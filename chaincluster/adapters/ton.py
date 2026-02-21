"""TON (The Open Network) blockchain adapter using the TON Center HTTP API v2.

This module provides two concrete adapters:

* **TONAdapter** -- live adapter that queries the TON Center API at
  ``https://toncenter.com/api/v2``.
* **TONSampleAdapter** -- offline / demo adapter that reads pre-recorded
  transaction data from local JSON files so the clustering engine can be
  exercised without network access.

Both implement the :class:`~chaincluster.adapters.base.ChainAdapter` interface.

TON Architecture Notes
----------------------
TON uses a workchain-based architecture:

- **Workchain 0** (basechain): Standard user accounts and smart contracts.
- **Workchain -1** (masterchain): Validator and governance contracts.

Address formats:

- **Raw format**: ``<workchain>:<64-hex-chars>``  (e.g. ``0:abcd...1234``)
- **User-friendly format**: Base64url-encoded 36-byte string, prefixed with
  flags that indicate bounceable (``EQ``) or non-bounceable (``UQ``) variants.
  The encoding includes a 1-byte tag, 1-byte workchain, 32-byte hash, and
  2-byte CRC16.

Transactions are identified by a triple: ``(account, lt, hash)`` where ``lt``
is the *logical time* -- a monotonically increasing counter per account.

Messages between contracts (internal messages) and from external sources
(external messages) form the primary transaction model.

API endpoint
------------
- TON Center v2: https://toncenter.com/api/v2

Rate limits
-----------
Without an API key the rate limit is roughly 1 rps.  With a key (available
from https://toncenter.com) the limit is typically 10 rps.

Protocol
--------
All calls use HTTP GET with query parameters.  Responses are JSON with a
top-level ``ok`` boolean and ``result`` field.
"""

from __future__ import annotations

import base64
import json
import logging
import re
import struct
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from chaincluster.adapters.base import ChainAdapter
from chaincluster.adapters.rate_limiter import RateLimitedSession
from chaincluster.config import ChainClusterConfig, load_config

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_API_URL = "https://toncenter.com/api/v2"
DEFAULT_RPS = 10.0

# Raw address format: workchain_id:64_hex_chars
_RAW_ADDR_RE = re.compile(r"^(-1|0):[0-9a-fA-F]{64}$")

# User-friendly base64url address: starts with EQ or UQ (bounceable / non-bounceable)
# 48 characters of base64url (36 bytes encoded).
_FRIENDLY_ADDR_RE = re.compile(
    r"^(?:EQ|UQ)[A-Za-z0-9_\-]{46}$"
)

# Known TON system addresses
ELECTOR_CONTRACT = "-1:3333333333333333333333333333333333333333333333333333333333333333"
CONFIG_CONTRACT = "-1:5555555555555555555555555555555555555555555555555555555555555555"

# TON nanoton to TON conversion
NANOTON = 1_000_000_000


def _crc16(data: bytes) -> int:
    """Compute CRC16-CCITT for TON address checksums."""
    crc = 0
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = (crc << 1) ^ 0x1021
            else:
                crc <<= 1
            crc &= 0xFFFF
    return crc


def _is_valid_raw_address(address: str) -> bool:
    """Return True if *address* matches the raw TON address format.

    Raw format: ``<workchain>:<64-hex-chars>`` where workchain is ``0``
    (basechain) or ``-1`` (masterchain).
    """
    return bool(_RAW_ADDR_RE.match(address))


def _is_valid_friendly_address(address: str) -> bool:
    """Return True if *address* matches the user-friendly base64url format.

    User-friendly addresses start with ``EQ`` (bounceable) or ``UQ``
    (non-bounceable) and are 48 characters of base64url encoding.
    """
    return bool(_FRIENDLY_ADDR_RE.match(address))


def _friendly_to_raw(address: str) -> str:
    """Convert a user-friendly base64url address to raw workchain:hex format.

    The 36-byte decoded payload is structured as:

    - 1 byte: tag (0x11 = bounceable, 0x51 = non-bounceable; +0x80 for testnet)
    - 1 byte: workchain_id (signed int8)
    - 32 bytes: account hash
    - 2 bytes: CRC16 checksum

    Parameters
    ----------
    address:
        User-friendly address string (48 chars, base64url).

    Returns
    -------
    str
        Raw address in ``workchain:hex`` format.

    Raises
    ------
    ValueError
        If the address is malformed or the checksum is invalid.
    """
    # Convert base64url to standard base64 for decoding
    b64_standard = address.replace("-", "+").replace("_", "/")

    # Pad if necessary
    padding = 4 - (len(b64_standard) % 4)
    if padding < 4:
        b64_standard += "=" * padding

    try:
        raw_bytes = base64.b64decode(b64_standard)
    except Exception as exc:
        raise ValueError(f"Failed to decode base64 address: {exc}") from exc

    if len(raw_bytes) != 36:
        raise ValueError(
            f"Decoded address must be 36 bytes, got {len(raw_bytes)}"
        )

    # Verify CRC16
    payload = raw_bytes[:34]
    expected_crc = struct.unpack(">H", raw_bytes[34:36])[0]
    actual_crc = _crc16(payload)

    if expected_crc != actual_crc:
        raise ValueError(
            f"Address CRC16 mismatch: expected {expected_crc:#06x}, "
            f"got {actual_crc:#06x}"
        )

    # Extract workchain (signed int8) and hash
    _tag = raw_bytes[0]
    workchain = struct.unpack("b", raw_bytes[1:2])[0]
    account_hash = raw_bytes[2:34].hex()

    return f"{workchain}:{account_hash}"


def _raw_to_friendly(raw_address: str, bounceable: bool = True) -> str:
    """Convert a raw workchain:hex address to user-friendly base64url format.

    Parameters
    ----------
    raw_address:
        Address in ``workchain:hex`` format.
    bounceable:
        If True, produce a bounceable (EQ-prefixed) address; otherwise
        non-bounceable (UQ-prefixed).

    Returns
    -------
    str
        User-friendly base64url-encoded address (48 chars).
    """
    parts = raw_address.split(":")
    if len(parts) != 2:
        raise ValueError(f"Invalid raw address format: {raw_address!r}")

    workchain = int(parts[0])
    account_hash = bytes.fromhex(parts[1])

    if len(account_hash) != 32:
        raise ValueError(
            f"Account hash must be 32 bytes, got {len(account_hash)}"
        )

    # Tag byte: 0x11 for bounceable, 0x51 for non-bounceable (mainnet)
    tag = 0x11 if bounceable else 0x51

    # Build payload: tag + workchain (signed int8) + hash
    payload = struct.pack("bB", tag, workchain & 0xFF) if workchain >= 0 else (
        struct.pack("b", tag) + struct.pack("b", workchain)
    )

    # Actually, let's be more precise with the struct packing
    payload = bytes([tag]) + struct.pack("b", workchain) + account_hash

    # Append CRC16
    crc = _crc16(payload)
    full_bytes = payload + struct.pack(">H", crc)

    # Encode as base64url without padding
    encoded = base64.urlsafe_b64encode(full_bytes).decode("ascii").rstrip("=")
    return encoded


# ---------------------------------------------------------------------------
# TONAdapter -- live network adapter
# ---------------------------------------------------------------------------

class TONAdapter(ChainAdapter):
    """Live TON adapter backed by the TON Center HTTP API v2.

    Parameters
    ----------
    config:
        Optional :class:`ChainClusterConfig`.  When *None*, the default
        configuration is loaded via :func:`load_config`.
    api_url:
        Explicit override for the TON Center API URL.  Takes precedence
        over the config value.
    rps:
        Requests-per-second rate limit.
    api_key:
        TON Center API key.  Without a key, the public endpoint is limited
        to approximately 1 rps.
    """

    # ---- ChainAdapter identity -------------------------------------------

    @property
    def chain_name(self) -> str:  # noqa: D401
        return "ton"

    @property
    def is_available(self) -> bool:
        """Check reachability by fetching masterchain info."""
        try:
            result = self._api_call("getMasterchainInfo")
            return isinstance(result, dict) and "last" in result
        except Exception:
            return False

    # ---- construction ----------------------------------------------------

    def __init__(
        self,
        config: Optional[ChainClusterConfig] = None,
        api_url: Optional[str] = None,
        rps: Optional[float] = None,
        api_key: Optional[str] = None,
    ) -> None:
        self._config = config or load_config()

        url = api_url or getattr(self._config.api, "toncenter_url", DEFAULT_API_URL)
        rate = rps or getattr(self._config.api, "toncenter_rps", DEFAULT_RPS)
        self._api_key = (
            api_key
            or getattr(self._config.api, "toncenter_key", "")
        )

        self._session = RateLimitedSession(
            base_url=url,
            rps=rate,
        )

        logger.info(
            "TONAdapter initialised -- api=%s  rps=%.1f  has_key=%s",
            url,
            rate,
            bool(self._api_key),
        )

    # ---- HTTP transport --------------------------------------------------

    def _api_call(
        self,
        method: str,
        params: Optional[Dict[str, Any]] = None,
    ) -> Any:
        """Execute a TON Center API GET request and return the ``result`` field.

        All TON Center v2 responses have the shape::

            {"ok": true, "result": ...}

        On error::

            {"ok": false, "error": "...", "code": 429}

        Parameters
        ----------
        method:
            API method name (appended to the base URL path).
        params:
            Query parameters for the GET request.

        Returns
        -------
        Any
            The ``result`` field from the API response.

        Raises
        ------
        RuntimeError
            On HTTP errors or API-level errors.
        """
        query_params = dict(params or {})

        # Attach API key if available
        if self._api_key:
            query_params["api_key"] = self._api_key

        resp = self._session.get(method, params=query_params)

        if resp.status_code == 429:
            logger.warning("TON Center rate limit hit (429), backing off...")
            time.sleep(2)
            return self._api_call(method, params)

        if resp.status_code != 200:
            raise RuntimeError(
                f"TON Center returned HTTP {resp.status_code} for {method}"
            )

        data = resp.json()

        if not data.get("ok"):
            error_msg = data.get("error", "Unknown error")
            error_code = data.get("code", "?")
            raise RuntimeError(
                f"TON Center API error {error_code}: {error_msg}"
            )

        return data.get("result")

    # ---- address helpers -------------------------------------------------

    def normalize_address(self, address: str) -> str:
        """Validate and return the canonical (raw) form of a TON address.

        Accepts both raw format (``workchain:hex``) and user-friendly
        base64url format (``EQ...`` / ``UQ...``).  The canonical form
        returned is always the raw format for consistent internal use.

        Parameters
        ----------
        address:
            TON address in either raw or user-friendly format.

        Returns
        -------
        str
            Canonical raw address (``workchain:64hex``).

        Raises
        ------
        ValueError
            If the address does not match any known TON address format.
        """
        if not isinstance(address, str) or not address.strip():
            raise ValueError("Address must be a non-empty string")

        addr = address.strip()

        # Raw format: workchain:hex
        if _is_valid_raw_address(addr):
            # Normalize hex to lowercase
            parts = addr.split(":")
            return f"{parts[0]}:{parts[1].lower()}"

        # User-friendly format: EQ.../UQ...
        if _is_valid_friendly_address(addr):
            raw = _friendly_to_raw(addr)
            parts = raw.split(":")
            return f"{parts[0]}:{parts[1].lower()}"

        raise ValueError(
            f"Invalid TON address: {addr!r}. "
            "Expected raw format (workchain:hex) or "
            "user-friendly format (EQ.../UQ...)"
        )

    # ---- single transaction ----------------------------------------------

    def get_transaction(self, txid: str) -> dict:
        """Fetch a single transaction by its composite identifier.

        TON transactions are identified by the triple
        ``(account, lt, hash)``.  The *txid* parameter should be formatted
        as ``<account>:<lt>:<hash>`` or just the transaction hash.

        For account-specific lookup, use the TON Center ``getTransactions``
        endpoint with account, lt, and hash parameters.

        Parameters
        ----------
        txid:
            Transaction identifier.  Can be:
            - ``account:lt:hash`` composite format
            - Transaction hash alone (requires knowing the account)

        Returns
        -------
        dict
            Normalised transaction data.
        """
        txid = txid.strip()

        # Parse composite format: account:lt:hash
        parts = txid.split(":")
        if len(parts) >= 4:
            # Raw account address has workchain:hash, so format is
            # workchain:account_hash:lt:tx_hash
            account = f"{parts[0]}:{parts[1]}"
            lt = parts[2]
            tx_hash = parts[3]
        elif len(parts) == 3:
            # Could be EQ_address:lt:hash or 0:account:lt
            # Try parsing as workchain:account being the first two
            if parts[0] in ("0", "-1"):
                # Looks like raw address start, but missing the tx hash
                # Treat as hash-only lookup
                logger.warning(
                    "Ambiguous txid format %r, treating as hash-only", txid
                )
                return {}
            else:
                # Probably friendly_address:lt:hash where friendly has no colon
                account = parts[0]
                lt = parts[1]
                tx_hash = parts[2]
        else:
            logger.warning(
                "Cannot look up TON transaction by hash alone. "
                "Use format account:lt:hash.  Got: %s", txid
            )
            return {}

        # Resolve account to raw format if needed
        try:
            account = self.normalize_address(account)
        except ValueError:
            pass  # Keep as-is if it doesn't validate

        result = self._api_call("getTransactions", {
            "address": account,
            "lt": lt,
            "hash": tx_hash,
            "limit": 1,
        })

        if not result or not isinstance(result, list) or len(result) == 0:
            return {}

        return self._normalize_tx(result[0])

    # ---- address transactions --------------------------------------------

    def get_address_transactions(
        self, address: str, limit: int = 50
    ) -> list[dict]:
        """Return up to *limit* recent transactions for *address*.

        Uses the ``getTransactions`` endpoint with logical time (``lt``)
        pagination.  TON paginates by providing the ``lt`` and ``hash``
        of the last transaction in each page to fetch the next batch.

        Parameters
        ----------
        address:
            TON address in any supported format.
        limit:
            Maximum number of transactions to return.

        Returns
        -------
        list[dict]
            List of normalised transaction dicts, ordered by logical time
            (most recent first).
        """
        address = self.normalize_address(address)

        all_txs: list[dict] = []
        remaining = limit
        lt: Optional[str] = None
        tx_hash: Optional[str] = None

        while remaining > 0:
            batch_size = min(remaining, 50)  # TON Center max per request

            params: Dict[str, Any] = {
                "address": address,
                "limit": batch_size,
            }

            # Pagination: use lt and hash from previous batch
            if lt is not None and tx_hash is not None:
                params["lt"] = lt
                params["hash"] = tx_hash

            result = self._api_call("getTransactions", params)

            if not result or not isinstance(result, list):
                break

            if len(result) == 0:
                break

            # When paginating, the first item of the new page is the same
            # as the last item of the previous page, so skip it.
            start_idx = 1 if lt is not None else 0
            new_txs = result[start_idx:]

            if not new_txs:
                break

            for raw_tx in new_txs:
                normalized = self._normalize_tx(raw_tx)
                if normalized:
                    all_txs.append(normalized)

            remaining -= len(new_txs)

            # Set pagination cursors from the last transaction
            last_tx = result[-1]
            lt = str(last_tx.get("transaction_id", {}).get("lt", ""))
            tx_hash = last_tx.get("transaction_id", {}).get("hash", "")

            if not lt or not tx_hash:
                break

        return all_txs[:limit]

    # ---- UTXOs (not applicable) ------------------------------------------

    def get_utxos(self, address: str) -> list[dict]:
        """TON uses an account model, not UTXOs.  Always returns ``[]``."""
        return []

    # ---- block info ------------------------------------------------------

    def get_block(self, block_id) -> dict:
        """Fetch block header information.

        In TON, blocks are identified by ``(workchain, shard, seqno)`` but
        this method accepts a masterchain sequence number for simplicity.

        Parameters
        ----------
        block_id:
            Masterchain block sequence number.

        Returns
        -------
        dict
            Block metadata including ``workchain``, ``shard``, ``seqno``,
            ``root_hash``, ``file_hash``, and ``gen_utime``.
        """
        seqno = int(block_id)

        # First get masterchain info to determine the shard
        try:
            mc_info = self._api_call("getMasterchainInfo")
        except RuntimeError:
            return {}

        if not mc_info or not isinstance(mc_info, dict):
            return {}

        # Use lookupBlock to find the block by seqno
        try:
            result = self._api_call("lookupBlock", {
                "workchain": -1,
                "shard": "-9223372036854775808",  # masterchain shard
                "seqno": seqno,
            })
        except RuntimeError:
            return {}

        if not result or not isinstance(result, dict):
            return {}

        return {
            "workchain": result.get("workchain", -1),
            "shard": result.get("shard", ""),
            "seqno": result.get("seqno", seqno),
            "root_hash": result.get("root_hash", ""),
            "file_hash": result.get("file_hash", ""),
            "gen_utime": result.get("gen_utime", 0),
            "global_id": result.get("global_id", 0),
        }

    # ---- address info ----------------------------------------------------

    def get_address_info(self, address: str) -> dict:
        """Return account information for *address*.

        Uses the ``getAddressInformation`` endpoint to retrieve the account
        balance, state (``active``, ``uninitialized``, ``frozen``), and
        code hash for smart contract accounts.

        Returns
        -------
        dict
            Keys: ``address``, ``balance_nanoton``, ``balance_ton``,
            ``state``, ``code_hash``, ``data_hash``, ``last_transaction_lt``,
            ``last_transaction_hash``.
        """
        address = self.normalize_address(address)

        result = self._api_call("getAddressInformation", {
            "address": address,
        })

        if not result or not isinstance(result, dict):
            return {
                "address": address,
                "balance_nanoton": 0,
                "balance_ton": 0.0,
                "state": "unknown",
                "code_hash": "",
                "data_hash": "",
                "last_transaction_lt": "",
                "last_transaction_hash": "",
            }

        balance = int(result.get("balance", 0))

        return {
            "address": address,
            "balance_nanoton": balance,
            "balance_ton": balance / NANOTON,
            "state": result.get("state", "unknown"),
            "code_hash": result.get("code", {}).get("hash", "") if isinstance(result.get("code"), dict) else "",
            "data_hash": result.get("data", {}).get("hash", "") if isinstance(result.get("data"), dict) else "",
            "last_transaction_lt": result.get("last_transaction_id", {}).get("lt", ""),
            "last_transaction_hash": result.get("last_transaction_id", {}).get("hash", ""),
            "frozen_hash": result.get("frozen_hash", ""),
        }

    # ---- extended methods ------------------------------------------------

    def get_address_balance(self, address: str) -> int:
        """Return the balance of *address* in nanotons.

        Uses the ``getAddressBalance`` endpoint for a lightweight query
        that avoids fetching full account state.
        """
        address = self.normalize_address(address)
        result = self._api_call("getAddressBalance", {
            "address": address,
        })
        return int(result) if result else 0

    def get_address_state(self, address: str) -> str:
        """Return the state of *address*: active, uninitialized, or frozen."""
        address = self.normalize_address(address)
        result = self._api_call("getAddressState", {
            "address": address,
        })
        return str(result) if result else "unknown"

    def detect_jetton_wallets(self, owner_address: str) -> list[dict]:
        """Attempt to detect jetton wallet contracts owned by *owner_address*.

        This is done by scanning recent transactions for ``transfer_notification``
        messages from known jetton wallet contracts.

        Parameters
        ----------
        owner_address:
            The owner address to scan for jetton activity.

        Returns
        -------
        list[dict]
            List of dicts with keys: ``jetton_wallet``, ``jetton_master``,
            ``balance`` (if determinable).
        """
        txs = self.get_address_transactions(owner_address, limit=100)
        jetton_wallets: Dict[str, dict] = {}

        for tx in txs:
            for msg in tx.get("in_messages", []) + tx.get("out_messages", []):
                # Jetton transfer notifications come from jetton wallet contracts
                op_code = msg.get("op_code", "")
                if op_code in ("0x7362d09c", "transfer_notification"):
                    source = msg.get("source", "")
                    if source and source not in jetton_wallets:
                        jetton_wallets[source] = {
                            "jetton_wallet": source,
                            "jetton_master": msg.get("metadata", {}).get("jetton_master", ""),
                            "balance": msg.get("metadata", {}).get("amount", 0),
                        }

        return list(jetton_wallets.values())

    def run_get_method(
        self,
        address: str,
        method: str,
        stack: Optional[list] = None,
    ) -> Any:
        """Execute a get method on a smart contract.

        Uses the ``runGetMethod`` endpoint.  This is useful for querying
        jetton wallet data, NFT metadata, etc.

        Parameters
        ----------
        address:
            Contract address.
        method:
            Name of the get method to call.
        stack:
            Input stack parameters (list of TVM stack entries).

        Returns
        -------
        Any
            The ``result`` field, typically containing ``stack`` and
            ``exit_code``.
        """
        address = self.normalize_address(address)

        params: Dict[str, Any] = {
            "address": address,
            "method": method,
        }
        if stack:
            params["stack"] = json.dumps(stack)

        return self._api_call("runGetMethod", params)

    # ---- batch fetch (override) ------------------------------------------

    def get_transaction_batch(self, txids: list[str]) -> list[dict]:
        """Fetch multiple transactions.

        Since TON Center does not support batch requests natively, this
        iterates through each txid sequentially.

        Failed fetches are logged and skipped rather than raising.
        """
        results: list[dict] = []
        for txid in txids:
            try:
                tx = self.get_transaction(txid)
                if tx:
                    results.append(tx)
            except Exception as exc:
                logger.warning("Failed to fetch TON tx %s: %s", txid, exc)
        return results

    # ---- mempool ---------------------------------------------------------

    def get_mempool_txs(self, address: str) -> list[dict]:
        """TON does not expose a public mempool.  Always returns ``[]``."""
        return []

    # ---- internal: normalise raw tx --------------------------------------

    @staticmethod
    def _normalize_tx(raw: dict) -> dict:
        """Convert a raw TON Center ``getTransactions`` entry into the
        ChainCluster internal representation.

        The TON Center ``getTransactions`` response items have the shape::

            {
                "transaction_id": {"lt": "12345", "hash": "base64..."},
                "utime": 1700000000,
                "fee": "1000000",
                "storage_fee": "500000",
                "other_fee": "500000",
                "in_msg": {
                    "source": "0:abc...",
                    "destination": "0:def...",
                    "value": "1000000000",
                    "message": "...",
                    "msg_data": {"@type": "msg.dataText", "text": "..."},
                    "body_hash": "...",
                },
                "out_msgs": [
                    {
                        "source": "0:def...",
                        "destination": "0:ghi...",
                        "value": "500000000",
                        ...
                    }
                ],
                "data": "...",
                "address": {"account_address": "0:def..."},
            }
        """
        if not raw:
            return {}

        tx_id = raw.get("transaction_id", {})
        lt = tx_id.get("lt", "")
        tx_hash = tx_id.get("hash", "")
        account_addr = raw.get("address", {}).get("account_address", "")

        # Compute a composite transaction identifier
        txid = f"{account_addr}:{lt}:{tx_hash}" if account_addr else tx_hash

        # Fee in nanotons
        fee = int(raw.get("fee", 0))
        storage_fee = int(raw.get("storage_fee", 0))
        other_fee = int(raw.get("other_fee", 0))

        # Process incoming message
        in_msg = raw.get("in_msg", {}) or {}
        in_messages: list[dict] = []

        if in_msg and (in_msg.get("source") or in_msg.get("value")):
            in_value = int(in_msg.get("value", 0))

            # Parse message body for op code
            msg_data = in_msg.get("msg_data", {}) or {}
            op_code = ""
            body_text = ""

            if isinstance(msg_data, dict):
                msg_type = msg_data.get("@type", "")
                if msg_type == "msg.dataText":
                    body_text = msg_data.get("text", "")
                elif msg_type == "msg.dataRaw":
                    body_raw = msg_data.get("body", "")
                    # First 4 bytes of the body cell is typically the op code
                    if body_raw and len(body_raw) >= 8:
                        op_code = body_raw[:8]

            in_messages.append({
                "source": in_msg.get("source", ""),
                "destination": in_msg.get("destination", ""),
                "value": in_value,
                "fwd_fee": int(in_msg.get("fwd_fee", 0)),
                "ihr_fee": int(in_msg.get("ihr_fee", 0)),
                "created_lt": in_msg.get("created_lt", ""),
                "body_hash": in_msg.get("body_hash", ""),
                "msg_data_type": msg_data.get("@type", "") if isinstance(msg_data, dict) else "",
                "body_text": body_text,
                "op_code": op_code,
                "bounce": in_msg.get("bounce", False),
                "bounced": in_msg.get("bounced", False),
            })

        # Process outgoing messages
        out_messages: list[dict] = []
        for out_msg in raw.get("out_msgs", []):
            if not out_msg:
                continue

            out_value = int(out_msg.get("value", 0))
            msg_data = out_msg.get("msg_data", {}) or {}
            op_code = ""
            body_text = ""

            if isinstance(msg_data, dict):
                msg_type = msg_data.get("@type", "")
                if msg_type == "msg.dataText":
                    body_text = msg_data.get("text", "")
                elif msg_type == "msg.dataRaw":
                    body_raw = msg_data.get("body", "")
                    if body_raw and len(body_raw) >= 8:
                        op_code = body_raw[:8]

            out_messages.append({
                "source": out_msg.get("source", ""),
                "destination": out_msg.get("destination", ""),
                "value": out_value,
                "fwd_fee": int(out_msg.get("fwd_fee", 0)),
                "ihr_fee": int(out_msg.get("ihr_fee", 0)),
                "created_lt": out_msg.get("created_lt", ""),
                "body_hash": out_msg.get("body_hash", ""),
                "msg_data_type": msg_data.get("@type", "") if isinstance(msg_data, dict) else "",
                "body_text": body_text,
                "op_code": op_code,
                "bounce": out_msg.get("bounce", False),
                "bounced": out_msg.get("bounced", False),
            })

        # Build inputs/outputs from messages for compatibility with the
        # standard ChainCluster transaction model
        inputs: list[dict] = []
        outputs: list[dict] = []

        # The in_msg sender is an input
        if in_messages:
            for msg in in_messages:
                if msg["source"] and msg["value"] > 0:
                    inputs.append({
                        "address": msg["source"],
                        "value": msg["value"],
                    })

        # The fee payer (account owner) is also an input
        if fee > 0:
            inputs.append({
                "address": account_addr,
                "value": fee,
                "is_fee": True,
            })

        # Out message destinations are outputs
        for msg in out_messages:
            if msg["destination"] and msg["value"] > 0:
                outputs.append({
                    "address": msg["destination"],
                    "value": msg["value"],
                })

        # Collect all unique addresses involved
        addresses_involved: list[str] = []
        for addr in [account_addr] + [m["source"] for m in in_messages] + \
                     [m["destination"] for m in in_messages] + \
                     [m["source"] for m in out_messages] + \
                     [m["destination"] for m in out_messages]:
            if addr and addr not in addresses_involved:
                addresses_involved.append(addr)

        return {
            "txid": txid,
            "tx_hash": tx_hash,
            "lt": lt,
            "account": account_addr,
            "block_time": raw.get("utime", 0),
            "fee": fee,
            "storage_fee": storage_fee,
            "other_fee": other_fee,
            "inputs": inputs,
            "outputs": outputs,
            "in_messages": in_messages,
            "out_messages": out_messages,
            "addresses_involved": addresses_involved,
            "total_out_value": sum(m["value"] for m in out_messages),
            "total_in_value": sum(m["value"] for m in in_messages),
            "message_count": len(in_messages) + len(out_messages),
            "data": raw.get("data", ""),
        }


# ---------------------------------------------------------------------------
# TONSampleAdapter -- offline / demo mode
# ---------------------------------------------------------------------------

class TONSampleAdapter(ChainAdapter):
    """Offline adapter that serves pre-recorded TON data from local JSON files.

    This is useful for demos, tests, and development without hitting the
    live TON Center API.  The expected directory layout under
    *sample_data_dir* is::

        sample_data/
            ton/
                transactions/
                    <account_lt_hash>.json
                addresses/
                    <address>.json
                blocks/
                    <seqno>.json

    Parameters
    ----------
    config:
        Optional configuration.  The ``sample_data_dir`` field controls
        where data is loaded from.
    sample_data_dir:
        Explicit override for the data directory.  Takes precedence over
        the config value when both are provided.
    """

    @property
    def chain_name(self) -> str:  # noqa: D401
        return "ton"

    @property
    def is_available(self) -> bool:
        """Return True when the sample data directory exists."""
        return self._base_dir.is_dir()

    def __init__(
        self,
        config: Optional[ChainClusterConfig] = None,
        sample_data_dir: Optional[str] = None,
    ) -> None:
        self._config = config or load_config()

        if sample_data_dir is not None:
            self._base_dir = Path(sample_data_dir) / "ton"
        else:
            self._base_dir = Path(self._config.sample_data_dir) / "ton"

        self._tx_dir = self._base_dir / "transactions"
        self._addr_dir = self._base_dir / "addresses"
        self._block_dir = self._base_dir / "blocks"

        logger.info(
            "TONSampleAdapter initialised -- data_dir=%s", self._base_dir
        )

    # ---- helpers ---------------------------------------------------------

    def _load_json(self, path: Path) -> Any:
        """Load and return parsed JSON from *path*, or raise FileNotFoundError."""
        if not path.exists():
            raise FileNotFoundError(f"Sample data not found: {path}")
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)

    # ---- address ---------------------------------------------------------

    def normalize_address(self, address: str) -> str:
        """Validate and normalise a TON address.

        Accepts raw and user-friendly formats.  Returns raw format.
        """
        if not isinstance(address, str) or not address.strip():
            raise ValueError("Address must be a non-empty string")

        addr = address.strip()

        if _is_valid_raw_address(addr):
            parts = addr.split(":")
            return f"{parts[0]}:{parts[1].lower()}"

        if _is_valid_friendly_address(addr):
            raw = _friendly_to_raw(addr)
            parts = raw.split(":")
            return f"{parts[0]}:{parts[1].lower()}"

        raise ValueError(f"Invalid TON address: {addr!r}")

    # ---- transaction -----------------------------------------------------

    def get_transaction(self, txid: str) -> dict:
        """Load a pre-recorded transaction by its identifier.

        Tries multiple filename patterns: the full composite id, the
        tx hash, and a sanitised version of the txid.
        """
        txid = txid.strip()
        # Try exact match first
        path = self._tx_dir / f"{txid.replace(':', '_')}.json"
        if not path.exists():
            # Try hash-only match
            parts = txid.split(":")
            if len(parts) >= 3:
                # Last part might be the hash
                hash_only = parts[-1]
                path = self._tx_dir / f"{hash_only}.json"

        return self._load_json(path)

    # ---- address transactions --------------------------------------------

    def get_address_transactions(
        self, address: str, limit: int = 50
    ) -> list[dict]:
        address = self.normalize_address(address)
        # Replace colons with underscores for filesystem safety
        safe_addr = address.replace(":", "_")
        path = self._addr_dir / f"{safe_addr}.json"
        data = self._load_json(path)
        txs = data.get("transactions", data.get("txs", []))
        return txs[:limit]

    # ---- UTXOs -----------------------------------------------------------

    def get_utxos(self, address: str) -> list[dict]:
        return []  # TON uses account model

    # ---- block -----------------------------------------------------------

    def get_block(self, block_id) -> dict:
        seqno_str = str(block_id).strip()
        path = self._block_dir / f"{seqno_str}.json"
        return self._load_json(path)

    # ---- address info ----------------------------------------------------

    def get_address_info(self, address: str) -> dict:
        address = self.normalize_address(address)
        safe_addr = address.replace(":", "_")
        path = self._addr_dir / f"{safe_addr}.json"
        try:
            data = self._load_json(path)
        except FileNotFoundError:
            return {
                "address": address,
                "balance_nanoton": 0,
                "balance_ton": 0.0,
                "state": "unknown",
            }

        info = data.get("info", data.get("account_info", {}))
        balance = int(info.get("balance", info.get("balance_nanoton", 0)))
        return {
            "address": address,
            "balance_nanoton": balance,
            "balance_ton": balance / NANOTON,
            "state": info.get("state", "unknown"),
            "code_hash": info.get("code_hash", ""),
            "data_hash": info.get("data_hash", ""),
        }

    # ---- batch -----------------------------------------------------------

    def get_transaction_batch(self, txids: list[str]) -> list[dict]:
        results: list[dict] = []
        for txid in txids:
            try:
                results.append(self.get_transaction(txid))
            except FileNotFoundError:
                logger.warning("Sample data missing for TON tx %s", txid)
        return results

    # ---- mempool ---------------------------------------------------------

    def get_mempool_txs(self, address: str) -> list[dict]:
        return []  # TON does not expose a public mempool
