"""XRP Ledger blockchain adapter using XRPL JSON-RPC API.

This module provides two concrete adapters:

* **XRPAdapter** -- live adapter that queries the XRPL public JSON-RPC
  endpoint (``https://s1.ripple.com:51234``) for transaction, account,
  ledger, and trust-line data.
* **XRPSampleAdapter** -- offline / demo adapter that reads pre-recorded
  XRP ledger data from local JSON files so the clustering engine can be
  exercised without network access.

Both implement the :class:`~chaincluster.adapters.base.ChainAdapter` interface.

API endpoints
-------------
- XRPL JSON-RPC (primary): https://s1.ripple.com:51234
- XRPL Cluster (fallback):  https://xrplcluster.com

The JSON-RPC 2.0 interface accepts POST requests with a JSON body
containing ``method`` and ``params`` fields.

Key RPC methods
---------------
- ``tx``            -- fetch a single transaction by hash
- ``account_tx``    -- paginated transaction history for an account
- ``account_info``  -- account balance, sequence, and metadata
- ``account_lines`` -- trust lines (IOU relationships)
- ``ledger``        -- ledger (block) data by index or hash

Ripple epoch
------------
XRP Ledger timestamps use a custom epoch that starts on
2000-01-01T00:00:00Z (Unix timestamp 946684800).  All ``date`` fields
returned by the RPC are seconds since that epoch.

Rate limits
-----------
Public XRPL nodes tolerate approximately 5 requests per second for
sustained traffic.  Burst rates may be higher, but we enforce 5 rps
to be a good citizen.
"""

from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path
from typing import Any, Optional

from chaincluster.adapters.base import ChainAdapter
from chaincluster.adapters.rate_limiter import RateLimitedSession
from chaincluster.config import ChainClusterConfig, load_config

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# XRP constants
# ---------------------------------------------------------------------------

# Ripple epoch offset: seconds between Unix epoch and Ripple epoch
# (2000-01-01T00:00:00Z)
RIPPLE_EPOCH_OFFSET = 946684800

# 1 XRP = 1,000,000 drops
DROPS_PER_XRP = 1_000_000

# ---------------------------------------------------------------------------
# Address validation
# ---------------------------------------------------------------------------

# XRP addresses are base58-encoded, start with "r", and are 25-35 characters.
# The alphabet excludes 0, O, I, l (same as Bitcoin base58check).
_XRP_ADDRESS_RE = re.compile(
    r"^r[1-9A-HJ-NP-Za-km-z]{24,34}$"
)

# X-addresses (tagged format) start with "X" and are 46 characters.
_X_ADDRESS_RE = re.compile(
    r"^X[1-9A-HJ-NP-Za-km-z]{45}$"
)


def _is_valid_xrp_address(address: str) -> bool:
    """Return True if *address* looks like a valid XRP mainnet address.

    Supports both classic r-addresses and X-addresses.  This is a
    format-only check (prefix + length + charset) -- it does NOT
    verify the base58 checksum.
    """
    if _XRP_ADDRESS_RE.match(address):
        return True
    if _X_ADDRESS_RE.match(address):
        return True
    return False


def _ripple_time_to_unix(ripple_time: int) -> int:
    """Convert a Ripple epoch timestamp to a Unix epoch timestamp."""
    return ripple_time + RIPPLE_EPOCH_OFFSET


def _drops_to_xrp(drops: int | str) -> float:
    """Convert drops (smallest XRP unit) to XRP."""
    return int(drops) / DROPS_PER_XRP


def _parse_amount(amount) -> dict:
    """Parse an XRPL Amount field.

    XRP amounts are represented as strings of drops (e.g. ``"1000000"``).
    IOU amounts are objects with ``currency``, ``issuer``, and ``value``
    fields.

    Returns
    -------
    dict
        ``{value: <float>, currency: <str>, issuer: <str|None>}``
    """
    if isinstance(amount, str):
        # Native XRP amount in drops
        return {
            "value": int(amount),
            "currency": "XRP",
            "issuer": None,
            "is_native": True,
        }
    elif isinstance(amount, dict):
        # IOU token
        return {
            "value": float(amount.get("value", "0")),
            "currency": amount.get("currency", ""),
            "issuer": amount.get("issuer"),
            "is_native": False,
        }
    return {"value": 0, "currency": "unknown", "issuer": None, "is_native": False}


# ---------------------------------------------------------------------------
# XRPAdapter -- live network adapter
# ---------------------------------------------------------------------------

class XRPAdapter(ChainAdapter):
    """Live XRP Ledger adapter backed by the XRPL public JSON-RPC API.

    All data is fetched via JSON-RPC 2.0 POST requests to the primary
    endpoint (``https://s1.ripple.com:51234``).  A fallback endpoint
    (``https://xrplcluster.com``) is tried when the primary is
    unavailable.

    Parameters
    ----------
    config:
        Optional :class:`ChainClusterConfig`.  When *None*, the default
        configuration is loaded via :func:`load_config`.
    primary_url:
        Override the primary JSON-RPC endpoint URL.
    fallback_url:
        Override the fallback JSON-RPC endpoint URL.
    """

    DEFAULT_PRIMARY_URL = "https://s1.ripple.com:51234"
    DEFAULT_FALLBACK_URL = "https://xrplcluster.com"
    DEFAULT_RPS = 5.0

    # ---- ChainAdapter identity -------------------------------------------

    @property
    def chain_name(self) -> str:  # noqa: D401
        return "xrp"

    @property
    def is_available(self) -> bool:
        """Check reachability by requesting the latest validated ledger."""
        try:
            result = self._rpc_request("server_info", [{}])
            return result.get("info", {}).get("validated_ledger") is not None
        except Exception:
            # Try fallback
            try:
                result = self._rpc_request(
                    "server_info", [{}], use_fallback=True
                )
                return result.get("info", {}).get("validated_ledger") is not None
            except Exception:
                return False

    # ---- construction ----------------------------------------------------

    def __init__(
        self,
        config: Optional[ChainClusterConfig] = None,
        primary_url: Optional[str] = None,
        fallback_url: Optional[str] = None,
    ) -> None:
        self._config = config or load_config()

        self._primary_url = primary_url or self.DEFAULT_PRIMARY_URL
        self._fallback_url = fallback_url or self.DEFAULT_FALLBACK_URL

        self._primary = RateLimitedSession(
            base_url=self._primary_url,
            rps=self.DEFAULT_RPS,
        )
        self._fallback = RateLimitedSession(
            base_url=self._fallback_url,
            rps=self.DEFAULT_RPS,
        )

        logger.info(
            "XRPAdapter initialised -- primary=%s  fallback=%s",
            self._primary_url,
            self._fallback_url,
        )

    # ---- JSON-RPC helpers ------------------------------------------------

    def _rpc_request(
        self,
        method: str,
        params: list,
        *,
        use_fallback: bool = False,
    ) -> dict:
        """Execute a single JSON-RPC 2.0 request and return the result.

        Parameters
        ----------
        method:
            The RPC method name (e.g. ``"tx"``, ``"account_tx"``).
        params:
            The ``params`` array for the RPC call.
        use_fallback:
            When True, use the fallback session instead of the primary.

        Returns
        -------
        dict
            The ``result`` field from the JSON-RPC response.

        Raises
        ------
        RuntimeError
            When the RPC returns an error or a non-200 HTTP status.
        """
        payload = {
            "method": method,
            "params": params,
        }

        session = self._fallback if use_fallback else self._primary
        resp = session.post("", json=payload)

        if resp.status_code != 200:
            raise RuntimeError(
                f"XRPL RPC HTTP {resp.status_code} for method={method}"
            )

        data = resp.json()
        result = data.get("result", {})

        # XRPL returns errors inside the result object
        if result.get("error"):
            raise RuntimeError(
                f"XRPL RPC error for method={method}: "
                f"{result.get('error')} - {result.get('error_message', '')}"
            )

        return result

    def _rpc_with_fallback(self, method: str, params: list) -> dict:
        """Try the primary endpoint first; fall back on error.

        Returns
        -------
        dict
            The ``result`` field from the JSON-RPC response.

        Raises
        ------
        RuntimeError
            When both endpoints fail.
        """
        # --- primary ---
        try:
            return self._rpc_request(method, params)
        except Exception as exc:
            logger.debug(
                "Primary XRPL RPC failed for %s: %s, trying fallback",
                method, exc,
            )

        # --- fallback ---
        try:
            return self._rpc_request(method, params, use_fallback=True)
        except Exception as exc:
            raise RuntimeError(
                f"Both XRPL endpoints failed for method={method}: {exc}"
            ) from exc

    # ---- address helpers -------------------------------------------------

    def normalize_address(self, address: str) -> str:
        """Validate and return the canonical form of an XRP address.

        XRP classic addresses (r-addresses) and X-addresses are
        case-sensitive and returned as-is after whitespace trimming.

        Raises
        ------
        ValueError
            If the address does not match any recognised XRP format.
        """
        if not isinstance(address, str) or not address.strip():
            raise ValueError("Address must be a non-empty string")

        addr = address.strip()

        if not _is_valid_xrp_address(addr):
            raise ValueError(
                f"Invalid XRP address: {addr!r} "
                "(expected r-address [25-35 chars] or X-address [46 chars])"
            )
        return addr

    # ---- single transaction ----------------------------------------------

    def get_transaction(self, txid: str) -> dict:
        """Fetch a transaction by its hash and return a normalised dict.

        The XRP Ledger ``tx`` RPC method returns the full transaction
        object including metadata (affected nodes, delivered amounts).

        Returns
        -------
        dict
            Normalised transaction with keys: ``txid``, ``block_height``
            (ledger_index), ``block_time``, ``fee``, ``inputs``,
            ``outputs``, ``tx_type``, ``destination_tag``, ``source_tag``,
            ``amount``, ``sender``, ``destination``.
        """
        txid = txid.strip()

        result = self._rpc_with_fallback("tx", [{
            "transaction": txid,
            "binary": False,
        }])

        return self._normalize_tx(result)

    # ---- address transactions (paginated) --------------------------------

    def get_address_transactions(
        self, address: str, limit: int = 50
    ) -> list[dict]:
        """Return up to *limit* transactions for *address*, paginated.

        Uses the ``account_tx`` RPC method with a ``marker`` for
        pagination.  Each page returns up to ``limit`` transactions
        (the server caps at 400 per request).
        """
        address = self.normalize_address(address)
        result_txs: list[dict] = []
        marker = None
        page_limit = min(limit, 400)  # XRPL max per request

        while len(result_txs) < limit:
            params: dict[str, Any] = {
                "account": address,
                "limit": page_limit,
                "forward": False,  # newest first
            }
            if marker is not None:
                params["marker"] = marker

            result = self._rpc_with_fallback("account_tx", [params])

            transactions = result.get("transactions", [])
            if not transactions:
                break

            for tx_entry in transactions:
                if len(result_txs) >= limit:
                    break
                # account_tx wraps each tx in {tx: {...}, meta: {...}}
                raw_tx = tx_entry.get("tx", tx_entry)
                meta = tx_entry.get("meta", {})
                normalized = self._normalize_tx(raw_tx, meta=meta)
                result_txs.append(normalized)

            # Pagination: check for marker
            marker = result.get("marker")
            if marker is None:
                break

        return result_txs

    # ---- UTXOs (not applicable) ------------------------------------------

    def get_utxos(self, address: str) -> list[dict]:
        """XRP uses an account model, not UTXOs.  Always returns ``[]``."""
        return []

    # ---- block (ledger) info ---------------------------------------------

    def get_block(self, block_id: str | int) -> dict:
        """Fetch ledger metadata by index (height) or hash.

        Parameters
        ----------
        block_id:
            Ledger index (int or numeric str) or ledger hash (hex str).

        Returns
        -------
        dict
            Keys: ``hash``, ``height`` (ledger_index), ``timestamp``,
            ``tx_count``, ``close_time``, ``parent_hash``,
            ``total_coins``.
        """
        params: dict[str, Any] = {
            "transactions": False,
            "expand": False,
        }

        if isinstance(block_id, int) or (
            isinstance(block_id, str) and block_id.isdigit()
        ):
            params["ledger_index"] = int(block_id)
        else:
            params["ledger_hash"] = str(block_id).strip()

        result = self._rpc_with_fallback("ledger", [params])

        ledger = result.get("ledger", result.get("ledger_current", {}))

        close_time = ledger.get("close_time", 0)

        return {
            "hash": ledger.get("ledger_hash", ledger.get("hash", "")),
            "height": ledger.get("ledger_index"),
            "timestamp": _ripple_time_to_unix(close_time) if close_time else None,
            "close_time": close_time,
            "tx_count": ledger.get("txn_count", len(ledger.get("transactions", []))),
            "parent_hash": ledger.get("parent_hash", ""),
            "total_coins": ledger.get("total_coins", ""),
        }

    # ---- address info ----------------------------------------------------

    def get_address_info(self, address: str) -> dict:
        """Return account information for *address*.

        Uses the ``account_info`` RPC method to fetch balance, sequence
        number, and owner count.

        Returns
        -------
        dict
            Keys: ``address``, ``balance`` (in drops), ``balance_xrp``,
            ``sequence``, ``owner_count``, ``flags``.
        """
        address = self.normalize_address(address)

        result = self._rpc_with_fallback("account_info", [{
            "account": address,
            "strict": True,
            "ledger_index": "validated",
        }])

        account_data = result.get("account_data", {})
        balance_drops = int(account_data.get("Balance", "0"))

        return {
            "address": address,
            "balance": balance_drops,
            "balance_xrp": _drops_to_xrp(balance_drops),
            "sequence": account_data.get("Sequence", 0),
            "owner_count": account_data.get("OwnerCount", 0),
            "flags": account_data.get("Flags", 0),
        }

    # ---- trust lines -----------------------------------------------------

    def get_trust_lines(self, address: str, limit: int = 200) -> list[dict]:
        """Return trust lines for *address*.

        Uses the ``account_lines`` RPC method.

        Returns
        -------
        list[dict]
            Each entry has keys: ``account`` (peer), ``currency``,
            ``balance``, ``limit``, ``limit_peer``, ``quality_in``,
            ``quality_out``.
        """
        address = self.normalize_address(address)
        all_lines: list[dict] = []
        marker = None

        while len(all_lines) < limit:
            params: dict[str, Any] = {
                "account": address,
                "limit": min(limit - len(all_lines), 400),
            }
            if marker is not None:
                params["marker"] = marker

            result = self._rpc_with_fallback("account_lines", [params])

            lines = result.get("lines", [])
            if not lines:
                break

            for line in lines:
                all_lines.append({
                    "account": line.get("account", ""),
                    "currency": line.get("currency", ""),
                    "balance": line.get("balance", "0"),
                    "limit": line.get("limit", "0"),
                    "limit_peer": line.get("limit_peer", "0"),
                    "quality_in": line.get("quality_in", 0),
                    "quality_out": line.get("quality_out", 0),
                })

            marker = result.get("marker")
            if marker is None:
                break

        return all_lines

    # ---- batch fetch -----------------------------------------------------

    def get_transaction_batch(self, txids: list[str]) -> list[dict]:
        """Fetch multiple transactions sequentially with rate limiting.

        Failed fetches are logged and skipped rather than raising.
        """
        results: list[dict] = []
        for txid in txids:
            try:
                results.append(self.get_transaction(txid))
            except Exception as exc:
                logger.warning("Failed to fetch XRP tx %s: %s", txid, exc)
        return results

    # ---- internal: normalise raw tx --------------------------------------

    @staticmethod
    def _normalize_tx(raw_tx: dict, *, meta: Optional[dict] = None) -> dict:
        """Convert an XRPL RPC transaction dict to the ChainCluster
        internal representation.

        Parameters
        ----------
        raw_tx:
            The raw transaction object from the XRPL RPC.
        meta:
            Optional metadata object (from ``account_tx`` wrapper).
            If not provided, ``raw_tx.get("meta")`` is used.

        Returns
        -------
        dict
            Normalised transaction.
        """
        if meta is None:
            meta = raw_tx.get("meta", raw_tx.get("metaData", {}))

        tx_type = raw_tx.get("TransactionType", "unknown")
        txid = raw_tx.get("hash", "")

        # Ledger / block info
        ledger_index = raw_tx.get("ledger_index", raw_tx.get("inLedger"))

        # Timestamp conversion: Ripple epoch -> Unix epoch
        ripple_date = raw_tx.get("date", 0)
        block_time = _ripple_time_to_unix(ripple_date) if ripple_date else None

        # Fee is always in drops
        fee = int(raw_tx.get("Fee", "0"))

        # Sender
        sender = raw_tx.get("Account", "")

        # Destination (for Payment-type transactions)
        destination = raw_tx.get("Destination", "")
        destination_tag = raw_tx.get("DestinationTag")
        source_tag = raw_tx.get("SourceTag")

        # Amount parsing
        amount_raw = raw_tx.get("Amount")
        amount = _parse_amount(amount_raw) if amount_raw is not None else {
            "value": 0, "currency": "XRP", "issuer": None, "is_native": True,
        }

        # Delivered amount (actual amount received, accounting for
        # partial payments)
        delivered_raw = (
            meta.get("delivered_amount")
            or meta.get("DeliveredAmount")
            or amount_raw
        )
        delivered = _parse_amount(delivered_raw) if delivered_raw is not None else amount

        # Transaction result / success
        tx_result = meta.get("TransactionResult", "")
        success = tx_result == "tesSUCCESS"

        # Build inputs/outputs in the common ChainCluster format
        inputs: list[dict] = []
        outputs: list[dict] = []

        if tx_type == "Payment" and sender and destination:
            inputs.append({
                "address": sender,
                "value": delivered["value"],
            })
            outputs.append({
                "address": destination,
                "value": delivered["value"],
            })
        elif sender:
            # Non-payment transaction types (OfferCreate, TrustSet, etc.)
            inputs.append({
                "address": sender,
                "value": fee,
            })

        # Memos (sometimes used for forensic metadata)
        memos = []
        for memo_wrapper in raw_tx.get("Memos", []):
            memo = memo_wrapper.get("Memo", {})
            memos.append({
                "type": memo.get("MemoType", ""),
                "data": memo.get("MemoData", ""),
            })

        return {
            "txid": txid,
            "block_height": ledger_index,
            "block_time": block_time,
            "fee": fee,
            "inputs": inputs,
            "outputs": outputs,
            "tx_type": tx_type,
            "sender": sender,
            "destination": destination,
            "destination_tag": destination_tag,
            "source_tag": source_tag,
            "amount": amount,
            "delivered_amount": delivered,
            "success": success,
            "tx_result": tx_result,
            "memos": memos,
            "metadata": {
                "flags": raw_tx.get("Flags", 0),
                "sequence": raw_tx.get("Sequence", 0),
                "signing_pub_key": raw_tx.get("SigningPubKey", ""),
            },
        }


# ---------------------------------------------------------------------------
# XRPSampleAdapter -- offline / demo mode
# ---------------------------------------------------------------------------

class XRPSampleAdapter(ChainAdapter):
    """Offline adapter that serves pre-recorded XRP Ledger data from
    local JSON files.

    This is useful for demos, tests, and development without hitting
    live XRPL APIs.  The expected directory layout under
    *sample_data_dir* is::

        sample_data/
            xrp/
                transactions/
                    <hash>.json         -- individual transaction files
                addresses/
                    <address>.json      -- address info + transaction list
                ledgers/
                    <index_or_hash>.json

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
        return "xrp"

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
            self._base_dir = Path(sample_data_dir) / "xrp"
        else:
            self._base_dir = Path(self._config.sample_data_dir) / "xrp"

        self._tx_dir = self._base_dir / "transactions"
        self._addr_dir = self._base_dir / "addresses"
        self._ledger_dir = self._base_dir / "ledgers"

        logger.info("XRPSampleAdapter initialised -- data_dir=%s", self._base_dir)

    # ---- helpers ---------------------------------------------------------

    def _load_json(self, path: Path) -> Any:
        """Load and return parsed JSON from *path*, or raise FileNotFoundError."""
        if not path.exists():
            raise FileNotFoundError(f"Sample data not found: {path}")
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)

    # ---- address ---------------------------------------------------------

    def normalize_address(self, address: str) -> str:
        addr = address.strip()
        if not _is_valid_xrp_address(addr):
            raise ValueError(f"Invalid XRP address: {addr!r}")
        return addr

    # ---- transaction -----------------------------------------------------

    def get_transaction(self, txid: str) -> dict:
        txid = txid.strip()
        path = self._tx_dir / f"{txid}.json"
        raw = self._load_json(path)
        return XRPAdapter._normalize_tx(raw)

    # ---- address transactions --------------------------------------------

    def get_address_transactions(
        self, address: str, limit: int = 50
    ) -> list[dict]:
        address = self.normalize_address(address)
        path = self._addr_dir / f"{address}.json"
        data = self._load_json(path)

        raw_txs = data.get("transactions", data.get("txs", []))
        result: list[dict] = []
        for raw_tx in raw_txs[:limit]:
            result.append(XRPAdapter._normalize_tx(raw_tx))
        return result

    # ---- UTXOs -----------------------------------------------------------

    def get_utxos(self, address: str) -> list[dict]:
        """XRP uses an account model.  Always returns ``[]``."""
        return []

    # ---- block (ledger) --------------------------------------------------

    def get_block(self, block_id: str | int) -> dict:
        block_id_str = str(block_id).strip()
        path = self._ledger_dir / f"{block_id_str}.json"
        raw = self._load_json(path)
        ledger = raw.get("ledger", raw)
        close_time = ledger.get("close_time", 0)
        return {
            "hash": ledger.get("ledger_hash", ledger.get("hash", block_id_str)),
            "height": ledger.get("ledger_index"),
            "timestamp": _ripple_time_to_unix(close_time) if close_time else None,
            "close_time": close_time,
            "tx_count": ledger.get("txn_count", len(ledger.get("transactions", []))),
            "parent_hash": ledger.get("parent_hash", ""),
            "total_coins": ledger.get("total_coins", ""),
        }

    # ---- address info ----------------------------------------------------

    def get_address_info(self, address: str) -> dict:
        address = self.normalize_address(address)
        path = self._addr_dir / f"{address}.json"
        data = self._load_json(path)

        account_data = data.get("account_data", data.get("info", {}))
        balance_drops = int(account_data.get("Balance", account_data.get("balance", "0")))

        return {
            "address": address,
            "balance": balance_drops,
            "balance_xrp": _drops_to_xrp(balance_drops),
            "sequence": account_data.get("Sequence", account_data.get("sequence", 0)),
            "owner_count": account_data.get("OwnerCount", account_data.get("owner_count", 0)),
            "flags": account_data.get("Flags", account_data.get("flags", 0)),
        }

    # ---- trust lines (from sample data) ----------------------------------

    def get_trust_lines(self, address: str, limit: int = 200) -> list[dict]:
        """Load trust lines from sample data."""
        address = self.normalize_address(address)
        path = self._addr_dir / f"{address}.json"
        try:
            data = self._load_json(path)
        except FileNotFoundError:
            return []

        lines = data.get("trust_lines", data.get("lines", []))
        return [
            {
                "account": line.get("account", ""),
                "currency": line.get("currency", ""),
                "balance": line.get("balance", "0"),
                "limit": line.get("limit", "0"),
                "limit_peer": line.get("limit_peer", "0"),
                "quality_in": line.get("quality_in", 0),
                "quality_out": line.get("quality_out", 0),
            }
            for line in lines[:limit]
        ]

    # ---- batch -----------------------------------------------------------

    def get_transaction_batch(self, txids: list[str]) -> list[dict]:
        results: list[dict] = []
        for txid in txids:
            try:
                results.append(self.get_transaction(txid))
            except FileNotFoundError:
                logger.warning("Sample data missing for XRP tx %s", txid)
        return results

    # ---- mempool ---------------------------------------------------------

    def get_mempool_txs(self, address: str) -> list[dict]:
        """XRP sample adapter does not support mempool data."""
        return []
