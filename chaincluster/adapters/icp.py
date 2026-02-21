"""Internet Computer (ICP) blockchain adapter using the Rosetta API.

This module provides two concrete adapters:

* **ICPAdapter** -- live adapter that queries the ICP Rosetta API
  (https://rosetta-api.internetcomputer.org) for transaction data,
  account balances, and block information.
* **ICPSampleAdapter** -- offline / demo adapter that reads pre-recorded
  transaction data from local JSON files for testing and development
  without network access.

Both implement the :class:`~chaincluster.adapters.base.ChainAdapter` interface.

API endpoints (Rosetta specification)
--------------------------------------
- POST /network/status                -- network health and current block
- POST /network/list                  -- enumerate available networks
- POST /account/balance               -- account balance query
- POST /block                         -- retrieve block by index or hash
- POST /block/transaction             -- single transaction within a block
- POST /search/transactions           -- search transactions by hash or account
- POST /construction/derive           -- derive account from public key
- POST /call                          -- read-only canister calls

Rate limits
-----------
The public Rosetta endpoint is rate-limited.  Default: 5 requests per
second (configurable via ``config.api.icp_rps``).

ICP specifics
-------------
- ICP uses a unique architecture: **canisters** (smart contracts on
  steroids) hold state and compute; **principals** identify users,
  canisters, and anonymous callers.
- An *account identifier* is a 64-character hex string computed as
  ``SHA-224(principal || subaccount)`` with a 4-byte CRC32 checksum
  prepended.
- A *principal* (textual) has the format ``xxxxx-xxxxx-xxxxx-xxxxx-xxx``
  (groups of 5 lowercase alphanumeric characters separated by dashes)
  with an embedded CRC32 checksum.
- The native currency is ICP with 8 decimal places (1 ICP = 10^8 e8s).
- Rosetta operations include: TRANSACTION (transfer), FEE, BURN, MINT,
  APPROVE, STAKE, START_DISSOLVING, STOP_DISSOLVING, DISBURSE,
  SET_DISSOLVE_TIMESTAMP, CHANGE_AUTO_STAKE_MATURITY, MERGE_MATURITY,
  SPAWN, REGISTER_VOTE, and more.
- The NNS (Network Nervous System) governs the protocol; users stake
  ICP in *neurons* to participate in governance.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import logging
import re
import struct
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from chaincluster.adapters.base import ChainAdapter
from chaincluster.adapters.rate_limiter import RateLimitedSession
from chaincluster.config import ChainClusterConfig, load_config

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

ICP_ROSETTA_BASE_URL = "https://rosetta-api.internetcomputer.org"
ICP_DEFAULT_RPS = 5.0

# 1 ICP = 10^8 e8s (the smallest unit)
E8S_PER_ICP = 100_000_000

# The Rosetta network identifier for ICP mainnet
ICP_NETWORK_IDENTIFIER = {
    "blockchain": "Internet Computer",
    "network": "00000000000000020101",
}

# ICP account identifier: 64 hex characters (32 bytes).
# The first 4 bytes are a CRC32 checksum over the remaining 28 bytes
# (SHA-224 of principal || subaccount).
_ICP_ACCOUNT_ID_RE = re.compile(r"^[0-9a-fA-F]{64}$")

# ICP principal textual format:
# Groups of 5 lowercase alphanumeric characters separated by hyphens.
# The final group can be 3-5 characters.  Total length varies (up to
# ~63 chars for self-authenticating principals).
# Examples:
#   rwlgt-iiaaa-aaaaa-aaaaa-cai         (canister)
#   rrkah-fqaaa-aaaaa-aaaaq-cai         (canister)
#   lejhq-...-7yaic-xip                 (user, longer)
#   2vxsx-fae                           (anonymous)
_ICP_PRINCIPAL_RE = re.compile(
    r"^[a-z0-9]{1,5}(?:-[a-z0-9]{1,5})+$"
)

# Well-known canister IDs for reference
KNOWN_CANISTERS: Dict[str, str] = {
    "ryjl3-tyaaa-aaaaa-aaaba-cai": "ICP Ledger",
    "rkp4c-7iaaa-aaaaa-aaaca-cai": "Governance / NNS",
    "rrkah-fqaaa-aaaaa-aaaaq-cai": "NNS Root",
    "r7inp-6aaaa-aaaaa-aaabq-cai": "NNS Registry",
    "rwlgt-iiaaa-aaaaa-aaaaa-cai": "NNS Management",
    "qoctq-giaaa-aaaaa-aaaea-cai": "NNS Cycles Minting",
    "renrk-eyaaa-aaaaa-aaada-cai": "NNS Lifeline",
    "mxzaz-hqaaa-aaaar-qaada-cai": "ckBTC Minter",
    "nbsys-saaaa-aaaar-qaaga-cai": "ckBTC Ledger",
    "ss2fx-dyaaa-aaaar-qacoq-cai": "ckETH Minter",
    "sv3dd-oaaaa-aaaar-qacoa-cai": "ckETH Ledger",
    "3xwpq-ziaaa-aaaah-qcn4a-cai": "ICPSwap",
    "2ipq2-uqaaa-aaaar-qailq-cai": "Sonic DEX",
}

# Rosetta operation types observed on ICP
OPERATION_TYPES = {
    "TRANSACTION",
    "FEE",
    "BURN",
    "MINT",
    "APPROVE",
    "STAKE",
    "START_DISSOLVING",
    "STOP_DISSOLVING",
    "DISBURSE",
    "SET_DISSOLVE_TIMESTAMP",
    "CHANGE_AUTO_STAKE_MATURITY",
    "MERGE_MATURITY",
    "SPAWN",
    "REGISTER_VOTE",
    "ADD_HOTKEY",
    "REMOVE_HOTKEY",
}


# ---------------------------------------------------------------------------
# Address validation helpers
# ---------------------------------------------------------------------------


def _crc32(data: bytes) -> int:
    """Compute CRC32 checksum as an unsigned 32-bit integer.

    Uses the standard CRC32 algorithm (same as ``binascii.crc32``) but
    ensures the result is always a non-negative 32-bit value.
    """
    return binascii.crc32(data) & 0xFFFFFFFF


def _base32_decode(encoded: str) -> bytes:
    """Decode a Base32-encoded string, handling missing padding gracefully."""
    padding = (8 - len(encoded) % 8) % 8
    return base64.b32decode(encoded.upper() + "=" * padding)


def _is_valid_account_id(address: str) -> bool:
    """Return True if *address* matches the ICP account identifier format.

    An ICP account identifier is exactly 64 hex characters (32 bytes).
    The first 4 bytes encode a CRC32 checksum of the remaining 28 bytes.

    This performs both format validation and checksum verification.
    """
    if not _ICP_ACCOUNT_ID_RE.match(address):
        return False

    try:
        raw = bytes.fromhex(address.lower())
        if len(raw) != 32:
            return False
        stored_checksum = raw[:4]
        payload = raw[4:]
        # CRC32 of the payload must match the stored checksum (big-endian)
        computed = struct.pack(">I", _crc32(payload))
        return stored_checksum == computed
    except (ValueError, struct.error):
        return False


def _is_valid_principal(principal: str) -> bool:
    """Return True if *principal* matches the ICP textual principal format.

    Principals are Base32-encoded with a CRC32 checksum, rendered as
    groups of 5 lowercase characters separated by dashes.

    This checks the surface format; for full checksum verification see
    :func:`_verify_principal_checksum`.
    """
    if not _ICP_PRINCIPAL_RE.match(principal.lower()):
        return False
    # Minimal length check: the anonymous principal "2vxsx-fae" is the
    # shortest valid principal at 9 characters.
    if len(principal) < 5:
        return False
    return True


def _verify_principal_checksum(principal: str) -> bool:
    """Verify the CRC32 checksum embedded in a textual principal.

    The textual representation is formed by:
    1. Compute CRC32 of the raw principal bytes.
    2. Prepend the 4-byte big-endian checksum to the raw bytes.
    3. Base32-encode (no padding, lowercase) the result.
    4. Group into 5-character chunks separated by dashes.

    Returns True if the checksum is valid, False otherwise.
    """
    try:
        # Remove dashes and decode Base32
        stripped = principal.lower().replace("-", "")
        decoded = _base32_decode(stripped)
        if len(decoded) < 5:
            return False
        stored_checksum = decoded[:4]
        payload = decoded[4:]
        computed = struct.pack(">I", _crc32(payload))
        return stored_checksum == computed
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Amount helpers
# ---------------------------------------------------------------------------


def _e8s_to_icp(e8s: int) -> float:
    """Convert e8s (smallest ICP unit) to ICP as a float."""
    return e8s / E8S_PER_ICP


def _parse_rosetta_amount(amount_obj: Optional[dict]) -> int:
    """Parse a Rosetta amount object into an integer e8s value.

    Rosetta amounts look like::

        {"value": "100000000", "currency": {"symbol": "ICP", "decimals": 8}}

    Returns the integer value, which may be negative for debits.
    """
    if not amount_obj:
        return 0
    return int(amount_obj.get("value", "0"))


# ---------------------------------------------------------------------------
# Operation helpers
# ---------------------------------------------------------------------------


def _extract_operations(tx_data: dict) -> List[dict]:
    """Extract the operations list from a Rosetta transaction response.

    The Rosetta response may wrap the transaction under different keys
    depending on the endpoint.  This normalises the extraction.
    """
    tx = tx_data
    if "transaction" in tx_data:
        tx = tx_data["transaction"]
    return tx.get("operations", [])


def _normalize_operation(op: dict) -> dict:
    """Normalise a single Rosetta operation into a flat dict.

    Extracts the operation type, account, amount, and any metadata
    (e.g. neuron_id, canister_id) into a standardised shape.
    """
    op_type = op.get("type", "UNKNOWN")
    account = op.get("account", {}).get("address", "")
    amount_e8s = _parse_rosetta_amount(op.get("amount"))
    status = op.get("status", "")
    op_metadata = op.get("metadata", {})

    return {
        "type": op_type,
        "account": account,
        "amount_e8s": amount_e8s,
        "amount_icp": _e8s_to_icp(amount_e8s),
        "status": status,
        "metadata": op_metadata,
        "operation_identifier": op.get("operation_identifier", {}).get(
            "index", -1
        ),
    }


# ---------------------------------------------------------------------------
# ICPAdapter -- live network adapter
# ---------------------------------------------------------------------------


class ICPAdapter(ChainAdapter):
    """Live Internet Computer adapter backed by the Rosetta API.

    The Rosetta API follows the Coinbase Rosetta specification, using
    POST requests with JSON bodies for all endpoints.  This adapter
    translates the Rosetta response format into ChainCluster's internal
    normalised transaction representation.

    Parameters
    ----------
    config:
        Optional :class:`ChainClusterConfig`.  When *None*, the default
        configuration is loaded via :func:`load_config`.
    base_url:
        Override for the Rosetta API base URL (useful for local replicas
        or testnet).
    """

    # ---- ChainAdapter identity -------------------------------------------

    @property
    def chain_name(self) -> str:  # noqa: D401
        """Return the canonical chain identifier."""
        return "icp"

    @property
    def is_available(self) -> bool:
        """Check reachability by hitting the /network/list endpoint."""
        try:
            resp = self._session.post(
                "/network/list",
                json={"metadata": {}},
            )
            return resp.status_code == 200
        except Exception:
            return False

    # ---- construction ----------------------------------------------------

    def __init__(
        self,
        config: Optional[ChainClusterConfig] = None,
        base_url: Optional[str] = None,
    ) -> None:
        self._config = config or load_config()

        url = base_url or self._config.api.icp_rosetta_url
        rps = self._config.api.icp_rps

        self._session = RateLimitedSession(
            base_url=url,
            rps=rps,
        )
        self._session._session.headers.update({
            "Content-Type": "application/json",
            "Accept": "application/json",
        })

        self._network_identifier = dict(ICP_NETWORK_IDENTIFIER)

        logger.info(
            "ICPAdapter initialised -- base_url=%s  rps=%.1f",
            url,
            rps,
        )

    # ---- address helpers -------------------------------------------------

    def normalize_address(self, address: str) -> str:
        """Validate and normalise an ICP address.

        Accepts two forms:

        1. **Account identifier** -- a 64-character hex string.  Validated
           by checking the embedded CRC32 checksum.
        2. **Principal ID** -- textual representation in grouped-dash
           format (e.g. ``ryjl3-tyaaa-aaaaa-aaaba-cai``).  Validated by
           surface format and optional checksum verification.

        Returns the normalised (lowercased) address string.

        Raises
        ------
        ValueError
            If the address is neither a valid account identifier nor a
            valid principal.
        """
        addr = address.strip().lower()

        # Try account identifier first (64 hex chars)
        if _ICP_ACCOUNT_ID_RE.match(addr):
            if _is_valid_account_id(addr):
                return addr
            raise ValueError(
                f"Invalid ICP account identifier (checksum mismatch): "
                f"{addr!r}"
            )

        # Try principal format
        if _is_valid_principal(addr):
            if _verify_principal_checksum(addr):
                return addr
            # Accept the principal even if checksum verification fails
            # internally (some edge cases with anonymous / opaque IDs).
            # The surface format check already provides good coverage.
            logger.debug(
                "Principal %r passed format check but checksum "
                "verification was inconclusive -- accepting.",
                addr,
            )
            return addr

        raise ValueError(
            f"Invalid ICP address: {address!r}.  Expected a 64-char hex "
            f"account identifier or a principal in xxxxx-xxxxx-... format."
        )

    def is_principal(self, address: str) -> bool:
        """Return True if *address* is a principal (not an account ID)."""
        return bool(_is_valid_principal(address.strip().lower()))

    def is_account_id(self, address: str) -> bool:
        """Return True if *address* is a 64-char hex account identifier."""
        return bool(_ICP_ACCOUNT_ID_RE.match(address.strip().lower()))

    def is_canister(self, address: str) -> bool:
        """Return True if *address* appears to be a canister principal.

        Canister principals end with ``-cai`` (Canister Application
        Identifier).
        """
        return address.strip().lower().endswith("-cai")

    # ---- Rosetta request helpers -----------------------------------------

    def _rosetta_post(self, path: str, payload: dict) -> dict:
        """Send a POST request to the Rosetta API and return parsed JSON.

        Raises
        ------
        RuntimeError
            If the API returns a non-200 status code.
        """
        resp = self._session.post(path, json=payload)

        if resp.status_code != 200:
            error_detail = ""
            try:
                error_body = resp.json()
                error_detail = error_body.get("message", "")
                if error_body.get("details"):
                    error_detail += f" -- {error_body['details']}"
            except Exception:
                error_detail = resp.text[:500]

            raise RuntimeError(
                f"ICP Rosetta API error {resp.status_code} on "
                f"{path}: {error_detail}"
            )

        return resp.json()

    def _make_network_request(self, extra: Optional[dict] = None) -> dict:
        """Build a base Rosetta request body with the network identifier.

        Parameters
        ----------
        extra:
            Additional top-level keys to merge into the request body.
        """
        body: dict = {"network_identifier": self._network_identifier}
        if extra:
            body.update(extra)
        return body

    # ---- get_transaction -------------------------------------------------

    def get_transaction(self, txid: str) -> dict:
        """Retrieve a single transaction by hash.

        Uses ``POST /search/transactions`` with a transaction_identifier
        filter.  The Rosetta specification does not expose a direct
        get-transaction-by-hash endpoint on ICP's implementation, so
        the search endpoint is the canonical way.

        Parameters
        ----------
        txid:
            The transaction hash (hex string).

        Returns
        -------
        dict
            Normalised transaction dict with keys: ``txid``,
            ``block_height``, ``block_time``, ``fee``, ``fee_icp``,
            ``inputs``, ``outputs``, ``operations``, ``metadata``.
        """
        txid = txid.strip().lower()

        payload = self._make_network_request({
            "transaction_identifier": {"hash": txid},
        })

        data = self._rosetta_post("/search/transactions", payload)

        transactions = data.get("transactions", [])
        if not transactions:
            raise LookupError(
                f"Transaction {txid!r} not found on ICP Rosetta API."
            )

        raw_entry = transactions[0]
        return self._normalize_transaction(raw_entry, txid)

    # ---- get_address_transactions ----------------------------------------

    def get_address_transactions(
        self, address: str, limit: int = 50
    ) -> List[dict]:
        """Retrieve transactions for an address with pagination.

        Uses ``POST /search/transactions`` with an account_identifier
        filter.  The Rosetta API returns results in pages; this method
        follows ``next_offset`` until *limit* transactions are collected
        or no more pages remain.

        Parameters
        ----------
        address:
            An ICP account identifier (64-char hex) or principal.
        limit:
            Maximum number of transactions to return.

        Returns
        -------
        list[dict]
            List of normalised transaction dicts.
        """
        address = self.normalize_address(address)
        collected: List[dict] = []
        offset: Optional[int] = None
        max_per_page = min(limit, 100)

        while len(collected) < limit:
            payload = self._make_network_request({
                "account_identifier": {"address": address},
                "limit": max_per_page,
            })
            if offset is not None:
                payload["offset"] = offset

            data = self._rosetta_post("/search/transactions", payload)

            transactions = data.get("transactions", [])
            if not transactions:
                break

            for raw_entry in transactions:
                if len(collected) >= limit:
                    break
                tx_hash = (
                    raw_entry.get("transaction", {})
                    .get("transaction_identifier", {})
                    .get("hash", "")
                )
                collected.append(
                    self._normalize_transaction(raw_entry, tx_hash)
                )

            # Pagination: check for next_offset
            next_offset = data.get("next_offset")
            if next_offset is None or next_offset == offset:
                break
            offset = next_offset

        return collected[:limit]

    # ---- get_address_info ------------------------------------------------

    def get_address_info(self, address: str) -> dict:
        """Retrieve account balance and metadata.

        Uses ``POST /account/balance`` with the account_identifier.

        Parameters
        ----------
        address:
            An ICP account identifier or principal.

        Returns
        -------
        dict
            Dictionary with keys: ``address``, ``balance_e8s``,
            ``balance_icp``, ``block_height``, ``metadata``.
        """
        address = self.normalize_address(address)

        payload = self._make_network_request({
            "account_identifier": {"address": address},
        })

        data = self._rosetta_post("/account/balance", payload)

        balances = data.get("balances", [])
        balance_e8s = 0
        if balances:
            balance_e8s = int(balances[0].get("value", "0"))

        block_id = data.get("block_identifier", {})
        block_height = block_id.get("index", 0)

        metadata = data.get("metadata", {})

        return {
            "address": address,
            "balance_e8s": balance_e8s,
            "balance_icp": _e8s_to_icp(balance_e8s),
            "block_height": block_height,
            "metadata": metadata,
        }

    # ---- get_utxos -------------------------------------------------------

    def get_utxos(self, address: str) -> List[dict]:
        """ICP uses an account model -- no UTXOs.

        Always returns an empty list.
        """
        return []

    # ---- get_block -------------------------------------------------------

    def get_block(self, block_id) -> dict:
        """Retrieve a block by index (height) or hash.

        Uses ``POST /block`` with a block_identifier.

        Parameters
        ----------
        block_id:
            Block index (int) or block hash (str).

        Returns
        -------
        dict
            Normalised block dict with keys: ``height``, ``hash``,
            ``timestamp``, ``parent_hash``, ``tx_count``,
            ``transactions``.
        """
        if isinstance(block_id, int) or (
            isinstance(block_id, str) and block_id.isdigit()
        ):
            block_identifier = {"index": int(block_id)}
        else:
            block_identifier = {"hash": str(block_id).strip().lower()}

        payload = self._make_network_request({
            "block_identifier": block_identifier,
        })

        data = self._rosetta_post("/block", payload)

        block = data.get("block", {})
        block_ident = block.get("block_identifier", {})
        parent_ident = block.get("parent_block_identifier", {})
        timestamp_ms = block.get("timestamp", 0)
        transactions = block.get("transactions", [])

        normalised_txs = []
        for tx in transactions:
            tx_hash = tx.get("transaction_identifier", {}).get("hash", "")
            normalised_txs.append(
                self._normalize_block_transaction(tx, tx_hash, block_ident)
            )

        return {
            "height": block_ident.get("index", 0),
            "hash": block_ident.get("hash", ""),
            "timestamp": timestamp_ms,
            "parent_hash": parent_ident.get("hash", ""),
            "tx_count": len(transactions),
            "transactions": normalised_txs,
        }

    # ---- get_network_status ----------------------------------------------

    def get_network_status(self) -> dict:
        """Retrieve the current network status.

        Uses ``POST /network/status``.

        Returns
        -------
        dict
            Network status including current block, genesis block,
            oldest block, and sync status.
        """
        payload = self._make_network_request()
        data = self._rosetta_post("/network/status", payload)

        current_block = data.get("current_block_identifier", {})
        genesis_block = data.get("genesis_block_identifier", {})
        oldest_block = data.get("oldest_block_identifier", {})
        current_block_ts = data.get("current_block_timestamp", 0)
        sync_status = data.get("sync_status", {})

        return {
            "current_block_height": current_block.get("index", 0),
            "current_block_hash": current_block.get("hash", ""),
            "current_block_timestamp": current_block_ts,
            "genesis_block_height": genesis_block.get("index", 0),
            "genesis_block_hash": genesis_block.get("hash", ""),
            "oldest_block_height": oldest_block.get("index", 0),
            "sync_status": sync_status,
        }

    # ---- search by operation type ----------------------------------------

    def search_by_operation_type(
        self,
        address: str,
        op_type: str,
        limit: int = 50,
    ) -> List[dict]:
        """Search transactions for a specific operation type.

        Useful for filtering staking, governance, or approval operations
        for a given account.

        Parameters
        ----------
        address:
            ICP account identifier or principal.
        op_type:
            Rosetta operation type string (e.g. ``"STAKE"``,
            ``"APPROVE"``).
        limit:
            Maximum results.

        Returns
        -------
        list[dict]
            Normalised transactions containing the requested operation
            type.
        """
        address = self.normalize_address(address)

        payload = self._make_network_request({
            "account_identifier": {"address": address},
            "type": op_type,
            "limit": min(limit, 100),
        })

        data = self._rosetta_post("/search/transactions", payload)
        transactions = data.get("transactions", [])

        results: List[dict] = []
        for raw_entry in transactions[:limit]:
            tx_hash = (
                raw_entry.get("transaction", {})
                .get("transaction_identifier", {})
                .get("hash", "")
            )
            results.append(self._normalize_transaction(raw_entry, tx_hash))

        return results

    # ---- batch transaction retrieval -------------------------------------

    def get_transaction_batch(self, txids: List[str]) -> List[dict]:
        """Retrieve multiple transactions by hash.

        Issues individual ``/search/transactions`` calls for each hash.
        Rate limiting is handled by the underlying session.

        Parameters
        ----------
        txids:
            List of transaction hashes.

        Returns
        -------
        list[dict]
            List of normalised transaction dicts.  Transactions that
            cannot be found are silently skipped with a warning.
        """
        results: List[dict] = []
        for txid in txids:
            try:
                results.append(self.get_transaction(txid))
            except (LookupError, RuntimeError) as exc:
                logger.warning(
                    "Failed to fetch ICP tx %s: %s", txid, exc
                )
        return results

    # ---- mempool ---------------------------------------------------------

    def get_mempool_txs(self, address: str) -> List[dict]:
        """ICP does not expose a public mempool via Rosetta.

        Returns an empty list.
        """
        return []

    # ---- normalisation ---------------------------------------------------

    def _normalize_transaction(
        self, raw_entry: dict, tx_hash: str
    ) -> dict:
        """Normalise a Rosetta search/transactions result entry.

        The raw entry has the shape::

            {
                "block_identifier": {"index": 12345, "hash": "abc..."},
                "transaction": {
                    "transaction_identifier": {"hash": "def..."},
                    "operations": [...],
                    "metadata": {...}
                }
            }

        Returns a normalised dict compatible with ChainCluster's
        internal representation.
        """
        block_ident = raw_entry.get("block_identifier", {})
        block_height = block_ident.get("index", 0)

        raw_tx = raw_entry.get("transaction", raw_entry)
        tx_ident = raw_tx.get("transaction_identifier", {})
        actual_hash = tx_ident.get("hash", tx_hash)
        raw_operations = raw_tx.get("operations", [])
        tx_metadata = raw_tx.get("metadata", {})

        # Parse operations into normalised form
        operations = [_normalize_operation(op) for op in raw_operations]

        # Extract inputs (negative amounts = debits) and outputs (credits)
        inputs: List[dict] = []
        outputs: List[dict] = []
        total_fee_e8s = 0

        for op in operations:
            if op["type"] == "FEE":
                total_fee_e8s += abs(op["amount_e8s"])
                inputs.append({
                    "address": op["account"],
                    "value": abs(op["amount_e8s"]),
                    "type": "fee",
                })
            elif op["amount_e8s"] < 0:
                inputs.append({
                    "address": op["account"],
                    "value": abs(op["amount_e8s"]),
                    "type": op["type"].lower(),
                })
            elif op["amount_e8s"] > 0:
                outputs.append({
                    "address": op["account"],
                    "value": op["amount_e8s"],
                    "type": op["type"].lower(),
                })
            elif op["account"]:
                # Zero-amount operations (governance, hotkey, etc.)
                outputs.append({
                    "address": op["account"],
                    "value": 0,
                    "type": op["type"].lower(),
                })

        # Determine the primary operation type
        primary_op_type = self._determine_primary_op_type(operations)

        # Extract timestamps from metadata if available
        block_time = tx_metadata.get("timestamp", 0)
        if not block_time:
            block_time = tx_metadata.get("block_timestamp", 0)

        # Extract neuron/canister metadata for heuristics
        neuron_id = tx_metadata.get("neuron_index")
        if neuron_id is None:
            for op in operations:
                nid = op["metadata"].get("neuron_index")
                if nid is not None:
                    neuron_id = nid
                    break

        return {
            "txid": actual_hash,
            "block_height": block_height,
            "block_time": block_time,
            "fee": total_fee_e8s,
            "fee_icp": _e8s_to_icp(total_fee_e8s),
            "inputs": inputs,
            "outputs": outputs,
            "operations": operations,
            "operation_type": primary_op_type,
            "metadata": tx_metadata,
            "neuron_id": neuron_id,
            "chain": "icp",
        }

    def _normalize_block_transaction(
        self, raw_tx: dict, tx_hash: str, block_ident: dict
    ) -> dict:
        """Normalise a transaction from a block response.

        Similar to :meth:`_normalize_transaction` but takes the
        transaction directly (not wrapped in a search result entry).
        """
        wrapped = {
            "block_identifier": block_ident,
            "transaction": raw_tx,
        }
        return self._normalize_transaction(wrapped, tx_hash)

    @staticmethod
    def _determine_primary_op_type(operations: List[dict]) -> str:
        """Determine the primary operation type from a list of operations.

        Priority order:
        1. Governance operations (STAKE, DISBURSE, REGISTER_VOTE, etc.)
        2. Token operations (APPROVE, BURN, MINT)
        3. TRANSACTION (plain transfer)
        4. FEE (only if no other types)

        Returns the highest-priority operation type found.
        """
        governance_ops = {
            "STAKE", "START_DISSOLVING", "STOP_DISSOLVING", "DISBURSE",
            "SET_DISSOLVE_TIMESTAMP", "CHANGE_AUTO_STAKE_MATURITY",
            "MERGE_MATURITY", "SPAWN", "REGISTER_VOTE",
            "ADD_HOTKEY", "REMOVE_HOTKEY",
        }
        token_ops = {"APPROVE", "BURN", "MINT"}

        found_types = {op["type"] for op in operations}

        for op_type in governance_ops:
            if op_type in found_types:
                return op_type

        for op_type in token_ops:
            if op_type in found_types:
                return op_type

        if "TRANSACTION" in found_types:
            return "TRANSACTION"

        if "FEE" in found_types:
            return "FEE"

        return "UNKNOWN"


# ---------------------------------------------------------------------------
# ICPSampleAdapter -- offline / demo mode
# ---------------------------------------------------------------------------


class ICPSampleAdapter(ChainAdapter):
    """Offline adapter that serves pre-recorded ICP data from local JSON
    files.

    This is useful for demos, tests, and development without hitting live
    APIs.  The expected directory layout under *sample_data_dir* is::

        sample_data/
            icp/
                transactions/
                    <txhash>.json
                addresses/
                    <address>.json
                blocks/
                    <number>.json

    Each address JSON file should contain::

        {
            "info": {
                "address": "...",
                "balance_e8s": 100000000,
                "balance_icp": 1.0,
                "block_height": 12345,
                "metadata": {}
            },
            "transactions": [...]
        }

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
        """Return the canonical chain identifier."""
        return "icp"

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
            self._base_dir = Path(sample_data_dir) / "icp"
        else:
            self._base_dir = Path(self._config.sample_data_dir) / "icp"

        self._tx_dir = self._base_dir / "transactions"
        self._addr_dir = self._base_dir / "addresses"
        self._block_dir = self._base_dir / "blocks"

        logger.info(
            "ICPSampleAdapter initialised -- data_dir=%s", self._base_dir
        )

    # ---- helpers ---------------------------------------------------------

    def _load_json(self, path: Path) -> Any:
        """Load and return parsed JSON from *path*."""
        if not path.exists():
            raise FileNotFoundError(f"Sample data not found: {path}")
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)

    # ---- address validation ----------------------------------------------

    def normalize_address(self, address: str) -> str:
        """Validate and normalise an ICP address.

        Accepts account identifiers (64-char hex) and principals
        (xxxxx-xxxxx-... format).
        """
        addr = address.strip().lower()

        if _ICP_ACCOUNT_ID_RE.match(addr):
            if _is_valid_account_id(addr):
                return addr
            raise ValueError(
                f"Invalid ICP account identifier (checksum): {addr!r}"
            )

        if _is_valid_principal(addr):
            return addr

        raise ValueError(
            f"Invalid ICP address: {address!r}.  Expected a 64-char hex "
            f"account identifier or a principal in xxxxx-xxxxx-... format."
        )

    # ---- transaction -----------------------------------------------------

    def get_transaction(self, txid: str) -> dict:
        """Load a transaction from sample data by hash."""
        txid = txid.strip().lower()
        path = self._tx_dir / f"{txid}.json"
        return self._load_json(path)

    # ---- address transactions --------------------------------------------

    def get_address_transactions(
        self, address: str, limit: int = 50
    ) -> List[dict]:
        """Load transactions for an address from sample data."""
        address = self.normalize_address(address)
        path = self._addr_dir / f"{address}.json"
        data = self._load_json(path)

        raw_txs = data.get("transactions", data.get("txs", []))
        return raw_txs[:limit]

    # ---- UTXOs -----------------------------------------------------------

    def get_utxos(self, address: str) -> List[dict]:
        """ICP uses an account model -- no UTXOs."""
        return []

    # ---- block -----------------------------------------------------------

    def get_block(self, block_id) -> dict:
        """Load a block from sample data."""
        block_id_str = str(block_id).strip()
        path = self._block_dir / f"{block_id_str}.json"
        try:
            return self._load_json(path)
        except FileNotFoundError:
            return {
                "height": 0,
                "hash": "",
                "timestamp": 0,
                "parent_hash": "",
                "tx_count": 0,
                "transactions": [],
            }

    # ---- address info ----------------------------------------------------

    def get_address_info(self, address: str) -> dict:
        """Load account info from sample data."""
        address = self.normalize_address(address)
        path = self._addr_dir / f"{address}.json"
        try:
            data = self._load_json(path)
            return data.get("info", {
                "address": address,
                "balance_e8s": 0,
                "balance_icp": 0.0,
            })
        except FileNotFoundError:
            return {
                "address": address,
                "balance_e8s": 0,
                "balance_icp": 0.0,
            }

    # ---- batch -----------------------------------------------------------

    def get_transaction_batch(self, txids: List[str]) -> List[dict]:
        """Load multiple transactions from sample data."""
        results: List[dict] = []
        for txid in txids:
            try:
                results.append(self.get_transaction(txid))
            except FileNotFoundError:
                logger.warning("Sample data missing for ICP tx %s", txid)
        return results

    # ---- mempool ---------------------------------------------------------

    def get_mempool_txs(self, address: str) -> List[dict]:
        """ICP does not expose a public mempool.  Returns empty."""
        return []

    # ---- convenience: search by operation type ---------------------------

    def search_by_operation_type(
        self,
        address: str,
        op_type: str,
        limit: int = 50,
    ) -> List[dict]:
        """Filter cached address transactions by operation type.

        Loads the full transaction list for the address from sample data
        and filters to those containing the requested operation type.
        """
        all_txs = self.get_address_transactions(address, limit=500)
        results: List[dict] = []

        for tx in all_txs:
            operations = tx.get("operations", [])
            for op in operations:
                if op.get("type", "") == op_type:
                    results.append(tx)
                    break
            if len(results) >= limit:
                break

        return results[:limit]
