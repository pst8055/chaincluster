"""Stellar blockchain adapter using the Horizon REST API.

This module provides two concrete adapters:

* **StellarAdapter** -- live adapter that queries the Stellar Horizon
  API (``https://horizon.stellar.org``) for transaction, account,
  operation, and effect data.
* **StellarSampleAdapter** -- offline / demo adapter that reads
  pre-recorded Stellar data from local JSON files so the clustering
  engine can be exercised without network access.

Both implement the :class:`~chaincluster.adapters.base.ChainAdapter` interface.

API endpoints
-------------
- Horizon (primary): https://horizon.stellar.org

The Horizon API is RESTful and returns JSON.  Pagination uses cursor-
based links (``_links.next.href``).

Stellar model
-------------
Stellar uses an **account-based** model.  Transactions contain one or
more *operations* (payments, path payments, manage offers, set options,
etc.).  Each operation can produce *effects* that describe what changed
on the ledger.

Memos are attached at the **transaction** level, not the operation level.
Supported memo types: ``text``, ``id``, ``hash``, ``return``.

Address formats
---------------
- **G-addresses**: Ed25519 public keys, 56 characters, base32-encoded
  starting with ``G``.
- **M-addresses**: Muxed accounts (SEP-0023), 69 characters, base32-
  encoded starting with ``M``.  These embed a G-address plus a 64-bit
  memo ID.

Rate limits
-----------
The public Horizon server generally permits 10 requests per second.
The rate is configurable via ``config.api.horizon_rps``.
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
# Stellar constants
# ---------------------------------------------------------------------------

# 1 XLM = 10,000,000 stroops
STROOPS_PER_XLM = 10_000_000

# ---------------------------------------------------------------------------
# Address validation
# ---------------------------------------------------------------------------

# G-address: Ed25519 public key, base32, 56 characters
_STELLAR_G_ADDRESS_RE = re.compile(r"^G[A-Z2-7]{55}$")

# M-address (muxed account, SEP-0023): base32, 69 characters
_STELLAR_M_ADDRESS_RE = re.compile(r"^M[A-Z2-7]{68}$")


def _is_valid_stellar_address(address: str) -> bool:
    """Return True if *address* looks like a valid Stellar address.

    Supports G-addresses (Ed25519 public keys) and M-addresses (muxed
    accounts).  This is a format-only check (prefix + length + charset)
    -- it does NOT verify the base32 checksum.
    """
    if _STELLAR_G_ADDRESS_RE.match(address):
        return True
    if _STELLAR_M_ADDRESS_RE.match(address):
        return True
    return False


def _stroops_to_xlm(stroops: int | str) -> float:
    """Convert stroops (smallest Stellar unit) to XLM."""
    return int(stroops) / STROOPS_PER_XLM


def _parse_stellar_amount(amount_str: str | None) -> float:
    """Parse a Horizon amount string (e.g. ``"100.0000000"``) to float."""
    if amount_str is None:
        return 0.0
    try:
        return float(amount_str)
    except (ValueError, TypeError):
        return 0.0


def _parse_iso_timestamp(iso_str: str | None) -> int | None:
    """Parse an ISO 8601 timestamp to a Unix epoch integer.

    Returns None if the string is empty or unparseable.
    """
    if not iso_str:
        return None
    try:
        from datetime import datetime, timezone
        dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
        return int(dt.timestamp())
    except (ValueError, AttributeError):
        return None


def _extract_memo(tx_data: dict) -> dict:
    """Extract memo information from a Horizon transaction response.

    Returns a dict with keys ``memo_type`` and ``memo_value``.
    """
    memo_type = tx_data.get("memo_type", "none")
    memo_value = tx_data.get("memo", "")
    if memo_type == "none" or not memo_value:
        return {"memo_type": "none", "memo_value": ""}
    return {"memo_type": memo_type, "memo_value": str(memo_value)}


# ---------------------------------------------------------------------------
# Operation type mapping
# ---------------------------------------------------------------------------

OPERATION_TYPES = {
    "create_account": "create_account",
    "payment": "payment",
    "path_payment_strict_receive": "path_payment",
    "path_payment_strict_send": "path_payment",
    "manage_sell_offer": "manage_offer",
    "manage_buy_offer": "manage_offer",
    "create_passive_sell_offer": "passive_offer",
    "set_options": "set_options",
    "change_trust": "change_trust",
    "allow_trust": "allow_trust",
    "account_merge": "account_merge",
    "manage_data": "manage_data",
    "bump_sequence": "bump_sequence",
    "create_claimable_balance": "claimable_balance",
    "claim_claimable_balance": "claimable_balance",
    "begin_sponsoring_future_reserves": "sponsorship",
    "end_sponsoring_future_reserves": "sponsorship",
    "revoke_sponsorship": "sponsorship",
    "clawback": "clawback",
    "set_trust_line_flags": "trust_flags",
    "liquidity_pool_deposit": "liquidity_pool",
    "liquidity_pool_withdraw": "liquidity_pool",
}


# ---------------------------------------------------------------------------
# StellarAdapter -- live network adapter
# ---------------------------------------------------------------------------

class StellarAdapter(ChainAdapter):
    """Live Stellar adapter backed by the Horizon REST API.

    All data is fetched via HTTP GET requests to the Horizon server.
    Pagination uses cursor-based links.

    Parameters
    ----------
    config:
        Optional :class:`ChainClusterConfig`.  When *None*, the default
        configuration is loaded via :func:`load_config`.
    horizon_url:
        Override the Horizon API base URL.
    """

    DEFAULT_HORIZON_URL = "https://horizon.stellar.org"
    DEFAULT_RPS = 10.0

    @property
    def chain_name(self) -> str:
        return "stellar"

    @property
    def is_available(self) -> bool:
        """Check reachability by fetching the root endpoint."""
        try:
            resp = self._session.get("")
            return resp.status_code == 200
        except Exception:
            return False

    def __init__(
        self,
        config: Optional[ChainClusterConfig] = None,
        horizon_url: Optional[str] = None,
    ) -> None:
        self._config = config or load_config()
        rps = getattr(self._config.api, "horizon_rps", self.DEFAULT_RPS)
        self._horizon_url = horizon_url or getattr(
            self._config.api, "horizon_url", self.DEFAULT_HORIZON_URL
        )
        self._session = RateLimitedSession(
            base_url=self._horizon_url,
            rps=rps,
        )
        logger.info(
            "StellarAdapter initialised -- horizon=%s  rps=%.1f",
            self._horizon_url, rps,
        )

    # ---- HTTP helpers ----------------------------------------------------

    def _get(self, path: str, params: dict | None = None) -> dict:
        """Execute a GET request and return the parsed JSON body."""
        resp = self._session.get(path, params=params or {})
        if resp.status_code == 404:
            raise FileNotFoundError(f"Stellar Horizon 404: {path}")
        if resp.status_code != 200:
            raise RuntimeError(
                f"Stellar Horizon HTTP {resp.status_code}: {path} -- "
                f"{resp.text[:200]}"
            )
        return resp.json()

    def _get_paginated(
        self,
        path: str,
        params: dict | None = None,
        limit: int = 50,
        record_key: str = "records",
    ) -> list[dict]:
        """Fetch paginated records from a Horizon endpoint.

        Follows ``_links.next.href`` until *limit* records are collected
        or no more pages exist.
        """
        collected: list[dict] = []
        params = dict(params or {})
        params.setdefault("limit", min(limit, 200))
        params.setdefault("order", "desc")
        current_path = path
        current_params: dict | None = params

        while len(collected) < limit:
            data = self._get(current_path, params=current_params)
            embedded = data.get("_embedded", {})
            records = embedded.get(record_key, [])
            if not records:
                break
            for record in records:
                if len(collected) >= limit:
                    break
                collected.append(record)
            next_href = data.get("_links", {}).get("next", {}).get("href")
            if not next_href or len(records) < params.get("limit", 200):
                break
            current_path = next_href
            current_params = None
        return collected

    # ---- address helpers -------------------------------------------------

    def normalize_address(self, address: str) -> str:
        """Validate and return the canonical form of a Stellar address.

        Supports G-addresses (Ed25519 public keys, 56 chars) and
        M-addresses (muxed accounts, 69 chars).
        """
        if not isinstance(address, str) or not address.strip():
            raise ValueError("Address must be a non-empty string")
        addr = address.strip().upper()
        if not _is_valid_stellar_address(addr):
            raise ValueError(
                f"Invalid Stellar address: {address!r} -- "
                "expected G-address (56 chars, base32) or "
                "M-address (69 chars, muxed account)"
            )
        return addr

    # ---- single transaction ----------------------------------------------

    def get_transaction(self, txid: str) -> dict:
        """Fetch a transaction by its hash and return a normalised dict.

        Makes three API calls:
        1. ``/transactions/{hash}`` -- transaction envelope and memo
        2. ``/transactions/{hash}/operations`` -- operations within the tx
        3. ``/transactions/{hash}/effects`` -- effects produced by the tx
        """
        txid = txid.strip()
        tx_data = self._get(f"transactions/{txid}")
        ops_data = self._get(f"transactions/{txid}/operations", params={"limit": 200})
        operations = ops_data.get("_embedded", {}).get("records", [])
        effects_data = self._get(f"transactions/{txid}/effects", params={"limit": 200})
        effects = effects_data.get("_embedded", {}).get("records", [])
        return self._normalize_tx(tx_data, operations=operations, effects=effects)

    # ---- address transactions (paginated) --------------------------------

    def get_address_transactions(self, address: str, limit: int = 50) -> list[dict]:
        """Return up to *limit* transactions for *address*."""
        address = self.normalize_address(address)
        raw_txs = self._get_paginated(
            f"accounts/{address}/transactions",
            params={"limit": min(limit, 200), "order": "desc"},
            limit=limit,
        )
        return [self._normalize_tx(tx_data) for tx_data in raw_txs]

    # ---- address operations ----------------------------------------------

    def get_address_operations(self, address: str, limit: int = 100) -> list[dict]:
        """Return up to *limit* operations for *address*."""
        address = self.normalize_address(address)
        raw_ops = self._get_paginated(
            f"accounts/{address}/operations",
            params={"limit": min(limit, 200), "order": "desc"},
            limit=limit,
        )
        return [self._normalize_operation(op) for op in raw_ops]

    # ---- UTXOs (not applicable) ------------------------------------------

    def get_utxos(self, address: str) -> list[dict]:
        """Stellar uses an account model, not UTXOs.  Always returns ``[]``."""
        return []

    # ---- block (ledger) info ---------------------------------------------

    def get_block(self, block_id: str | int) -> dict:
        """Fetch ledger metadata by sequence number."""
        sequence = str(block_id).strip()
        data = self._get(f"ledgers/{sequence}")
        return {
            "hash": data.get("hash", ""),
            "height": data.get("sequence"),
            "timestamp": _parse_iso_timestamp(data.get("closed_at")),
            "closed_at": data.get("closed_at", ""),
            "tx_count": data.get("successful_transaction_count", 0),
            "failed_tx_count": data.get("failed_transaction_count", 0),
            "operation_count": data.get("operation_count", 0),
            "base_fee": data.get("base_fee_in_stroops", 100),
            "total_coins": data.get("total_coins", ""),
        }

    # ---- address info ----------------------------------------------------

    def get_address_info(self, address: str) -> dict:
        """Return account information for *address* including balances,
        signers, thresholds, data entries, and flags."""
        address = self.normalize_address(address)
        data = self._get(f"accounts/{address}")

        balances = []
        for bal in data.get("balances", []):
            balances.append({
                "asset_type": bal.get("asset_type", ""),
                "asset_code": bal.get("asset_code", "native"),
                "asset_issuer": bal.get("asset_issuer", ""),
                "balance": _parse_stellar_amount(bal.get("balance")),
                "limit": _parse_stellar_amount(bal.get("limit")),
                "is_authorized": bal.get("is_authorized", False),
                "is_authorized_to_maintain_liabilities": bal.get(
                    "is_authorized_to_maintain_liabilities", False
                ),
            })

        signers = []
        for signer in data.get("signers", []):
            signers.append({
                "key": signer.get("key", ""),
                "type": signer.get("type", ""),
                "weight": signer.get("weight", 0),
            })

        thresholds = data.get("thresholds", {})
        flags = data.get("flags", {})

        return {
            "address": address,
            "sequence": data.get("sequence", "0"),
            "balances": balances,
            "signers": signers,
            "thresholds": {
                "low_threshold": thresholds.get("low_threshold", 0),
                "med_threshold": thresholds.get("med_threshold", 0),
                "high_threshold": thresholds.get("high_threshold", 0),
            },
            "data": data.get("data", {}),
            "flags": {
                "auth_required": flags.get("auth_required", False),
                "auth_revocable": flags.get("auth_revocable", False),
                "auth_immutable": flags.get("auth_immutable", False),
                "auth_clawback_enabled": flags.get("auth_clawback_enabled", False),
            },
            "num_sponsoring": data.get("num_sponsoring", 0),
            "num_sponsored": data.get("num_sponsored", 0),
            "subentry_count": data.get("subentry_count", 0),
            "home_domain": data.get("home_domain", ""),
            "last_modified_ledger": data.get("last_modified_ledger"),
        }

    # ---- trust lines -----------------------------------------------------

    def get_trust_lines(self, address: str, limit: int = 200) -> list[dict]:
        """Return trustlines for *address* extracted from account balances."""
        info = self.get_address_info(address)
        lines = []
        for bal in info.get("balances", []):
            if bal["asset_type"] == "native":
                continue
            lines.append({
                "asset_code": bal["asset_code"],
                "asset_issuer": bal["asset_issuer"],
                "balance": bal["balance"],
                "limit": bal["limit"],
                "is_authorized": bal["is_authorized"],
            })
            if len(lines) >= limit:
                break
        return lines

    # ---- batch fetch -----------------------------------------------------

    def get_transaction_batch(self, txids: list[str]) -> list[dict]:
        """Fetch multiple transactions sequentially with rate limiting."""
        results: list[dict] = []
        for txid in txids:
            try:
                results.append(self.get_transaction(txid))
            except Exception as exc:
                logger.warning("Failed to fetch Stellar tx %s: %s", txid, exc)
        return results

    # ---- internal: normalise raw tx --------------------------------------

    @staticmethod
    def _normalize_tx(
        tx_data: dict,
        *,
        operations: list[dict] | None = None,
        effects: list[dict] | None = None,
    ) -> dict:
        """Convert a Horizon transaction response to the ChainCluster
        internal representation."""
        txid = tx_data.get("hash", tx_data.get("id", ""))
        ledger = tx_data.get("ledger", tx_data.get("ledger_attr"))
        created_at = tx_data.get("created_at", "")
        block_time = _parse_iso_timestamp(created_at)
        fee_charged = int(tx_data.get("fee_charged", tx_data.get("fee_paid", 0)))
        source_account = tx_data.get("source_account", "")
        success = tx_data.get("successful", True)
        operation_count = tx_data.get("operation_count", 0)

        memo = _extract_memo(tx_data)

        normalized_ops = []
        if operations:
            normalized_ops = [
                StellarAdapter._normalize_operation(op) for op in operations
            ]

        normalized_effects = []
        if effects:
            for effect in effects:
                normalized_effects.append({
                    "id": effect.get("id", ""),
                    "type": effect.get("type", ""),
                    "account": effect.get("account", ""),
                    "amount": _parse_stellar_amount(effect.get("amount")),
                    "asset_type": effect.get("asset_type", ""),
                    "asset_code": effect.get("asset_code", ""),
                    "asset_issuer": effect.get("asset_issuer", ""),
                })

        inputs: list[dict] = []
        outputs: list[dict] = []

        for op in normalized_ops:
            op_type = op.get("type", "")
            if op_type in ("payment", "path_payment"):
                source = op.get("from", source_account)
                destination = op.get("to", "")
                amount = op.get("amount", 0.0)
                if source:
                    inputs.append({"address": source, "value": amount})
                if destination:
                    outputs.append({"address": destination, "value": amount})
            elif op_type == "create_account":
                funder = op.get("funder", source_account)
                created = op.get("account", "")
                starting = op.get("starting_balance", 0.0)
                if funder:
                    inputs.append({"address": funder, "value": starting})
                if created:
                    outputs.append({"address": created, "value": starting})
            elif op_type == "account_merge":
                source = op.get("account", source_account)
                into = op.get("into", "")
                if source:
                    inputs.append({"address": source, "value": 0})
                if into:
                    outputs.append({"address": into, "value": 0})

        if not inputs and source_account:
            inputs.append({"address": source_account, "value": fee_charged})

        tx_type = "unknown"
        if normalized_ops:
            op_types = [op.get("type", "") for op in normalized_ops]
            if len(set(op_types)) == 1:
                tx_type = op_types[0]
            else:
                tx_type = "multi_op"
        elif operation_count == 1:
            tx_type = "single_op"

        return {
            "txid": txid,
            "block_height": ledger,
            "block_time": block_time,
            "created_at": created_at,
            "fee": fee_charged,
            "fee_xlm": fee_charged / STROOPS_PER_XLM if fee_charged else 0.0,
            "inputs": inputs,
            "outputs": outputs,
            "tx_type": tx_type,
            "sender": source_account,
            "success": success,
            "operation_count": operation_count,
            "operations": normalized_ops,
            "effects": normalized_effects,
            "memo": memo,
            "metadata": {
                "envelope_xdr": tx_data.get("envelope_xdr", ""),
                "result_xdr": tx_data.get("result_xdr", ""),
                "fee_meta_xdr": tx_data.get("fee_meta_xdr", ""),
                "paging_token": tx_data.get("paging_token", ""),
            },
        }

    @staticmethod
    def _normalize_operation(op: dict) -> dict:
        """Normalise a single Horizon operation record."""
        op_type_raw = op.get("type", op.get("type_i", "unknown"))
        op_type = OPERATION_TYPES.get(str(op_type_raw), str(op_type_raw))

        base = {
            "id": op.get("id", ""),
            "type": op_type,
            "type_raw": op_type_raw,
            "source_account": op.get("source_account", ""),
            "transaction_hash": op.get("transaction_hash", ""),
            "created_at": op.get("created_at", ""),
        }

        if op_type in ("payment", "path_payment"):
            base.update({
                "from": op.get("from", op.get("source_account", "")),
                "to": op.get("to", ""),
                "amount": _parse_stellar_amount(op.get("amount")),
                "asset_type": op.get("asset_type", ""),
                "asset_code": op.get("asset_code", "native"),
                "asset_issuer": op.get("asset_issuer", ""),
            })
            if op_type == "path_payment":
                base.update({
                    "source_amount": _parse_stellar_amount(op.get("source_amount")),
                    "source_asset_type": op.get("source_asset_type", ""),
                    "source_asset_code": op.get("source_asset_code", "native"),
                    "source_asset_issuer": op.get("source_asset_issuer", ""),
                    "path": op.get("path", []),
                })
        elif op_type == "create_account":
            base.update({
                "account": op.get("account", ""),
                "funder": op.get("funder", ""),
                "starting_balance": _parse_stellar_amount(op.get("starting_balance")),
            })
        elif op_type == "account_merge":
            base.update({
                "account": op.get("account", op.get("source_account", "")),
                "into": op.get("into", ""),
            })
        elif op_type == "change_trust":
            base.update({
                "asset_type": op.get("asset_type", ""),
                "asset_code": op.get("asset_code", ""),
                "asset_issuer": op.get("asset_issuer", ""),
                "limit": _parse_stellar_amount(op.get("limit")),
                "trustee": op.get("trustee", ""),
                "trustor": op.get("trustor", op.get("source_account", "")),
            })
        elif op_type == "set_options":
            base.update({
                "signer_key": op.get("signer_key", ""),
                "signer_weight": op.get("signer_weight"),
                "home_domain": op.get("home_domain", ""),
                "inflation_dest": op.get("inflation_dest", ""),
                "set_flags_s": op.get("set_flags_s", []),
                "clear_flags_s": op.get("clear_flags_s", []),
            })
        elif op_type == "manage_data":
            base.update({
                "name": op.get("name", ""),
                "value": op.get("value", ""),
            })
        elif op_type in ("manage_offer", "passive_offer"):
            base.update({
                "offer_id": op.get("offer_id", ""),
                "amount": _parse_stellar_amount(op.get("amount")),
                "price": op.get("price", ""),
                "buying_asset_type": op.get("buying_asset_type", ""),
                "buying_asset_code": op.get("buying_asset_code", ""),
                "buying_asset_issuer": op.get("buying_asset_issuer", ""),
                "selling_asset_type": op.get("selling_asset_type", ""),
                "selling_asset_code": op.get("selling_asset_code", ""),
                "selling_asset_issuer": op.get("selling_asset_issuer", ""),
            })

        return base


# ---------------------------------------------------------------------------
# StellarSampleAdapter -- offline / demo mode
# ---------------------------------------------------------------------------

class StellarSampleAdapter(ChainAdapter):
    """Offline adapter that serves pre-recorded Stellar data from local
    JSON files.

    Expected directory layout::

        sample_data/stellar/
            transactions/<hash>.json
            addresses/<address>.json
            ledgers/<sequence>.json
    """

    @property
    def chain_name(self) -> str:
        return "stellar"

    @property
    def is_available(self) -> bool:
        return self._base_dir.is_dir()

    def __init__(
        self,
        config: Optional[ChainClusterConfig] = None,
        sample_data_dir: Optional[str] = None,
    ) -> None:
        self._config = config or load_config()
        if sample_data_dir is not None:
            self._base_dir = Path(sample_data_dir) / "stellar"
        else:
            self._base_dir = Path(self._config.sample_data_dir) / "stellar"
        self._tx_dir = self._base_dir / "transactions"
        self._addr_dir = self._base_dir / "addresses"
        self._ledger_dir = self._base_dir / "ledgers"
        logger.info("StellarSampleAdapter initialised -- data_dir=%s", self._base_dir)

    def _load_json(self, path: Path) -> Any:
        if not path.exists():
            raise FileNotFoundError(f"Sample data not found: {path}")
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)

    def normalize_address(self, address: str) -> str:
        addr = address.strip().upper()
        if not _is_valid_stellar_address(addr):
            raise ValueError(f"Invalid Stellar address: {address!r}")
        return addr

    def get_transaction(self, txid: str) -> dict:
        txid = txid.strip()
        path = self._tx_dir / f"{txid}.json"
        raw = self._load_json(path)
        operations = raw.get("operations", [])
        effects = raw.get("effects", [])
        return StellarAdapter._normalize_tx(raw, operations=operations, effects=effects)

    def get_address_transactions(self, address: str, limit: int = 50) -> list[dict]:
        address = self.normalize_address(address)
        path = self._addr_dir / f"{address}.json"
        data = self._load_json(path)
        raw_txs = data.get("transactions", data.get("txs", []))
        result: list[dict] = []
        for raw_tx in raw_txs[:limit]:
            ops = raw_tx.get("operations", [])
            effs = raw_tx.get("effects", [])
            result.append(StellarAdapter._normalize_tx(raw_tx, operations=ops, effects=effs))
        return result

    def get_address_operations(self, address: str, limit: int = 100) -> list[dict]:
        address = self.normalize_address(address)
        path = self._addr_dir / f"{address}.json"
        data = self._load_json(path)
        raw_ops = data.get("operations", [])
        return [StellarAdapter._normalize_operation(op) for op in raw_ops[:limit]]

    def get_utxos(self, address: str) -> list[dict]:
        return []

    def get_block(self, block_id: str | int) -> dict:
        block_id_str = str(block_id).strip()
        path = self._ledger_dir / f"{block_id_str}.json"
        raw = self._load_json(path)
        return {
            "hash": raw.get("hash", ""),
            "height": raw.get("sequence"),
            "timestamp": _parse_iso_timestamp(raw.get("closed_at")),
            "closed_at": raw.get("closed_at", ""),
            "tx_count": raw.get("successful_transaction_count", 0),
            "failed_tx_count": raw.get("failed_transaction_count", 0),
            "operation_count": raw.get("operation_count", 0),
            "base_fee": raw.get("base_fee_in_stroops", 100),
            "total_coins": raw.get("total_coins", ""),
        }

    def get_address_info(self, address: str) -> dict:
        address = self.normalize_address(address)
        path = self._addr_dir / f"{address}.json"
        data = self._load_json(path)
        account_data = data.get("account_data", data.get("info", data))
        balances = []
        for bal in account_data.get("balances", []):
            balances.append({
                "asset_type": bal.get("asset_type", ""),
                "asset_code": bal.get("asset_code", "native"),
                "asset_issuer": bal.get("asset_issuer", ""),
                "balance": _parse_stellar_amount(bal.get("balance")),
                "limit": _parse_stellar_amount(bal.get("limit")),
                "is_authorized": bal.get("is_authorized", False),
                "is_authorized_to_maintain_liabilities": bal.get(
                    "is_authorized_to_maintain_liabilities", False),
            })
        signers = []
        for signer in account_data.get("signers", []):
            signers.append({
                "key": signer.get("key", ""),
                "type": signer.get("type", ""),
                "weight": signer.get("weight", 0),
            })
        thresholds = account_data.get("thresholds", {})
        flags = account_data.get("flags", {})
        return {
            "address": address,
            "sequence": account_data.get("sequence", "0"),
            "balances": balances,
            "signers": signers,
            "thresholds": {
                "low_threshold": thresholds.get("low_threshold", 0),
                "med_threshold": thresholds.get("med_threshold", 0),
                "high_threshold": thresholds.get("high_threshold", 0),
            },
            "data": account_data.get("data", {}),
            "flags": {
                "auth_required": flags.get("auth_required", False),
                "auth_revocable": flags.get("auth_revocable", False),
                "auth_immutable": flags.get("auth_immutable", False),
                "auth_clawback_enabled": flags.get("auth_clawback_enabled", False),
            },
            "num_sponsoring": account_data.get("num_sponsoring", 0),
            "num_sponsored": account_data.get("num_sponsored", 0),
            "subentry_count": account_data.get("subentry_count", 0),
            "home_domain": account_data.get("home_domain", ""),
            "last_modified_ledger": account_data.get("last_modified_ledger"),
        }

    def get_trust_lines(self, address: str, limit: int = 200) -> list[dict]:
        info = self.get_address_info(address)
        lines = []
        for bal in info.get("balances", []):
            if bal["asset_type"] == "native":
                continue
            lines.append({
                "asset_code": bal["asset_code"],
                "asset_issuer": bal["asset_issuer"],
                "balance": bal["balance"],
                "limit": bal["limit"],
                "is_authorized": bal["is_authorized"],
            })
            if len(lines) >= limit:
                break
        return lines

    def get_transaction_batch(self, txids: list[str]) -> list[dict]:
        results: list[dict] = []
        for txid in txids:
            try:
                results.append(self.get_transaction(txid))
            except FileNotFoundError:
                logger.warning("Sample data missing for Stellar tx %s", txid)
        return results

    def get_mempool_txs(self, address: str) -> list[dict]:
        return []
