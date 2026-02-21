"""Hedera Hashgraph blockchain adapter using the Mirror Node REST API.

This module provides two concrete adapters:

* **HederaAdapter** -- live adapter that queries the Hedera Mirror Node
  API for transaction, account, token, and scheduled transaction data.
* **HederaSampleAdapter** -- offline / demo adapter that reads
  pre-recorded Hedera data from local JSON files.

Both implement the :class:`~chaincluster.adapters.base.ChainAdapter` interface.

API endpoints
-------------
- Mirror Node: https://mainnet-public.mirrornode.hedera.com/api/v1

Hedera model
------------
Hedera uses an **account-based** model with unique account IDs in the
format ``0.0.XXXXX`` (shard.realm.number).  Unlike most blockchains,
Hedera does not use cryptographic addresses for routing -- instead,
accounts are identified by their numeric ID.

Key features:
- **Account IDs**: ``0.0.12345`` format (shard.realm.number)
- **EVM aliases**: 0x-prefixed 20-byte Ethereum-compatible addresses
- **Scheduled transactions**: multi-sig transactions that execute when
  enough signatures are collected
- **HTS tokens**: Hedera Token Service for fungible and non-fungible tokens

Rate limits: configurable via ``config.api.hedera_rps`` (default 10 rps).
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
# Hedera constants
# ---------------------------------------------------------------------------

# 1 HBAR = 100,000,000 tinybars
TINYBARS_PER_HBAR = 100_000_000

# ---------------------------------------------------------------------------
# Address / Account ID validation
# ---------------------------------------------------------------------------

# Account ID format: 0.0.XXXXX (shard.realm.number)
_HEDERA_ACCOUNT_RE = re.compile(r"^\d+\.\d+\.\d+$")

# EVM alias: 0x-prefixed, 40 hex characters
_HEDERA_EVM_RE = re.compile(r"^0x[0-9a-fA-F]{40}$")


def _is_valid_hedera_account(account_id: str) -> bool:
    """Return True if *account_id* is a valid Hedera account identifier.

    Supports both native account IDs (0.0.XXXXX) and EVM aliases
    (0x-prefixed hex).
    """
    if _HEDERA_ACCOUNT_RE.match(account_id):
        return True
    if _HEDERA_EVM_RE.match(account_id):
        return True
    return False


def _tinybars_to_hbar(tinybars: int | str) -> float:
    """Convert tinybars to HBAR."""
    return int(tinybars) / TINYBARS_PER_HBAR


def _parse_hedera_timestamp(ts_str: str | None) -> int | None:
    """Parse a Hedera timestamp string (seconds.nanoseconds) to Unix int."""
    if not ts_str:
        return None
    try:
        parts = str(ts_str).split(".")
        return int(parts[0])
    except (ValueError, IndexError):
        return None


# ---------------------------------------------------------------------------
# Transaction type mapping
# ---------------------------------------------------------------------------

TRANSACTION_TYPES = {
    "CRYPTOTRANSFER": "crypto_transfer",
    "CRYPTOAPPROVEALLOWANCE": "crypto_approve",
    "CRYPTODELETEALLOWANCE": "crypto_delete_allowance",
    "CRYPTOCREATEACCOUNT": "crypto_create",
    "CRYPTODELETE": "crypto_delete",
    "CRYPTOUPDATEACCOUNT": "crypto_update",
    "TOKENTRANSFER": "token_transfer",
    "TOKENASSOCIATE": "token_associate",
    "TOKENDISSOCIATE": "token_dissociate",
    "TOKENCREATION": "token_create",
    "TOKENUPDATE": "token_update",
    "TOKENMINT": "token_mint",
    "TOKENBURN": "token_burn",
    "TOKENWIPE": "token_wipe",
    "TOKENFREEZE": "token_freeze",
    "TOKENUNFREEZE": "token_unfreeze",
    "SCHEDULECREATE": "schedule_create",
    "SCHEDULESIGN": "schedule_sign",
    "SCHEDULEDELETE": "schedule_delete",
    "CONTRACTCALL": "contract_call",
    "CONTRACTCREATEINSTANCE": "contract_create",
    "CONTRACTUPDATEINSTANCE": "contract_update",
    "CONTRACTDELETEINSTANCE": "contract_delete",
    "CONSENSUSCREATETOPIC": "topic_create",
    "CONSENSUSUPDATETOPIC": "topic_update",
    "CONSENSUSDELETETOPIC": "topic_delete",
    "CONSENSUSSUBMITMESSAGE": "topic_message",
    "FILECREATE": "file_create",
    "FILEUPDATE": "file_update",
    "FILEDELETE": "file_delete",
    "FILEAPPEND": "file_append",
}


# ---------------------------------------------------------------------------
# HederaAdapter -- live network adapter
# ---------------------------------------------------------------------------

class HederaAdapter(ChainAdapter):
    """Live Hedera adapter backed by the Mirror Node REST API.

    Parameters
    ----------
    config:
        Optional :class:`ChainClusterConfig`.  When *None*, the default
        configuration is loaded via :func:`load_config`.
    mirror_url:
        Override the Mirror Node API base URL.
    """

    DEFAULT_MIRROR_URL = "https://mainnet-public.mirrornode.hedera.com/api/v1"
    DEFAULT_RPS = 10.0

    @property
    def chain_name(self) -> str:
        return "hedera"

    @property
    def is_available(self) -> bool:
        """Check reachability by fetching the network info endpoint."""
        try:
            resp = self._session.get("network/exchangerate")
            return resp.status_code == 200
        except Exception:
            return False

    def __init__(
        self,
        config: Optional[ChainClusterConfig] = None,
        mirror_url: Optional[str] = None,
    ) -> None:
        self._config = config or load_config()
        rps = getattr(self._config.api, "hedera_rps", self.DEFAULT_RPS)
        self._mirror_url = mirror_url or getattr(
            self._config.api, "hedera_mirror_url", self.DEFAULT_MIRROR_URL
        )
        self._session = RateLimitedSession(
            base_url=self._mirror_url,
            rps=rps,
        )
        logger.info(
            "HederaAdapter initialised -- mirror=%s  rps=%.1f",
            self._mirror_url, rps,
        )

    # ---- HTTP helpers ----------------------------------------------------

    def _get(self, path: str, params: dict | None = None) -> dict:
        """Execute a GET request and return the parsed JSON body."""
        resp = self._session.get(path, params=params or {})
        if resp.status_code == 404:
            raise FileNotFoundError(f"Hedera Mirror 404: {path}")
        if resp.status_code != 200:
            raise RuntimeError(
                f"Hedera Mirror HTTP {resp.status_code}: {path} -- "
                f"{resp.text[:200]}"
            )
        return resp.json()

    def _get_paginated(
        self,
        path: str,
        params: dict | None = None,
        limit: int = 50,
        record_key: str = "transactions",
    ) -> list[dict]:
        """Fetch paginated records from a Mirror Node endpoint."""
        collected: list[dict] = []
        params = dict(params or {})
        params.setdefault("limit", min(limit, 100))
        params.setdefault("order", "desc")
        current_path = path
        current_params: dict | None = params

        while len(collected) < limit:
            data = self._get(current_path, params=current_params)
            records = data.get(record_key, [])
            if not records:
                break
            for record in records:
                if len(collected) >= limit:
                    break
                collected.append(record)

            next_link = data.get("links", {}).get("next")
            if not next_link:
                break
            current_path = next_link
            current_params = None
        return collected

    # ---- address helpers -------------------------------------------------

    def normalize_address(self, address: str) -> str:
        """Validate and return the canonical form of a Hedera account ID.

        Supports 0.0.XXXXX format and 0x-prefixed EVM aliases.
        """
        if not isinstance(address, str) or not address.strip():
            raise ValueError("Address must be a non-empty string")
        addr = address.strip()
        if not _is_valid_hedera_account(addr):
            raise ValueError(
                f"Invalid Hedera account: {address!r} -- "
                "expected 0.0.XXXXX format or 0x-prefixed EVM alias"
            )
        return addr

    # ---- single transaction ----------------------------------------------

    def get_transaction(self, txid: str) -> dict:
        """Fetch a transaction by its ID and return a normalised dict."""
        txid = txid.strip()
        data = self._get(f"transactions/{txid}")
        transactions = data.get("transactions", [data])
        if not transactions:
            raise FileNotFoundError(f"Transaction not found: {txid}")
        return self._normalize_tx(transactions[0])

    # ---- address transactions (paginated) --------------------------------

    def get_address_transactions(
        self, address: str, limit: int = 50
    ) -> list[dict]:
        """Return up to *limit* transactions for *address*."""
        address = self.normalize_address(address)
        raw_txs = self._get_paginated(
            "transactions",
            params={"account.id": address, "limit": min(limit, 100), "order": "desc"},
            limit=limit,
        )
        return [self._normalize_tx(tx) for tx in raw_txs]

    # ---- UTXOs (not applicable) ------------------------------------------

    def get_utxos(self, address: str) -> list[dict]:
        """Hedera uses an account model.  Always returns ``[]``."""
        return []

    # ---- block info ------------------------------------------------------

    def get_block(self, block_id: str | int) -> dict:
        """Fetch block info from the blocks endpoint."""
        block_id_str = str(block_id).strip()
        try:
            data = self._get(f"blocks/{block_id_str}")
            return {
                "hash": data.get("hash", ""),
                "height": data.get("number", block_id_str),
                "timestamp": _parse_hedera_timestamp(
                    data.get("timestamp", {}).get("from")
                ),
                "tx_count": data.get("count", 0),
            }
        except Exception:
            return {"hash": "", "height": block_id_str, "timestamp": None, "tx_count": 0}

    # ---- address info ----------------------------------------------------

    def get_address_info(self, address: str) -> dict:
        """Return account information for *address*."""
        address = self.normalize_address(address)
        data = self._get(f"accounts/{address}")

        balance = data.get("balance", {})
        hbar_balance = balance.get("balance", 0)

        tokens = []
        for token in balance.get("tokens", []):
            tokens.append({
                "token_id": token.get("token_id", ""),
                "balance": token.get("balance", 0),
            })

        key = data.get("key", {})

        return {
            "address": address,
            "account_id": data.get("account", address),
            "balance": hbar_balance,
            "balance_hbar": _tinybars_to_hbar(hbar_balance),
            "tokens": tokens,
            "token_count": len(tokens),
            "key_type": key.get("_type", ""),
            "key_value": key.get("key", ""),
            "auto_renew_period": data.get("auto_renew_period", 0),
            "created_timestamp": _parse_hedera_timestamp(data.get("created_timestamp")),
            "deleted": data.get("deleted", False),
            "evm_address": data.get("evm_address", ""),
            "max_automatic_token_associations": data.get("max_automatic_token_associations", 0),
            "memo": data.get("memo", ""),
            "receiver_sig_required": data.get("receiver_sig_required", False),
            "staked_account_id": data.get("staked_account_id", ""),
            "staked_node_id": data.get("staked_node_id"),
        }

    # ---- token info ------------------------------------------------------

    def get_token_info(self, token_id: str) -> dict:
        """Fetch HTS token metadata."""
        data = self._get(f"tokens/{token_id}")
        return {
            "token_id": data.get("token_id", token_id),
            "name": data.get("name", ""),
            "symbol": data.get("symbol", ""),
            "total_supply": data.get("total_supply", "0"),
            "decimals": data.get("decimals", "0"),
            "type": data.get("type", ""),
            "treasury_account_id": data.get("treasury_account_id", ""),
            "created_timestamp": _parse_hedera_timestamp(data.get("created_timestamp")),
            "custom_fees": data.get("custom_fees", {}),
        }

    # ---- scheduled transactions ------------------------------------------

    def get_schedule_info(self, schedule_id: str) -> dict:
        """Fetch scheduled transaction info including signers."""
        data = self._get(f"schedules/{schedule_id}")
        signers = []
        for sig in data.get("signatures", []):
            signers.append({
                "consensus_timestamp": sig.get("consensus_timestamp", ""),
                "public_key_prefix": sig.get("public_key_prefix", ""),
                "signature": sig.get("signature", ""),
                "type": sig.get("type", ""),
            })
        return {
            "schedule_id": data.get("schedule_id", schedule_id),
            "creator_account_id": data.get("creator_account_id", ""),
            "payer_account_id": data.get("payer_account_id", ""),
            "executed_timestamp": _parse_hedera_timestamp(data.get("executed_timestamp")),
            "signers": signers,
            "memo": data.get("memo", ""),
            "transaction_body": data.get("transaction_body", ""),
        }

    # ---- batch fetch -----------------------------------------------------

    def get_transaction_batch(self, txids: list[str]) -> list[dict]:
        """Fetch multiple transactions sequentially with rate limiting."""
        results: list[dict] = []
        for txid in txids:
            try:
                results.append(self.get_transaction(txid))
            except Exception as exc:
                logger.warning("Failed to fetch Hedera tx %s: %s", txid, exc)
        return results

    # ---- internal: normalise raw tx --------------------------------------

    @staticmethod
    def _normalize_tx(raw_tx: dict) -> dict:
        """Convert a Mirror Node transaction to ChainCluster internal format."""
        txid = raw_tx.get("transaction_id", raw_tx.get("id", ""))
        tx_type_raw = raw_tx.get("name", raw_tx.get("type", ""))
        tx_type = TRANSACTION_TYPES.get(tx_type_raw, tx_type_raw)

        consensus_ts = raw_tx.get("consensus_timestamp", "")
        block_time = _parse_hedera_timestamp(consensus_ts)

        charged_fee = int(raw_tx.get("charged_tx_fee", 0))
        result = raw_tx.get("result", "")
        success = result == "SUCCESS"

        node_account = raw_tx.get("node", "")
        memo = raw_tx.get("memo_base64", "")
        scheduled = raw_tx.get("scheduled", False)

        transfers = raw_tx.get("transfers", [])
        token_transfers = raw_tx.get("token_transfers", [])
        nft_transfers = raw_tx.get("nft_transfers", [])

        inputs: list[dict] = []
        outputs: list[dict] = []

        for transfer in transfers:
            account = transfer.get("account", "")
            amount = transfer.get("amount", 0)
            if amount < 0:
                inputs.append({"address": account, "value": abs(amount)})
            elif amount > 0:
                outputs.append({"address": account, "value": amount})

        # Determine sender (largest negative transfer, excluding node/fee)
        sender = ""
        max_debit = 0
        for inp in inputs:
            if inp["value"] > max_debit:
                max_debit = inp["value"]
                sender = inp["address"]

        normalized_token_transfers = []
        for tt in token_transfers:
            normalized_token_transfers.append({
                "token_id": tt.get("token_id", ""),
                "account": tt.get("account", ""),
                "amount": tt.get("amount", 0),
            })

        normalized_nft_transfers = []
        for nft in nft_transfers:
            normalized_nft_transfers.append({
                "token_id": nft.get("token_id", ""),
                "serial_number": nft.get("serial_number", 0),
                "sender_account_id": nft.get("sender_account_id", ""),
                "receiver_account_id": nft.get("receiver_account_id", ""),
            })

        return {
            "txid": txid,
            "block_height": None,
            "block_time": block_time,
            "consensus_timestamp": consensus_ts,
            "fee": charged_fee,
            "fee_hbar": _tinybars_to_hbar(charged_fee),
            "inputs": inputs,
            "outputs": outputs,
            "tx_type": tx_type,
            "tx_type_raw": tx_type_raw,
            "sender": sender,
            "success": success,
            "result": result,
            "node_account": node_account,
            "memo": memo,
            "scheduled": scheduled,
            "transfers": transfers,
            "token_transfers": normalized_token_transfers,
            "nft_transfers": normalized_nft_transfers,
            "metadata": {
                "valid_start_timestamp": raw_tx.get("valid_start_timestamp", ""),
                "valid_duration_seconds": raw_tx.get("valid_duration_seconds", 0),
                "max_fee": raw_tx.get("max_fee", "0"),
                "entity_id": raw_tx.get("entity_id", ""),
            },
        }


# ---------------------------------------------------------------------------
# HederaSampleAdapter -- offline / demo mode
# ---------------------------------------------------------------------------

class HederaSampleAdapter(ChainAdapter):
    """Offline adapter serving pre-recorded Hedera data from local JSON files.

    Expected directory layout::

        sample_data/hedera/
            transactions/<txid>.json
            addresses/<account_id>.json
            tokens/<token_id>.json
            schedules/<schedule_id>.json
    """

    @property
    def chain_name(self) -> str:
        return "hedera"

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
            self._base_dir = Path(sample_data_dir) / "hedera"
        else:
            self._base_dir = Path(self._config.sample_data_dir) / "hedera"
        self._tx_dir = self._base_dir / "transactions"
        self._addr_dir = self._base_dir / "addresses"
        self._token_dir = self._base_dir / "tokens"
        self._schedule_dir = self._base_dir / "schedules"
        logger.info("HederaSampleAdapter initialised -- data_dir=%s", self._base_dir)

    # ---- helpers ---------------------------------------------------------

    def _load_json(self, path: Path) -> Any:
        """Load and return parsed JSON from *path*."""
        if not path.exists():
            raise FileNotFoundError(f"Sample data not found: {path}")
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)

    @staticmethod
    def _safe_filename(name: str) -> str:
        """Convert dots and dashes to underscores for filesystem safety."""
        return name.replace(".", "_").replace("-", "_")

    # ---- address ---------------------------------------------------------

    def normalize_address(self, address: str) -> str:
        addr = address.strip()
        if not _is_valid_hedera_account(addr):
            raise ValueError(f"Invalid Hedera account: {address!r}")
        return addr

    # ---- transaction -----------------------------------------------------

    def get_transaction(self, txid: str) -> dict:
        txid = txid.strip()
        safe_txid = self._safe_filename(txid)
        path = self._tx_dir / f"{safe_txid}.json"
        raw = self._load_json(path)
        transactions = raw.get("transactions", [raw])
        return HederaAdapter._normalize_tx(transactions[0])

    # ---- address transactions --------------------------------------------

    def get_address_transactions(
        self, address: str, limit: int = 50
    ) -> list[dict]:
        address = self.normalize_address(address)
        safe_addr = self._safe_filename(address)
        path = self._addr_dir / f"{safe_addr}.json"
        data = self._load_json(path)
        raw_txs = data.get("transactions", data.get("txs", []))
        return [HederaAdapter._normalize_tx(tx) for tx in raw_txs[:limit]]

    # ---- UTXOs -----------------------------------------------------------

    def get_utxos(self, address: str) -> list[dict]:
        """Hedera uses an account model.  Always returns ``[]``."""
        return []

    # ---- block -----------------------------------------------------------

    def get_block(self, block_id: str | int) -> dict:
        return {
            "hash": "",
            "height": str(block_id),
            "timestamp": None,
            "tx_count": 0,
        }

    # ---- address info ----------------------------------------------------

    def get_address_info(self, address: str) -> dict:
        address = self.normalize_address(address)
        safe_addr = self._safe_filename(address)
        path = self._addr_dir / f"{safe_addr}.json"
        data = self._load_json(path)
        account = data.get("account_data", data.get("info", data))
        balance_data = account.get("balance", {})
        hbar_balance = balance_data.get("balance", account.get("balance", 0))
        if isinstance(hbar_balance, dict):
            hbar_balance = hbar_balance.get("balance", 0)

        tokens = []
        for token in balance_data.get("tokens", account.get("tokens", [])):
            tokens.append({
                "token_id": token.get("token_id", ""),
                "balance": token.get("balance", 0),
            })

        key = account.get("key", {})
        return {
            "address": address,
            "account_id": account.get("account", address),
            "balance": hbar_balance,
            "balance_hbar": _tinybars_to_hbar(hbar_balance) if isinstance(hbar_balance, (int, str)) else 0.0,
            "tokens": tokens,
            "token_count": len(tokens),
            "key_type": key.get("_type", ""),
            "key_value": key.get("key", ""),
            "auto_renew_period": account.get("auto_renew_period", 0),
            "created_timestamp": _parse_hedera_timestamp(account.get("created_timestamp")),
            "deleted": account.get("deleted", False),
            "evm_address": account.get("evm_address", ""),
            "memo": account.get("memo", ""),
        }

    # ---- token info ------------------------------------------------------

    def get_token_info(self, token_id: str) -> dict:
        """Load HTS token metadata from sample data."""
        safe_id = self._safe_filename(token_id)
        path = self._token_dir / f"{safe_id}.json"
        raw = self._load_json(path)
        return {
            "token_id": raw.get("token_id", token_id),
            "name": raw.get("name", ""),
            "symbol": raw.get("symbol", ""),
            "total_supply": raw.get("total_supply", "0"),
            "decimals": raw.get("decimals", "0"),
            "type": raw.get("type", ""),
            "treasury_account_id": raw.get("treasury_account_id", ""),
        }

    # ---- scheduled transaction info --------------------------------------

    def get_schedule_info(self, schedule_id: str) -> dict:
        """Load scheduled transaction info from sample data."""
        safe_id = self._safe_filename(schedule_id)
        path = self._schedule_dir / f"{safe_id}.json"
        raw = self._load_json(path)
        return {
            "schedule_id": raw.get("schedule_id", schedule_id),
            "creator_account_id": raw.get("creator_account_id", ""),
            "payer_account_id": raw.get("payer_account_id", ""),
            "executed_timestamp": _parse_hedera_timestamp(raw.get("executed_timestamp")),
            "signers": raw.get("signatures", []),
            "memo": raw.get("memo", ""),
        }

    # ---- batch -----------------------------------------------------------

    def get_transaction_batch(self, txids: list[str]) -> list[dict]:
        results: list[dict] = []
        for txid in txids:
            try:
                results.append(self.get_transaction(txid))
            except FileNotFoundError:
                logger.warning("Sample data missing for Hedera tx %s", txid)
        return results

    # ---- mempool ---------------------------------------------------------

    def get_mempool_txs(self, address: str) -> list[dict]:
        """Hedera sample adapter does not support mempool data."""
        return []
