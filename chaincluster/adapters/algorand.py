"""Algorand blockchain adapter using the Indexer REST API.

This module provides two concrete adapters:

* **AlgorandAdapter** -- live adapter that queries the Algorand Indexer
  API (``https://mainnet-idx.algonode.cloud``) for transaction, account,
  asset, and application data.
* **AlgorandSampleAdapter** -- offline / demo adapter that reads
  pre-recorded Algorand data from local JSON files.

Both implement the :class:`~chaincluster.adapters.base.ChainAdapter` interface.

API endpoints
-------------
- Indexer (primary): https://mainnet-idx.algonode.cloud
- Algod (node):      https://mainnet-api.algonode.cloud

The Indexer provides a RESTful search API over historical blockchain
data.  Algod provides current state and transaction submission.

Algorand model
--------------
Algorand uses an **account-based** model with several transaction types:

- **pay**    -- native ALGO payment
- **axfer**  -- Algorand Standard Asset (ASA) transfer (opt-in, transfer, clawback)
- **appl**   -- Application (smart contract) call
- **keyreg** -- Key registration (participation keys, offline/online)
- **acfg**   -- Asset configuration (create, reconfigure, destroy)
- **afrz**   -- Asset freeze/unfreeze

Rekey feature
-------------
Algorand has a unique **rekey** feature: any account can delegate its
signing authority to another account by setting an ``auth-addr`` field.
This is a powerful clustering signal because rekeying implies direct
control by the auth-addr holder.

Address format
--------------
Algorand addresses are 58 characters, base32-encoded (RFC 4648 without
padding), consisting of a 32-byte Ed25519 public key + 4-byte checksum.

Rate limits
-----------
AlgoNode public endpoints are generally rate-limited to ~10 requests
per second.  Configurable via ``config.api.algorand_rps``.
"""

from __future__ import annotations

import json
import logging
import re
import hashlib
import time
from pathlib import Path
from typing import Any, Optional

from chaincluster.adapters.base import ChainAdapter
from chaincluster.adapters.rate_limiter import RateLimitedSession
from chaincluster.config import ChainClusterConfig, load_config

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Algorand constants
# ---------------------------------------------------------------------------

# 1 ALGO = 1,000,000 microAlgos
MICROALGOS_PER_ALGO = 1_000_000

# ---------------------------------------------------------------------------
# Address validation
# ---------------------------------------------------------------------------

# Algorand addresses: 58 characters, base32 (A-Z, 2-7)
_ALGO_ADDRESS_RE = re.compile(r"^[A-Z2-7]{58}$")


def _is_valid_algo_address(address: str) -> bool:
    """Return True if *address* looks like a valid Algorand address.

    Validates format only (58-char base32).  Does NOT verify the
    4-byte checksum embedded in the last 4 bytes.
    """
    return bool(_ALGO_ADDRESS_RE.match(address))


def _microalgos_to_algo(microalgos: int | str) -> float:
    """Convert microAlgos to ALGO."""
    return int(microalgos) / MICROALGOS_PER_ALGO


def _parse_algorand_timestamp(ts: int | None) -> int | None:
    """Algorand round timestamps are Unix timestamps (seconds since epoch)."""
    if ts is None or ts == 0:
        return None
    return int(ts)


# ---------------------------------------------------------------------------
# Transaction type mapping
# ---------------------------------------------------------------------------

TRANSACTION_TYPES = {
    "pay": "payment",
    "axfer": "asset_transfer",
    "appl": "application_call",
    "keyreg": "key_registration",
    "acfg": "asset_config",
    "afrz": "asset_freeze",
}


# ---------------------------------------------------------------------------
# AlgorandAdapter -- live network adapter
# ---------------------------------------------------------------------------

class AlgorandAdapter(ChainAdapter):
    """Live Algorand adapter backed by the Indexer REST API.

    Parameters
    ----------
    config:
        Optional :class:`ChainClusterConfig`.  When *None*, the default
        configuration is loaded via :func:`load_config`.
    indexer_url:
        Override the Indexer API base URL.
    algod_url:
        Override the Algod API base URL (used for current state queries).
    """

    DEFAULT_INDEXER_URL = "https://mainnet-idx.algonode.cloud"
    DEFAULT_ALGOD_URL = "https://mainnet-api.algonode.cloud"
    DEFAULT_RPS = 10.0

    @property
    def chain_name(self) -> str:
        return "algorand"

    @property
    def is_available(self) -> bool:
        """Check reachability by fetching the indexer health endpoint."""
        try:
            resp = self._indexer.get("health")
            return resp.status_code == 200
        except Exception:
            return False

    def __init__(
        self,
        config: Optional[ChainClusterConfig] = None,
        indexer_url: Optional[str] = None,
        algod_url: Optional[str] = None,
    ) -> None:
        self._config = config or load_config()
        rps = getattr(self._config.api, "algorand_rps", self.DEFAULT_RPS)

        self._indexer_url = indexer_url or getattr(
            self._config.api, "indexer_url", self.DEFAULT_INDEXER_URL
        )
        self._algod_url = algod_url or getattr(
            self._config.api, "algod_url", self.DEFAULT_ALGOD_URL
        )

        self._indexer = RateLimitedSession(
            base_url=self._indexer_url,
            rps=rps,
        )
        self._algod = RateLimitedSession(
            base_url=self._algod_url,
            rps=rps,
        )

        logger.info(
            "AlgorandAdapter initialised -- indexer=%s  algod=%s  rps=%.1f",
            self._indexer_url, self._algod_url, rps,
        )

    # ---- HTTP helpers ----------------------------------------------------

    def _get_indexer(self, path: str, params: dict | None = None) -> dict:
        """Execute a GET request against the Indexer API."""
        resp = self._indexer.get(path, params=params or {})
        if resp.status_code == 404:
            raise FileNotFoundError(f"Algorand Indexer 404: {path}")
        if resp.status_code != 200:
            raise RuntimeError(
                f"Algorand Indexer HTTP {resp.status_code}: {path} -- "
                f"{resp.text[:200]}"
            )
        return resp.json()

    def _get_algod(self, path: str, params: dict | None = None) -> dict:
        """Execute a GET request against the Algod API."""
        resp = self._algod.get(path, params=params or {})
        if resp.status_code == 404:
            raise FileNotFoundError(f"Algorand Algod 404: {path}")
        if resp.status_code != 200:
            raise RuntimeError(
                f"Algorand Algod HTTP {resp.status_code}: {path} -- "
                f"{resp.text[:200]}"
            )
        return resp.json()

    # ---- address helpers -------------------------------------------------

    def normalize_address(self, address: str) -> str:
        """Validate and return the canonical form of an Algorand address.

        Algorand addresses are 58-character base32 strings (uppercase).
        """
        if not isinstance(address, str) or not address.strip():
            raise ValueError("Address must be a non-empty string")
        addr = address.strip().upper()
        if not _is_valid_algo_address(addr):
            raise ValueError(
                f"Invalid Algorand address: {address!r} -- "
                "expected 58-character base32 string"
            )
        return addr

    # ---- single transaction ----------------------------------------------

    def get_transaction(self, txid: str) -> dict:
        """Fetch a transaction by its ID and return a normalised dict.

        Uses ``GET /v2/transactions/{txid}``.
        """
        txid = txid.strip()
        data = self._get_indexer(f"v2/transactions/{txid}")
        tx = data.get("transaction", data)
        return self._normalize_tx(tx)

    # ---- address transactions (paginated) --------------------------------

    def get_address_transactions(
        self, address: str, limit: int = 50
    ) -> list[dict]:
        """Return up to *limit* transactions for *address*.

        Uses ``GET /v2/accounts/{address}/transactions`` with
        ``next-token`` pagination.
        """
        address = self.normalize_address(address)
        result_txs: list[dict] = []
        next_token = None

        while len(result_txs) < limit:
            params: dict[str, Any] = {
                "limit": min(limit - len(result_txs), 100),
            }
            if next_token:
                params["next"] = next_token

            data = self._get_indexer(
                f"v2/accounts/{address}/transactions", params=params
            )

            transactions = data.get("transactions", [])
            if not transactions:
                break

            for tx in transactions:
                if len(result_txs) >= limit:
                    break
                result_txs.append(self._normalize_tx(tx))

            next_token = data.get("next-token")
            if not next_token:
                break

        return result_txs

    # ---- UTXOs (not applicable) ------------------------------------------

    def get_utxos(self, address: str) -> list[dict]:
        """Algorand uses an account model, not UTXOs.  Always returns ``[]``."""
        return []

    # ---- block (round) info ----------------------------------------------

    def get_block(self, block_id: str | int) -> dict:
        """Fetch block (round) metadata.

        Uses the Algod API: ``GET /v2/blocks/{round}``.
        """
        round_num = str(block_id).strip()
        data = self._get_algod(f"v2/blocks/{round_num}")
        block = data.get("block", data)
        return {
            "hash": block.get("hash", block.get("blk", "")),
            "height": block.get("rnd", block.get("round")),
            "timestamp": _parse_algorand_timestamp(block.get("ts", block.get("timestamp"))),
            "tx_count": len(block.get("txns", block.get("transactions", []))),
            "seed": block.get("seed", ""),
            "previous_block_hash": block.get("prev", ""),
            "rewards_level": block.get("earn", 0),
            "rewards_rate": block.get("rate", 0),
        }

    # ---- address info ----------------------------------------------------

    def get_address_info(self, address: str) -> dict:
        """Return account information for *address*.

        Uses ``GET /v2/accounts/{address}`` from the Indexer to fetch
        balance, assets, created apps, local state, and auth-addr.
        """
        address = self.normalize_address(address)
        data = self._get_indexer(f"v2/accounts/{address}")
        account = data.get("account", data)

        # Parse assets held
        assets = []
        for asset in account.get("assets", []):
            assets.append({
                "asset_id": asset.get("asset-id", 0),
                "amount": asset.get("amount", 0),
                "is_frozen": asset.get("is-frozen", False),
                "opted_in": True,
            })

        # Parse created apps
        created_apps = []
        for app in account.get("created-apps", []):
            created_apps.append({
                "app_id": app.get("id", 0),
                "params": app.get("params", {}),
            })

        # Parse app local states (opted-in applications)
        apps_local_state = []
        for state in account.get("apps-local-state", []):
            apps_local_state.append({
                "app_id": state.get("id", 0),
                "key_value": state.get("key-value", []),
                "schema": state.get("schema", {}),
            })

        balance = account.get("amount", 0)
        auth_addr = account.get("auth-addr", "")

        return {
            "address": address,
            "balance": balance,
            "balance_algo": _microalgos_to_algo(balance),
            "status": account.get("status", ""),
            "round": account.get("round", 0),
            "assets": assets,
            "asset_count": len(assets),
            "created_apps": created_apps,
            "apps_local_state": apps_local_state,
            "auth_addr": auth_addr,
            "total_apps_opted_in": account.get("total-apps-opted-in", 0),
            "total_assets_opted_in": account.get("total-assets-opted-in", 0),
            "total_created_apps": account.get("total-created-apps", 0),
            "total_created_assets": account.get("total-created-assets", 0),
            "pending_rewards": account.get("pending-rewards", 0),
            "rewards": account.get("rewards", 0),
            "amount_without_pending_rewards": account.get(
                "amount-without-pending-rewards", balance
            ),
        }

    # ---- asset info ------------------------------------------------------

    def get_asset_info(self, asset_id: int) -> dict:
        """Fetch ASA (Algorand Standard Asset) metadata.

        Uses ``GET /v2/assets/{asset_id}``.
        """
        data = self._get_indexer(f"v2/assets/{asset_id}")
        asset = data.get("asset", data)
        params = asset.get("params", {})
        return {
            "asset_id": asset.get("index", asset_id),
            "name": params.get("name", ""),
            "unit_name": params.get("unit-name", ""),
            "total": params.get("total", 0),
            "decimals": params.get("decimals", 0),
            "creator": params.get("creator", ""),
            "manager": params.get("manager", ""),
            "reserve": params.get("reserve", ""),
            "freeze": params.get("freeze", ""),
            "clawback": params.get("clawback", ""),
            "url": params.get("url", ""),
            "default_frozen": params.get("default-frozen", False),
        }

    # ---- batch fetch -----------------------------------------------------

    def get_transaction_batch(self, txids: list[str]) -> list[dict]:
        """Fetch multiple transactions sequentially with rate limiting."""
        results: list[dict] = []
        for txid in txids:
            try:
                results.append(self.get_transaction(txid))
            except Exception as exc:
                logger.warning("Failed to fetch Algorand tx %s: %s", txid, exc)
        return results

    # ---- internal: normalise raw tx --------------------------------------

    @staticmethod
    def _normalize_tx(raw_tx: dict) -> dict:
        """Convert an Indexer transaction response to the ChainCluster
        internal representation."""
        txid = raw_tx.get("id", raw_tx.get("tx", ""))
        tx_type_raw = raw_tx.get("tx-type", raw_tx.get("type", ""))
        tx_type = TRANSACTION_TYPES.get(tx_type_raw, tx_type_raw)

        sender = raw_tx.get("sender", "")
        fee = raw_tx.get("fee", 0)
        round_num = raw_tx.get("confirmed-round", raw_tx.get("round", 0))
        round_time = raw_tx.get("round-time", 0)
        block_time = _parse_algorand_timestamp(round_time)

        # Rekey detection
        rekey_to = raw_tx.get("rekey-to", "")

        # Build inputs/outputs based on transaction type
        inputs: list[dict] = []
        outputs: list[dict] = []

        # Payment transaction
        pay_tx = raw_tx.get("payment-transaction", {})
        if pay_tx:
            receiver = pay_tx.get("receiver", "")
            amount = pay_tx.get("amount", 0)
            close_to = pay_tx.get("close-remainder-to", "")
            close_amount = pay_tx.get("close-amount", 0)

            if sender:
                inputs.append({"address": sender, "value": amount + fee})
            if receiver:
                outputs.append({"address": receiver, "value": amount})
            if close_to:
                outputs.append({"address": close_to, "value": close_amount})

        # Asset transfer transaction
        axfer_tx = raw_tx.get("asset-transfer-transaction", {})
        if axfer_tx:
            receiver = axfer_tx.get("receiver", "")
            amount = axfer_tx.get("amount", 0)
            asset_id = axfer_tx.get("asset-id", 0)
            close_to = axfer_tx.get("close-to", "")
            close_amount = axfer_tx.get("close-amount", 0)
            asset_sender = axfer_tx.get("sender", "")  # clawback sender

            effective_sender = asset_sender or sender
            if effective_sender:
                inputs.append({"address": effective_sender, "value": amount})
            if receiver:
                outputs.append({"address": receiver, "value": amount})
            if close_to:
                outputs.append({"address": close_to, "value": close_amount})

        # Application call
        appl_tx = raw_tx.get("application-transaction", {})
        app_id = appl_tx.get("application-id", 0) if appl_tx else 0
        on_completion = appl_tx.get("on-completion", "") if appl_tx else ""
        app_args = appl_tx.get("application-args", []) if appl_tx else []
        accounts = appl_tx.get("accounts", []) if appl_tx else []
        foreign_apps = appl_tx.get("foreign-apps", []) if appl_tx else []
        foreign_assets = appl_tx.get("foreign-assets", []) if appl_tx else []

        if appl_tx and sender:
            inputs.append({"address": sender, "value": fee})

        # Key registration
        keyreg_tx = raw_tx.get("keyreg-transaction", {})

        # Asset config
        acfg_tx = raw_tx.get("asset-config-transaction", {})
        configured_asset_id = acfg_tx.get("asset-id", 0) if acfg_tx else 0

        # If no inputs were added yet, add sender with fee
        if not inputs and sender:
            inputs.append({"address": sender, "value": fee})

        # Inner transactions (for ABI/ATC grouped calls)
        inner_txns = raw_tx.get("inner-txns", [])
        normalized_inner = []
        for inner in inner_txns:
            normalized_inner.append(AlgorandAdapter._normalize_tx(inner))

        # Group ID (atomic transaction groups)
        group_id = raw_tx.get("group", "")

        # Note field (base64 encoded memo)
        note = raw_tx.get("note", "")

        return {
            "txid": txid,
            "block_height": round_num,
            "block_time": block_time,
            "fee": fee,
            "fee_algo": _microalgos_to_algo(fee),
            "inputs": inputs,
            "outputs": outputs,
            "tx_type": tx_type,
            "tx_type_raw": tx_type_raw,
            "sender": sender,
            "success": True,  # Indexer only returns confirmed txs
            # Payment fields
            "payment": {
                "receiver": pay_tx.get("receiver", ""),
                "amount": pay_tx.get("amount", 0),
                "close_remainder_to": pay_tx.get("close-remainder-to", ""),
                "close_amount": pay_tx.get("close-amount", 0),
            } if pay_tx else None,
            # Asset transfer fields
            "asset_transfer": {
                "asset_id": axfer_tx.get("asset-id", 0),
                "amount": axfer_tx.get("amount", 0),
                "receiver": axfer_tx.get("receiver", ""),
                "sender": axfer_tx.get("sender", ""),
                "close_to": axfer_tx.get("close-to", ""),
                "close_amount": axfer_tx.get("close-amount", 0),
            } if axfer_tx else None,
            # Application call fields
            "application_call": {
                "app_id": app_id,
                "on_completion": on_completion,
                "app_args": app_args,
                "accounts": accounts,
                "foreign_apps": foreign_apps,
                "foreign_assets": foreign_assets,
            } if appl_tx else None,
            # Key registration fields
            "key_registration": {
                "vote_key": keyreg_tx.get("vote-participation-key", ""),
                "selection_key": keyreg_tx.get("selection-participation-key", ""),
                "state_proof_key": keyreg_tx.get("state-proof-key", ""),
                "vote_first": keyreg_tx.get("vote-first-valid", 0),
                "vote_last": keyreg_tx.get("vote-last-valid", 0),
                "vote_key_dilution": keyreg_tx.get("vote-key-dilution", 0),
                "non_participation": keyreg_tx.get("non-participation", False),
            } if keyreg_tx else None,
            # Asset config fields
            "asset_config": {
                "asset_id": configured_asset_id,
                "params": acfg_tx.get("params", {}),
            } if acfg_tx else None,
            # Rekey
            "rekey_to": rekey_to,
            # Group
            "group_id": group_id,
            # Note / memo
            "note": note,
            # Inner transactions
            "inner_transactions": normalized_inner,
            # Metadata
            "metadata": {
                "genesis_id": raw_tx.get("genesis-id", ""),
                "genesis_hash": raw_tx.get("genesis-hash", ""),
                "first_valid": raw_tx.get("first-valid", 0),
                "last_valid": raw_tx.get("last-valid", 0),
                "lease": raw_tx.get("lease", ""),
            },
        }


# ---------------------------------------------------------------------------
# AlgorandSampleAdapter -- offline / demo mode
# ---------------------------------------------------------------------------

class AlgorandSampleAdapter(ChainAdapter):
    """Offline adapter that serves pre-recorded Algorand data from local
    JSON files.

    Expected directory layout::

        sample_data/algorand/
            transactions/<txid>.json
            addresses/<address>.json
            blocks/<round>.json
            assets/<asset_id>.json
    """

    @property
    def chain_name(self) -> str:
        return "algorand"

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
            self._base_dir = Path(sample_data_dir) / "algorand"
        else:
            self._base_dir = Path(self._config.sample_data_dir) / "algorand"
        self._tx_dir = self._base_dir / "transactions"
        self._addr_dir = self._base_dir / "addresses"
        self._block_dir = self._base_dir / "blocks"
        self._asset_dir = self._base_dir / "assets"
        logger.info("AlgorandSampleAdapter initialised -- data_dir=%s", self._base_dir)

    def _load_json(self, path: Path) -> Any:
        if not path.exists():
            raise FileNotFoundError(f"Sample data not found: {path}")
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)

    def normalize_address(self, address: str) -> str:
        addr = address.strip().upper()
        if not _is_valid_algo_address(addr):
            raise ValueError(f"Invalid Algorand address: {address!r}")
        return addr

    def get_transaction(self, txid: str) -> dict:
        txid = txid.strip()
        path = self._tx_dir / f"{txid}.json"
        raw = self._load_json(path)
        tx = raw.get("transaction", raw)
        return AlgorandAdapter._normalize_tx(tx)

    def get_address_transactions(self, address: str, limit: int = 50) -> list[dict]:
        address = self.normalize_address(address)
        path = self._addr_dir / f"{address}.json"
        data = self._load_json(path)
        raw_txs = data.get("transactions", data.get("txs", []))
        result: list[dict] = []
        for raw_tx in raw_txs[:limit]:
            result.append(AlgorandAdapter._normalize_tx(raw_tx))
        return result

    def get_utxos(self, address: str) -> list[dict]:
        return []

    def get_block(self, block_id: str | int) -> dict:
        block_id_str = str(block_id).strip()
        path = self._block_dir / f"{block_id_str}.json"
        raw = self._load_json(path)
        block = raw.get("block", raw)
        return {
            "hash": block.get("hash", ""),
            "height": block.get("rnd", block.get("round")),
            "timestamp": _parse_algorand_timestamp(block.get("ts", block.get("timestamp"))),
            "tx_count": len(block.get("txns", block.get("transactions", []))),
            "seed": block.get("seed", ""),
            "previous_block_hash": block.get("prev", ""),
        }

    def get_address_info(self, address: str) -> dict:
        address = self.normalize_address(address)
        path = self._addr_dir / f"{address}.json"
        data = self._load_json(path)
        account = data.get("account", data.get("info", data))
        assets = []
        for asset in account.get("assets", []):
            assets.append({
                "asset_id": asset.get("asset-id", 0),
                "amount": asset.get("amount", 0),
                "is_frozen": asset.get("is-frozen", False),
                "opted_in": True,
            })
        created_apps = []
        for app in account.get("created-apps", []):
            created_apps.append({
                "app_id": app.get("id", 0),
                "params": app.get("params", {}),
            })
        apps_local_state = []
        for state in account.get("apps-local-state", []):
            apps_local_state.append({
                "app_id": state.get("id", 0),
                "key_value": state.get("key-value", []),
                "schema": state.get("schema", {}),
            })
        balance = account.get("amount", 0)
        return {
            "address": address,
            "balance": balance,
            "balance_algo": _microalgos_to_algo(balance),
            "status": account.get("status", ""),
            "round": account.get("round", 0),
            "assets": assets,
            "asset_count": len(assets),
            "created_apps": created_apps,
            "apps_local_state": apps_local_state,
            "auth_addr": account.get("auth-addr", ""),
            "total_apps_opted_in": account.get("total-apps-opted-in", 0),
            "total_assets_opted_in": account.get("total-assets-opted-in", 0),
            "total_created_apps": account.get("total-created-apps", 0),
            "total_created_assets": account.get("total-created-assets", 0),
            "pending_rewards": account.get("pending-rewards", 0),
            "rewards": account.get("rewards", 0),
            "amount_without_pending_rewards": account.get(
                "amount-without-pending-rewards", balance),
        }

    def get_asset_info(self, asset_id: int) -> dict:
        path = self._asset_dir / f"{asset_id}.json"
        raw = self._load_json(path)
        asset = raw.get("asset", raw)
        params = asset.get("params", {})
        return {
            "asset_id": asset.get("index", asset_id),
            "name": params.get("name", ""),
            "unit_name": params.get("unit-name", ""),
            "total": params.get("total", 0),
            "decimals": params.get("decimals", 0),
            "creator": params.get("creator", ""),
            "manager": params.get("manager", ""),
            "reserve": params.get("reserve", ""),
            "freeze": params.get("freeze", ""),
            "clawback": params.get("clawback", ""),
            "url": params.get("url", ""),
            "default_frozen": params.get("default-frozen", False),
        }

    def get_transaction_batch(self, txids: list[str]) -> list[dict]:
        results: list[dict] = []
        for txid in txids:
            try:
                results.append(self.get_transaction(txid))
            except FileNotFoundError:
                logger.warning("Sample data missing for Algorand tx %s", txid)
        return results

    def get_mempool_txs(self, address: str) -> list[dict]:
        return []
