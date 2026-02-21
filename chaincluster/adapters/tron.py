"""Tron blockchain adapter using TronGrid REST API.

This module provides two concrete adapters:

* **TronAdapter** -- live adapter that queries the TronGrid API
  (https://api.trongrid.io) for transaction data, account information,
  TRC-20 token transfers, and block details.
* **TronSampleAdapter** -- offline / demo adapter that reads pre-recorded
  transaction data from local JSON files for testing and development
  without network access.

Both implement the :class:`~chaincluster.adapters.base.ChainAdapter` interface.

API endpoints
-------------
- GET  /v1/transactions/{txID}                   -- transaction by ID
- GET  /v1/accounts/{address}/transactions       -- account transactions
- GET  /v1/accounts/{address}                    -- account info + balance
- GET  /v1/accounts/{address}/transactions/trc20 -- TRC-20 token transfers
- POST /wallet/getblock                          -- block by number
- GET  /v1/contracts/{address}                   -- contract info

Rate limits
-----------
TronGrid free tier allows approximately 15 requests per second.

Tron specifics
--------------
- Tron uses an account model (no UTXOs).
- Addresses start with ``T`` and are 34-character Base58Check-encoded.
- The native currency unit is SUN (1 TRX = 1,000,000 SUN).
- Transaction types are identified via ``raw_data.contract[0].type``:
  - ``TransferContract`` -- plain TRX transfer
  - ``TriggerSmartContract`` -- smart contract invocation
  - ``TransferAssetContract`` -- TRC-10 token transfer
  - ``FreezeBalanceV2Contract`` / ``DelegateResourceContract`` -- energy/bandwidth
"""

from __future__ import annotations

import json
import logging
import re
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

TRONGRID_BASE_URL = "https://api.trongrid.io"
TRONGRID_FREE_RPS = 15.0

# 1 TRX = 1,000,000 SUN
SUN_PER_TRX = 1_000_000

# Tron mainnet addresses: Base58Check starting with 'T', 34 characters.
_TRON_ADDRESS_RE = re.compile(r"^T[1-9A-HJ-NP-Za-km-z]{33}$")

# Well-known contract types in raw_data.contract[].type
CONTRACT_TYPE_TRANSFER = "TransferContract"
CONTRACT_TYPE_TRIGGER_SMART = "TriggerSmartContract"
CONTRACT_TYPE_TRANSFER_ASSET = "TransferAssetContract"
CONTRACT_TYPE_FREEZE_V2 = "FreezeBalanceV2Contract"
CONTRACT_TYPE_UNFREEZE_V2 = "UnfreezeBalanceV2Contract"
CONTRACT_TYPE_DELEGATE_RESOURCE = "DelegateResourceContract"
CONTRACT_TYPE_UNDELEGATE_RESOURCE = "UnDelegateResourceContract"


def _is_valid_tron_address(address: str) -> bool:
    """Return True if *address* matches the Tron mainnet address format.

    This is a format-only check (prefix + length + charset).  It does NOT
    verify the Base58Check checksum.
    """
    return bool(_TRON_ADDRESS_RE.match(address))


# ---------------------------------------------------------------------------
# TronAdapter -- live network adapter
# ---------------------------------------------------------------------------

class TronAdapter(ChainAdapter):
    """Live Tron adapter backed by the TronGrid REST API.

    Parameters
    ----------
    config:
        Optional :class:`ChainClusterConfig`.  When *None*, the default
        configuration is loaded via :func:`load_config`.
    api_key:
        Optional TronGrid API key for higher rate limits.  When provided,
        it is sent as the ``TRON-PRO-API-KEY`` header on every request.
    base_url:
        Override for the TronGrid base URL (useful for testnet or
        self-hosted full nodes).
    """

    # ---- ChainAdapter identity -------------------------------------------

    @property
    def chain_name(self) -> str:  # noqa: D401
        return "tron"

    @property
    def is_available(self) -> bool:
        """Check reachability by hitting the node info endpoint."""
        try:
            resp = self._session.get("/wallet/getnodeinfo")
            return resp.status_code == 200
        except Exception:
            return False

    # ---- construction ----------------------------------------------------

    def __init__(
        self,
        config: Optional[ChainClusterConfig] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
    ) -> None:
        self._config = config or load_config()

        url = base_url or TRONGRID_BASE_URL
        self._session = RateLimitedSession(
            base_url=url,
            rps=TRONGRID_FREE_RPS,
        )

        # Attach optional API key for higher rate limits
        self._api_key = api_key
        if self._api_key:
            self._session._session.headers.update(
                {"TRON-PRO-API-KEY": self._api_key}
            )

        logger.info(
            "TronAdapter initialised -- base_url=%s  api_key=%s",
            url,
            "set" if self._api_key else "none",
        )

    # ---- address helpers -------------------------------------------------

    def normalize_address(self, address: str) -> str:
        """Validate and return the canonical form of a Tron address.

        Tron addresses are Base58Check-encoded, start with ``T``, and are
        exactly 34 characters.  They are case-sensitive, so the address is
        returned unchanged after validation.

        Raises
        ------
        ValueError
            If the address does not match the expected format.
        """
        if not isinstance(address, str) or not address.strip():
            raise ValueError("Address must be a non-empty string")

        addr = address.strip()

        if not _is_valid_tron_address(addr):
            raise ValueError(
                f"Invalid Tron address: {addr!r} "
                "(expected T-prefix, 34 chars, Base58 charset)"
            )
        return addr

    # ---- single transaction ----------------------------------------------

    def get_transaction(self, txid: str) -> dict:
        """Fetch a transaction by its hex txid and return a normalised dict.

        The TronGrid ``/v1/transactions/{txID}`` endpoint returns a rich
        object.  We extract the contract parameters and normalise into
        the ChainCluster internal format with ``inputs``, ``outputs``,
        ``fee``, energy/bandwidth metadata, etc.

        Returns
        -------
        dict
            Normalised transaction with keys: ``txid``, ``block_height``,
            ``block_time``, ``fee``, ``inputs``, ``outputs``,
            ``contract_type``, ``energy_usage``, ``bandwidth_usage``,
            ``metadata``.
        """
        txid = txid.strip()
        resp = self._session.get(f"/v1/transactions/{txid}")
        resp.raise_for_status()
        data = resp.json()

        # TronGrid wraps the result in a "data" array
        tx_list = data.get("data", [])
        if not tx_list:
            logger.warning("Transaction not found: %s", txid)
            return {}

        raw = tx_list[0]
        return self._normalize_tx(raw)

    # ---- address transactions (paginated) --------------------------------

    def get_address_transactions(
        self, address: str, limit: int = 50
    ) -> list[dict]:
        """Return up to *limit* transactions for *address*, paginated.

        TronGrid uses a ``fingerprint`` parameter for cursor-based
        pagination.  Each response includes a ``meta.fingerprint`` value
        that is passed as a query parameter to fetch the next page.
        """
        address = self.normalize_address(address)
        result: list[dict] = []
        fingerprint: Optional[str] = None
        page_limit = min(limit, 200)  # TronGrid max per page

        while len(result) < limit:
            params: Dict[str, Any] = {
                "limit": min(page_limit, limit - len(result)),
                "order_by": "block_timestamp,desc",
            }
            if fingerprint:
                params["fingerprint"] = fingerprint

            resp = self._session.get(
                f"/v1/accounts/{address}/transactions", params=params
            )

            if resp.status_code != 200:
                logger.warning(
                    "Failed to fetch transactions for %s: HTTP %d",
                    address,
                    resp.status_code,
                )
                break

            data = resp.json()
            tx_list = data.get("data", [])

            if not tx_list:
                break

            for raw_tx in tx_list:
                if len(result) >= limit:
                    break
                normalized = self._normalize_tx(raw_tx)
                if normalized:
                    result.append(normalized)

            # Pagination: get the fingerprint for the next page
            meta = data.get("meta", {})
            next_fingerprint = meta.get("fingerprint")
            if not next_fingerprint or next_fingerprint == fingerprint:
                break
            fingerprint = next_fingerprint

        return result

    # ---- TRC-20 token transfers ------------------------------------------

    def get_trc20_transfers(
        self, address: str, limit: int = 100
    ) -> list[dict]:
        """Fetch TRC-20 token transfers for *address*.

        Returns a list of dicts with keys: ``txid``, ``from_addr``,
        ``to_addr``, ``value``, ``token_name``, ``token_symbol``,
        ``token_decimal``, ``contract_address``, ``block_timestamp``.
        """
        address = self.normalize_address(address)
        result: list[dict] = []
        fingerprint: Optional[str] = None
        page_limit = min(limit, 200)

        while len(result) < limit:
            params: Dict[str, Any] = {
                "limit": min(page_limit, limit - len(result)),
                "order_by": "block_timestamp,desc",
            }
            if fingerprint:
                params["fingerprint"] = fingerprint

            resp = self._session.get(
                f"/v1/accounts/{address}/transactions/trc20", params=params
            )

            if resp.status_code != 200:
                logger.warning(
                    "Failed to fetch TRC-20 transfers for %s: HTTP %d",
                    address,
                    resp.status_code,
                )
                break

            data = resp.json()
            transfer_list = data.get("data", [])

            if not transfer_list:
                break

            for t in transfer_list:
                if len(result) >= limit:
                    break
                result.append(self._normalize_trc20_transfer(t))

            meta = data.get("meta", {})
            next_fingerprint = meta.get("fingerprint")
            if not next_fingerprint or next_fingerprint == fingerprint:
                break
            fingerprint = next_fingerprint

        return result

    # ---- UTXOs (N/A for account model) -----------------------------------

    def get_utxos(self, address: str) -> list[dict]:
        """Tron uses an account model -- there are no UTXOs.

        Always returns an empty list.
        """
        return []

    # ---- block info ------------------------------------------------------

    def get_block(self, block_id) -> dict:
        """Fetch block metadata by block number.

        Uses the ``POST /wallet/getblock`` endpoint which accepts a
        JSON body with ``id_or_num`` and ``detail`` fields.

        Returns
        -------
        dict
            Keys: ``height``, ``timestamp``, ``tx_count``, ``block_hash``,
            ``parent_hash``, ``witness_address``.
        """
        block_num = int(block_id) if not isinstance(block_id, int) else block_id

        resp = self._session.post(
            "/wallet/getblock",
            json={"id_or_num": str(block_num), "detail": False},
        )

        if resp.status_code != 200:
            logger.warning(
                "Failed to fetch block %s: HTTP %d", block_id, resp.status_code
            )
            return {}

        raw = resp.json()
        header = raw.get("block_header", {}).get("raw_data", {})

        return {
            "height": header.get("number", block_num),
            "timestamp": header.get("timestamp", 0),
            "tx_count": len(raw.get("transactions", [])),
            "block_hash": raw.get("blockID", ""),
            "parent_hash": header.get("parentHash", ""),
            "witness_address": header.get("witness_address", ""),
        }

    # ---- address info summary --------------------------------------------

    def get_address_info(self, address: str) -> dict:
        """Return account information for *address*.

        Queries ``GET /v1/accounts/{address}`` and extracts balance,
        account type, energy, and bandwidth information.

        Returns
        -------
        dict
            Keys: ``address``, ``balance_sun``, ``balance_trx``,
            ``account_type``, ``net_usage`` (bandwidth used),
            ``net_limit``, ``energy_usage``, ``energy_limit``,
            ``create_time``, ``is_contract``.
        """
        address = self.normalize_address(address)

        resp = self._session.get(f"/v1/accounts/{address}")
        if resp.status_code != 200:
            logger.warning(
                "Failed to fetch account info for %s: HTTP %d",
                address,
                resp.status_code,
            )
            return {"address": address}

        data = resp.json()
        account_list = data.get("data", [])
        if not account_list:
            return {"address": address, "balance_sun": 0, "balance_trx": 0.0}

        account = account_list[0]
        balance_sun = account.get("balance", 0)

        # Energy and bandwidth from the account resource fields
        net_usage = account.get("net_usage", 0)
        net_limit = account.get("free_net_limit", 0)
        energy_usage = account.get("energy_usage", 0)
        energy_limit = account.get("energy_limit", 0)

        # Account resource detail (frozen balances, delegated)
        account_resource = account.get("account_resource", {})
        energy_window_size = account_resource.get("energy_window_size", 0)

        return {
            "address": address,
            "balance_sun": balance_sun,
            "balance_trx": balance_sun / SUN_PER_TRX,
            "account_type": account.get("account_type", "unknown"),
            "net_usage": net_usage,
            "net_limit": net_limit,
            "energy_usage": energy_usage,
            "energy_limit": energy_limit,
            "energy_window_size": energy_window_size,
            "create_time": account.get("create_time", 0),
            "is_contract": bool(account.get("is_witness", False)),
            "trc20_balances": account.get("trc20", []),
            "frozen_v2": account.get("frozenV2", []),
        }

    # ---- contract info ---------------------------------------------------

    def get_contract_info(self, address: str) -> dict:
        """Fetch smart contract metadata for *address*.

        Uses ``GET /v1/contracts/{address}`` which returns contract
        bytecode, ABI, and deployment info.

        Returns
        -------
        dict
            Keys: ``is_contract``, ``contract_name``, ``consume_user_energy_percent``,
            ``origin_energy_limit``, ``origin_address``.
        """
        address = self.normalize_address(address)
        resp = self._session.get(f"/v1/contracts/{address}")

        if resp.status_code != 200:
            return {"is_contract": False, "address": address}

        data = resp.json()
        contract_list = data.get("data", [])
        if not contract_list:
            return {"is_contract": False, "address": address}

        contract = contract_list[0]
        return {
            "is_contract": True,
            "address": address,
            "contract_name": contract.get("name", ""),
            "consume_user_energy_percent": contract.get(
                "consume_user_resource_percent", 0
            ),
            "origin_energy_limit": contract.get("origin_energy_limit", 0),
            "origin_address": contract.get("origin_address", ""),
            "bytecode": contract.get("bytecode", "")[:100] + "...",
        }

    # ---- batch fetch -----------------------------------------------------

    def get_transaction_batch(self, txids: list[str]) -> list[dict]:
        """Fetch multiple transactions sequentially with rate limiting.

        Failed fetches are logged and skipped rather than raising.
        """
        results: list[dict] = []
        for txid in txids:
            try:
                tx = self.get_transaction(txid)
                if tx:
                    results.append(tx)
            except Exception as exc:
                logger.warning("Failed to fetch tx %s: %s", txid, exc)
        return results

    # ---- internal: normalise raw tx --------------------------------------

    def _normalize_tx(self, raw_tx: dict) -> dict:
        """Convert a TronGrid raw transaction to the ChainCluster internal
        representation.

        TronGrid JSON shape (abbreviated)::

            {
                "txID": "abc...",
                "blockNumber": 12345678,
                "block_timestamp": 1700000000000,
                "ret": [{"contractRet": "SUCCESS", "fee": 1000}],
                "raw_data": {
                    "contract": [{
                        "type": "TransferContract",
                        "parameter": {
                            "value": {
                                "owner_address": "41...",
                                "to_address": "41...",
                                "amount": 1000000
                            }
                        }
                    }],
                    "timestamp": 1700000000000,
                    "expiration": 1700000060000
                },
                "energy_usage": 0,
                "net_usage": 268,
                "energy_usage_total": 0
            }
        """
        tx_id = raw_tx.get("txID", "")
        block_number = raw_tx.get("blockNumber", 0)
        block_timestamp = raw_tx.get("block_timestamp", 0)

        # Extract fee from ret array
        ret_list = raw_tx.get("ret", [{}])
        ret = ret_list[0] if ret_list else {}
        fee_sun = ret.get("fee", 0)
        contract_ret = ret.get("contractRet", "UNKNOWN")

        # Energy and bandwidth usage
        energy_usage = raw_tx.get("energy_usage", 0)
        energy_usage_total = raw_tx.get("energy_usage_total", 0)
        net_usage = raw_tx.get("net_usage", 0)
        net_fee = raw_tx.get("net_fee", 0)
        energy_fee = raw_tx.get("energy_fee", 0)

        # Extract contract info
        raw_data = raw_tx.get("raw_data", {})
        contracts = raw_data.get("contract", [])

        if not contracts:
            return {
                "txid": tx_id,
                "block_height": block_number,
                "block_time": block_timestamp,
                "fee": fee_sun,
                "fee_trx": fee_sun / SUN_PER_TRX,
                "inputs": [],
                "outputs": [],
                "contract_type": "Unknown",
                "status": contract_ret,
                "energy_usage": energy_usage_total,
                "bandwidth_usage": net_usage,
                "metadata": {},
            }

        contract = contracts[0]
        contract_type = contract.get("type", "Unknown")
        param_value = contract.get("parameter", {}).get("value", {})

        inputs, outputs, metadata = self._extract_io_from_contract(
            contract_type, param_value
        )

        return {
            "txid": tx_id,
            "block_height": block_number,
            "block_time": block_timestamp,
            "fee": fee_sun,
            "fee_trx": fee_sun / SUN_PER_TRX,
            "inputs": inputs,
            "outputs": outputs,
            "contract_type": contract_type,
            "status": contract_ret,
            "energy_usage": energy_usage_total,
            "energy_fee": energy_fee,
            "bandwidth_usage": net_usage,
            "net_fee": net_fee,
            "metadata": metadata,
        }

    def _extract_io_from_contract(
        self, contract_type: str, param_value: dict
    ) -> tuple[list[dict], list[dict], dict]:
        """Extract inputs, outputs, and extra metadata from the contract
        parameter value based on the contract type.

        Returns
        -------
        tuple[list, list, dict]
            (inputs, outputs, metadata)
        """
        inputs: list[dict] = []
        outputs: list[dict] = []
        metadata: dict = {}

        owner_address = self._hex_to_base58(
            param_value.get("owner_address", "")
        )

        if contract_type == CONTRACT_TYPE_TRANSFER:
            # Plain TRX transfer
            to_address = self._hex_to_base58(
                param_value.get("to_address", "")
            )
            amount = param_value.get("amount", 0)

            inputs.append({"address": owner_address, "value": amount})
            outputs.append({"address": to_address, "value": amount})
            metadata["transfer_type"] = "TRX"

        elif contract_type == CONTRACT_TYPE_TRIGGER_SMART:
            # Smart contract call
            contract_address = self._hex_to_base58(
                param_value.get("contract_address", "")
            )
            call_value = param_value.get("call_value", 0)
            call_data = param_value.get("data", "")

            inputs.append({"address": owner_address, "value": call_value})
            outputs.append({
                "address": contract_address,
                "value": call_value,
            })

            metadata["contract_address"] = contract_address
            metadata["call_data"] = call_data
            metadata["method_id"] = (
                "0x" + call_data[:8] if call_data and len(call_data) >= 8
                else ""
            )
            metadata["transfer_type"] = "smart_contract"

        elif contract_type == CONTRACT_TYPE_TRANSFER_ASSET:
            # TRC-10 token transfer
            to_address = self._hex_to_base58(
                param_value.get("to_address", "")
            )
            amount = param_value.get("amount", 0)
            asset_name = param_value.get("asset_name", "")

            inputs.append({"address": owner_address, "value": amount})
            outputs.append({"address": to_address, "value": amount})
            metadata["transfer_type"] = "TRC10"
            metadata["asset_name"] = asset_name

        elif contract_type in (
            CONTRACT_TYPE_FREEZE_V2,
            CONTRACT_TYPE_UNFREEZE_V2,
        ):
            # Stake 2.0 freeze/unfreeze
            frozen_balance = param_value.get("frozen_balance", 0)
            resource_type = param_value.get("resource", "BANDWIDTH")

            inputs.append({
                "address": owner_address,
                "value": frozen_balance,
            })
            metadata["transfer_type"] = "freeze_v2"
            metadata["resource"] = resource_type
            metadata["frozen_balance"] = frozen_balance

        elif contract_type in (
            CONTRACT_TYPE_DELEGATE_RESOURCE,
            CONTRACT_TYPE_UNDELEGATE_RESOURCE,
        ):
            # Energy / bandwidth delegation
            receiver_address = self._hex_to_base58(
                param_value.get("receiver_address", "")
            )
            balance = param_value.get("balance", 0)
            resource_type = param_value.get("resource", "BANDWIDTH")

            inputs.append({"address": owner_address, "value": balance})
            outputs.append({"address": receiver_address, "value": balance})
            metadata["transfer_type"] = "delegate_resource"
            metadata["resource"] = resource_type
            metadata["delegated_balance"] = balance

        else:
            # Generic fallback for other contract types
            inputs.append({"address": owner_address, "value": 0})
            metadata["transfer_type"] = contract_type
            metadata["raw_params"] = param_value

        return inputs, outputs, metadata

    @staticmethod
    def _hex_to_base58(hex_address: str) -> str:
        """Convert a hex-encoded Tron address (41-prefix) to Base58Check.

        If the address is already in Base58 (T-prefix) it is returned
        unchanged.  If conversion fails, the original string is returned
        as a fallback.

        Note: This uses a pure-Python implementation to avoid external
        dependencies.  For production use, consider the ``base58`` package.
        """
        if not hex_address:
            return ""

        # Already Base58
        if hex_address.startswith("T") and len(hex_address) == 34:
            return hex_address

        # Strip 0x prefix if present
        if hex_address.startswith("0x") or hex_address.startswith("0X"):
            hex_address = hex_address[2:]

        # Tron hex addresses should start with 41 and be 42 hex chars
        if not hex_address.startswith("41") or len(hex_address) != 42:
            return hex_address

        try:
            import hashlib

            addr_bytes = bytes.fromhex(hex_address)

            # Double SHA-256 for checksum
            h1 = hashlib.sha256(addr_bytes).digest()
            h2 = hashlib.sha256(h1).digest()
            checksum = h2[:4]

            full_bytes = addr_bytes + checksum

            # Base58 encode
            alphabet = b"123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
            num = int.from_bytes(full_bytes, "big")
            encoded = b""
            while num > 0:
                num, remainder = divmod(num, 58)
                encoded = bytes([alphabet[remainder]]) + encoded

            # Preserve leading zero bytes
            for byte in full_bytes:
                if byte == 0:
                    encoded = bytes([alphabet[0]]) + encoded
                else:
                    break

            return encoded.decode("ascii")
        except Exception:
            return hex_address

    # ---- internal: normalise TRC-20 transfer -----------------------------

    @staticmethod
    def _normalize_trc20_transfer(raw: dict) -> dict:
        """Convert a TronGrid TRC-20 transfer record to internal format.

        TronGrid TRC-20 shape::

            {
                "transaction_id": "abc...",
                "token_info": {
                    "symbol": "USDT",
                    "address": "TR7NHqjeKQxGTCi8q8ZY4pL8otSzgjLj6t",
                    "decimals": 6,
                    "name": "Tether USD"
                },
                "block_timestamp": 1700000000000,
                "from": "Tabc...",
                "to": "Tdef...",
                "type": "Transfer",
                "value": "1000000"
            }
        """
        token_info = raw.get("token_info", {})
        return {
            "txid": raw.get("transaction_id", ""),
            "from_addr": raw.get("from", ""),
            "to_addr": raw.get("to", ""),
            "value": int(raw.get("value", "0")),
            "token_name": token_info.get("name", ""),
            "token_symbol": token_info.get("symbol", ""),
            "token_decimal": token_info.get("decimals", 0),
            "contract_address": token_info.get("address", ""),
            "block_timestamp": raw.get("block_timestamp", 0),
            "transfer_type": raw.get("type", "Transfer"),
        }


# ---------------------------------------------------------------------------
# TronSampleAdapter -- offline / demo mode
# ---------------------------------------------------------------------------

class TronSampleAdapter(ChainAdapter):
    """Offline adapter that serves pre-recorded Tron data from local JSON
    files.

    This is useful for demos, tests, and development without hitting live
    APIs.  The expected directory layout under *sample_data_dir* is::

        sample_data/
            tron/
                transactions/
                    <txid>.json
                addresses/
                    <address>.json
                blocks/
                    <number>.json
                trc20_transfers.json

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
        return "tron"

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
            self._base_dir = Path(sample_data_dir) / "tron"
        else:
            self._base_dir = Path(self._config.sample_data_dir) / "tron"

        self._tx_dir = self._base_dir / "transactions"
        self._addr_dir = self._base_dir / "addresses"
        self._block_dir = self._base_dir / "blocks"

        logger.info(
            "TronSampleAdapter initialised -- data_dir=%s", self._base_dir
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
        addr = address.strip()
        if not _is_valid_tron_address(addr):
            raise ValueError(f"Invalid Tron address: {addr!r}")
        return addr

    # ---- transaction -----------------------------------------------------

    def get_transaction(self, txid: str) -> dict:
        txid = txid.strip()
        path = self._tx_dir / f"{txid}.json"
        return self._load_json(path)

    # ---- address transactions --------------------------------------------

    def get_address_transactions(
        self, address: str, limit: int = 50
    ) -> list[dict]:
        address = self.normalize_address(address)
        path = self._addr_dir / f"{address}.json"
        data = self._load_json(path)

        raw_txs = data.get("transactions", data.get("txs", []))
        return raw_txs[:limit]

    # ---- UTXOs -----------------------------------------------------------

    def get_utxos(self, address: str) -> list[dict]:
        return []  # Tron uses an account model

    # ---- block -----------------------------------------------------------

    def get_block(self, block_id) -> dict:
        block_id_str = str(block_id).strip()
        path = self._block_dir / f"{block_id_str}.json"
        try:
            return self._load_json(path)
        except FileNotFoundError:
            return {"height": 0, "timestamp": 0, "tx_count": 0}

    # ---- address info ----------------------------------------------------

    def get_address_info(self, address: str) -> dict:
        address = self.normalize_address(address)
        path = self._addr_dir / f"{address}.json"
        try:
            data = self._load_json(path)
            return data.get("info", {"address": address})
        except FileNotFoundError:
            return {"address": address}

    # ---- TRC-20 transfers ------------------------------------------------

    def get_trc20_transfers(
        self, address: str, limit: int = 100
    ) -> list[dict]:
        """Load TRC-20 transfers from the sample data file."""
        address = self.normalize_address(address)
        trc20_path = self._base_dir / "trc20_transfers.json"
        try:
            all_transfers = self._load_json(trc20_path)
        except FileNotFoundError:
            return []

        matching = [
            t
            for t in all_transfers
            if t.get("from_addr") == address or t.get("to_addr") == address
        ]
        return matching[:limit]

    # ---- batch -----------------------------------------------------------

    def get_transaction_batch(self, txids: list[str]) -> list[dict]:
        results: list[dict] = []
        for txid in txids:
            try:
                results.append(self.get_transaction(txid))
            except FileNotFoundError:
                logger.warning("Sample data missing for tx %s", txid)
        return results
