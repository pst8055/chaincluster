"""Aptos blockchain adapter using the public REST API.

Provides AptosAdapter (live) and AptosSampleAdapter (offline).
Both implement the ChainAdapter interface.

API endpoint: https://fullnode.mainnet.aptoslabs.com/v1
Aptos uses the Move language and an account resources model.
Addresses are 0x-prefixed 64 hex digit (32-byte) account addresses.
Transactions contain payloads: entry_function_payload, script_payload,
module_bundle_payload.  Coin type for APT: 0x1::aptos_coin::AptosCoin.
"""

from __future__ import annotations

import json, logging, re, time
from pathlib import Path
from typing import Any, Dict, List, Optional

from chaincluster.adapters.base import ChainAdapter
from chaincluster.adapters.rate_limiter import RateLimitedSession
from chaincluster.config import ChainClusterConfig, load_config

logger = logging.getLogger(__name__)

DEFAULT_API_URL = "https://fullnode.mainnet.aptoslabs.com/v1"
DEFAULT_RPS = 10.0

# Aptos addresses: 0x + 64 hex digits (32 bytes), case-insensitive
_APTOS_ADDR_RE = re.compile(r"^0x[0-9a-fA-F]{1,64}$")

APT_COIN_TYPE = "0x1::aptos_coin::AptosCoin"

# Well-known module addresses
KNOWN_MODULES = frozenset({
    "0x1::coin", "0x1::aptos_coin", "0x1::aptos_account",
    "0x1::managed_coin", "0x1::staking_contract",
    "0x1::delegation_pool", "0x1::stake",
})

# Well-known DEX and DeFi modules
KNOWN_DEFI = frozenset({
    "0x190d44266241744264b964a37b8f09863167a12d3e70cda39376cfb4e3561e12",  # LiquidSwap
    "0xc7efb4076dbe143cbcd98cfaaa929ecfc8f299203dfff63b95ccb6bfe19850fa",  # PancakeSwap
    "0x6f986d146e4a90b828d8c12c14b6f4e003fdff11a8eecceceb63744363eaac01",  # Thala
    "0xc0deb00c405f84c85dc13442e305df75d1288100cdd82675695f6148c7ece51c",  # Econia
})


def _is_valid_aptos_address(address: str) -> bool:
    """Return True if address matches valid Aptos format (0x + up to 64 hex)."""
    if not address or not isinstance(address, str):
        return False
    return bool(_APTOS_ADDR_RE.match(address))


def normalize_aptos_address(address: str) -> str:
    """Normalize an Aptos address to 0x + 64 lowercase hex digits."""
    address = address.strip().lower()
    if not address.startswith("0x"):
        address = "0x" + address
    # Pad to 66 chars (0x + 64 hex digits)
    hex_part = address[2:]
    if len(hex_part) > 64:
        raise ValueError(f"Aptos address too long: {address!r}")
    hex_part = hex_part.zfill(64)
    return "0x" + hex_part


class AptosAdapter(ChainAdapter):
    """Live Aptos adapter backed by the REST API.

    Parameters
    ----------
    config : ChainClusterConfig, optional
    api_url : str, optional
    rps : float, optional
    """

    @property
    def chain_name(self) -> str:
        return "aptos"

    @property
    def is_available(self) -> bool:
        try:
            resp = self._session.get("")
            data = resp.json()
            return resp.status_code == 200 and "chain_id" in data
        except Exception:
            return False

    def __init__(
        self,
        config: Optional[ChainClusterConfig] = None,
        api_url: Optional[str] = None,
        rps: Optional[float] = None,
    ) -> None:
        self._config = config or load_config()
        url = api_url or getattr(
            getattr(self._config, "api", None), "aptos_api_url", None
        ) or DEFAULT_API_URL
        rate = rps or getattr(
            getattr(self._config, "api", None), "aptos_rps", None
        ) or DEFAULT_RPS
        self._session = RateLimitedSession(base_url=url, rps=rate)
        logger.info("AptosAdapter initialised -- api=%s  rps=%.1f", url, rate)

    def _api_get(self, path: str, params: Optional[dict] = None) -> Any:
        """Execute a GET request against the Aptos REST API.

        Raises RuntimeError on non-2xx responses.
        """
        resp = self._session.get(path, params=params or {})
        if resp.status_code == 429:
            logger.warning("Aptos API rate limit hit (429), backing off...")
            time.sleep(2)
            return self._api_get(path, params)
        if resp.status_code == 404:
            return None
        if resp.status_code not in (200, 202):
            raise RuntimeError(
                f"Aptos API returned HTTP {resp.status_code} for GET {path}"
            )
        return resp.json()

    def normalize_address(self, address: str) -> str:
        """Validate and normalize an Aptos address to 0x + 64 lowercase hex."""
        if not isinstance(address, str) or not address.strip():
            raise ValueError("Address must be a non-empty string")
        addr = address.strip().lower()
        if not addr.startswith("0x"):
            addr = "0x" + addr
        hex_part = addr[2:]
        if not re.match(r"^[0-9a-f]{1,64}$", hex_part):
            raise ValueError(f"Invalid Aptos address: {address!r}")
        hex_part = hex_part.zfill(64)
        return "0x" + hex_part

    def get_transaction(self, txid: str) -> dict:
        """Fetch a transaction by hash.

        Uses GET /v1/transactions/by_hash/{hash}.
        """
        txid = txid.strip()
        if not txid.startswith("0x"):
            txid = "0x" + txid
        raw = self._api_get(f"/transactions/by_hash/{txid}")
        if not raw:
            return {}
        return self._normalize_tx(raw)

    def get_address_transactions(
        self, address: str, limit: int = 50
    ) -> list[dict]:
        """Return up to *limit* transactions for *address*.

        Uses GET /v1/accounts/{address}/transactions.
        """
        address = self.normalize_address(address)
        raw = self._api_get(
            f"/accounts/{address}/transactions",
            params={"limit": min(limit, 100)},
        )
        if not raw or not isinstance(raw, list):
            return []
        results: list[dict] = []
        for tx in raw[:limit]:
            try:
                results.append(self._normalize_tx(tx))
            except Exception as exc:
                logger.debug("Failed to normalize tx: %s", exc)
        return results

    def get_utxos(self, address: str) -> list[dict]:
        """Aptos uses an account model, not UTXOs."""
        return []

    def get_block(self, block_id) -> dict:
        """Fetch block by height or version.

        Uses GET /v1/blocks/by_height/{height}.
        """
        raw = self._api_get(f"/blocks/by_height/{block_id}")
        if not raw:
            return {}
        return {
            "block_height": int(raw.get("block_height", 0)),
            "block_hash": raw.get("block_hash", ""),
            "block_timestamp": raw.get("block_timestamp", ""),
            "first_version": raw.get("first_version", ""),
            "last_version": raw.get("last_version", ""),
        }

    def get_address_info(self, address: str) -> dict:
        """Return account info including resources.

        Uses GET /v1/accounts/{address} and
        GET /v1/accounts/{address}/resources for balance.
        """
        address = self.normalize_address(address)
        account_raw = self._api_get(f"/accounts/{address}")
        if not account_raw:
            return {
                "address": address, "sequence_number": 0,
                "authentication_key": "", "balance_octas": 0,
                "balance_apt": 0.0, "has_code": False,
            }
        seq = int(account_raw.get("sequence_number", "0"))
        auth_key = account_raw.get("authentication_key", "")

        # Fetch APT coin balance from resources
        balance_octas = 0
        has_code = False
        try:
            resources = self._api_get(f"/accounts/{address}/resources")
            if isinstance(resources, list):
                for r in resources:
                    rtype = r.get("type", "")
                    if rtype == f"0x1::coin::CoinStore<{APT_COIN_TYPE}>":
                        coin_data = r.get("data", {}).get("coin", {})
                        balance_octas = int(coin_data.get("value", "0"))
                    if rtype == "0x1::code::PackageRegistry":
                        has_code = True
        except Exception as exc:
            logger.debug("Failed to fetch resources for %s: %s", address, exc)

        return {
            "address": address,
            "sequence_number": seq,
            "authentication_key": auth_key,
            "balance_octas": balance_octas,
            "balance_apt": balance_octas / 1e8,
            "has_code": has_code,
        }

    def get_transaction_batch(self, txids: list[str]) -> list[dict]:
        results: list[dict] = []
        for txid in txids:
            try:
                tx = self.get_transaction(txid)
                if tx:
                    results.append(tx)
            except Exception as exc:
                logger.warning("Failed to fetch tx %s: %s", txid, exc)
        return results


    @staticmethod
    def _normalize_tx(raw: dict) -> dict:
        """Convert a raw Aptos REST API transaction into ChainCluster format.

        Aptos transactions have the shape::

            {
                "version": "123456",
                "hash": "0x...",
                "state_change_hash": "0x...",
                "event_root_hash": "0x...",
                "state_checkpoint_hash": null,
                "gas_used": "100",
                "success": true,
                "vm_status": "Executed successfully",
                "accumulator_root_hash": "0x...",
                "changes": [...],
                "sender": "0x...",
                "sequence_number": "0",
                "max_gas_amount": "2000",
                "gas_unit_price": "100",
                "expiration_timestamp_secs": "...",
                "payload": {
                    "type": "entry_function_payload",
                    "function": "0x1::coin::transfer",
                    "type_arguments": ["0x1::aptos_coin::AptosCoin"],
                    "arguments": ["0x...", "1000000"]
                },
                "events": [...],
                "timestamp": "1700000000000000"
            }
        """
        sender = raw.get("sender", "")
        tx_hash = raw.get("hash", "")
        payload = raw.get("payload", {})
        payload_type = payload.get("type", "")
        function = payload.get("function", "")
        type_args = payload.get("type_arguments", [])
        arguments = payload.get("arguments", [])

        gas_used = int(raw.get("gas_used", "0"))
        gas_unit_price = int(raw.get("gas_unit_price", "0"))
        fee_octas = gas_used * gas_unit_price

        # Extract transfer details from common patterns
        inputs: List[Dict[str, Any]] = []
        outputs: List[Dict[str, Any]] = []
        transfer_amount = 0

        if function in ("0x1::coin::transfer", "0x1::aptos_account::transfer",
                        "0x1::aptos_account::transfer_coins"):
            if len(arguments) >= 2:
                receiver = arguments[0] if isinstance(arguments[0], str) else ""
                try:
                    transfer_amount = int(arguments[1])
                except (ValueError, IndexError):
                    transfer_amount = 0
                if transfer_amount > 0 and receiver:
                    inputs.append({
                        "address": sender, "value": transfer_amount,
                        "signer": True,
                    })
                    outputs.append({
                        "address": receiver, "value": transfer_amount,
                    })

        # Parse events for additional transfer info
        events = raw.get("events", [])
        token_transfers: List[dict] = []
        for event in events:
            etype = event.get("type", "")
            edata = event.get("data", {})
            if "::coin::WithdrawEvent" in etype or "::coin::DepositEvent" in etype:
                token_transfers.append({
                    "type": etype,
                    "amount": int(edata.get("amount", "0")),
                    "account": event.get("guid", {}).get("account_address", ""),
                })

        # Parse module interactions
        module_address = ""
        module_name = ""
        function_name = ""
        if function and "::" in function:
            parts = function.split("::")
            if len(parts) >= 3:
                module_address = parts[0]
                module_name = parts[1]
                function_name = parts[2]

        return {
            "txid": tx_hash,
            "version": int(raw.get("version", "0")),
            "block_height": None,
            "timestamp": raw.get("timestamp", ""),
            "sender": sender,
            "payload_type": payload_type,
            "function": function,
            "module_address": module_address,
            "module_name": module_name,
            "function_name": function_name,
            "type_arguments": type_args,
            "arguments": arguments,
            "gas_used": gas_used,
            "gas_unit_price": gas_unit_price,
            "fee_octas": fee_octas,
            "fee_apt": fee_octas / 1e8,
            "success": raw.get("success", False),
            "vm_status": raw.get("vm_status", ""),
            "events": events,
            "token_transfers": token_transfers,
            "transfer_amount": transfer_amount,
            "inputs": inputs,
            "outputs": outputs,
            "fee": fee_octas,
        }


class AptosSampleAdapter(ChainAdapter):
    """Offline adapter serving pre-recorded Aptos data from local JSON files.

    Expected layout: sample_data/aptos/{transactions,addresses,blocks}/*.json
    """

    @property
    def chain_name(self) -> str:
        return "aptos"

    @property
    def is_available(self) -> bool:
        return self._base_dir.is_dir()

    def __init__(self, config: Optional[ChainClusterConfig] = None,
                 sample_data_dir: Optional[str] = None) -> None:
        self._config = config or load_config()
        if sample_data_dir is not None:
            self._base_dir = Path(sample_data_dir) / "aptos"
        else:
            self._base_dir = Path(self._config.sample_data_dir) / "aptos"
        self._tx_dir = self._base_dir / "transactions"
        self._addr_dir = self._base_dir / "addresses"
        self._block_dir = self._base_dir / "blocks"
        logger.info("AptosSampleAdapter initialised -- data_dir=%s", self._base_dir)

    def _load_json(self, path: Path) -> Any:
        if not path.exists():
            raise FileNotFoundError(f"Sample data not found: {path}")
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)

    def normalize_address(self, address: str) -> str:
        addr = address.strip().lower()
        if not addr.startswith("0x"):
            addr = "0x" + addr
        hex_part = addr[2:]
        if not re.match(r"^[0-9a-f]{1,64}$", hex_part):
            raise ValueError(f"Invalid Aptos address: {address!r}")
        return "0x" + hex_part.zfill(64)

    def get_transaction(self, txid: str) -> dict:
        txid = txid.strip()
        if txid.startswith("0x"):
            txid = txid[2:]
        return self._load_json(self._tx_dir / f"{txid}.json")

    def get_address_transactions(self, address: str, limit: int = 50) -> list[dict]:
        address = self.normalize_address(address)
        safe = address.replace("0x", "")
        for name in (safe, address):
            try:
                data = self._load_json(self._addr_dir / f"{name}.json")
                break
            except FileNotFoundError:
                continue
        else:
            return []
        return data.get("transactions", data.get("txs", []))[:limit]

    def get_utxos(self, address: str) -> list[dict]:
        return []

    def get_block(self, block_id) -> dict:
        return self._load_json(self._block_dir / f"{str(block_id).strip()}.json")

    def get_address_info(self, address: str) -> dict:
        address = self.normalize_address(address)
        safe = address.replace("0x", "")
        for name in (safe, address):
            try:
                data = self._load_json(self._addr_dir / f"{name}.json")
                break
            except FileNotFoundError:
                continue
        else:
            return {"address": address, "sequence_number": 0,
                    "authentication_key": "", "balance_octas": 0,
                    "balance_apt": 0.0, "has_code": False}
        info = data.get("info", data.get("account_info", {}))
        bal = int(info.get("balance_octas", info.get("balance", 0)))
        return {"address": address,
                "sequence_number": info.get("sequence_number", 0),
                "authentication_key": info.get("authentication_key", ""),
                "balance_octas": bal, "balance_apt": bal / 1e8,
                "has_code": info.get("has_code", False)}

    def get_transaction_batch(self, txids: list[str]) -> list[dict]:
        results: list[dict] = []
        for txid in txids:
            try:
                results.append(self.get_transaction(txid))
            except FileNotFoundError:
                logger.warning("Sample data missing for tx %s", txid)
        return results

    def get_mempool_txs(self, address: str) -> list[dict]:
        return []
