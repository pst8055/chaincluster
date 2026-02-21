"""Ethereum blockchain adapter using Etherscan API."""

import json
import logging
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Optional, List, Dict

from chaincluster.adapters.base import ChainAdapter
from chaincluster.adapters.rate_limiter import RateLimitedSession
from chaincluster.config import ChainClusterConfig, load_config


class EthereumAdapter(ChainAdapter):
    """Ethereum adapter using Etherscan public API."""

    def __init__(self, config: ChainClusterConfig = None):
        config = config or load_config()
        self.api_key = config.api.etherscan_key
        self.base_url = config.api.etherscan_url
        self.session = RateLimitedSession(base_url=self.base_url, rps=config.api.etherscan_rps)
        self.logger = logging.getLogger("chaincluster.ethereum")

    @property
    def chain_name(self) -> str:
        return "ethereum"

    @property
    def is_available(self) -> bool:
        try:
            resp = self.session.get(
                self.base_url, params={"module": "proxy", "action": "eth_blockNumber", "apikey": self.api_key}
            )
            data = resp.json()
            return data.get("result") is not None
        except Exception:
            return False

    def normalize_address(self, address: str) -> str:
        addr = address.strip().lower()
        if not addr.startswith("0x"):
            addr = "0x" + addr
        if not re.match(r"^0x[0-9a-f]{40}$", addr):
            raise ValueError(f"Invalid Ethereum address: {address}")
        return addr

    def _etherscan_request(self, params: dict) -> list:
        """Make an Etherscan API request and return the result field."""
        params["apikey"] = self.api_key
        resp = self.session.get(self.base_url, params=params)
        data = resp.json()

        status = data.get("status", "0")
        message = data.get("message", "")
        result = data.get("result", [])

        if status == "0" and "No transactions found" not in message:
            if "rate limit" in str(result).lower() or "rate limit" in message.lower():
                self.logger.warning("Etherscan rate limit hit, waiting...")
                time.sleep(2)
                return self._etherscan_request(params)
            if result and isinstance(result, str) and "error" in result.lower():
                self.logger.error("Etherscan error: %s", result)
                return []

        return result if isinstance(result, list) else []

    def get_transaction(self, txid: str) -> dict:
        params = {
            "module": "proxy",
            "action": "eth_getTransactionByHash",
            "txhash": txid,
        }
        resp = self.session.get(self.base_url, params={**params, "apikey": self.api_key})
        data = resp.json()
        raw = data.get("result")
        if not raw:
            return {}

        # Fetch receipt for gas used and status
        receipt_params = {
            "module": "proxy",
            "action": "eth_getTransactionReceipt",
            "txhash": txid,
            "apikey": self.api_key,
        }
        receipt_resp = self.session.get(self.base_url, params=receipt_params)
        receipt = receipt_resp.json().get("result", {}) or {}

        return {
            "txid": raw.get("hash", txid),
            "block_height": int(raw.get("blockNumber", "0x0"), 16),
            "block_time": 0,
            "from_addr": (raw.get("from") or "").lower(),
            "to_addr": (raw.get("to") or "").lower() if raw.get("to") else "",
            "value": int(raw.get("value", "0x0"), 16),
            "gas_price": int(raw.get("gasPrice", "0x0"), 16),
            "gas_used": int(receipt.get("gasUsed", "0x0"), 16),
            "input_data": raw.get("input", "0x"),
            "is_contract_creation": raw.get("to") is None,
            "status": int(receipt.get("status", "0x1"), 16),
            "method_id": raw.get("input", "0x")[:10] if len(raw.get("input", "")) >= 10 else "",
            "nonce": int(raw.get("nonce", "0x0"), 16),
            # Compat with Bitcoin-style interface
            "inputs": [{"address": (raw.get("from") or "").lower(), "value": int(raw.get("value", "0x0"), 16)}],
            "outputs": [{"address": (raw.get("to") or "").lower(), "value": int(raw.get("value", "0x0"), 16)}] if raw.get("to") else [],
        }

    def get_address_transactions(self, address: str, limit: int = 100) -> list:
        addr = self.normalize_address(address)
        params = {
            "module": "account",
            "action": "txlist",
            "address": addr,
            "startblock": 0,
            "endblock": 99999999,
            "page": 1,
            "offset": min(limit, 10000),
            "sort": "desc",
        }
        results = self._etherscan_request(params)
        return [self._normalize_etherscan_tx(tx) for tx in results[:limit]]

    def get_internal_transactions(self, address: str, limit: int = 100) -> list:
        addr = self.normalize_address(address)
        params = {
            "module": "account",
            "action": "txlistinternal",
            "address": addr,
            "startblock": 0,
            "endblock": 99999999,
            "page": 1,
            "offset": min(limit, 10000),
            "sort": "desc",
        }
        results = self._etherscan_request(params)
        return [
            {
                "txid": r.get("hash", ""),
                "from_addr": r.get("from", "").lower(),
                "to_addr": r.get("to", "").lower(),
                "value": int(r.get("value", "0")),
                "block_height": int(r.get("blockNumber", "0")),
                "is_error": r.get("isError", "0") == "1",
            }
            for r in results[:limit]
        ]

    def get_token_transfers(self, address: str, limit: int = 100) -> list:
        addr = self.normalize_address(address)
        params = {
            "module": "account",
            "action": "tokentx",
            "address": addr,
            "startblock": 0,
            "endblock": 99999999,
            "page": 1,
            "offset": min(limit, 10000),
            "sort": "desc",
        }
        results = self._etherscan_request(params)
        return [
            {
                "txid": r.get("hash", ""),
                "from_addr": r.get("from", "").lower(),
                "to_addr": r.get("to", "").lower(),
                "token_name": r.get("tokenName", ""),
                "token_symbol": r.get("tokenSymbol", ""),
                "token_decimal": int(r.get("tokenDecimal", "18")),
                "value": int(r.get("value", "0")),
                "contract_address": r.get("contractAddress", "").lower(),
                "block_height": int(r.get("blockNumber", "0")),
                "block_time": int(r.get("timeStamp", "0")),
            }
            for r in results[:limit]
        ]

    def get_erc721_transfers(self, address: str, limit: int = 100) -> list:
        addr = self.normalize_address(address)
        params = {
            "module": "account",
            "action": "tokennfttx",
            "address": addr,
            "page": 1,
            "offset": min(limit, 10000),
            "sort": "desc",
        }
        results = self._etherscan_request(params)
        return [
            {
                "txid": r.get("hash", ""),
                "from_addr": r.get("from", "").lower(),
                "to_addr": r.get("to", "").lower(),
                "token_name": r.get("tokenName", ""),
                "token_id": r.get("tokenID", ""),
                "contract_address": r.get("contractAddress", "").lower(),
            }
            for r in results[:limit]
        ]

    def get_address_info(self, address: str) -> dict:
        addr = self.normalize_address(address)
        params = {"module": "account", "action": "balance", "address": addr}
        result = self._etherscan_request(params)
        balance_wei = int(result) if isinstance(result, str) and result.isdigit() else 0

        txs = self.get_address_transactions(addr, limit=1)
        return {
            "address": addr,
            "balance_wei": balance_wei,
            "balance_eth": balance_wei / 1e18,
            "tx_count": len(txs),
        }

    def get_contract_info(self, address: str) -> dict:
        addr = self.normalize_address(address)
        abi_params = {"module": "contract", "action": "getabi", "address": addr}
        abi_result = self._etherscan_request(abi_params)

        src_params = {"module": "contract", "action": "getsourcecode", "address": addr}
        src_result = self._etherscan_request(src_params)

        is_contract = bool(abi_result and abi_result != "Contract source code not verified")
        source_info = src_result[0] if isinstance(src_result, list) and src_result else {}
        return {
            "is_contract": is_contract,
            "contract_name": source_info.get("ContractName", ""),
            "compiler_version": source_info.get("CompilerVersion", ""),
        }

    def resolve_ens(self, name: str) -> Optional[str]:
        """Placeholder for ENS resolution."""
        return None

    def get_utxos(self, address: str) -> list:
        return []  # Ethereum doesn't use UTXOs

    def get_block(self, block_id) -> dict:
        hex_block = hex(int(block_id)) if isinstance(block_id, int) else block_id
        params = {
            "module": "proxy",
            "action": "eth_getBlockByNumber",
            "tag": hex_block,
            "boolean": "false",
            "apikey": self.api_key,
        }
        resp = self.session.get(self.base_url, params=params)
        data = resp.json().get("result", {}) or {}
        return {
            "height": int(data.get("number", "0x0"), 16),
            "timestamp": int(data.get("timestamp", "0x0"), 16),
            "tx_count": len(data.get("transactions", [])),
        }

    def _normalize_etherscan_tx(self, raw: dict) -> dict:
        return {
            "txid": raw.get("hash", ""),
            "block_height": int(raw.get("blockNumber", "0")),
            "block_time": int(raw.get("timeStamp", "0")),
            "from_addr": raw.get("from", "").lower(),
            "to_addr": (raw.get("to") or "").lower(),
            "value": int(raw.get("value", "0")),
            "gas_price": int(raw.get("gasPrice", "0")),
            "gas_used": int(raw.get("gasUsed", "0")),
            "input_data": raw.get("input", "0x"),
            "is_contract_creation": raw.get("to") == "" or raw.get("to") is None,
            "status": raw.get("txreceipt_status", "1") == "1",
            "method_id": raw.get("methodId", raw.get("input", "0x")[:10] if len(raw.get("input", "")) >= 10 else ""),
            "nonce": int(raw.get("nonce", "0")),
            "fee": int(raw.get("gasPrice", "0")) * int(raw.get("gasUsed", "0")),
            "inputs": [{"address": raw.get("from", "").lower(), "value": int(raw.get("value", "0"))}],
            "outputs": [{"address": (raw.get("to") or "").lower(), "value": int(raw.get("value", "0"))}] if raw.get("to") else [],
        }


class EthereumSampleAdapter(ChainAdapter):
    """Offline adapter that reads from sample data JSON files."""

    def __init__(self, config: ChainClusterConfig = None):
        config = config or load_config()
        self.sample_dir = Path(config.sample_data_dir)
        self.logger = logging.getLogger("chaincluster.ethereum.sample")
        self._data = self._load_sample_data()

    @property
    def chain_name(self) -> str:
        return "ethereum"

    @property
    def is_available(self) -> bool:
        return bool(self._data.get("transactions"))

    def normalize_address(self, address: str) -> str:
        addr = address.strip().lower()
        if not addr.startswith("0x"):
            addr = "0x" + addr
        return addr

    def _load_sample_data(self) -> dict:
        for search_path in [self.sample_dir, Path("sample_data"), Path(__file__).parent.parent.parent / "sample_data"]:
            fp = search_path / "eth_exploit_txs.json"
            if fp.exists():
                self.logger.info("Loading sample data from %s", fp)
                return json.loads(fp.read_text())
        self.logger.warning("No sample data found")
        return {"transactions": [], "token_transfers": [], "internal_transactions": []}

    def get_transaction(self, txid: str) -> dict:
        for tx in self._data.get("transactions", []):
            if tx.get("txid") == txid:
                return tx
        return {}

    def get_address_transactions(self, address: str, limit: int = 100) -> list:
        addr = self.normalize_address(address)
        txs = [
            tx for tx in self._data.get("transactions", [])
            if tx.get("from_addr") == addr or tx.get("to_addr") == addr
            or any(i.get("address") == addr for i in tx.get("inputs", []))
            or any(o.get("address") == addr for o in tx.get("outputs", []))
        ]
        return txs[:limit]

    def get_utxos(self, address: str) -> list:
        return []

    def get_block(self, block_id) -> dict:
        return {"height": 0, "timestamp": 0, "tx_count": 0}

    def get_token_transfers(self, address: str, limit: int = 100) -> list:
        addr = self.normalize_address(address)
        return [
            t for t in self._data.get("token_transfers", [])
            if t.get("from_addr") == addr or t.get("to_addr") == addr
        ][:limit]
