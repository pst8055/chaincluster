"""Generic EVM chain adapter supporting Etherscan-compatible APIs.

Provides a single adapter class that works across all EVM-compatible chains
that expose an Etherscan-style API: BscScan, PolygonScan, Arbiscan,
SnowScan (Avalanche), BaseScan, and Optimistic Etherscan.

Usage
-----
    from chaincluster.adapters.evm import EVMAdapter, get_evm_adapter

    # Direct instantiation
    adapter = EVMAdapter("bsc", api_key="YOUR_BSCSCAN_KEY")
    txs = adapter.get_address_transactions("0x...")

    # Factory helper (reads API key from environment)
    adapter = get_evm_adapter("polygon")
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from chaincluster.adapters.base import ChainAdapter
from chaincluster.adapters.rate_limiter import RateLimitedSession
from chaincluster.config import ChainClusterConfig, load_config

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Chain configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EVMChainConfig:
    """Immutable descriptor for a single EVM chain's explorer API."""

    chain_name: str           # internal identifier, e.g. "bsc"
    display_name: str         # human-readable, e.g. "BNB Smart Chain"
    api_url: str              # *Scan API base URL
    explorer_url: str         # block explorer web URL
    native_symbol: str        # e.g. "BNB", "MATIC"
    native_decimals: int      # always 18 for standard EVM chains
    rps: float                # requests-per-second rate limit
    env_key_name: str         # environment variable holding the API key


SUPPORTED_EVM_CHAINS: Dict[str, EVMChainConfig] = {
    "bsc": EVMChainConfig(
        chain_name="bsc",
        display_name="BNB Smart Chain",
        api_url="https://api.bscscan.com/api",
        explorer_url="https://bscscan.com",
        native_symbol="BNB",
        native_decimals=18,
        rps=5.0,
        env_key_name="BSCSCAN_API_KEY",
    ),
    "polygon": EVMChainConfig(
        chain_name="polygon",
        display_name="Polygon PoS",
        api_url="https://api.polygonscan.com/api",
        explorer_url="https://polygonscan.com",
        native_symbol="POL",
        native_decimals=18,
        rps=5.0,
        env_key_name="POLYGONSCAN_API_KEY",
    ),
    "arbitrum": EVMChainConfig(
        chain_name="arbitrum",
        display_name="Arbitrum One",
        api_url="https://api.arbiscan.io/api",
        explorer_url="https://arbiscan.io",
        native_symbol="ETH",
        native_decimals=18,
        rps=5.0,
        env_key_name="ARBISCAN_API_KEY",
    ),
    "avalanche": EVMChainConfig(
        chain_name="avalanche",
        display_name="Avalanche C-Chain",
        api_url="https://api.snowscan.xyz/api",
        explorer_url="https://snowscan.xyz",
        native_symbol="AVAX",
        native_decimals=18,
        rps=5.0,
        env_key_name="SNOWSCAN_API_KEY",
    ),
    "base": EVMChainConfig(
        chain_name="base",
        display_name="Base",
        api_url="https://api.basescan.org/api",
        explorer_url="https://basescan.org",
        native_symbol="ETH",
        native_decimals=18,
        rps=5.0,
        env_key_name="BASESCAN_API_KEY",
    ),
    "optimism": EVMChainConfig(
        chain_name="optimism",
        display_name="OP Mainnet",
        api_url="https://api-optimistic.etherscan.io/api",
        explorer_url="https://optimistic.etherscan.io",
        native_symbol="ETH",
        native_decimals=18,
        rps=5.0,
        env_key_name="OPTIMISM_API_KEY",
    ),
}

# Regex shared by all EVM address validation
_EVM_ADDRESS_RE = re.compile(r"^0x[0-9a-f]{40}$")


def list_supported_chains() -> List[str]:
    """Return the identifiers of every supported EVM chain."""
    return list(SUPPORTED_EVM_CHAINS.keys())


# ---------------------------------------------------------------------------
# Live adapter
# ---------------------------------------------------------------------------

class EVMAdapter(ChainAdapter):
    """Unified adapter for any EVM chain with an Etherscan-compatible API.

    Parameters
    ----------
    chain_id:
        One of the keys in :data:`SUPPORTED_EVM_CHAINS` (e.g. ``"bsc"``).
    config:
        Optional :class:`ChainClusterConfig`.  When *None*, a default config
        is loaded via :func:`load_config`.
    api_key:
        Explicit API key.  When *None*, the adapter reads the key from the
        environment variable specified by the chain's :attr:`env_key_name`.
    """

    def __init__(
        self,
        chain_id: str,
        config: Optional[ChainClusterConfig] = None,
        api_key: Optional[str] = None,
    ) -> None:
        chain_id_lower = chain_id.strip().lower()
        if chain_id_lower not in SUPPORTED_EVM_CHAINS:
            raise ValueError(
                f"Unsupported EVM chain '{chain_id}'. "
                f"Supported chains: {', '.join(SUPPORTED_EVM_CHAINS)}"
            )

        self._chain_id = chain_id_lower
        self._chain_config = SUPPORTED_EVM_CHAINS[chain_id_lower]
        self._config = config or load_config()

        # Resolve API key: explicit arg > env var > empty string (rate-limited)
        self.api_key = api_key or os.getenv(self._chain_config.env_key_name, "")

        self.base_url = self._chain_config.api_url
        self.session = RateLimitedSession(
            base_url=self.base_url,
            rps=self._chain_config.rps,
        )
        self.logger = logging.getLogger(f"chaincluster.evm.{self._chain_id}")

        if not self.api_key:
            self.logger.warning(
                "No API key configured for %s (env var %s). "
                "Requests will be heavily rate-limited by the provider.",
                self._chain_config.display_name,
                self._chain_config.env_key_name,
            )

    # -- Properties ----------------------------------------------------------

    @property
    def chain_name(self) -> str:
        return self._chain_id

    @property
    def chain_config(self) -> EVMChainConfig:
        """Return the underlying chain configuration object."""
        return self._chain_config

    @property
    def display_name(self) -> str:
        return self._chain_config.display_name

    @property
    def native_symbol(self) -> str:
        return self._chain_config.native_symbol

    @property
    def explorer_url(self) -> str:
        return self._chain_config.explorer_url

    @property
    def is_available(self) -> bool:
        """Check connectivity by requesting the latest block number."""
        try:
            resp = self.session.get(
                self.base_url,
                params={
                    "module": "proxy",
                    "action": "eth_blockNumber",
                    "apikey": self.api_key,
                },
            )
            data = resp.json()
            return data.get("result") is not None
        except Exception:
            return False

    # -- Address helpers -----------------------------------------------------

    def normalize_address(self, address: str) -> str:
        """Validate and normalise an EVM address to lowercase 0x-prefixed form.

        Raises :class:`ValueError` for malformed addresses.
        """
        addr = address.strip().lower()
        if not addr.startswith("0x"):
            addr = "0x" + addr
        if not _EVM_ADDRESS_RE.match(addr):
            raise ValueError(
                f"Invalid {self._chain_config.display_name} address: {address}"
            )
        return addr

    def get_explorer_tx_url(self, txid: str) -> str:
        """Return the block explorer URL for a given transaction hash."""
        return f"{self._chain_config.explorer_url}/tx/{txid}"

    def get_explorer_address_url(self, address: str) -> str:
        """Return the block explorer URL for a given address."""
        return f"{self._chain_config.explorer_url}/address/{address}"

    # -- Core API helper -----------------------------------------------------

    def _etherscan_request(self, params: dict, *, _retry: int = 0) -> Any:
        """Execute a request against the *Scan API and return the result.

        For list-returning endpoints the method returns a ``list``.  For
        single-value endpoints (e.g. balance) it returns the raw ``result``
        value (often a string).

        Automatic retry on rate-limit errors (up to 3 attempts).
        """
        max_retries = 3
        params["apikey"] = self.api_key

        try:
            resp = self.session.get(self.base_url, params=params)
            data = resp.json()
        except Exception as exc:
            self.logger.error(
                "%s API request failed: %s", self._chain_config.display_name, exc
            )
            return []

        status = data.get("status", "0")
        message = data.get("message", "")
        result = data.get("result", [])

        # Handle rate-limit responses
        result_str = str(result).lower()
        if "rate limit" in result_str or "rate limit" in message.lower():
            if _retry < max_retries:
                wait_time = 1.0 * (2 ** _retry)  # exponential back-off
                self.logger.warning(
                    "%s rate limit hit, retrying in %.1fs (attempt %d/%d)...",
                    self._chain_config.display_name,
                    wait_time,
                    _retry + 1,
                    max_retries,
                )
                time.sleep(wait_time)
                return self._etherscan_request(params, _retry=_retry + 1)
            self.logger.error(
                "%s rate limit exceeded after %d retries",
                self._chain_config.display_name,
                max_retries,
            )
            return []

        # Status "0" with an actual error (not just empty results)
        if status == "0" and "No transactions found" not in message:
            if isinstance(result, str) and "error" in result.lower():
                self.logger.error(
                    "%s API error: %s", self._chain_config.display_name, result
                )
                return []

        # For balance queries the result is a numeric string, not a list.
        # Return it as-is so callers can parse it.
        if isinstance(result, str):
            return result

        return result if isinstance(result, list) else []

    # -- Proxy / raw RPC calls -----------------------------------------------

    def _proxy_request(self, params: dict) -> Optional[dict]:
        """Execute a proxy-module call and return the decoded ``result`` dict.

        Proxy calls wrap JSON-RPC and always return a single object (or
        *None* on failure), unlike the account-module list endpoints.
        """
        params["apikey"] = self.api_key
        try:
            resp = self.session.get(self.base_url, params=params)
            data = resp.json()
        except Exception as exc:
            self.logger.error(
                "%s proxy request failed: %s",
                self._chain_config.display_name,
                exc,
            )
            return None
        result = data.get("result")
        if result is None or isinstance(result, str):
            # Some error conditions return a string message instead of a dict
            return None
        return result

    # -- Transaction retrieval -----------------------------------------------

    def get_transaction(self, txid: str) -> dict:
        """Fetch a single transaction by hash.

        Combines ``eth_getTransactionByHash`` and ``eth_getTransactionReceipt``
        to assemble a comprehensive record.
        """
        raw = self._proxy_request({
            "module": "proxy",
            "action": "eth_getTransactionByHash",
            "txhash": txid,
        })
        if not raw:
            return {}

        # Fetch receipt for gas used and execution status
        receipt = self._proxy_request({
            "module": "proxy",
            "action": "eth_getTransactionReceipt",
            "txhash": txid,
        }) or {}

        return self._normalize_proxy_tx(raw, receipt)

    def get_address_transactions(self, address: str, limit: int = 100) -> List[dict]:
        """Return normal (external) transactions for *address*."""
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
        if not isinstance(results, list):
            return []
        return [self._normalize_tx(tx) for tx in results[:limit]]

    def get_internal_transactions(self, address: str, limit: int = 100) -> List[dict]:
        """Return internal (trace-level) transactions for *address*."""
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
        if not isinstance(results, list):
            return []
        return [
            {
                "txid": r.get("hash", ""),
                "from_addr": r.get("from", "").lower(),
                "to_addr": r.get("to", "").lower(),
                "value": int(r.get("value", "0")),
                "block_height": int(r.get("blockNumber", "0")),
                "block_time": int(r.get("timeStamp", "0")),
                "is_error": r.get("isError", "0") == "1",
                "type": r.get("type", ""),
                "gas_used": int(r.get("gasUsed", "0")),
                "trace_id": r.get("traceId", ""),
            }
            for r in results[:limit]
        ]

    def get_token_transfers(self, address: str, limit: int = 100) -> List[dict]:
        """Return ERC-20 token transfers involving *address*."""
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
        if not isinstance(results, list):
            return []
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

    def get_erc721_transfers(self, address: str, limit: int = 100) -> List[dict]:
        """Return ERC-721 (NFT) transfers involving *address*."""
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
        if not isinstance(results, list):
            return []
        return [
            {
                "txid": r.get("hash", ""),
                "from_addr": r.get("from", "").lower(),
                "to_addr": r.get("to", "").lower(),
                "token_name": r.get("tokenName", ""),
                "token_symbol": r.get("tokenSymbol", ""),
                "token_id": r.get("tokenID", ""),
                "contract_address": r.get("contractAddress", "").lower(),
                "block_height": int(r.get("blockNumber", "0")),
                "block_time": int(r.get("timeStamp", "0")),
            }
            for r in results[:limit]
        ]

    # -- Address info --------------------------------------------------------

    def get_address_info(self, address: str) -> dict:
        """Return balance and basic metadata for *address*."""
        addr = self.normalize_address(address)
        params = {"module": "account", "action": "balance", "address": addr}
        result = self._etherscan_request(params)

        balance_wei = 0
        if isinstance(result, str) and result.isdigit():
            balance_wei = int(result)

        decimals = self._chain_config.native_decimals
        symbol = self._chain_config.native_symbol

        # Grab a single tx to check activity (avoids fetching the full list)
        txs = self.get_address_transactions(addr, limit=1)

        return {
            "address": addr,
            "chain": self._chain_id,
            "balance_wei": balance_wei,
            f"balance_{symbol.lower()}": balance_wei / (10 ** decimals),
            "native_symbol": symbol,
            "tx_count": len(txs),
            "explorer_url": self.get_explorer_address_url(addr),
        }

    def get_contract_info(self, address: str) -> dict:
        """Check whether *address* is a verified contract and return metadata."""
        addr = self.normalize_address(address)

        abi_result = self._etherscan_request({
            "module": "contract",
            "action": "getabi",
            "address": addr,
        })
        src_result = self._etherscan_request({
            "module": "contract",
            "action": "getsourcecode",
            "address": addr,
        })

        is_contract = bool(
            abi_result
            and abi_result != "Contract source code not verified"
        )
        source_info = (
            src_result[0]
            if isinstance(src_result, list) and src_result
            else {}
        )

        return {
            "address": addr,
            "chain": self._chain_id,
            "is_contract": is_contract,
            "contract_name": source_info.get("ContractName", ""),
            "compiler_version": source_info.get("CompilerVersion", ""),
            "optimization_used": source_info.get("OptimizationUsed", ""),
            "explorer_url": self.get_explorer_address_url(addr),
        }

    # -- Block retrieval -----------------------------------------------------

    def get_block(self, block_id) -> dict:
        """Retrieve block header information by number or hex tag."""
        if isinstance(block_id, int):
            hex_block = hex(block_id)
        elif isinstance(block_id, str) and not block_id.startswith("0x"):
            hex_block = hex(int(block_id))
        else:
            hex_block = block_id

        data = self._proxy_request({
            "module": "proxy",
            "action": "eth_getBlockByNumber",
            "tag": hex_block,
            "boolean": "false",
        }) or {}

        return {
            "chain": self._chain_id,
            "height": int(data.get("number", "0x0"), 16),
            "hash": data.get("hash", ""),
            "timestamp": int(data.get("timestamp", "0x0"), 16),
            "tx_count": len(data.get("transactions", [])),
            "gas_used": int(data.get("gasUsed", "0x0"), 16),
            "gas_limit": int(data.get("gasLimit", "0x0"), 16),
            "miner": (data.get("miner") or "").lower(),
        }

    # -- UTXO (not applicable for EVM) ---------------------------------------

    def get_utxos(self, address: str) -> List[dict]:
        """EVM chains do not use UTXOs; always returns an empty list."""
        return []

    # -- Normalisation helpers -----------------------------------------------

    def _normalize_proxy_tx(self, raw: dict, receipt: dict) -> dict:
        """Normalise a transaction obtained via the proxy (JSON-RPC) module."""
        from_addr = (raw.get("from") or "").lower()
        to_addr = (raw.get("to") or "").lower()
        value = int(raw.get("value", "0x0"), 16)
        gas_price = int(raw.get("gasPrice", "0x0"), 16)
        gas_used = int(receipt.get("gasUsed", "0x0"), 16)
        input_data = raw.get("input", "0x")

        return {
            "txid": raw.get("hash", ""),
            "chain": self._chain_id,
            "block_height": int(raw.get("blockNumber", "0x0"), 16),
            "block_time": 0,  # not available from proxy calls
            "from_addr": from_addr,
            "to_addr": to_addr,
            "value": value,
            "gas_price": gas_price,
            "gas_used": gas_used,
            "fee": gas_price * gas_used,
            "input_data": input_data,
            "is_contract_creation": raw.get("to") is None,
            "status": int(receipt.get("status", "0x1"), 16),
            "method_id": input_data[:10] if len(input_data) >= 10 else "",
            "nonce": int(raw.get("nonce", "0x0"), 16),
            "native_symbol": self._chain_config.native_symbol,
            "explorer_url": self.get_explorer_tx_url(raw.get("hash", "")),
            # Compat with Bitcoin-style interface used by the clustering engine
            "inputs": [{"address": from_addr, "value": value}],
            "outputs": (
                [{"address": to_addr, "value": value}] if to_addr else []
            ),
        }

    def _normalize_tx(self, raw: dict) -> dict:
        """Normalise a transaction from the account-module txlist endpoint."""
        from_addr = raw.get("from", "").lower()
        to_addr = (raw.get("to") or "").lower()
        value = int(raw.get("value", "0"))
        gas_price = int(raw.get("gasPrice", "0"))
        gas_used = int(raw.get("gasUsed", "0"))
        input_data = raw.get("input", "0x")
        method_id = raw.get(
            "methodId",
            input_data[:10] if len(input_data) >= 10 else "",
        )

        return {
            "txid": raw.get("hash", ""),
            "chain": self._chain_id,
            "block_height": int(raw.get("blockNumber", "0")),
            "block_time": int(raw.get("timeStamp", "0")),
            "from_addr": from_addr,
            "to_addr": to_addr,
            "value": value,
            "gas_price": gas_price,
            "gas_used": gas_used,
            "fee": gas_price * gas_used,
            "input_data": input_data,
            "is_contract_creation": raw.get("to") == "" or raw.get("to") is None,
            "status": raw.get("txreceipt_status", "1") == "1",
            "method_id": method_id,
            "nonce": int(raw.get("nonce", "0")),
            "native_symbol": self._chain_config.native_symbol,
            "explorer_url": self.get_explorer_tx_url(raw.get("hash", "")),
            # Compat with Bitcoin-style interface used by the clustering engine
            "inputs": [{"address": from_addr, "value": value}],
            "outputs": (
                [{"address": to_addr, "value": value}] if to_addr else []
            ),
        }

    # -- String representation -----------------------------------------------

    def __repr__(self) -> str:
        key_status = "configured" if self.api_key else "missing"
        return (
            f"<EVMAdapter chain={self._chain_id!r} "
            f"display={self._chain_config.display_name!r} "
            f"api_key={key_status}>"
        )


# ---------------------------------------------------------------------------
# Offline / sample-data adapter
# ---------------------------------------------------------------------------

class EVMSampleAdapter(ChainAdapter):
    """Offline adapter that serves pre-recorded data for any EVM chain.

    Useful for testing, demos, and environments without network access.
    Sample data is loaded from a JSON file named ``{chain_id}_sample_txs.json``
    inside the configured ``sample_data_dir``.
    """

    def __init__(
        self,
        chain_id: str,
        config: Optional[ChainClusterConfig] = None,
    ) -> None:
        chain_id_lower = chain_id.strip().lower()
        if chain_id_lower not in SUPPORTED_EVM_CHAINS:
            raise ValueError(
                f"Unsupported EVM chain '{chain_id}'. "
                f"Supported chains: {', '.join(SUPPORTED_EVM_CHAINS)}"
            )

        self._chain_id = chain_id_lower
        self._chain_config = SUPPORTED_EVM_CHAINS[chain_id_lower]
        self._config = config or load_config()
        self.sample_dir = Path(self._config.sample_data_dir)
        self.logger = logging.getLogger(f"chaincluster.evm.{self._chain_id}.sample")
        self._data = self._load_sample_data()

    @property
    def chain_name(self) -> str:
        return self._chain_id

    @property
    def is_available(self) -> bool:
        return bool(self._data.get("transactions"))

    def normalize_address(self, address: str) -> str:
        addr = address.strip().lower()
        if not addr.startswith("0x"):
            addr = "0x" + addr
        return addr

    def _load_sample_data(self) -> dict:
        """Search common locations for a sample data JSON file."""
        filename = f"{self._chain_id}_sample_txs.json"
        search_paths = [
            self.sample_dir,
            Path("sample_data"),
            Path(__file__).parent.parent.parent / "sample_data",
        ]
        for search_path in search_paths:
            fp = search_path / filename
            if fp.exists():
                self.logger.info("Loading %s sample data from %s", self._chain_id, fp)
                try:
                    return json.loads(fp.read_text())
                except (json.JSONDecodeError, OSError) as exc:
                    self.logger.warning("Failed to parse %s: %s", fp, exc)

        self.logger.warning(
            "No sample data found for %s (searched for %s)", self._chain_id, filename
        )
        return {
            "transactions": [],
            "token_transfers": [],
            "internal_transactions": [],
        }

    def get_transaction(self, txid: str) -> dict:
        for tx in self._data.get("transactions", []):
            if tx.get("txid") == txid:
                return tx
        return {}

    def get_address_transactions(self, address: str, limit: int = 100) -> List[dict]:
        addr = self.normalize_address(address)
        txs = [
            tx
            for tx in self._data.get("transactions", [])
            if tx.get("from_addr") == addr
            or tx.get("to_addr") == addr
            or any(i.get("address") == addr for i in tx.get("inputs", []))
            or any(o.get("address") == addr for o in tx.get("outputs", []))
        ]
        return txs[:limit]

    def get_internal_transactions(self, address: str, limit: int = 100) -> List[dict]:
        addr = self.normalize_address(address)
        return [
            t
            for t in self._data.get("internal_transactions", [])
            if t.get("from_addr") == addr or t.get("to_addr") == addr
        ][:limit]

    def get_token_transfers(self, address: str, limit: int = 100) -> List[dict]:
        addr = self.normalize_address(address)
        return [
            t
            for t in self._data.get("token_transfers", [])
            if t.get("from_addr") == addr or t.get("to_addr") == addr
        ][:limit]

    def get_utxos(self, address: str) -> List[dict]:
        return []

    def get_block(self, block_id) -> dict:
        return {
            "chain": self._chain_id,
            "height": 0,
            "hash": "",
            "timestamp": 0,
            "tx_count": 0,
            "gas_used": 0,
            "gas_limit": 0,
            "miner": "",
        }

    def get_address_info(self, address: str) -> dict:
        addr = self.normalize_address(address)
        txs = self.get_address_transactions(addr, limit=1)
        return {
            "address": addr,
            "chain": self._chain_id,
            "balance_wei": 0,
            f"balance_{self._chain_config.native_symbol.lower()}": 0.0,
            "native_symbol": self._chain_config.native_symbol,
            "tx_count": len(txs),
            "explorer_url": f"{self._chain_config.explorer_url}/address/{addr}",
        }

    def __repr__(self) -> str:
        loaded = len(self._data.get("transactions", []))
        return (
            f"<EVMSampleAdapter chain={self._chain_id!r} "
            f"transactions_loaded={loaded}>"
        )


# ---------------------------------------------------------------------------
# Factory helper
# ---------------------------------------------------------------------------

def get_evm_adapter(
    chain_id: str,
    config: Optional[ChainClusterConfig] = None,
    api_key: Optional[str] = None,
) -> ChainAdapter:
    """Create and return the appropriate adapter for *chain_id*.

    When the global config (or the supplied *config*) has ``use_sample_data``
    set to ``True``, an :class:`EVMSampleAdapter` is returned instead of the
    live :class:`EVMAdapter`.

    Parameters
    ----------
    chain_id:
        Chain identifier (e.g. ``"bsc"``, ``"polygon"``).
    config:
        Optional :class:`ChainClusterConfig`.
    api_key:
        Explicit API key; passed through to :class:`EVMAdapter`.

    Returns
    -------
    ChainAdapter
        Either :class:`EVMAdapter` or :class:`EVMSampleAdapter`.

    Raises
    ------
    ValueError
        If *chain_id* is not in :data:`SUPPORTED_EVM_CHAINS`.
    """
    config = config or load_config()

    if config.use_sample_data:
        return EVMSampleAdapter(chain_id, config=config)

    return EVMAdapter(chain_id, config=config, api_key=api_key)
