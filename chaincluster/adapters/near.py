"""NEAR Protocol blockchain adapter using the public JSON-RPC endpoint.

Provides NEARAdapter (live) and NEARSampleAdapter (offline).
Both implement the ChainAdapter interface.

API endpoint: https://rpc.mainnet.near.org (JSON-RPC 2.0 POST)
Key methods: tx, EXPERIMENTAL_tx_status, query, block, chunk.
NEAR uses named accounts (alice.near) and implicit accounts (64-hex).
"""

from __future__ import annotations

import json, logging, re, time
from pathlib import Path
from typing import Any, Dict, List, Optional

from chaincluster.adapters.base import ChainAdapter
from chaincluster.adapters.rate_limiter import RateLimitedSession
from chaincluster.config import ChainClusterConfig, load_config

logger = logging.getLogger(__name__)

DEFAULT_RPC_URL = "https://rpc.mainnet.near.org"
DEFAULT_INDEXER_URL = "https://api.kitwallet.app"
DEFAULT_RPS = 5.0

_NEAR_NAMED_RE = re.compile(
    r"^(?:[a-z0-9](?:[a-z0-9_-]*[a-z0-9])?\.)*[a-z0-9](?:[a-z0-9_-]*[a-z0-9])?$"
)
_NEAR_IMPLICIT_RE = re.compile(r"^[0-9a-f]{64}$")
_MAX_ACCT_LEN = 64
_MIN_ACCT_LEN = 2

SYSTEM_ACCOUNT = "system"
NEAR_REGISTRAR = "near"
TG_REGISTRAR = "tg"

KNOWN_CONTRACTS = frozenset({
    "wrap.near", "v2.ref-finance.near", "token.sweat", "usn",
    "aurora", "app.nearlend.near", "meta-pool.near",
    "linear-protocol.near", "priceoracle.near",
    "token.burrow.near", "v2.burrow.finance.near",
})

ACTION_TYPES = frozenset({
    "Transfer", "FunctionCall", "CreateAccount", "AddKey",
    "DeleteKey", "Stake", "DeployContract", "DeleteAccount",
})


def _is_valid_near_account(account_id: str) -> bool:
    """Return True if *account_id* matches a valid NEAR account format."""
    if not account_id or not isinstance(account_id, str):
        return False
    if _NEAR_IMPLICIT_RE.match(account_id):
        return True
    length = len(account_id)
    if length < _MIN_ACCT_LEN or length > _MAX_ACCT_LEN:
        return False
    return bool(_NEAR_NAMED_RE.match(account_id))


def is_implicit_account(account_id: str) -> bool:
    """Return True if the account is an implicit (64-char hex) account."""
    return bool(_NEAR_IMPLICIT_RE.match(account_id))


def is_named_account(account_id: str) -> bool:
    """Return True if the account is a named (human-readable) account."""
    if is_implicit_account(account_id):
        return False
    return _is_valid_near_account(account_id)


def get_parent_account(account_id: str) -> Optional[str]:
    """Extract the parent account from a named sub-account.

    ``bob.alice.near`` -> ``alice.near``, ``alice.near`` -> ``near``.
    Returns None for top-level or implicit accounts.
    """
    if is_implicit_account(account_id):
        return None
    parts = account_id.split(".")
    if len(parts) <= 1:
        return None
    return ".".join(parts[1:])


def get_account_depth(account_id: str) -> int:
    """Return naming hierarchy depth. Implicit accounts return 0."""
    if is_implicit_account(account_id):
        return 0
    return account_id.count(".")


def get_registrar(account_id: str) -> Optional[str]:
    """Return the top-level registrar suffix (e.g. 'near', 'tg')."""
    if is_implicit_account(account_id):
        return None
    parts = account_id.split(".")
    if len(parts) < 2:
        return None
    return parts[-1]


class NEARAdapter(ChainAdapter):
    """Live NEAR Protocol adapter backed by JSON-RPC 2.0 over HTTP POST.

    Parameters
    ----------
    config : ChainClusterConfig, optional
    rpc_url : str, optional
    indexer_url : str, optional
        Kitwallet-compatible indexer for listing account transactions.
    rps : float, optional
    """

    @property
    def chain_name(self) -> str:
        return "near"

    @property
    def is_available(self) -> bool:
        try:
            result = self._rpc_call("status", [])
            return isinstance(result, dict) and "chain_id" in result
        except Exception:
            return False

    def __init__(
        self,
        config: Optional[ChainClusterConfig] = None,
        rpc_url: Optional[str] = None,
        indexer_url: Optional[str] = None,
        rps: Optional[float] = None,
    ) -> None:
        self._config = config or load_config()
        url = rpc_url or getattr(
            getattr(self._config, "api", None), "near_rpc_url", None
        ) or DEFAULT_RPC_URL
        rate = rps or getattr(
            getattr(self._config, "api", None), "near_rps", None
        ) or DEFAULT_RPS
        self._rpc_session = RateLimitedSession(base_url=url, rps=rate)
        self._indexer_url = indexer_url or DEFAULT_INDEXER_URL
        self._indexer_session = RateLimitedSession(
            base_url=self._indexer_url, rps=rate,
        )
        self._rpc_id = 0
        logger.info(
            "NEARAdapter initialised -- rpc=%s  indexer=%s  rps=%.1f",
            url, self._indexer_url, rate,
        )

    def _next_id(self) -> int:
        self._rpc_id += 1
        return self._rpc_id

    def _rpc_call(self, method: str, params: Any) -> Any:
        """Execute a single JSON-RPC 2.0 call and return the result.

        Raises RuntimeError on RPC-level errors.
        """
        payload = {
            "jsonrpc": "2.0", "id": self._next_id(),
            "method": method, "params": params,
        }
        resp = self._rpc_session.post("", json=payload)
        if resp.status_code == 429:
            logger.warning("NEAR RPC rate limit hit (429), backing off...")
            time.sleep(2)
            return self._rpc_call(method, params)
        if resp.status_code != 200:
            raise RuntimeError(
                f"NEAR RPC returned HTTP {resp.status_code} for {method}"
            )
        data = resp.json()
        if "error" in data and data["error"]:
            err = data["error"]
            if isinstance(err, dict):
                code = err.get("code", "?")
                msg = err.get("message", str(err))
                cause = err.get("data", "")
                raise RuntimeError(f"NEAR RPC error {code}: {msg} -- {cause}")
            raise RuntimeError(f"NEAR RPC error: {err}")
        return data.get("result")

    def normalize_address(self, address: str) -> str:
        """Validate and return canonical NEAR account ID (lowercased)."""
        if not isinstance(address, str) or not address.strip():
            raise ValueError("Address must be a non-empty string")
        addr = address.strip().lower()
        if not _is_valid_near_account(addr):
            raise ValueError(
                f"Invalid NEAR account ID: {addr!r} "
                "(expected named account or 64-char hex implicit account)"
            )
        return addr

    def get_transaction(self, txid: str, sender_id: str = "") -> dict:
        """Fetch a transaction by hash.

        NEAR's tx RPC requires sender_id.  If omitted we fall back to
        EXPERIMENTAL_tx_status.
        """
        txid = txid.strip()
        if sender_id:
            raw = self._rpc_call("tx", [txid, sender_id])
        else:
            try:
                raw = self._rpc_call("EXPERIMENTAL_tx_status", [txid, "system"])
            except RuntimeError:
                raw = self._rpc_call("tx", [txid, "system"])
        if not raw:
            return {}
        return self._normalize_tx(raw)

    def get_address_transactions(
        self, address: str, limit: int = 50
    ) -> list[dict]:
        """Return up to *limit* recent transactions for *address*.

        Uses indexer API first, falls back to block scanning.
        """
        address = self.normalize_address(address)
        tx_hashes = self._get_tx_hashes_from_indexer(address, limit)
        if not tx_hashes:
            logger.debug("Indexer empty for %s, trying block scan", address)
            tx_hashes = self._get_tx_hashes_from_blocks(address, limit)
        if not tx_hashes:
            return []
        results: list[dict] = []
        for tx_hash, sender_hint in tx_hashes[:limit]:
            try:
                tx = self.get_transaction(tx_hash, sender_id=sender_hint)
                if tx:
                    results.append(tx)
            except Exception as exc:
                logger.debug("Failed to fetch tx %s: %s", tx_hash, exc)
        return results

    def _get_tx_hashes_from_indexer(self, address: str, limit: int) -> List[tuple]:
        """Query Kitwallet-compatible indexer for tx hashes."""
        try:
            resp = self._indexer_session.get(
                f"/account/{address}/activity",
                params={"limit": min(limit, 100)},
            )
            if resp.status_code != 200:
                return []
            data = resp.json()
            results: List[tuple] = []
            if isinstance(data, list):
                for e in data:
                    h = e.get("hash", e.get("transaction_hash", ""))
                    s = e.get("signer_id", e.get("signer_account_id", address))
                    if h:
                        results.append((h, s))
            elif isinstance(data, dict):
                for e in data.get("activities", data.get("transactions", [])):
                    h = e.get("hash", e.get("transaction_hash", ""))
                    s = e.get("signer_id", address)
                    if h:
                        results.append((h, s))
            return results
        except Exception as exc:
            logger.debug("Indexer query failed for %s: %s", address, exc)
            return []

    def _get_tx_hashes_from_blocks(self, address: str, limit: int) -> List[tuple]:
        """Fallback: scan recent blocks for txs involving address."""
        results: List[tuple] = []
        try:
            status = self._rpc_call("status", [])
            if not status:
                return []
            latest = status.get("sync_info", {}).get("latest_block_height", 0)
            if not latest:
                return []
            for offset in range(min(20, limit)):
                height = latest - offset
                if height < 1:
                    break
                try:
                    block = self._rpc_call("block", {"block_id": height})
                    if not block:
                        continue
                    for ch in block.get("chunks", []):
                        ch_hash = ch.get("chunk_hash", "")
                        if not ch_hash:
                            continue
                        try:
                            chunk = self._rpc_call("chunk", {"chunk_id": ch_hash})
                            if not chunk:
                                continue
                            for tx in chunk.get("transactions", []):
                                sig = tx.get("signer_id", "")
                                rcv = tx.get("receiver_id", "")
                                h = tx.get("hash", "")
                                if address in (sig, rcv) and h:
                                    results.append((h, sig))
                                if len(results) >= limit:
                                    return results
                        except Exception:
                            continue
                except Exception:
                    continue
        except Exception as exc:
            logger.debug("Block scan failed for %s: %s", address, exc)
        return results

    def get_utxos(self, address: str) -> list[dict]:
        """NEAR uses an account model, not UTXOs."""
        return []

    def get_block(self, block_id) -> dict:
        """Fetch block metadata by height or hash."""
        if isinstance(block_id, int) or (isinstance(block_id, str) and block_id.isdigit()):
            params = {"block_id": int(block_id)}
        else:
            params = {"block_id": str(block_id)}
        raw = self._rpc_call("block", params)
        if not raw:
            return {}
        header = raw.get("header", {})
        return {
            "block_height": header.get("height"),
            "block_hash": header.get("hash", ""),
            "block_time": header.get("timestamp"),
            "block_time_human": self._nano_to_iso(header.get("timestamp", 0)),
            "prev_hash": header.get("prev_hash", ""),
            "chunk_count": len(raw.get("chunks", [])),
            "author": raw.get("author", ""),
            "gas_price": header.get("gas_price", "0"),
            "total_supply": header.get("total_supply", ""),
        }

    def get_address_info(self, address: str) -> dict:
        """Return account info using view_account RPC query."""
        address = self.normalize_address(address)
        try:
            raw = self._rpc_call("query", {
                "request_type": "view_account",
                "finality": "final",
                "account_id": address,
            })
        except RuntimeError as exc:
            if "does not exist" in str(exc).lower():
                return {
                    "address": address, "balance_yocto": 0,
                    "balance_near": 0.0, "storage_usage": 0,
                    "code_hash": "", "locked": "0", "locked_near": 0.0,
                    "is_contract": False, "account_type": "nonexistent",
                }
            raise
        if not raw:
            return {
                "address": address, "balance_yocto": 0,
                "balance_near": 0.0, "storage_usage": 0,
                "code_hash": "", "locked": "0", "locked_near": 0.0,
                "is_contract": False, "account_type": "unknown",
            }
        balance_yocto = int(raw.get("amount", "0"))
        locked_yocto = int(raw.get("locked", "0"))
        code_hash = raw.get("code_hash", "")
        storage = raw.get("storage_usage", 0)
        is_contract = code_hash != "" and code_hash != "11111111111111111111111111111111"
        if is_implicit_account(address):
            acct_type = "implicit"
        elif is_contract:
            acct_type = "contract"
        else:
            acct_type = "named"
        return {
            "address": address, "balance_yocto": balance_yocto,
            "balance_near": balance_yocto / 1e24, "storage_usage": storage,
            "code_hash": code_hash, "locked": str(locked_yocto),
            "locked_near": locked_yocto / 1e24, "is_contract": is_contract,
            "account_type": acct_type,
        }

    def get_access_keys(self, address: str) -> list[dict]:
        """Return access keys. Shared full-access keys = same entity."""
        address = self.normalize_address(address)
        try:
            raw = self._rpc_call("query", {
                "request_type": "view_access_key_list",
                "finality": "final", "account_id": address,
            })
        except RuntimeError:
            return []
        if not raw:
            return []
        result: list[dict] = []
        for ki in raw.get("keys", []):
            pk = ki.get("public_key", "")
            ak = ki.get("access_key", {})
            perm = ak.get("permission", "")
            allowance = receiver_id = None
            if isinstance(perm, dict) and "FunctionCall" in perm:
                fc = perm["FunctionCall"]
                allowance = fc.get("allowance")
                receiver_id = fc.get("receiver_id")
            result.append({
                "public_key": pk, "nonce": ak.get("nonce", 0),
                "permission": perm, "is_full_access": perm == "FullAccess",
                "allowance": allowance, "receiver_id": receiver_id,
            })
        return result

    def get_transaction_batch(self, txids: list[str]) -> list[dict]:
        results: list[dict] = []
        for txid in txids:
            try:
                tx = self.get_transaction(txid.strip())
                if tx:
                    results.append(tx)
            except Exception as exc:
                logger.warning("Failed to fetch tx %s: %s", txid, exc)
        return results


    @staticmethod
    def _normalize_tx(raw: dict) -> dict:
        """Convert raw NEAR RPC tx response into ChainCluster format.

        Parses actions (Transfer, FunctionCall, CreateAccount, AddKey,
        DeleteKey, Stake, DeployContract, DeleteAccount) and aggregates
        gas/deposit from transaction and receipt outcomes.
        """
        tx_data = raw.get("transaction", {})
        tx_outcome = raw.get("transaction_outcome", {})
        outcome = tx_outcome.get("outcome", {})
        status = raw.get("status", {})
        signer_id = tx_data.get("signer_id", "")
        receiver_id = tx_data.get("receiver_id", "")
        tx_hash = tx_data.get("hash", "")

        actions_raw = tx_data.get("actions", [])
        actions: List[Dict[str, Any]] = []
        total_deposit = 0
        for action in actions_raw:
            if isinstance(action, str):
                actions.append({"type": action, "deposit": 0})
            elif isinstance(action, dict):
                for atype, adata in action.items():
                    parsed: Dict[str, Any] = {"type": atype}
                    if isinstance(adata, dict):
                        dep = int(adata.get("deposit", "0"))
                        parsed["deposit"] = dep
                        total_deposit += dep
                        if atype == "FunctionCall":
                            parsed["method_name"] = adata.get("method_name", "")
                            parsed["args"] = adata.get("args", "")
                            parsed["gas"] = adata.get("gas", 0)
                        elif atype == "Transfer":
                            parsed["amount"] = dep
                        elif atype == "Stake":
                            parsed["stake"] = int(adata.get("stake", "0"))
                            parsed["public_key"] = adata.get("public_key", "")
                        elif atype == "AddKey":
                            parsed["public_key"] = adata.get("public_key", "")
                            parsed["access_key"] = adata.get("access_key", {})
                        elif atype == "DeleteKey":
                            parsed["public_key"] = adata.get("public_key", "")
                        elif atype == "DeployContract":
                            code = adata.get("code", "")
                            parsed["code_length"] = len(code) if code else 0
                        elif atype == "DeleteAccount":
                            parsed["beneficiary_id"] = adata.get("beneficiary_id", "")
                    else:
                        parsed["deposit"] = 0
                    actions.append(parsed)

        if isinstance(status, dict):
            is_success = "SuccessValue" in status or "SuccessReceiptId" in status
            failure_reason = ""
            if "Failure" in status:
                is_success = False
                failure_reason = str(status["Failure"])
        else:
            is_success = True
            failure_reason = ""

        gas_burnt = outcome.get("gas_burnt", 0)
        tokens_burnt = outcome.get("tokens_burnt", "0")
        receipts_outcome = raw.get("receipts_outcome", [])
        total_gas = gas_burnt
        all_logs: List[str] = list(outcome.get("logs", []))
        receipt_ids: List[str] = []
        for ro in receipts_outcome:
            rout = ro.get("outcome", {})
            total_gas += rout.get("gas_burnt", 0)
            all_logs.extend(rout.get("logs", []))
            receipt_ids.append(ro.get("id", ""))

        inputs: List[Dict[str, Any]] = []
        outputs: List[Dict[str, Any]] = []
        if total_deposit > 0:
            inputs.append({"address": signer_id, "value": total_deposit, "signer": True})
            outputs.append({"address": receiver_id, "value": total_deposit})

        return {
            "txid": tx_hash,
            "block_hash": tx_outcome.get("block_hash", ""),
            "block_height": None,
            "signer_id": signer_id,
            "receiver_id": receiver_id,
            "public_key": tx_data.get("public_key", ""),
            "nonce": tx_data.get("nonce", 0),
            "actions": actions,
            "total_deposit": total_deposit,
            "total_deposit_near": total_deposit / 1e24,
            "gas_burnt": total_gas,
            "tokens_burnt": tokens_burnt,
            "status": "success" if is_success else "failure",
            "failure_reason": failure_reason,
            "logs": all_logs,
            "receipt_ids": receipt_ids,
            "inputs": inputs,
            "outputs": outputs,
            "fee": total_gas,
        }

    @staticmethod
    def _nano_to_iso(nanoseconds: int) -> str:
        """Convert NEAR nanosecond timestamp to ISO 8601 string."""
        if not nanoseconds:
            return ""
        try:
            import datetime
            seconds = nanoseconds / 1_000_000_000
            dt = datetime.datetime.fromtimestamp(seconds, tz=datetime.timezone.utc)
            return dt.isoformat()
        except (ValueError, OSError, OverflowError):
            return ""


class NEARSampleAdapter(ChainAdapter):
    """Offline adapter serving pre-recorded NEAR data from local JSON files.

    Expected layout: sample_data/near/{transactions,addresses,blocks}/*.json
    """

    @property
    def chain_name(self) -> str:
        return "near"

    @property
    def is_available(self) -> bool:
        return self._base_dir.is_dir()

    def __init__(self, config: Optional[ChainClusterConfig] = None,
                 sample_data_dir: Optional[str] = None) -> None:
        self._config = config or load_config()
        if sample_data_dir is not None:
            self._base_dir = Path(sample_data_dir) / "near"
        else:
            self._base_dir = Path(self._config.sample_data_dir) / "near"
        self._tx_dir = self._base_dir / "transactions"
        self._addr_dir = self._base_dir / "addresses"
        self._block_dir = self._base_dir / "blocks"
        logger.info("NEARSampleAdapter initialised -- data_dir=%s", self._base_dir)

    def _load_json(self, path: Path) -> Any:
        if not path.exists():
            raise FileNotFoundError(f"Sample data not found: {path}")
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)

    def normalize_address(self, address: str) -> str:
        addr = address.strip().lower()
        if not _is_valid_near_account(addr):
            raise ValueError(f"Invalid NEAR account ID: {addr!r}")
        return addr

    def get_transaction(self, txid: str) -> dict:
        return self._load_json(self._tx_dir / f"{txid.strip()}.json")

    def get_address_transactions(self, address: str, limit: int = 50) -> list[dict]:
        address = self.normalize_address(address)
        safe = address.replace(".", "_")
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
        safe = address.replace(".", "_")
        for name in (safe, address):
            try:
                data = self._load_json(self._addr_dir / f"{name}.json")
                break
            except FileNotFoundError:
                continue
        else:
            return {"address": address, "balance_yocto": 0, "balance_near": 0.0,
                    "storage_usage": 0, "code_hash": "", "locked": "0",
                    "locked_near": 0.0, "is_contract": False, "account_type": "unknown"}
        info = data.get("info", data.get("account_info", {}))
        bal = int(info.get("amount", info.get("balance_yocto", 0)))
        return {"address": address, "balance_yocto": bal, "balance_near": bal / 1e24,
                "storage_usage": info.get("storage_usage", 0),
                "code_hash": info.get("code_hash", ""),
                "locked": info.get("locked", "0"),
                "locked_near": int(info.get("locked", "0")) / 1e24,
                "is_contract": info.get("is_contract", False),
                "account_type": info.get("account_type", "unknown")}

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
