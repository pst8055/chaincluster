"""Kaspa blockchain adapter using the Kaspa REST API.

This module provides two concrete adapters:

* **KaspaAdapter** -- live adapter that queries the official Kaspa
  REST API (https://api.kaspa.org).
* **KaspaSampleAdapter** -- offline / demo adapter that reads
  pre-recorded transaction data from local JSON files.

Both implement the :class:`~chaincluster.adapters.base.ChainAdapter` interface.

Kaspa architecture
------------------
Kaspa is a proof-of-work cryptocurrency built on the **PHANTOM/GhostDAG**
consensus protocol.  Unlike traditional blockchains, Kaspa uses a **blockDAG**
(Directed Acyclic Graph) structure where blocks can reference multiple parent
blocks simultaneously.  This enables extremely fast block times (currently
**1 block per second**) while maintaining security.

Key differences from Bitcoin:

- **BlockDAG, not blockchain**: blocks form a DAG, not a linear chain.
- **UTXO model**: like Bitcoin, all CIO and change detection heuristics apply.
- **1-second block time**: extremely fast finality.
- **No smart contracts**: pure payment chain, simplifying analysis.
- **Address format**: ``kaspa:`` prefix followed by a Bech32-like payload.

API endpoint
------------
- Kaspa REST API: https://api.kaspa.org

Rate limits
-----------
Default: 5 rps.  Configurable via ``config.api.kaspa_rps``.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Optional

from chaincluster.adapters.base import ChainAdapter
from chaincluster.adapters.rate_limiter import RateLimitedSession
from chaincluster.config import ChainClusterConfig, load_config

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Address validation
# ---------------------------------------------------------------------------

_KASPA_ADDR_RE = re.compile(
    r"^kaspa:[qpzry9x8gf2tvdw0s3jn54khce6mua7l]{20,80}$", re.IGNORECASE,
)
_KASPA_TESTNET_RE = re.compile(
    r"^kaspatest:[qpzry9x8gf2tvdw0s3jn54khce6mua7l]{20,80}$", re.IGNORECASE,
)
_KASPA_DEVNET_RE = re.compile(
    r"^kaspadev:[qpzry9x8gf2tvdw0s3jn54khce6mua7l]{20,80}$", re.IGNORECASE,
)

_COINBASE_SUBNETWORK = "0100000000000000000000000000000000000000"


def _is_valid_kaspa_address(address: str) -> bool:
    """Format-only check for kaspa:, kaspatest:, kaspadev: addresses."""
    if not address or not isinstance(address, str):
        return False
    addr = address.strip().lower()
    return bool(
        _KASPA_ADDR_RE.match(addr)
        or _KASPA_TESTNET_RE.match(addr)
        or _KASPA_DEVNET_RE.match(addr)
    )


def _normalize_kaspa_address(address: str) -> str:
    return address.strip().lower()


def _is_coinbase_tx(tx_data: dict) -> bool:
    """Check if a Kaspa transaction is a coinbase (mining reward)."""
    sn = tx_data.get("subnetwork_id", tx_data.get("subnetworkId", ""))
    if sn == _COINBASE_SUBNETWORK:
        return True
    return not tx_data.get("inputs", [])


# ---------------------------------------------------------------------------
# KaspaAdapter -- live network adapter
# ---------------------------------------------------------------------------

class KaspaAdapter(ChainAdapter):
    """Live Kaspa adapter backed by the Kaspa REST API.

    The normalisation layer translates Kaspa's JSON format into the
    ChainCluster internal representation, handling both camelCase and
    snake_case field naming conventions.

    Parameters
    ----------
    config : ChainClusterConfig, optional
        Configuration object.
    base_url : str, optional
        Override the default Kaspa API base URL.
    rps : float, optional
        Override the default rate limit.
    """

    @property
    def chain_name(self) -> str:
        return "kaspa"

    @property
    def is_available(self) -> bool:
        try:
            resp = self._session.get("/info/kaspad")
            return resp.status_code == 200
        except Exception:
            return False

    def __init__(
        self,
        config: Optional[ChainClusterConfig] = None,
        base_url: Optional[str] = None,
        rps: Optional[float] = None,
    ) -> None:
        self._config = config or load_config()
        self._base_url = base_url or self._config.api.kaspa_url
        self._rps = rps if rps is not None else self._config.api.kaspa_rps
        self._session = RateLimitedSession(base_url=self._base_url, rps=self._rps)
        logger.info("KaspaAdapter initialised -- base_url=%s  rps=%.2f", self._base_url, self._rps)

    def normalize_address(self, address: str) -> str:
        """Validate and return the canonical form of a Kaspa address."""
        if not isinstance(address, str) or not address.strip():
            raise ValueError("Address must be a non-empty string")
        addr = _normalize_kaspa_address(address)
        if not _is_valid_kaspa_address(addr):
            raise ValueError(f"Invalid Kaspa address: {addr!r}")
        return addr

    def _fetch(self, endpoint: str, params: Optional[dict] = None) -> Any:
        """Perform a rate-limited GET and return decoded JSON."""
        try:
            resp = self._session.get(endpoint, params=params or {})
            if resp.status_code == 200:
                return resp.json()
            if resp.status_code == 404:
                raise RuntimeError(f"Kaspa resource not found: {endpoint}")
            if resp.status_code == 429:
                raise RuntimeError("Kaspa API rate limit exceeded.")
            try:
                error_msg = resp.json().get("error", resp.text[:200])
            except Exception:
                error_msg = resp.text[:200]
            raise RuntimeError(f"Kaspa HTTP {resp.status_code} for {endpoint}: {error_msg}")
        except RuntimeError:
            raise
        except Exception as exc:
            raise RuntimeError(f"Kaspa request failed for {endpoint}: {exc}") from exc

    def get_transaction(self, txid: str) -> dict:
        """Fetch a transaction by ID with full UTXO resolution."""
        txid = txid.strip().lower()
        raw = self._fetch(f"/transactions/{txid}", params={
            "inputs": "true", "outputs": "true", "resolve_previous_outpoints": "light",
        })
        return self._normalize_transaction(raw)

    def get_address_transactions(self, address: str, limit: int = 50) -> list[dict]:
        """Return up to *limit* transactions for *address* using full-transactions endpoint."""
        address = self.normalize_address(address)
        results: list[dict] = []
        offset = 0
        page_size = min(limit, 50)
        while len(results) < limit:
            fetch_limit = min(limit - len(results), page_size)
            try:
                raw_txs = self._fetch(
                    f"/addresses/{address}/full-transactions",
                    params={"limit": str(fetch_limit), "offset": str(offset),
                            "resolve_previous_outpoints": "light"},
                )
            except RuntimeError as exc:
                logger.warning("Kaspa tx fetch for %s offset %d: %s", address, offset, exc)
                break
            if not raw_txs or not isinstance(raw_txs, list):
                break
            for raw_tx in raw_txs:
                if len(results) >= limit:
                    break
                try:
                    results.append(self._normalize_transaction(raw_tx))
                except Exception as exc:
                    logger.warning("Kaspa tx normalize failed: %s", exc)
            if len(raw_txs) < fetch_limit:
                break
            offset += len(raw_txs)
        return results

    def get_utxos(self, address: str) -> list[dict]:
        """Return the UTXO set for *address* (values in sompi)."""
        address = self.normalize_address(address)
        raw_utxos = self._fetch(f"/addresses/{address}/utxos")
        if not isinstance(raw_utxos, list):
            return []
        utxos: list[dict] = []
        for u in raw_utxos:
            op = u.get("outpoint", {})
            ue = u.get("utxoEntry", u.get("entry", {}))
            utxos.append({
                "txid": op.get("transactionId", op.get("transaction_id", "")),
                "vout": op.get("index", 0),
                "value": int(ue.get("amount", 0)),
                "is_coinbase": ue.get("isCoinbase", ue.get("is_coinbase", False)),
                "block_daa_score": ue.get("blockDaaScore", ue.get("block_daa_score", 0)),
                "script_public_key": ue.get("scriptPublicKey", ue.get("script_public_key", {})),
                "confirmed": True,
            })
        return utxos

    def get_address_info(self, address: str) -> dict:
        address = self.normalize_address(address)
        raw = self._fetch(f"/addresses/{address}/balance")
        return {
            "address": address,
            "balance": int(raw.get("balance", 0)) if isinstance(raw, dict) else 0,
        }

    def get_block(self, block_id: str | int) -> dict:
        """Fetch block metadata by hash (DAG-aware: multiple parents)."""
        raw = self._fetch(f"/blocks/{block_id}")
        header = raw.get("header", raw.get("verboseData", raw))
        verbose = raw.get("verboseData", {})
        parent_hashes: list[str] = []
        for pg in header.get("parents", []):
            if isinstance(pg, dict):
                parent_hashes.extend(pg.get("parentHashes", pg.get("parent_hashes", [])))
            elif isinstance(pg, str):
                parent_hashes.append(pg)
        return {
            "hash": verbose.get("hash", header.get("hash", str(block_id))),
            "blue_score": verbose.get("blueScore", verbose.get("blue_score")),
            "timestamp": header.get("timestamp", verbose.get("timestamp")),
            "parent_hashes": parent_hashes,
            "tx_count": len(raw.get("transactions", [])),
            "bits": header.get("bits"), "nonce": header.get("nonce"),
            "daa_score": header.get("daaScore", header.get("daa_score")),
            "merge_set_blues_hashes": verbose.get("mergeSetBluesHashes", []),
            "merge_set_reds_hashes": verbose.get("mergeSetRedsHashes", []),
        }

    def get_transaction_batch(self, txids: list[str]) -> list[dict]:
        results: list[dict] = []
        for txid in txids:
            try:
                results.append(self.get_transaction(txid))
            except Exception as exc:
                logger.warning("Failed to fetch Kaspa tx %s: %s", txid, exc)
        return results

    def get_mempool_txs(self, address: str) -> list[dict]:
        """Kaspa 1-second blocks make the mempool nearly always empty."""
        return []

    def get_network_info(self) -> dict:
        """Fetch Kaspa network information including DAG metrics."""
        raw = self._fetch("/info/kaspad")
        return {
            "virtual_daa_score": raw.get("virtualDaaScore"),
            "network_name": raw.get("networkName", "kaspa-mainnet"),
            "block_count": raw.get("blockCount"),
            "header_count": raw.get("headerCount"),
            "tip_hashes": raw.get("tipHashes", []),
            "mempool_size": raw.get("mempoolSize", 0),
            "server_version": raw.get("serverVersion", ""),
        }

    def get_block_coinbase(self, block_hash: str) -> Optional[dict]:
        """Extract the coinbase transaction from a block."""
        raw = self._fetch(f"/blocks/{block_hash}")
        for raw_tx in raw.get("transactions", []):
            if _is_coinbase_tx(raw_tx):
                return self._normalize_transaction(raw_tx)
        return None

    # ---- internal: normalise transaction ---------------------------------

    @staticmethod
    def _normalize_transaction(raw: dict) -> dict:
        """Convert Kaspa API transaction data into ChainCluster internal format."""
        txid = raw.get("transaction_id", raw.get("transactionId", ""))
        if not txid:
            txid = raw.get("verboseData", {}).get("transactionId", raw.get("hash", ""))

        verbose = raw.get("verboseData", {})
        block_hash = verbose.get("blockHash", verbose.get("block_hash", ""))
        block_hashes = verbose.get("blockHashes", verbose.get("block_hashes",
                                   [block_hash] if block_hash else []))
        block_time = verbose.get("blockTime", verbose.get("block_time"))
        if block_time and isinstance(block_time, (int, float)):
            block_time = int(block_time / 1000) if block_time > 1e12 else int(block_time)

        is_accepted = verbose.get("isAccepted", verbose.get("is_accepted", True))
        mass = raw.get("mass", 0)
        subnetwork_id = raw.get("subnetworkId", raw.get("subnetwork_id", ""))
        is_coinbase = _is_coinbase_tx(raw)

        # -- inputs --------------------------------------------------------
        inputs: list[dict] = []
        input_addresses: set[str] = set()
        total_in = 0
        for inp in raw.get("inputs", []):
            po = inp.get("previousOutpoint", {})
            prev_txid = inp.get("previousOutpointHash",
                        inp.get("previous_outpoint_hash",
                        po.get("transactionId", po.get("transaction_id", ""))))
            prev_vout = inp.get("previousOutpointIndex",
                        inp.get("previous_outpoint_index", po.get("index", 0)))
            address = inp.get("previousOutpointAddress",
                     inp.get("previous_outpoint_address", ""))
            value = int(inp.get("previousOutpointAmount",
                    inp.get("previous_outpoint_amount", 0)))
            inputs.append({
                "address": address, "value": value,
                "prev_txid": prev_txid, "prev_vout": prev_vout,
                "sig_op_count": inp.get("sigOpCount", inp.get("sig_op_count", 0)),
            })
            if address:
                input_addresses.add(address.lower())
            total_in += value

        # -- outputs -------------------------------------------------------
        outputs: list[dict] = []
        output_addresses: set[str] = set()
        total_out = 0
        for idx, out in enumerate(raw.get("outputs", [])):
            vo = out.get("verboseData", {})
            address = vo.get("scriptPublicKeyAddress",
                     vo.get("script_public_key_address",
                     out.get("scriptPublicKeyAddress",
                     out.get("script_public_key_address", ""))))
            value = int(out.get("amount", 0))
            script_type = vo.get("scriptPublicKeyType",
                         vo.get("script_public_key_type",
                         out.get("scriptPublicKeyType",
                         out.get("script_public_key_type", "unknown"))))
            outputs.append({
                "address": address, "value": value, "output_index": idx,
                "script_type": script_type,
                "script_public_key": out.get("scriptPublicKey", out.get("script_public_key", {})),
            })
            if address:
                output_addresses.add(address.lower())
            total_out += value

        fee = max(total_in - total_out, 0) if not is_coinbase and total_in > 0 else 0

        return {
            "txid": txid,
            "block_hashes": block_hashes,
            "block_hash": block_hashes[0] if block_hashes else "",
            "block_time": block_time,
            "blue_score": verbose.get("acceptingBlockBlueScore",
                          verbose.get("accepting_block_blue_score")),
            "accepting_block_hash": verbose.get("acceptingBlockHash",
                                   verbose.get("accepting_block_hash", "")),
            "mass": mass, "fee": fee,
            "inputs": inputs, "outputs": outputs,
            "input_addresses": sorted(input_addresses),
            "output_addresses": sorted(output_addresses),
            "is_coinbase": is_coinbase, "is_accepted": is_accepted,
            "subnetwork_id": subnetwork_id,
            "total_input_value": total_in, "total_output_value": total_out,
        }


# ---------------------------------------------------------------------------
# KaspaSampleAdapter -- offline / demo mode
# ---------------------------------------------------------------------------

class KaspaSampleAdapter(ChainAdapter):
    """Offline adapter serving pre-recorded Kaspa data from local JSON files.

    Expected layout::

        sample_data/kaspa/
            transactions/<txid>.json
            addresses/<address>.json
            blocks/<hash>.json
    """

    @property
    def chain_name(self) -> str:
        return "kaspa"

    @property
    def is_available(self) -> bool:
        return self._base_dir.is_dir()

    def __init__(self, config: Optional[ChainClusterConfig] = None, sample_data_dir: Optional[str] = None) -> None:
        self._config = config or load_config()
        if sample_data_dir is not None:
            self._base_dir = Path(sample_data_dir) / "kaspa"
        else:
            self._base_dir = Path(self._config.sample_data_dir) / "kaspa"
        self._tx_dir = self._base_dir / "transactions"
        self._addr_dir = self._base_dir / "addresses"
        self._block_dir = self._base_dir / "blocks"
        logger.info("KaspaSampleAdapter initialised -- data_dir=%s", self._base_dir)

    def _load_json(self, path: Path) -> Any:
        if not path.exists():
            raise FileNotFoundError(f"Sample data not found: {path}")
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)

    def normalize_address(self, address: str) -> str:
        addr = _normalize_kaspa_address(address)
        if not _is_valid_kaspa_address(addr):
            raise ValueError(f"Invalid Kaspa address: {addr!r}")
        return addr

    def get_transaction(self, txid: str) -> dict:
        txid = txid.strip().lower()
        return KaspaAdapter._normalize_transaction(self._load_json(self._tx_dir / f"{txid}.json"))

    def get_address_transactions(self, address: str, limit: int = 50) -> list[dict]:
        address = self.normalize_address(address)
        data = self._load_json(self._addr_dir / f"{address}.json")
        results: list[dict] = []
        for raw_tx in data.get("transactions", data.get("txs", []))[:limit]:
            if isinstance(raw_tx, str):
                try:
                    results.append(self.get_transaction(raw_tx))
                except FileNotFoundError:
                    logger.warning("Sample tx not found: %s", raw_tx)
            elif isinstance(raw_tx, dict):
                try:
                    results.append(KaspaAdapter._normalize_transaction(raw_tx))
                except Exception as exc:
                    logger.warning("Kaspa sample normalize failed: %s", exc)
        return results

    def get_utxos(self, address: str) -> list[dict]:
        address = self.normalize_address(address)
        data = self._load_json(self._addr_dir / f"{address}.json")
        utxos: list[dict] = []
        for u in data.get("utxos", data.get("utxo", [])):
            op = u.get("outpoint", {})
            ue = u.get("utxoEntry", u.get("entry", u))
            utxos.append({
                "txid": op.get("transactionId", op.get("transaction_id", u.get("txid", ""))),
                "vout": op.get("index", u.get("vout", 0)),
                "value": int(ue.get("amount", u.get("value", 0))),
                "is_coinbase": ue.get("isCoinbase", ue.get("is_coinbase", False)),
                "block_daa_score": ue.get("blockDaaScore", ue.get("block_daa_score", 0)),
                "confirmed": True,
            })
        return utxos

    def get_block(self, block_id: str | int) -> dict:
        raw = self._load_json(self._block_dir / f"{str(block_id).strip().lower()}.json")
        header = raw.get("header", raw)
        verbose = raw.get("verboseData", {})
        parent_hashes: list[str] = []
        for pg in header.get("parents", []):
            if isinstance(pg, dict):
                parent_hashes.extend(pg.get("parentHashes", pg.get("parent_hashes", [])))
            elif isinstance(pg, str):
                parent_hashes.append(pg)
        return {
            "hash": verbose.get("hash", header.get("hash", str(block_id))),
            "blue_score": verbose.get("blueScore"), "timestamp": header.get("timestamp"),
            "parent_hashes": parent_hashes,
            "tx_count": len(raw.get("transactions", [])),
            "bits": header.get("bits"), "nonce": header.get("nonce"),
            "daa_score": header.get("daaScore", header.get("daa_score")),
        }

    def get_address_info(self, address: str) -> dict:
        address = self.normalize_address(address)
        data = self._load_json(self._addr_dir / f"{address}.json")
        info = data.get("info", data.get("balance", data))
        return {"address": address, "balance": int(info.get("balance", 0)) if isinstance(info, dict) else 0}

    def get_transaction_batch(self, txids: list[str]) -> list[dict]:
        results: list[dict] = []
        for txid in txids:
            try:
                results.append(self.get_transaction(txid))
            except FileNotFoundError:
                logger.warning("Sample data missing for Kaspa tx %s", txid)
        return results

    def get_mempool_txs(self, address: str) -> list[dict]:
        return []
