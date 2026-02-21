"""Litecoin blockchain adapter using litecoinspace.org Esplora-compatible API.

This module provides two concrete adapters:

* **LitecoinAdapter** -- live adapter that queries the litecoinspace.org
  Esplora-compatible API.  The API surface is identical to Blockstream's
  Esplora for Bitcoin, so the same normalisation logic applies.
* **LitecoinSampleAdapter** -- offline / demo adapter that reads pre-recorded
  transaction data from local JSON files so the clustering engine can be
  exercised without network access.

Both implement the :class:`~chaincluster.adapters.base.ChainAdapter` interface.

Litecoin is a Bitcoin fork that uses the UTXO model, so all existing Bitcoin
heuristics (common-input-ownership, change detection, etc.) apply directly.

API endpoint
------------
- litecoinspace.org Esplora: https://litecoinspace.org/api

Rate limits
-----------
litecoinspace.org does not publish formal limits; empirically it tolerates
approximately 10 requests per second.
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
# Address validation helpers
# ---------------------------------------------------------------------------

# Legacy P2PKH addresses start with "L" (occasionally "K" or others, but L is
# the standard mainnet prefix for Litecoin).
_P2PKH_RE = re.compile(r"^[LK][a-km-zA-HJ-NP-Z1-9]{25,34}$")

# P2SH addresses start with "M" (or "3" on older software, but M is the
# modern Litecoin mainnet prefix per LIP-0017).
_P2SH_RE = re.compile(r"^[M3][a-km-zA-HJ-NP-Z1-9]{25,34}$")

# Native SegWit (Bech32) addresses start with "ltc1".
_BECH32_RE = re.compile(r"^ltc1[qpzry9x8gf2tvdw0s3jn54khce6mua7l]{11,71}$", re.IGNORECASE)


def _is_valid_ltc_address(address: str) -> bool:
    """Return True if *address* looks like a plausible mainnet LTC address.

    This is a *format-only* check (prefix + length + charset).  It does NOT
    verify the checksum because that would require pulling in bech32 / base58
    libraries.
    """
    if _P2PKH_RE.match(address):
        return True
    if _P2SH_RE.match(address):
        return True
    if _BECH32_RE.match(address):
        return True
    return False


# ---------------------------------------------------------------------------
# LitecoinAdapter -- live network adapter
# ---------------------------------------------------------------------------

class LitecoinAdapter(ChainAdapter):
    """Live Litecoin adapter backed by litecoinspace.org Esplora API.

    The litecoinspace.org API mirrors the Blockstream Esplora endpoint schema
    exactly, which means the same normalisation logic used for Bitcoin applies
    here without modification.

    Parameters
    ----------
    config:
        Optional :class:`ChainClusterConfig`.  When *None*, the default
        configuration is loaded via :func:`load_config`.
    base_url:
        Override the default API base URL.  Useful for pointing to a
        self-hosted Esplora instance.
    rps:
        Override the default rate limit (requests per second).
    """

    # ---- ChainAdapter identity -------------------------------------------

    @property
    def chain_name(self) -> str:  # noqa: D401
        return "litecoin"

    @property
    def is_available(self) -> bool:
        """Check reachability by hitting the lightweight ``/blocks/tip/height`` endpoint."""
        try:
            resp = self._session.get("/blocks/tip/height")
            return resp.status_code == 200
        except Exception:
            return False

    # ---- construction ----------------------------------------------------

    def __init__(
        self,
        config: Optional[ChainClusterConfig] = None,
        base_url: str = "https://litecoinspace.org/api",
        rps: float = 10.0,
    ) -> None:
        self._config = config or load_config()

        self._session = RateLimitedSession(
            base_url=base_url,
            rps=rps,
        )

        logger.info(
            "LitecoinAdapter initialised -- base_url=%s  rps=%.1f",
            base_url,
            rps,
        )

    # ---- address helpers -------------------------------------------------

    def normalize_address(self, address: str) -> str:
        """Validate and return the canonical form of a Litecoin address.

        Bech32 (ltc1...) addresses are lowercased.  Base58 addresses are
        returned as-is since they are case-sensitive.

        Raises
        ------
        ValueError
            If the address does not match any recognised mainnet format.
        """
        if not isinstance(address, str) or not address.strip():
            raise ValueError("Address must be a non-empty string")

        addr = address.strip()

        # Bech32 -- canonical form is lowercase
        if addr.lower().startswith("ltc1"):
            addr = addr.lower()

        if not _is_valid_ltc_address(addr):
            raise ValueError(
                f"Invalid Litecoin address: {addr!r} "
                "(expected prefix L, M, 3, or ltc1 with valid length and charset)"
            )
        return addr

    # ---- single transaction ----------------------------------------------

    def get_transaction(self, txid: str) -> dict:
        """Fetch a transaction by its hex txid and return a normalised dict.

        Returns
        -------
        dict
            Normalised transaction with keys: ``txid``, ``block_height``,
            ``block_time``, ``fee``, ``inputs``, ``outputs``, ``size``,
            ``weight``, ``is_coinbase``.
        """
        txid = txid.strip().lower()
        raw = self._fetch(f"/tx/{txid}")
        return self._normalize_tx(raw)

    # ---- address transactions (paginated) --------------------------------

    def get_address_transactions(self, address: str, limit: int = 50) -> list[dict]:
        """Return up to *limit* transactions for *address*, paginated.

        The Esplora ``/address/{addr}/txs`` endpoint returns at most 25
        transactions per page.  Pagination is achieved by passing the txid
        of the last transaction in the previous page via
        ``/address/{addr}/txs/chain/{last_seen_txid}``.
        """
        address = self.normalize_address(address)
        result: list[dict] = []
        last_seen_txid: Optional[str] = None
        page_size = 25  # Esplora default

        while len(result) < limit:
            if last_seen_txid is None:
                endpoint = f"/address/{address}/txs"
            else:
                endpoint = f"/address/{address}/txs/chain/{last_seen_txid}"

            page: list[dict] = self._fetch(endpoint)

            if not page:
                break

            for raw_tx in page:
                if len(result) >= limit:
                    break
                result.append(self._normalize_tx(raw_tx))

            # If we got fewer than a full page we have reached the end.
            if len(page) < page_size:
                break

            last_seen_txid = page[-1]["txid"]

        return result

    # ---- UTXOs -----------------------------------------------------------

    def get_utxos(self, address: str) -> list[dict]:
        """Return the unspent transaction output set for *address*.

        Returns
        -------
        list[dict]
            Each element has keys: ``txid``, ``vout``, ``value`` (litoshis),
            ``block_height``, ``confirmed``.
        """
        address = self.normalize_address(address)
        raw_utxos: list[dict] = self._fetch(f"/address/{address}/utxo")
        utxos = []
        for u in raw_utxos:
            utxos.append({
                "txid": u.get("txid", ""),
                "vout": u.get("vout", 0),
                "value": u.get("value", 0),
                "block_height": u.get("status", {}).get("block_height"),
                "confirmed": u.get("status", {}).get("confirmed", False),
            })
        return utxos

    # ---- block info ------------------------------------------------------

    def get_block(self, block_id: str | int) -> dict:
        """Fetch block metadata by hash or height.

        If *block_id* is an integer it is treated as a block height; the
        block hash is resolved first via ``/block-height/{height}``.

        Returns
        -------
        dict
            Keys: ``hash``, ``height``, ``timestamp``, ``tx_count``,
            ``size``, ``weight``, ``previous_block_hash``, ``merkle_root``.
        """
        if isinstance(block_id, int) or (isinstance(block_id, str) and block_id.isdigit()):
            # Resolve height -> hash
            resp = self._session.get(f"/block-height/{block_id}")
            resp.raise_for_status()
            block_hash = resp.text.strip()
        else:
            block_hash = str(block_id).strip().lower()

        raw = self._fetch(f"/block/{block_hash}")

        return {
            "hash": raw.get("id", block_hash),
            "height": raw.get("height"),
            "timestamp": raw.get("timestamp"),
            "tx_count": raw.get("tx_count"),
            "size": raw.get("size"),
            "weight": raw.get("weight"),
            "previous_block_hash": raw.get("previousblockhash"),
            "merkle_root": raw.get("merkle_root"),
        }

    # ---- batch fetch -----------------------------------------------------

    def get_transaction_batch(self, txids: list[str]) -> list[dict]:
        """Fetch multiple transactions sequentially with rate limiting.

        Failed fetches are logged and skipped rather than raising.
        """
        results: list[dict] = []
        for txid in txids:
            try:
                results.append(self.get_transaction(txid))
            except Exception as exc:
                logger.warning("Failed to fetch LTC tx %s: %s", txid, exc)
        return results

    # ---- address info summary --------------------------------------------

    def get_address_info(self, address: str) -> dict:
        """Return aggregate statistics for *address*.

        Returns
        -------
        dict
            Keys: ``address``, ``tx_count``, ``funded_sum`` (total litoshis
            received), ``spent_sum`` (total litoshis sent), ``balance``
            (funded_sum - spent_sum).
        """
        address = self.normalize_address(address)
        raw = self._fetch(f"/address/{address}")

        chain_stats = raw.get("chain_stats", {})
        mempool_stats = raw.get("mempool_stats", {})

        funded = chain_stats.get("funded_txo_sum", 0) + mempool_stats.get("funded_txo_sum", 0)
        spent = chain_stats.get("spent_txo_sum", 0) + mempool_stats.get("spent_txo_sum", 0)
        tx_count = chain_stats.get("tx_count", 0) + mempool_stats.get("tx_count", 0)

        return {
            "address": address,
            "tx_count": tx_count,
            "funded_sum": funded,
            "spent_sum": spent,
            "balance": funded - spent,
        }

    # ---- mempool (unconfirmed) -------------------------------------------

    def get_mempool_txs(self, address: str) -> list[dict]:
        """Return unconfirmed (mempool) transactions involving *address*."""
        address = self.normalize_address(address)
        raw_txs: list[dict] = self._fetch(f"/address/{address}/txs/mempool")
        return [self._normalize_tx(tx) for tx in raw_txs]

    # ---- internal: fetch -------------------------------------------------

    def _fetch(self, endpoint: str) -> Any:
        """Perform a rate-limited GET and return decoded JSON.

        Parameters
        ----------
        endpoint:
            The API path (e.g. ``/tx/{txid}``).

        Returns
        -------
        Any
            Decoded JSON response (dict or list depending on the endpoint).

        Raises
        ------
        RuntimeError
            When the API returns a non-200 response.
        """
        try:
            resp = self._session.get(endpoint)
            if resp.status_code == 200:
                return resp.json()
            raise RuntimeError(
                f"litecoinspace.org returned HTTP {resp.status_code} for {endpoint}"
            )
        except RuntimeError:
            raise
        except Exception as exc:
            raise RuntimeError(
                f"litecoinspace.org request failed for {endpoint}: {exc}"
            ) from exc

    # ---- internal: normalise raw tx --------------------------------------

    @staticmethod
    def _normalize_tx(raw_tx: dict) -> dict:
        """Convert an Esplora-format transaction dict to the ChainCluster
        internal representation.

        The litecoinspace.org API returns the same Esplora JSON schema used
        by Blockstream for Bitcoin, so the normalisation logic is identical.

        Esplora JSON shape (abbreviated)::

            {
                "txid": "abc...",
                "vin": [
                    {
                        "txid": "prev...",
                        "vout": 0,
                        "prevout": {"scriptpubkey_address": "L...", "value": 50000},
                        "is_coinbase": false
                    }
                ],
                "vout": [
                    {
                        "scriptpubkey_address": "M...",
                        "scriptpubkey_type": "p2sh",
                        "value": 40000
                    }
                ],
                "size": 225,
                "weight": 900,
                "fee": 1000,
                "status": {
                    "confirmed": true,
                    "block_height": 2600000,
                    "block_time": 1700000000
                }
            }
        """
        status = raw_tx.get("status", {})
        confirmed = status.get("confirmed", False)

        # -- inputs --------------------------------------------------------
        inputs: list[dict] = []
        is_coinbase = False
        for vin in raw_tx.get("vin", []):
            if vin.get("is_coinbase", False):
                is_coinbase = True
                inputs.append({
                    "address": None,
                    "value": 0,
                    "prev_txid": None,
                    "prev_vout": None,
                })
                continue

            prevout = vin.get("prevout") or {}
            inputs.append({
                "address": prevout.get("scriptpubkey_address"),
                "value": prevout.get("value", 0),
                "prev_txid": vin.get("txid"),
                "prev_vout": vin.get("vout"),
            })

        # -- outputs -------------------------------------------------------
        outputs: list[dict] = []
        for vout in raw_tx.get("vout", []):
            outputs.append({
                "address": vout.get("scriptpubkey_address"),
                "value": vout.get("value", 0),
                "script_type": vout.get("scriptpubkey_type", "unknown"),
                "spent": bool(vout.get("spent", False)),
            })

        return {
            "txid": raw_tx.get("txid", ""),
            "block_height": status.get("block_height") if confirmed else None,
            "block_time": status.get("block_time") if confirmed else None,
            "fee": raw_tx.get("fee", 0),
            "inputs": inputs,
            "outputs": outputs,
            "size": raw_tx.get("size", 0),
            "weight": raw_tx.get("weight", 0),
            "is_coinbase": is_coinbase,
        }


# ---------------------------------------------------------------------------
# LitecoinSampleAdapter -- offline / demo mode
# ---------------------------------------------------------------------------

class LitecoinSampleAdapter(ChainAdapter):
    """Offline adapter that serves pre-recorded Litecoin data from local JSON
    files.

    This is useful for demos, tests, and development without hitting live
    APIs.  The expected directory layout under *sample_data_dir* is::

        sample_data/
            litecoin/
                transactions/
                    <txid>.json        -- individual transaction files
                addresses/
                    <address>.json     -- address info + transaction list
                blocks/
                    <hash_or_height>.json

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
        return "litecoin"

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
            self._base_dir = Path(sample_data_dir) / "litecoin"
        else:
            self._base_dir = Path(self._config.sample_data_dir) / "litecoin"

        self._tx_dir = self._base_dir / "transactions"
        self._addr_dir = self._base_dir / "addresses"
        self._block_dir = self._base_dir / "blocks"

        logger.info("LitecoinSampleAdapter initialised -- data_dir=%s", self._base_dir)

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
        if addr.lower().startswith("ltc1"):
            addr = addr.lower()
        if not _is_valid_ltc_address(addr):
            raise ValueError(f"Invalid Litecoin address: {addr!r}")
        return addr

    # ---- transaction -----------------------------------------------------

    def get_transaction(self, txid: str) -> dict:
        txid = txid.strip().lower()
        path = self._tx_dir / f"{txid}.json"
        raw = self._load_json(path)
        return LitecoinAdapter._normalize_tx(raw)

    # ---- address transactions --------------------------------------------

    def get_address_transactions(self, address: str, limit: int = 50) -> list[dict]:
        address = self.normalize_address(address)
        path = self._addr_dir / f"{address}.json"
        data = self._load_json(path)

        raw_txs = data.get("transactions", data.get("txs", []))
        result: list[dict] = []
        for raw_tx in raw_txs[:limit]:
            result.append(LitecoinAdapter._normalize_tx(raw_tx))
        return result

    # ---- UTXOs -----------------------------------------------------------

    def get_utxos(self, address: str) -> list[dict]:
        address = self.normalize_address(address)
        path = self._addr_dir / f"{address}.json"
        data = self._load_json(path)

        utxos = []
        for u in data.get("utxos", []):
            utxos.append({
                "txid": u.get("txid", ""),
                "vout": u.get("vout", 0),
                "value": u.get("value", 0),
                "block_height": u.get("block_height") or u.get("status", {}).get("block_height"),
                "confirmed": u.get("confirmed", u.get("status", {}).get("confirmed", False)),
            })
        return utxos

    # ---- block -----------------------------------------------------------

    def get_block(self, block_id: str | int) -> dict:
        block_id_str = str(block_id).strip().lower()
        path = self._block_dir / f"{block_id_str}.json"
        raw = self._load_json(path)
        return {
            "hash": raw.get("id", raw.get("hash", block_id_str)),
            "height": raw.get("height"),
            "timestamp": raw.get("timestamp"),
            "tx_count": raw.get("tx_count"),
            "size": raw.get("size"),
            "weight": raw.get("weight"),
            "previous_block_hash": raw.get("previousblockhash"),
            "merkle_root": raw.get("merkle_root"),
        }

    # ---- batch -----------------------------------------------------------

    def get_transaction_batch(self, txids: list[str]) -> list[dict]:
        results: list[dict] = []
        for txid in txids:
            try:
                results.append(self.get_transaction(txid))
            except FileNotFoundError:
                logger.warning("Sample data missing for LTC tx %s", txid)
        return results

    # ---- address info ----------------------------------------------------

    def get_address_info(self, address: str) -> dict:
        address = self.normalize_address(address)
        path = self._addr_dir / f"{address}.json"
        data = self._load_json(path)

        info = data.get("info", {})
        chain_stats = info.get("chain_stats", data.get("chain_stats", {}))
        mempool_stats = info.get("mempool_stats", data.get("mempool_stats", {}))

        funded = chain_stats.get("funded_txo_sum", 0) + mempool_stats.get("funded_txo_sum", 0)
        spent = chain_stats.get("spent_txo_sum", 0) + mempool_stats.get("spent_txo_sum", 0)
        tx_count = chain_stats.get("tx_count", 0) + mempool_stats.get("tx_count", 0)

        return {
            "address": address,
            "tx_count": tx_count,
            "funded_sum": funded,
            "spent_sum": spent,
            "balance": funded - spent,
        }

    # ---- mempool ---------------------------------------------------------

    def get_mempool_txs(self, address: str) -> list[dict]:
        address = self.normalize_address(address)
        path = self._addr_dir / f"{address}.json"
        try:
            data = self._load_json(path)
        except FileNotFoundError:
            return []

        mempool_txs = data.get("mempool_txs", [])
        return [LitecoinAdapter._normalize_tx(tx) for tx in mempool_txs]
