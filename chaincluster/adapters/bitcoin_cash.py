"""Bitcoin Cash blockchain adapter using Blockchair API.

This module provides two concrete adapters:

* **BitcoinCashAdapter** -- live adapter that queries the Blockchair
  ``/bitcoin-cash`` API endpoints.  Blockchair uses a different JSON schema
  from Esplora, so the normalisation layer translates Blockchair's "dashboard"
  format into the ChainCluster internal representation.
* **BitcoinCashSampleAdapter** -- offline / demo adapter that reads
  pre-recorded transaction data from local JSON files.

Both implement the :class:`~chaincluster.adapters.base.ChainAdapter` interface.

Bitcoin Cash is a Bitcoin fork that uses the UTXO model, so all existing
Bitcoin heuristics (common-input-ownership, change detection, etc.) apply
directly.

API endpoint
------------
- Blockchair: https://api.blockchair.com/bitcoin-cash

Rate limits
-----------
Blockchair's free tier allows 30 requests per minute (~0.5 rps).  Passing an
API key (available via paid plans) raises the limit.

Blockchair dashboard format (abbreviated)
-----------------------------------------
``GET /dashboards/transaction/{hash}``::

    {
        "data": {
            "<txid>": {
                "transaction": {
                    "hash": "abc...",
                    "block_id": 800000,
                    "time": "2024-01-01 00:00:00",
                    "size": 225,
                    "weight": 900,
                    "fee": 1000,
                    "is_coinbase": false,
                    ...
                },
                "inputs": [
                    {
                        "recipient": "bitcoincash:qp...",
                        "value": 50000,
                        "spending_transaction_hash": "abc...",
                        "spending_index": 0,
                        "transaction_hash": "prev...",
                        "index": 0,
                        ...
                    }
                ],
                "outputs": [
                    {
                        "recipient": "bitcoincash:qr...",
                        "value": 40000,
                        "type": "pubkeyhash",
                        "is_spent": true,
                        ...
                    }
                ]
            }
        },
        "context": { ... }
    }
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

# CashAddr format: "bitcoincash:q..." or "bitcoincash:p..." (lowercase, no
# mixed case).  The payload uses the Bech32-like charset.
_CASHADDR_RE = re.compile(
    r"^(bitcoincash:)?[qp][qpzry9x8gf2tvdw0s3jn54khce6mua7l]{41,111}$",
    re.IGNORECASE,
)

# Legacy format addresses inherited from Bitcoin: P2PKH (1...) and P2SH (3...).
_LEGACY_RE = re.compile(r"^[13][a-km-zA-HJ-NP-Z1-9]{25,34}$")


def _is_valid_bch_address(address: str) -> bool:
    """Return True if *address* looks like a plausible mainnet BCH address.

    Supports both CashAddr (``bitcoincash:qp...``) and legacy (``1...``,
    ``3...``) formats.  This is a format-only check; it does NOT verify
    the checksum.
    """
    if _CASHADDR_RE.match(address):
        return True
    if _LEGACY_RE.match(address):
        return True
    return False


def _normalize_bch_address(address: str) -> str:
    """Return the canonical lowercase CashAddr form if applicable.

    CashAddr addresses are lowercased and the ``bitcoincash:`` prefix is
    preserved (or added if absent, for q/p-prefix strings).  Legacy
    addresses are returned as-is.
    """
    addr = address.strip()

    # CashAddr -- lowercase is canonical
    lower = addr.lower()
    if lower.startswith("bitcoincash:"):
        return lower
    if re.match(r"^[qp]", lower):
        # Bare CashAddr without scheme prefix -- add it for consistency
        return f"bitcoincash:{lower}"

    return addr


# ---------------------------------------------------------------------------
# Blockchair response helpers
# ---------------------------------------------------------------------------

def _parse_blockchair_time(time_str: Optional[str]) -> Optional[int]:
    """Convert a Blockchair datetime string like ``'2024-01-01 12:00:00'``
    into a Unix timestamp (int), or return *None* if the input is falsy.
    """
    if not time_str:
        return None
    try:
        from datetime import datetime, timezone
        dt = datetime.strptime(time_str, "%Y-%m-%d %H:%M:%S")
        dt = dt.replace(tzinfo=timezone.utc)
        return int(dt.timestamp())
    except Exception:
        return None


# ---------------------------------------------------------------------------
# BitcoinCashAdapter -- live network adapter
# ---------------------------------------------------------------------------

class BitcoinCashAdapter(ChainAdapter):
    """Live Bitcoin Cash adapter backed by the Blockchair API.

    Blockchair returns data in its own "dashboard" format which differs
    from Esplora.  The normalisation methods translate this into the
    ChainCluster internal representation.

    Parameters
    ----------
    config:
        Optional :class:`ChainClusterConfig`.  When *None*, the default
        configuration is loaded via :func:`load_config`.
    base_url:
        Override the default API base URL.
    rps:
        Override the default rate limit (requests per second).
    api_key:
        Optional Blockchair API key for higher rate limits.
    """

    # ---- ChainAdapter identity -------------------------------------------

    @property
    def chain_name(self) -> str:  # noqa: D401
        return "bitcoin_cash"

    @property
    def is_available(self) -> bool:
        """Check reachability by hitting the lightweight ``/stats`` endpoint."""
        try:
            resp = self._session.get("/stats")
            return resp.status_code == 200
        except Exception:
            return False

    # ---- construction ----------------------------------------------------

    def __init__(
        self,
        config: Optional[ChainClusterConfig] = None,
        base_url: str = "https://api.blockchair.com/bitcoin-cash",
        rps: float = 0.5,
        api_key: Optional[str] = None,
    ) -> None:
        self._config = config or load_config()
        self._api_key = api_key

        self._session = RateLimitedSession(
            base_url=base_url,
            rps=rps,
        )

        logger.info(
            "BitcoinCashAdapter initialised -- base_url=%s  rps=%.2f  api_key=%s",
            base_url,
            rps,
            "set" if api_key else "none",
        )

    # ---- address helpers -------------------------------------------------

    def normalize_address(self, address: str) -> str:
        """Validate and return the canonical form of a Bitcoin Cash address.

        CashAddr addresses are lowercased and the ``bitcoincash:`` prefix is
        ensured.  Legacy addresses are returned as-is.

        Raises
        ------
        ValueError
            If the address does not match any recognised format.
        """
        if not isinstance(address, str) or not address.strip():
            raise ValueError("Address must be a non-empty string")

        addr = _normalize_bch_address(address)

        if not _is_valid_bch_address(addr):
            raise ValueError(
                f"Invalid Bitcoin Cash address: {addr!r} "
                "(expected CashAddr bitcoincash:q.../p... or legacy 1.../3...)"
            )
        return addr

    # ---- query params helper ---------------------------------------------

    def _params(self) -> dict:
        """Return base query parameters (includes API key when set)."""
        if self._api_key:
            return {"key": self._api_key}
        return {}

    # ---- single transaction ----------------------------------------------

    def get_transaction(self, txid: str) -> dict:
        """Fetch a transaction by its hex txid and return a normalised dict.

        Uses the Blockchair ``/dashboards/transaction/{hash}`` endpoint.

        Returns
        -------
        dict
            Normalised transaction with keys: ``txid``, ``block_height``,
            ``block_time``, ``fee``, ``inputs``, ``outputs``, ``size``,
            ``weight``, ``is_coinbase``.
        """
        txid = txid.strip().lower()
        raw = self._fetch(f"/dashboards/transaction/{txid}")

        data = raw.get("data", {})
        tx_data = data.get(txid, {})
        if not tx_data:
            # Blockchair sometimes keys by the txid in different case
            tx_data = next(iter(data.values()), {})

        return self._normalize_tx_dashboard(tx_data)

    # ---- address transactions --------------------------------------------

    def get_address_transactions(self, address: str, limit: int = 50) -> list[dict]:
        """Return up to *limit* transactions for *address*.

        Blockchair's ``/dashboards/address/{addr}`` returns the last 100
        transactions by default.  For more granular pagination the
        ``/address/{addr}/transactions`` endpoint is used with offset.
        """
        address = self.normalize_address(address)
        result: list[dict] = []
        offset = 0
        page_size = 50  # Blockchair returns up to 100 per call

        while len(result) < limit:
            remaining = limit - len(result)
            fetch_limit = min(remaining, page_size)

            raw = self._fetch(
                f"/dashboards/address/{address}",
                params={
                    "transaction_details": "true",
                    "limit": str(fetch_limit),
                    "offset": str(offset),
                },
            )

            data = raw.get("data", {})
            addr_data = data.get(address, {})
            if not addr_data:
                addr_data = next(iter(data.values()), {})

            transactions = addr_data.get("transactions", [])

            if not transactions:
                break

            # When transaction_details=true, Blockchair includes full tx info
            # but sometimes only returns txid strings.  Handle both cases.
            if transactions and isinstance(transactions[0], str):
                # Only txids returned -- fetch individually
                for tx_hash in transactions:
                    if len(result) >= limit:
                        break
                    try:
                        result.append(self.get_transaction(tx_hash))
                    except Exception as exc:
                        logger.warning("Failed to fetch BCH tx %s: %s", tx_hash, exc)
            else:
                for tx_detail in transactions:
                    if len(result) >= limit:
                        break
                    result.append(self._normalize_tx_dashboard(tx_detail))

            if len(transactions) < fetch_limit:
                break

            offset += len(transactions)

        return result

    # ---- UTXOs -----------------------------------------------------------

    def get_utxos(self, address: str) -> list[dict]:
        """Return the unspent transaction output set for *address*.

        Uses the Blockchair address dashboard and filters for unspent
        outputs.

        Returns
        -------
        list[dict]
            Each element has keys: ``txid``, ``vout``, ``value`` (satoshis),
            ``block_height``, ``confirmed``.
        """
        address = self.normalize_address(address)
        raw = self._fetch(f"/dashboards/address/{address}", params={"limit": "0"})

        data = raw.get("data", {})
        addr_data = data.get(address, {})
        if not addr_data:
            addr_data = next(iter(data.values()), {})

        utxos = []
        for u in addr_data.get("utxo", []):
            utxos.append({
                "txid": u.get("transaction_hash", ""),
                "vout": u.get("index", 0),
                "value": u.get("value", 0),
                "block_height": u.get("block_id"),
                "confirmed": u.get("block_id", -1) > 0,
            })
        return utxos

    # ---- block info ------------------------------------------------------

    def get_block(self, block_id: str | int) -> dict:
        """Fetch block metadata by hash or height.

        Returns
        -------
        dict
            Keys: ``hash``, ``height``, ``timestamp``, ``tx_count``,
            ``size``, ``weight``, ``previous_block_hash``, ``merkle_root``.
        """
        raw = self._fetch(f"/dashboards/block/{block_id}")

        data = raw.get("data", {})
        block_data = next(iter(data.values()), {}) if data else {}
        block_info = block_data.get("block", {})

        return {
            "hash": block_info.get("hash", str(block_id)),
            "height": block_info.get("id"),
            "timestamp": _parse_blockchair_time(block_info.get("time")),
            "tx_count": block_info.get("transaction_count"),
            "size": block_info.get("size"),
            "weight": block_info.get("weight"),
            "previous_block_hash": block_info.get("previous_block_hash"),
            "merkle_root": block_info.get("merkle_root"),
        }

    # ---- batch fetch -----------------------------------------------------

    def get_transaction_batch(self, txids: list[str]) -> list[dict]:
        """Fetch multiple transactions.

        Blockchair supports batching up to 10 txids in a single
        ``/dashboards/transactions/{hash1},{hash2},...`` call.  Failed
        fetches are logged and skipped rather than raising.
        """
        results: list[dict] = []
        batch_size = 10

        for i in range(0, len(txids), batch_size):
            batch = txids[i : i + batch_size]
            joined = ",".join(t.strip().lower() for t in batch)
            try:
                raw = self._fetch(f"/dashboards/transactions/{joined}")
                data = raw.get("data", {})
                for txid_key, tx_data in data.items():
                    try:
                        results.append(self._normalize_tx_dashboard(tx_data))
                    except Exception as exc:
                        logger.warning("Failed to normalise BCH tx %s: %s", txid_key, exc)
            except Exception as exc:
                logger.warning("Failed to fetch BCH tx batch: %s", exc)
                # Fall back to individual fetches
                for txid in batch:
                    try:
                        results.append(self.get_transaction(txid))
                    except Exception as inner_exc:
                        logger.warning("Failed to fetch BCH tx %s: %s", txid, inner_exc)

        return results

    # ---- address info summary --------------------------------------------

    def get_address_info(self, address: str) -> dict:
        """Return aggregate statistics for *address*.

        Returns
        -------
        dict
            Keys: ``address``, ``tx_count``, ``funded_sum`` (total satoshis
            received), ``spent_sum`` (total satoshis sent), ``balance``
            (funded_sum - spent_sum).
        """
        address = self.normalize_address(address)
        raw = self._fetch(f"/dashboards/address/{address}", params={"limit": "0"})

        data = raw.get("data", {})
        addr_data = data.get(address, {})
        if not addr_data:
            addr_data = next(iter(data.values()), {})

        addr_info = addr_data.get("address", {})

        received = addr_info.get("received", 0)
        spent = addr_info.get("spent", 0)
        balance = addr_info.get("balance", received - spent)
        tx_count = addr_info.get("transaction_count", 0)

        return {
            "address": address,
            "tx_count": tx_count,
            "funded_sum": received,
            "spent_sum": spent,
            "balance": balance,
        }

    # ---- mempool (unconfirmed) -------------------------------------------

    def get_mempool_txs(self, address: str) -> list[dict]:
        """Return unconfirmed (mempool) transactions involving *address*.

        Blockchair's free tier does not provide a dedicated mempool endpoint
        per address.  We fetch the address dashboard and filter for
        unconfirmed transactions (block_id <= 0).
        """
        address = self.normalize_address(address)
        try:
            raw = self._fetch(
                f"/dashboards/address/{address}",
                params={"transaction_details": "true", "limit": "100"},
            )
        except Exception:
            return []

        data = raw.get("data", {})
        addr_data = data.get(address, {})
        if not addr_data:
            addr_data = next(iter(data.values()), {})

        mempool = []
        for tx_detail in addr_data.get("transactions", []):
            if isinstance(tx_detail, dict):
                tx_info = tx_detail.get("transaction", tx_detail)
                if tx_info.get("block_id", 1) <= 0:
                    mempool.append(self._normalize_tx_dashboard(tx_detail))

        return mempool

    # ---- internal: fetch -------------------------------------------------

    def _fetch(self, endpoint: str, params: Optional[dict] = None) -> Any:
        """Perform a rate-limited GET and return decoded JSON.

        Parameters
        ----------
        endpoint:
            The API path (e.g. ``/dashboards/transaction/{hash}``).
        params:
            Additional query parameters.

        Returns
        -------
        Any
            Decoded JSON response.

        Raises
        ------
        RuntimeError
            When the API returns a non-200 response or the response contains
            an error context.
        """
        query = self._params()
        if params:
            query.update(params)

        try:
            resp = self._session.get(endpoint, params=query)
            if resp.status_code == 200:
                payload = resp.json()
                # Blockchair wraps errors in the context object
                ctx = payload.get("context", {})
                if ctx.get("code", 200) != 200:
                    raise RuntimeError(
                        f"Blockchair API error for {endpoint}: "
                        f"code={ctx.get('code')} error={ctx.get('error')}"
                    )
                return payload

            raise RuntimeError(
                f"Blockchair returned HTTP {resp.status_code} for {endpoint}"
            )
        except RuntimeError:
            raise
        except Exception as exc:
            raise RuntimeError(
                f"Blockchair request failed for {endpoint}: {exc}"
            ) from exc

    # ---- internal: normalise Blockchair dashboard tx ---------------------

    @staticmethod
    def _normalize_tx_dashboard(tx_data: dict) -> dict:
        """Convert a Blockchair "dashboard" transaction object to the
        ChainCluster internal representation.

        Parameters
        ----------
        tx_data:
            The value from ``data.<txid>`` which contains ``transaction``,
            ``inputs``, and ``outputs`` sub-dicts.
        """
        tx_info = tx_data.get("transaction", {})
        raw_inputs = tx_data.get("inputs", [])
        raw_outputs = tx_data.get("outputs", [])

        block_id = tx_info.get("block_id", -1)
        confirmed = block_id is not None and block_id > 0
        is_coinbase = bool(tx_info.get("is_coinbase", False))

        # -- inputs --------------------------------------------------------
        inputs: list[dict] = []
        for inp in raw_inputs:
            if is_coinbase and not inp.get("recipient"):
                inputs.append({
                    "address": None,
                    "value": 0,
                    "prev_txid": None,
                    "prev_vout": None,
                })
            else:
                inputs.append({
                    "address": inp.get("recipient"),
                    "value": inp.get("value", 0),
                    "prev_txid": inp.get("transaction_hash"),
                    "prev_vout": inp.get("index"),
                })

        # -- outputs -------------------------------------------------------
        outputs: list[dict] = []
        for out in raw_outputs:
            script_type = out.get("type", "unknown")
            # Map Blockchair type names to Esplora-style names for consistency
            type_map = {
                "pubkeyhash": "p2pkh",
                "scripthash": "p2sh",
                "witness_v0_keyhash": "v0_p2wpkh",
                "witness_v0_scripthash": "v0_p2wsh",
                "witness_v1_taproot": "v1_p2tr",
                "multisig": "multisig",
                "nulldata": "op_return",
            }
            mapped_type = type_map.get(script_type, script_type)

            outputs.append({
                "address": out.get("recipient"),
                "value": out.get("value", 0),
                "script_type": mapped_type,
                "spent": bool(out.get("is_spent", False)),
            })

        return {
            "txid": tx_info.get("hash", ""),
            "block_height": block_id if confirmed else None,
            "block_time": _parse_blockchair_time(tx_info.get("time")) if confirmed else None,
            "fee": tx_info.get("fee", 0),
            "inputs": inputs,
            "outputs": outputs,
            "size": tx_info.get("size", 0),
            "weight": tx_info.get("weight", 0),
            "is_coinbase": is_coinbase,
        }


# ---------------------------------------------------------------------------
# BitcoinCashSampleAdapter -- offline / demo mode
# ---------------------------------------------------------------------------

class BitcoinCashSampleAdapter(ChainAdapter):
    """Offline adapter that serves pre-recorded Bitcoin Cash data from local
    JSON files.

    This is useful for demos, tests, and development without hitting live
    APIs.  The expected directory layout under *sample_data_dir* is::

        sample_data/
            bitcoin_cash/
                transactions/
                    <txid>.json        -- Blockchair dashboard format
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
        return "bitcoin_cash"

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
            self._base_dir = Path(sample_data_dir) / "bitcoin_cash"
        else:
            self._base_dir = Path(self._config.sample_data_dir) / "bitcoin_cash"

        self._tx_dir = self._base_dir / "transactions"
        self._addr_dir = self._base_dir / "addresses"
        self._block_dir = self._base_dir / "blocks"

        logger.info("BitcoinCashSampleAdapter initialised -- data_dir=%s", self._base_dir)

    # ---- helpers ---------------------------------------------------------

    def _load_json(self, path: Path) -> Any:
        """Load and return parsed JSON from *path*, or raise FileNotFoundError."""
        if not path.exists():
            raise FileNotFoundError(f"Sample data not found: {path}")
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)

    # ---- address ---------------------------------------------------------

    def normalize_address(self, address: str) -> str:
        addr = _normalize_bch_address(address)
        if not _is_valid_bch_address(addr):
            raise ValueError(f"Invalid Bitcoin Cash address: {addr!r}")
        return addr

    # ---- transaction -----------------------------------------------------

    def get_transaction(self, txid: str) -> dict:
        txid = txid.strip().lower()
        path = self._tx_dir / f"{txid}.json"
        raw = self._load_json(path)
        return BitcoinCashAdapter._normalize_tx_dashboard(raw)

    # ---- address transactions --------------------------------------------

    def get_address_transactions(self, address: str, limit: int = 50) -> list[dict]:
        address = self.normalize_address(address)
        path = self._addr_dir / f"{address}.json"
        data = self._load_json(path)

        raw_txs = data.get("transactions", data.get("txs", []))
        result: list[dict] = []
        for raw_tx in raw_txs[:limit]:
            result.append(BitcoinCashAdapter._normalize_tx_dashboard(raw_tx))
        return result

    # ---- UTXOs -----------------------------------------------------------

    def get_utxos(self, address: str) -> list[dict]:
        address = self.normalize_address(address)
        path = self._addr_dir / f"{address}.json"
        data = self._load_json(path)

        utxos = []
        for u in data.get("utxos", data.get("utxo", [])):
            utxos.append({
                "txid": u.get("transaction_hash", u.get("txid", "")),
                "vout": u.get("index", u.get("vout", 0)),
                "value": u.get("value", 0),
                "block_height": u.get("block_id", u.get("block_height")),
                "confirmed": u.get("block_id", u.get("block_height", -1)) > 0
                if u.get("block_id", u.get("block_height"))
                else u.get("confirmed", False),
            })
        return utxos

    # ---- block -----------------------------------------------------------

    def get_block(self, block_id: str | int) -> dict:
        block_id_str = str(block_id).strip().lower()
        path = self._block_dir / f"{block_id_str}.json"
        raw = self._load_json(path)

        block_info = raw.get("block", raw)
        return {
            "hash": block_info.get("hash", block_id_str),
            "height": block_info.get("id", block_info.get("height")),
            "timestamp": _parse_blockchair_time(block_info.get("time"))
            if isinstance(block_info.get("time"), str)
            else block_info.get("time", block_info.get("timestamp")),
            "tx_count": block_info.get("transaction_count", block_info.get("tx_count")),
            "size": block_info.get("size"),
            "weight": block_info.get("weight"),
            "previous_block_hash": block_info.get("previous_block_hash", block_info.get("previousblockhash")),
            "merkle_root": block_info.get("merkle_root"),
        }

    # ---- batch -----------------------------------------------------------

    def get_transaction_batch(self, txids: list[str]) -> list[dict]:
        results: list[dict] = []
        for txid in txids:
            try:
                results.append(self.get_transaction(txid))
            except FileNotFoundError:
                logger.warning("Sample data missing for BCH tx %s", txid)
        return results

    # ---- address info ----------------------------------------------------

    def get_address_info(self, address: str) -> dict:
        address = self.normalize_address(address)
        path = self._addr_dir / f"{address}.json"
        data = self._load_json(path)

        addr_info = data.get("address", data.get("info", {}))

        received = addr_info.get("received", addr_info.get("funded_sum", 0))
        spent = addr_info.get("spent", addr_info.get("spent_sum", 0))
        balance = addr_info.get("balance", received - spent)
        tx_count = addr_info.get("transaction_count", addr_info.get("tx_count", 0))

        return {
            "address": address,
            "tx_count": tx_count,
            "funded_sum": received,
            "spent_sum": spent,
            "balance": balance,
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
        return [BitcoinCashAdapter._normalize_tx_dashboard(tx) for tx in mempool_txs]
