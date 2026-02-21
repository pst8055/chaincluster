"""Zcash blockchain adapter using the Blockchair API.

This module provides two concrete adapters:

* **ZcashAdapter** -- live adapter that queries the Blockchair
  ``/zcash`` API endpoints.  Blockchair uses its standard "dashboard"
  format, but Zcash transactions include additional shielded components
  (Sapling spends and outputs) that are absent from pure UTXO chains.
* **ZcashSampleAdapter** -- offline / demo adapter that reads
  pre-recorded transaction data from local JSON files.

Both implement the :class:`~chaincluster.adapters.base.ChainAdapter` interface.

Zcash transaction model
-----------------------
Zcash transactions can contain both **transparent** and **shielded**
components:

- **Transparent** (t-addresses, prefixed ``t1`` for P2PKH or ``t3`` for
  P2SH): works identically to Bitcoin.  Fully visible on-chain --
  inputs, outputs, and amounts are all public.  All Bitcoin heuristics
  apply.
- **Shielded** (z-addresses, prefixed ``zs`` for Sapling): uses
  zk-SNARKs to hide sender, receiver, and amount.  Only the *count* of
  shielded spends/outputs and the *value_balance* (net flow between
  transparent and shielded pools) are visible on-chain.
- **Unified** (u-addresses, prefixed ``u1``): encode receivers for
  multiple pools; the adapter normalises them but cannot query their
  shielded activity.

The normalised transaction dict produced by this adapter augments the
standard UTXO fields with Zcash-specific keys:

``transparent_inputs``
    Same structure as Bitcoin inputs (address, value, prev_txid, prev_vout).
``transparent_outputs``
    Same structure as Bitcoin outputs (address, value, script_type, spent).
``shielded_spends``
    Integer count of Sapling/Orchard spends (addresses and amounts hidden).
``shielded_outputs``
    Integer count of Sapling/Orchard outputs (addresses and amounts hidden).
``value_balance``
    Net zatoshi flow between transparent and shielded pools.  Positive
    means value moved *into* the shielded pool (shielding); negative
    means value moved *out* (deshielding).
``pool_transition``
    One of ``"t_to_z"`` (shielding), ``"z_to_t"`` (deshielding),
    ``"transparent"`` (fully transparent), ``"shielded"`` (fully
    shielded), or ``"mixed"`` (complex multi-pool interaction).

API endpoint
------------
- Blockchair: https://api.blockchair.com/zcash

Rate limits
-----------
Blockchair's free tier allows 30 requests per minute (~0.5 rps).
Passing an API key (available via paid plans) raises the limit.

Blockchair dashboard format (Zcash-specific fields)
----------------------------------------------------
``GET /dashboards/transaction/{hash}``::

    {
        "data": {
            "<txid>": {
                "transaction": {
                    "hash": "abc...",
                    "block_id": 2000000,
                    "time": "2024-06-01 12:00:00",
                    "size": 300,
                    "fee": 10000,
                    "is_coinbase": false,
                    "shielded_value_balance_sapling": -50000000,
                    "shielded_value_balance_orchard": 0,
                    ...
                },
                "inputs": [ ... ],
                "outputs": [ ... ]
            }
        },
        "context": { ... }
    }

Note: Blockchair exposes ``shielded_value_balance_sapling`` and
``shielded_value_balance_orchard`` at the transaction level.  The
adapter sums them into a single ``value_balance``.  Shielded spend
and output counts are inferred from auxiliary fields when available
or estimated from the transaction size heuristic.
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

# Transparent P2PKH: t1 + 33 base58 chars = 35 total
_T1_RE = re.compile(r"^t1[a-km-zA-HJ-NP-Z1-9]{33}$")

# Transparent P2SH: t3 + 33 base58 chars = 35 total
_T3_RE = re.compile(r"^t3[a-km-zA-HJ-NP-Z1-9]{33}$")

# Sapling shielded: zs + 76 bech32-like chars = 78 total
# The actual character set is broader than bech32 for Sapling; we use
# a permissive alphanumeric pattern here as a format-only check.
_ZS_RE = re.compile(r"^zs[a-zA-Z0-9]{76}$")

# Unified addresses: u1 + variable-length bech32m payload
_UNIFIED_RE = re.compile(r"^u1[a-zA-Z0-9]{50,200}$")


def _is_transparent_address(address: str) -> bool:
    """Return True if *address* is a Zcash transparent address (t1 or t3)."""
    return bool(_T1_RE.match(address) or _T3_RE.match(address))


def _is_shielded_address(address: str) -> bool:
    """Return True if *address* is a Zcash shielded Sapling address (zs)."""
    return bool(_ZS_RE.match(address))


def _is_unified_address(address: str) -> bool:
    """Return True if *address* is a Zcash unified address (u1)."""
    return bool(_UNIFIED_RE.match(address))


def _is_valid_zcash_address(address: str) -> bool:
    """Return True if *address* looks like a plausible mainnet Zcash address.

    Supports transparent (``t1``, ``t3``), Sapling shielded (``zs``), and
    unified (``u1``) address formats.  This is a format-only check; it
    does NOT verify checksums.
    """
    return (
        _is_transparent_address(address)
        or _is_shielded_address(address)
        or _is_unified_address(address)
    )


def _address_type(address: str) -> str:
    """Return a human-readable address type string.

    Returns one of ``"t1_p2pkh"``, ``"t3_p2sh"``, ``"zs_sapling"``,
    ``"u1_unified"``, or ``"unknown"``.
    """
    if _T1_RE.match(address):
        return "t1_p2pkh"
    if _T3_RE.match(address):
        return "t3_p2sh"
    if _ZS_RE.match(address):
        return "zs_sapling"
    if _UNIFIED_RE.match(address):
        return "u1_unified"
    return "unknown"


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


def _classify_pool_transition(
    transparent_inputs: list,
    transparent_outputs: list,
    shielded_spends: int,
    shielded_outputs: int,
    value_balance: int,
) -> str:
    """Classify a Zcash transaction's pool transition type.

    Parameters
    ----------
    transparent_inputs : list
        List of transparent input dicts.
    transparent_outputs : list
        List of transparent output dicts.
    shielded_spends : int
        Number of shielded spends.
    shielded_outputs : int
        Number of shielded outputs.
    value_balance : int
        Net zatoshi flow into the shielded pool (positive = shielding).

    Returns
    -------
    str
        One of ``"transparent"``, ``"shielded"``, ``"t_to_z"``,
        ``"z_to_t"``, or ``"mixed"``.
    """
    has_transparent_in = len(transparent_inputs) > 0
    has_transparent_out = len(transparent_outputs) > 0
    has_shielded_in = shielded_spends > 0
    has_shielded_out = shielded_outputs > 0

    # Fully transparent -- no shielded components at all
    if not has_shielded_in and not has_shielded_out:
        return "transparent"

    # Fully shielded -- no transparent components at all
    if not has_transparent_in and not has_transparent_out:
        return "shielded"

    # Shielding: transparent inputs fund shielded outputs, positive value_balance
    if has_transparent_in and has_shielded_out and not has_shielded_in and value_balance > 0:
        return "t_to_z"

    # Deshielding: shielded spends fund transparent outputs, negative value_balance
    if has_shielded_in and has_transparent_out and not has_transparent_in and value_balance < 0:
        return "z_to_t"

    # Everything else is a mixed transaction
    return "mixed"


# ---------------------------------------------------------------------------
# ZcashAdapter -- live network adapter
# ---------------------------------------------------------------------------

class ZcashAdapter(ChainAdapter):
    """Live Zcash adapter backed by the Blockchair API.

    Blockchair returns data in its standard "dashboard" format.  For
    Zcash, the adapter augments the standard UTXO normalisation with
    shielded pool metadata (spend/output counts, value balance, pool
    transition classification).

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
        return "zcash"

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
        base_url: str = "https://api.blockchair.com/zcash",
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
            "ZcashAdapter initialised -- base_url=%s  rps=%.2f  api_key=%s",
            base_url,
            rps,
            "set" if api_key else "none",
        )

    # ---- address helpers -------------------------------------------------

    def normalize_address(self, address: str) -> str:
        """Validate and return the canonical form of a Zcash address.

        Transparent addresses (``t1...``, ``t3...``) are case-sensitive
        Base58Check and returned as-is after stripping whitespace.
        Shielded Sapling addresses (``zs...``) and unified addresses
        (``u1...``) are returned with whitespace stripped.

        Raises
        ------
        ValueError
            If the address does not match any recognised mainnet format.
        """
        if not isinstance(address, str) or not address.strip():
            raise ValueError("Address must be a non-empty string")

        addr = address.strip()

        if not _is_valid_zcash_address(addr):
            raise ValueError(
                f"Invalid Zcash address: {addr!r} "
                "(expected t1... for P2PKH, t3... for P2SH, "
                "zs... for Sapling shielded, or u1... for unified)"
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
            Normalised transaction with standard UTXO keys plus
            Zcash-specific shielded pool metadata.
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

        Only works for transparent (``t1``, ``t3``) addresses.  Shielded
        addresses cannot be queried from a block explorer because their
        transaction history is hidden by zk-SNARKs.

        Raises
        ------
        ValueError
            If *address* is a shielded or unified address.
        """
        address = self.normalize_address(address)

        if _is_shielded_address(address):
            raise ValueError(
                f"Cannot query transaction history for shielded address {address!r}. "
                "Shielded addresses are hidden by zk-SNARKs and not visible "
                "on any block explorer."
            )
        if _is_unified_address(address):
            raise ValueError(
                f"Cannot query transaction history for unified address {address!r}. "
                "Unified addresses may contain shielded receivers; only transparent "
                "activity is visible on-chain."
            )

        result: list[dict] = []
        offset = 0
        page_size = 50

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

            if transactions and isinstance(transactions[0], str):
                for tx_hash in transactions:
                    if len(result) >= limit:
                        break
                    try:
                        result.append(self.get_transaction(tx_hash))
                    except Exception as exc:
                        logger.warning("Failed to fetch ZEC tx %s: %s", tx_hash, exc)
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
        """Return the unspent transparent output set for *address*.

        Only works for transparent (``t1``, ``t3``) addresses.  Shielded
        UTXOs (notes) are not visible on-chain.

        Returns
        -------
        list[dict]
            Each element has keys: ``txid``, ``vout``, ``value`` (zatoshis),
            ``block_height``, ``confirmed``.
        """
        address = self.normalize_address(address)

        if _is_shielded_address(address) or _is_unified_address(address):
            raise ValueError(
                f"Cannot query UTXOs for non-transparent address {address!r}. "
                "Shielded notes are not visible on-chain."
            )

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
            ``size``, ``previous_block_hash``, ``merkle_root``.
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
                        logger.warning("Failed to normalise ZEC tx %s: %s", txid_key, exc)
            except Exception as exc:
                logger.warning("Failed to fetch ZEC tx batch: %s", exc)
                for txid in batch:
                    try:
                        results.append(self.get_transaction(txid))
                    except Exception as inner_exc:
                        logger.warning("Failed to fetch ZEC tx %s: %s", txid, inner_exc)

        return results

    # ---- address info summary --------------------------------------------

    def get_address_info(self, address: str) -> dict:
        """Return aggregate statistics for a transparent *address*.

        Returns
        -------
        dict
            Keys: ``address``, ``address_type``, ``tx_count``,
            ``funded_sum``, ``spent_sum``, ``balance``.
        """
        address = self.normalize_address(address)

        if _is_shielded_address(address) or _is_unified_address(address):
            return {
                "address": address,
                "address_type": _address_type(address),
                "tx_count": None,
                "funded_sum": None,
                "spent_sum": None,
                "balance": None,
                "note": "Shielded/unified address -- on-chain stats not available",
            }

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
            "address_type": _address_type(address),
            "tx_count": tx_count,
            "funded_sum": received,
            "spent_sum": spent,
            "balance": balance,
        }

    # ---- mempool (unconfirmed) -------------------------------------------

    def get_mempool_txs(self, address: str) -> list[dict]:
        """Return unconfirmed (mempool) transactions involving *address*.

        Only works for transparent addresses.  Blockchair's free tier
        does not provide a dedicated mempool endpoint per address.  We
        fetch the address dashboard and filter for unconfirmed
        transactions (block_id <= 0).
        """
        address = self.normalize_address(address)

        if _is_shielded_address(address) or _is_unified_address(address):
            return []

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
            When the API returns a non-200 response or the response
            contains an error context.
        """
        query = self._params()
        if params:
            query.update(params)

        try:
            resp = self._session.get(endpoint, params=query)
            if resp.status_code == 200:
                payload = resp.json()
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
        ChainCluster internal representation with Zcash-specific fields.

        Parameters
        ----------
        tx_data:
            The value from ``data.<txid>`` which contains ``transaction``,
            ``inputs``, and ``outputs`` sub-dicts.

        Returns
        -------
        dict
            Normalised transaction with both standard UTXO fields and
            Zcash shielded pool metadata.
        """
        tx_info = tx_data.get("transaction", {})
        raw_inputs = tx_data.get("inputs", [])
        raw_outputs = tx_data.get("outputs", [])

        block_id = tx_info.get("block_id", -1)
        confirmed = block_id is not None and block_id > 0
        is_coinbase = bool(tx_info.get("is_coinbase", False))

        # -- transparent inputs --------------------------------------------
        transparent_inputs: list[dict] = []
        for inp in raw_inputs:
            if is_coinbase and not inp.get("recipient"):
                transparent_inputs.append({
                    "address": None,
                    "value": 0,
                    "prev_txid": None,
                    "prev_vout": None,
                })
            else:
                transparent_inputs.append({
                    "address": inp.get("recipient"),
                    "value": inp.get("value", 0),
                    "prev_txid": inp.get("transaction_hash"),
                    "prev_vout": inp.get("index"),
                })

        # -- transparent outputs -------------------------------------------
        transparent_outputs: list[dict] = []
        for out in raw_outputs:
            script_type = out.get("type", "unknown")
            type_map = {
                "pubkeyhash": "p2pkh",
                "scripthash": "p2sh",
                "witness_v0_keyhash": "v0_p2wpkh",
                "witness_v0_scripthash": "v0_p2wsh",
                "multisig": "multisig",
                "nulldata": "op_return",
            }
            mapped_type = type_map.get(script_type, script_type)

            transparent_outputs.append({
                "address": out.get("recipient"),
                "value": out.get("value", 0),
                "script_type": mapped_type,
                "spent": bool(out.get("is_spent", False)),
            })

        # -- shielded components -------------------------------------------
        # Blockchair provides value balances for Sapling and Orchard pools.
        # Positive value_balance = value flowing into the shielded pool
        # (shielding).  Negative = value flowing out (deshielding).
        sapling_balance = tx_info.get("shielded_value_balance_sapling", 0) or 0
        orchard_balance = tx_info.get("shielded_value_balance_orchard", 0) or 0
        value_balance = sapling_balance + orchard_balance

        # Shielded spend/output counts.  Blockchair may expose these
        # directly; if not, we infer from the has_* flags or fall back
        # to inferring from the value_balance direction.
        shielded_spends = tx_info.get("shielded_spends_count", 0) or 0
        shielded_outputs_count = tx_info.get("shielded_outputs_count", 0) or 0

        # Some Blockchair responses use boolean flags instead of counts
        if shielded_spends == 0 and tx_info.get("has_shielded_spends", False):
            shielded_spends = max(1, shielded_spends)
        if shielded_outputs_count == 0 and tx_info.get("has_shielded_outputs", False):
            shielded_outputs_count = max(1, shielded_outputs_count)

        # If the value_balance is non-zero but we have zero counts, infer
        # that at least one shielded operation occurred
        if value_balance > 0 and shielded_outputs_count == 0:
            shielded_outputs_count = 1
        if value_balance < 0 and shielded_spends == 0:
            shielded_spends = 1

        # -- pool transition classification --------------------------------
        pool_transition = _classify_pool_transition(
            transparent_inputs=transparent_inputs,
            transparent_outputs=transparent_outputs,
            shielded_spends=shielded_spends,
            shielded_outputs=shielded_outputs_count,
            value_balance=value_balance,
        )

        # -- build the normalised transaction dict -------------------------
        # Keep generic "inputs" and "outputs" keys pointing to the
        # transparent components for compatibility with Bitcoin heuristics.
        return {
            "txid": tx_info.get("hash", ""),
            "block_height": block_id if confirmed else None,
            "block_time": _parse_blockchair_time(tx_info.get("time")) if confirmed else None,
            "fee": tx_info.get("fee", 0),
            "size": tx_info.get("size", 0),
            "is_coinbase": is_coinbase,
            # Standard UTXO-compatible fields (transparent only)
            "inputs": transparent_inputs,
            "outputs": transparent_outputs,
            # Zcash-specific fields
            "transparent_inputs": transparent_inputs,
            "transparent_outputs": transparent_outputs,
            "shielded_spends": shielded_spends,
            "shielded_outputs": shielded_outputs_count,
            "value_balance": value_balance,
            "pool_transition": pool_transition,
        }


# ---------------------------------------------------------------------------
# ZcashSampleAdapter -- offline / demo mode
# ---------------------------------------------------------------------------

class ZcashSampleAdapter(ChainAdapter):
    """Offline adapter that serves pre-recorded Zcash data from local
    JSON files.

    This is useful for demos, tests, and development without hitting live
    APIs.  The expected directory layout under *sample_data_dir* is::

        sample_data/
            zcash/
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
        return "zcash"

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
            self._base_dir = Path(sample_data_dir) / "zcash"
        else:
            self._base_dir = Path(self._config.sample_data_dir) / "zcash"

        self._tx_dir = self._base_dir / "transactions"
        self._addr_dir = self._base_dir / "addresses"
        self._block_dir = self._base_dir / "blocks"

        logger.info("ZcashSampleAdapter initialised -- data_dir=%s", self._base_dir)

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
        if not _is_valid_zcash_address(addr):
            raise ValueError(f"Invalid Zcash address: {addr!r}")
        return addr

    # ---- transaction -----------------------------------------------------

    def get_transaction(self, txid: str) -> dict:
        txid = txid.strip().lower()
        path = self._tx_dir / f"{txid}.json"
        raw = self._load_json(path)
        return ZcashAdapter._normalize_tx_dashboard(raw)

    # ---- address transactions --------------------------------------------

    def get_address_transactions(self, address: str, limit: int = 50) -> list[dict]:
        address = self.normalize_address(address)

        if _is_shielded_address(address) or _is_unified_address(address):
            raise ValueError(
                f"Cannot query transaction history for non-transparent "
                f"address {address!r}"
            )

        path = self._addr_dir / f"{address}.json"
        data = self._load_json(path)

        raw_txs = data.get("transactions", data.get("txs", []))
        result: list[dict] = []
        for raw_tx in raw_txs[:limit]:
            result.append(ZcashAdapter._normalize_tx_dashboard(raw_tx))
        return result

    # ---- UTXOs -----------------------------------------------------------

    def get_utxos(self, address: str) -> list[dict]:
        address = self.normalize_address(address)

        if _is_shielded_address(address) or _is_unified_address(address):
            raise ValueError(
                f"Cannot query UTXOs for non-transparent address {address!r}"
            )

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
            "previous_block_hash": block_info.get(
                "previous_block_hash", block_info.get("previousblockhash")
            ),
            "merkle_root": block_info.get("merkle_root"),
        }

    # ---- batch -----------------------------------------------------------

    def get_transaction_batch(self, txids: list[str]) -> list[dict]:
        results: list[dict] = []
        for txid in txids:
            try:
                results.append(self.get_transaction(txid))
            except FileNotFoundError:
                logger.warning("Sample data missing for ZEC tx %s", txid)
        return results

    # ---- address info ----------------------------------------------------

    def get_address_info(self, address: str) -> dict:
        address = self.normalize_address(address)

        if _is_shielded_address(address) or _is_unified_address(address):
            return {
                "address": address,
                "address_type": _address_type(address),
                "tx_count": None,
                "funded_sum": None,
                "spent_sum": None,
                "balance": None,
                "note": "Shielded/unified address -- on-chain stats not available",
            }

        path = self._addr_dir / f"{address}.json"
        data = self._load_json(path)

        addr_info = data.get("address", data.get("info", {}))

        received = addr_info.get("received", addr_info.get("funded_sum", 0))
        spent = addr_info.get("spent", addr_info.get("spent_sum", 0))
        balance = addr_info.get("balance", received - spent)
        tx_count = addr_info.get("transaction_count", addr_info.get("tx_count", 0))

        return {
            "address": address,
            "address_type": _address_type(address),
            "tx_count": tx_count,
            "funded_sum": received,
            "spent_sum": spent,
            "balance": balance,
        }

    # ---- mempool ---------------------------------------------------------

    def get_mempool_txs(self, address: str) -> list[dict]:
        address = self.normalize_address(address)

        if _is_shielded_address(address) or _is_unified_address(address):
            return []

        path = self._addr_dir / f"{address}.json"
        try:
            data = self._load_json(path)
        except FileNotFoundError:
            return []

        mempool_txs = data.get("mempool_txs", [])
        return [ZcashAdapter._normalize_tx_dashboard(tx) for tx in mempool_txs]
