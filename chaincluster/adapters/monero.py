"""Monero blockchain adapter using public daemon JSON-RPC and xmrchain.net.

This module provides two concrete adapters:

* **MoneroAdapter** -- live adapter that queries a public Monero daemon via
  JSON-RPC (primary) and falls back to the xmrchain.net block explorer API
  for enriched or unavailable data.
* **MoneroSampleAdapter** -- offline / demo adapter that reads pre-recorded
  Monero transaction data from local JSON files.

Both implement the :class:`~chaincluster.adapters.base.ChainAdapter` interface.

IMPORTANT -- Fundamental Limitations of Monero Analysis
-------------------------------------------------------
Monero's privacy architecture makes several standard blockchain-analysis
operations **infeasible** without the wallet's private view key:

1. **Cannot query transactions by address.**  Every transaction creates a
   one-time stealth address for the recipient.  Without the view key there
   is no way to determine which outputs belong to a given address.

2. **Cannot enumerate UTXOs for an address.**  Same reason as above -- the
   link between a public address and on-chain outputs is cryptographically
   hidden by stealth addresses.

3. **Transaction amounts are hidden.**  RingCT (since block 1,220,516)
   encrypts output amounts using Pedersen commitments.  Amount-based
   heuristics (common in Bitcoin analysis) do not apply.

4. **Inputs are obscured by ring signatures.**  Each input references a
   *ring* of possible source outputs (currently 16 members).  Only one is
   the real spend; the rest are decoys.  Identifying the real spend is a
   probabilistic exercise, not a deterministic one.

Any clustering results produced from Monero data are **probabilistic
hypotheses**, not conclusions.  They should always be accompanied by
explicit confidence intervals and the caveat that Monero's design is
specifically intended to resist this type of analysis.

API endpoints
-------------
- Monero daemon JSON-RPC:  http://node.moneroworld.com:18089/json_rpc
- Monero daemon raw:       http://node.moneroworld.com:18089/get_transactions
- xmrchain.net explorer:   https://xmrchain.net/api

Rate limits
-----------
Public Monero nodes are community-operated and rate-limited.  We default
to 2 requests per second to be a good citizen.

References
----------
- Moser et al., "An Empirical Analysis of Traceability in the Monero
  Blockchain" (2018)
- Kumar et al., "A Traceability Analysis of Monero's Blockchain" (2017)
- Yu et al., "An Empirical Analysis of Monero Decoy Selection Algorithm"
  (2020)
"""

from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path
from typing import Any, Optional

from chaincluster.adapters.base import ChainAdapter
from chaincluster.adapters.rate_limiter import RateLimitedSession
from chaincluster.config import ChainClusterConfig, load_config

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Address validation helpers
# ---------------------------------------------------------------------------

# Standard Monero address: 95 characters, starts with "4".
_STANDARD_ADDR_RE = re.compile(r"^4[0-9A-Za-z]{94}$")

# Monero subaddress: 95 characters, starts with "8".
_SUBADDR_RE = re.compile(r"^8[0-9A-Za-z]{94}$")

# Integrated address: 106 characters, starts with "4".
# Embeds a payment ID into the address.
_INTEGRATED_ADDR_RE = re.compile(r"^4[0-9A-Za-z]{105}$")

# Monero transaction hash: 64 hex chars.
_TX_HASH_RE = re.compile(r"^[0-9a-fA-F]{64}$")

# Piconero conversion factor: 1 XMR = 1e12 piconero.
PICONERO_PER_XMR = 10**12

# Default public Monero daemon endpoint.
DEFAULT_DAEMON_URL = "http://node.moneroworld.com:18089"

# Default xmrchain.net explorer API.
DEFAULT_EXPLORER_URL = "https://xmrchain.net"

# Default rate limit for public nodes.
DEFAULT_RPS = 2.0


def _is_valid_monero_address(address: str) -> bool:
    """Return True if *address* matches a recognised Monero address format.

    This is a **format-only** check (prefix + length + charset).  It does
    NOT verify the Base58 checksum or the spend/view key embedded in the
    address.  A proper checksum verification would require the ``monero``
    or ``varint`` libraries.

    Recognised formats:

    - Standard address:   95 chars, starts with ``4``
    - Subaddress:         95 chars, starts with ``8``
    - Integrated address: 106 chars, starts with ``4``
    """
    if _STANDARD_ADDR_RE.match(address):
        return True
    if _SUBADDR_RE.match(address):
        return True
    if _INTEGRATED_ADDR_RE.match(address):
        return True
    return False


def _classify_address(address: str) -> str:
    """Return the type of a Monero address: 'standard', 'subaddress',
    'integrated', or 'unknown'.
    """
    if _INTEGRATED_ADDR_RE.match(address):
        return "integrated"
    if _STANDARD_ADDR_RE.match(address):
        return "standard"
    if _SUBADDR_RE.match(address):
        return "subaddress"
    return "unknown"


# ---------------------------------------------------------------------------
# MoneroAdapter -- live network adapter
# ---------------------------------------------------------------------------

class MoneroAdapter(ChainAdapter):
    """Live Monero adapter backed by a public daemon JSON-RPC endpoint and
    the xmrchain.net block explorer.

    IMPORTANT: Monero's privacy design means that most address-centric
    queries (get_address_transactions, get_utxos, get_address_info) are
    **not possible** without the wallet's private view key.  These methods
    return empty or minimal results and log an explicit warning.

    The adapter *can* fetch and normalise individual transactions by hash,
    fetch blocks by height, and retrieve node status information.  This is
    sufficient for the probabilistic ring-analysis and timing-correlation
    heuristics implemented in the ``heuristics.monero`` package.

    Parameters
    ----------
    config :
        Optional :class:`ChainClusterConfig`.  When *None*, the default
        configuration is loaded via :func:`load_config`.
    daemon_url :
        Override for the Monero daemon JSON-RPC base URL.
    explorer_url :
        Override for the xmrchain.net explorer base URL.
    rps :
        Maximum requests per second.  Defaults to 2.0.
    """

    # ---- ChainAdapter identity -------------------------------------------

    @property
    def chain_name(self) -> str:  # noqa: D401
        return "monero"

    @property
    def is_available(self) -> bool:
        """Check reachability by calling the ``get_info`` JSON-RPC method."""
        try:
            payload = {
                "jsonrpc": "2.0",
                "id": "0",
                "method": "get_info",
            }
            resp = self._daemon.post("/json_rpc", json=payload)
            if resp.status_code == 200:
                data = resp.json()
                return "result" in data
        except Exception as exc:
            logger.debug("Monero daemon health check failed: %s", exc)

        # Fallback: try the explorer.
        try:
            resp = self._explorer.get("/api/networkinfo")
            return resp.status_code == 200
        except Exception:
            return False

    # ---- construction ----------------------------------------------------

    def __init__(
        self,
        config: Optional[ChainClusterConfig] = None,
        daemon_url: Optional[str] = None,
        explorer_url: Optional[str] = None,
        rps: float = DEFAULT_RPS,
    ) -> None:
        self._config = config or load_config()

        _daemon_url = daemon_url or DEFAULT_DAEMON_URL
        _explorer_url = explorer_url or DEFAULT_EXPLORER_URL

        self._daemon = RateLimitedSession(
            base_url=_daemon_url,
            rps=rps,
        )
        self._explorer = RateLimitedSession(
            base_url=_explorer_url,
            rps=rps,
        )

        logger.info(
            "MoneroAdapter initialised -- daemon=%s  explorer=%s  rps=%.1f",
            _daemon_url,
            _explorer_url,
            rps,
        )

    # ---- address helpers -------------------------------------------------

    def normalize_address(self, address: str) -> str:
        """Validate and return a Monero address in canonical form.

        Monero addresses are case-sensitive Base58 strings.  They are
        returned as-is after format validation.

        Address types:

        - **Standard** (95 chars, prefix ``4``): default wallet address.
        - **Subaddress** (95 chars, prefix ``8``): privacy-preserving
          sub-account address.
        - **Integrated** (106 chars, prefix ``4``): standard address with
          an embedded 8-byte payment ID.

        Raises
        ------
        ValueError
            If the address does not match any recognised Monero format.
        """
        if not isinstance(address, str) or not address.strip():
            raise ValueError("Address must be a non-empty string")

        addr = address.strip()

        if not _is_valid_monero_address(addr):
            raise ValueError(
                f"Invalid Monero address: {addr!r} -- "
                "expected 95-char address starting with '4' (standard) or "
                "'8' (subaddress), or 106-char integrated address starting "
                "with '4'."
            )
        return addr

    # ---- single transaction ----------------------------------------------

    def get_transaction(self, txid: str) -> dict:
        """Fetch a Monero transaction by its hex hash and return a
        normalised dict.

        The adapter first tries the daemon's ``/get_transactions`` endpoint
        (which returns full ring-member and key-image data).  On failure it
        falls back to the xmrchain.net API which returns a pre-parsed
        representation.

        Returns
        -------
        dict
            Normalised transaction with keys:

            - ``txid`` -- the transaction hash
            - ``block_height`` -- block height (None if unconfirmed)
            - ``block_time`` -- block timestamp (None if unconfirmed)
            - ``key_images`` -- list of key image hex strings (one per input)
            - ``ring_members`` -- list of lists; for each input, the
              possible source output public keys (the ring)
            - ``outputs`` -- list of dicts with stealth-address output info
            - ``fee`` -- transaction fee in piconero
            - ``tx_extra`` -- hex-encoded extra data field
            - ``rct_type`` -- RingCT type integer (0 = none, else RingCT)
            - ``inputs`` -- generic input list for adapter compatibility
            - ``outputs_generic`` -- generic output list for compatibility

        Note
        ----
        Because Monero hides real inputs behind ring signatures, the
        ``inputs`` field does **not** contain the actual source address or
        amount.  Instead it contains key images and ring-member references.
        This is fundamentally different from Bitcoin's transparent inputs.
        """
        txid = txid.strip().lower()
        if not _TX_HASH_RE.match(txid):
            raise ValueError(f"Invalid Monero transaction hash: {txid!r}")

        # --- primary: daemon /get_transactions endpoint ---
        try:
            return self._fetch_tx_from_daemon(txid)
        except Exception as exc:
            logger.debug(
                "Daemon /get_transactions failed for %s: %s -- trying explorer",
                txid,
                exc,
            )

        # --- fallback: xmrchain.net explorer API ---
        try:
            return self._fetch_tx_from_explorer(txid)
        except Exception as exc:
            raise RuntimeError(
                f"Both daemon and explorer failed to fetch Monero tx {txid}: {exc}"
            ) from exc

    # ---- address transactions (NOT POSSIBLE) -----------------------------

    def get_address_transactions(self, address: str, limit: int = 50) -> list[dict]:
        """Return transactions for a Monero address.

        .. warning::

            **This is not possible in Monero without the wallet's private
            view key.**  Monero uses one-time stealth addresses for every
            output, so there is no way to scan the blockchain for
            transactions belonging to a particular public address without
            the corresponding view key.

            This method always returns an empty list and logs a warning.

        Parameters
        ----------
        address :
            A Monero address (validated but not usable for on-chain queries).
        limit :
            Ignored.

        Returns
        -------
        list[dict]
            Always ``[]``.
        """
        self.normalize_address(address)  # validate format
        logger.warning(
            "MoneroAdapter.get_address_transactions() called for %s... -- "
            "this is not possible without the wallet's private view key. "
            "Monero uses stealth addresses; on-chain outputs cannot be "
            "linked to a public address without cryptographic access. "
            "Returning empty list.",
            address[:12],
        )
        return []

    # ---- UTXOs (NOT POSSIBLE) --------------------------------------------

    def get_utxos(self, address: str) -> list[dict]:
        """Return unspent outputs for a Monero address.

        .. warning::

            **Not possible without the wallet's private view key.**
            See :meth:`get_address_transactions` for details.

        Returns
        -------
        list[dict]
            Always ``[]``.
        """
        logger.warning(
            "MoneroAdapter.get_utxos() called -- not possible without "
            "the wallet's private view key. Returning empty list."
        )
        return []

    # ---- block info ------------------------------------------------------

    def get_block(self, block_id: int | str) -> dict:
        """Fetch block metadata by height.

        Uses the daemon ``get_block`` JSON-RPC method (primary) with
        fallback to the xmrchain.net explorer.

        Parameters
        ----------
        block_id :
            Block height (integer) or block hash (64-char hex string).

        Returns
        -------
        dict
            Keys: ``hash``, ``height``, ``timestamp``, ``tx_count``,
            ``tx_hashes``, ``size``, ``difficulty``, ``reward``,
            ``previous_block_hash``.
        """
        # --- primary: daemon JSON-RPC ---
        try:
            return self._fetch_block_from_daemon(block_id)
        except Exception as exc:
            logger.debug(
                "Daemon get_block failed for %s: %s -- trying explorer",
                block_id,
                exc,
            )

        # --- fallback: xmrchain.net ---
        try:
            return self._fetch_block_from_explorer(block_id)
        except Exception as exc:
            raise RuntimeError(
                f"Both daemon and explorer failed to fetch Monero block "
                f"{block_id}: {exc}"
            ) from exc

    # ---- address info (NOT POSSIBLE) ------------------------------------

    def get_address_info(self, address: str) -> dict:
        """Return minimal information for a Monero address.

        .. warning::

            **Not possible without the wallet's private view key.**
            On-chain balance, transaction count, and history cannot be
            determined from the public address alone.

        Returns
        -------
        dict
            Minimal dict with the address, its type classification, and
            an explicit note about the privacy limitation.
        """
        addr = self.normalize_address(address)
        addr_type = _classify_address(addr)
        logger.warning(
            "MoneroAdapter.get_address_info() called for %s... -- "
            "balance and transaction data are not available without "
            "the wallet's private view key.",
            addr[:12],
        )
        return {
            "address": addr,
            "address_type": addr_type,
            "chain": "monero",
            "note": (
                "Monero address info is not available without the wallet's "
                "private view key. Stealth addresses prevent on-chain "
                "linkage between public addresses and transaction outputs."
            ),
            "tx_count": None,
            "balance": None,
        }

    # ---- batch fetch -----------------------------------------------------

    def get_transaction_batch(self, txids: list[str]) -> list[dict]:
        """Fetch multiple Monero transactions sequentially.

        The daemon's ``/get_transactions`` endpoint supports batching
        natively (multiple hashes in one request).  We attempt a single
        batch call first; on failure we fall back to individual fetches.
        """
        # Try native batch via daemon.
        try:
            return self._fetch_tx_batch_from_daemon(txids)
        except Exception as exc:
            logger.debug(
                "Batch daemon fetch failed (%s), falling back to individual",
                exc,
            )

        # Individual fallback.
        results: list[dict] = []
        for txid in txids:
            try:
                results.append(self.get_transaction(txid))
            except Exception as exc:
                logger.warning("Failed to fetch Monero tx %s: %s", txid, exc)
        return results

    # ---- chain height helper ---------------------------------------------

    def get_chain_height(self) -> int:
        """Return the current chain height from the daemon.

        Uses the ``get_block_count`` JSON-RPC method.
        """
        payload = {
            "jsonrpc": "2.0",
            "id": "0",
            "method": "get_block_count",
        }
        resp = self._daemon.post("/json_rpc", json=payload)
        resp.raise_for_status()
        data = resp.json()
        result = data.get("result", {})
        count = result.get("count", 0)
        if count == 0:
            raise RuntimeError("get_block_count returned 0")
        return count

    # ---- node info -------------------------------------------------------

    def get_node_info(self) -> dict:
        """Return daemon node information via the ``get_info`` RPC method.

        Useful for diagnostics and confirming connectivity.
        """
        payload = {
            "jsonrpc": "2.0",
            "id": "0",
            "method": "get_info",
        }
        resp = self._daemon.post("/json_rpc", json=payload)
        resp.raise_for_status()
        data = resp.json()
        result = data.get("result", {})
        return {
            "height": result.get("height"),
            "difficulty": result.get("difficulty"),
            "tx_count": result.get("tx_count"),
            "tx_pool_size": result.get("tx_pool_size"),
            "version": result.get("version"),
            "outgoing_connections": result.get("outgoing_connections_count"),
            "incoming_connections": result.get("incoming_connections_count"),
            "synchronized": result.get("synchronized", False),
            "network_type": result.get("nettype", "mainnet"),
        }

    # =====================================================================
    # Internal: daemon fetch methods
    # =====================================================================

    def _fetch_tx_from_daemon(self, txid: str) -> dict:
        """Fetch a single transaction from the daemon ``/get_transactions``
        endpoint and normalise it.

        The ``/get_transactions`` endpoint is NOT a JSON-RPC method -- it
        is a plain POST endpoint on the daemon that accepts::

            {"txs_hashes": ["<hex>", ...], "decode_as_json": true}

        and returns the raw transaction data including ring members, key
        images, and outputs.
        """
        payload = {
            "txs_hashes": [txid],
            "decode_as_json": True,
        }
        resp = self._daemon.post("/get_transactions", json=payload)
        resp.raise_for_status()
        data = resp.json()

        if data.get("status") != "OK":
            raise RuntimeError(
                f"Daemon /get_transactions returned status: "
                f"{data.get('status', 'unknown')}"
            )

        txs_list = data.get("txs", [])
        if not txs_list:
            raise RuntimeError(f"Transaction {txid} not found on daemon")

        raw_tx = txs_list[0]
        return self._normalize_daemon_tx(raw_tx, txid)

    def _fetch_tx_batch_from_daemon(self, txids: list[str]) -> list[dict]:
        """Batch-fetch multiple transactions from the daemon in a single
        ``/get_transactions`` call.
        """
        clean_ids = [t.strip().lower() for t in txids]
        payload = {
            "txs_hashes": clean_ids,
            "decode_as_json": True,
        }
        resp = self._daemon.post("/get_transactions", json=payload)
        resp.raise_for_status()
        data = resp.json()

        if data.get("status") != "OK":
            raise RuntimeError(
                f"Daemon batch /get_transactions returned status: "
                f"{data.get('status', 'unknown')}"
            )

        results: list[dict] = []
        for i, raw_tx in enumerate(data.get("txs", [])):
            try:
                txid = raw_tx.get("tx_hash", clean_ids[i] if i < len(clean_ids) else "")
                results.append(self._normalize_daemon_tx(raw_tx, txid))
            except Exception as exc:
                logger.warning("Failed to normalise batched tx %d: %s", i, exc)

        return results

    def _normalize_daemon_tx(self, raw_tx: dict, txid: str) -> dict:
        """Normalise a raw transaction dict from the daemon's
        ``/get_transactions`` response.

        The daemon returns the decoded JSON representation in the
        ``as_json`` field (a JSON string that must be parsed again).
        """
        # Parse the embedded JSON string if present.
        tx_json_str = raw_tx.get("as_json", "")
        if tx_json_str and isinstance(tx_json_str, str):
            try:
                tx_data = json.loads(tx_json_str)
            except json.JSONDecodeError:
                tx_data = {}
        else:
            tx_data = {}

        # Extract block info.
        block_height = raw_tx.get("block_height")
        block_timestamp = raw_tx.get("block_timestamp")
        in_pool = raw_tx.get("in_pool", False)

        if in_pool:
            block_height = None
            block_timestamp = None

        # Extract key images from inputs (vin).
        key_images: list[str] = []
        ring_members: list[list[dict]] = []
        generic_inputs: list[dict] = []

        for vin_entry in tx_data.get("vin", []):
            key_info = vin_entry.get("key", {})
            ki = key_info.get("k_image", "")
            if ki:
                key_images.append(ki)

            # Ring member offsets -- these are relative offsets into the
            # global output index.  The real output is hidden among these.
            offsets = key_info.get("key_offsets", [])
            amount = key_info.get("amount", 0)

            # Convert relative offsets to absolute indices.
            absolute_indices: list[int] = []
            running = 0
            for offset in offsets:
                running += offset
                absolute_indices.append(running)

            members = [
                {"global_output_index": idx, "relative_offset": off}
                for idx, off in zip(absolute_indices, offsets)
            ]
            ring_members.append(members)

            generic_inputs.append({
                "key_image": ki,
                "amount": amount,
                "ring_size": len(offsets),
                "ring_member_indices": absolute_indices,
            })

        # Extract outputs (vout).
        outputs: list[dict] = []
        generic_outputs: list[dict] = []

        for vout_entry in tx_data.get("vout", []):
            target = vout_entry.get("target", {})
            # Post-RingCT outputs use "tagged_key" or "key".
            stealth_key = ""
            if "tagged_key" in target:
                stealth_key = target["tagged_key"].get("key", "")
            elif "key" in target:
                if isinstance(target["key"], str):
                    stealth_key = target["key"]
                elif isinstance(target["key"], dict):
                    stealth_key = target["key"].get("key", "")

            amount = vout_entry.get("amount", 0)

            outputs.append({
                "stealth_address": stealth_key,
                "amount": amount,  # 0 for RingCT transactions
            })
            generic_outputs.append({
                "address": stealth_key,  # stealth address (one-time key)
                "value": amount,
                "script_type": "stealth",
            })

        # Extract fee and RingCT type.
        rct_signatures = tx_data.get("rct_signatures", {})
        fee = rct_signatures.get("txnFee", 0)
        rct_type = rct_signatures.get("type", 0)

        # tx_extra.
        tx_extra = tx_data.get("extra", [])
        tx_extra_hex = ""
        if isinstance(tx_extra, list):
            try:
                tx_extra_hex = bytes(tx_extra).hex()
            except (ValueError, TypeError):
                tx_extra_hex = str(tx_extra)
        elif isinstance(tx_extra, str):
            tx_extra_hex = tx_extra

        return {
            "txid": raw_tx.get("tx_hash", txid),
            "block_height": block_height,
            "block_time": block_timestamp,
            "key_images": key_images,
            "ring_members": ring_members,
            "outputs": outputs,
            "fee": fee,
            "tx_extra": tx_extra_hex,
            "rct_type": rct_type,
            "inputs": generic_inputs,
            "outputs_generic": generic_outputs,
            "in_pool": in_pool,
            "chain": "monero",
        }

    # =====================================================================
    # Internal: explorer fetch methods
    # =====================================================================

    def _fetch_tx_from_explorer(self, txid: str) -> dict:
        """Fetch a transaction from the xmrchain.net API and normalise it.

        ``GET /api/transaction/{txhash}`` returns a pre-parsed transaction
        with decoded ring members, key images, and output data.
        """
        resp = self._explorer.get(f"/api/transaction/{txid}")
        resp.raise_for_status()

        if resp.status_code != 200:
            raise RuntimeError(
                f"xmrchain.net returned HTTP {resp.status_code} for tx {txid}"
            )

        data = resp.json()
        if data.get("status") == "fail":
            raise RuntimeError(
                f"xmrchain.net returned failure for tx {txid}: "
                f"{data.get('message', 'unknown error')}"
            )

        tx_data = data.get("data", data)
        return self._normalize_explorer_tx(tx_data, txid)

    def _normalize_explorer_tx(self, tx_data: dict, txid: str) -> dict:
        """Normalise a transaction from the xmrchain.net API format."""
        block_height = tx_data.get("block_height")
        block_time = tx_data.get("timestamp", tx_data.get("block_timestamp"))

        # Key images and ring members from explorer format.
        key_images: list[str] = []
        ring_members: list[list[dict]] = []
        generic_inputs: list[dict] = []

        for inp in tx_data.get("inputs", []):
            ki = inp.get("key_image", "")
            if ki:
                key_images.append(ki)

            mixins = inp.get("mixins", inp.get("ring_members", []))
            members = []
            for mixin in mixins:
                if isinstance(mixin, dict):
                    members.append({
                        "public_key": mixin.get("public_key", ""),
                        "block_height": mixin.get("block_no", mixin.get("height")),
                    })
                elif isinstance(mixin, str):
                    members.append({"public_key": mixin})

            ring_members.append(members)
            generic_inputs.append({
                "key_image": ki,
                "amount": inp.get("amount", 0),
                "ring_size": len(members),
            })

        # Outputs.
        outputs: list[dict] = []
        generic_outputs: list[dict] = []

        for out in tx_data.get("outputs", []):
            stealth_key = out.get("public_key", out.get("stealth_address", ""))
            amount = out.get("amount", 0)
            outputs.append({
                "stealth_address": stealth_key,
                "amount": amount,
            })
            generic_outputs.append({
                "address": stealth_key,
                "value": amount,
                "script_type": "stealth",
            })

        fee = tx_data.get("tx_fee", tx_data.get("fee", 0))
        rct_type = tx_data.get("rct_type", 0)
        tx_extra = tx_data.get("extra", tx_data.get("tx_extra", ""))

        return {
            "txid": tx_data.get("tx_hash", txid),
            "block_height": block_height,
            "block_time": block_time,
            "key_images": key_images,
            "ring_members": ring_members,
            "outputs": outputs,
            "fee": fee,
            "tx_extra": tx_extra if isinstance(tx_extra, str) else str(tx_extra),
            "rct_type": rct_type,
            "inputs": generic_inputs,
            "outputs_generic": generic_outputs,
            "in_pool": False,
            "chain": "monero",
        }

    # =====================================================================
    # Internal: block fetch methods
    # =====================================================================

    def _fetch_block_from_daemon(self, block_id: int | str) -> dict:
        """Fetch a block from the daemon via the ``get_block`` JSON-RPC
        method.
        """
        params: dict[str, Any] = {}
        if isinstance(block_id, int) or (
            isinstance(block_id, str) and block_id.isdigit()
        ):
            params["height"] = int(block_id)
        else:
            params["hash"] = str(block_id).strip().lower()

        payload = {
            "jsonrpc": "2.0",
            "id": "0",
            "method": "get_block",
            "params": params,
        }
        resp = self._daemon.post("/json_rpc", json=payload)
        resp.raise_for_status()
        data = resp.json()

        if "error" in data:
            raise RuntimeError(
                f"Daemon get_block error: {data['error'].get('message', data['error'])}"
            )

        result = data.get("result", {})
        block_header = result.get("block_header", {})

        # Parse the block blob JSON for tx_hashes.
        blob_json_str = result.get("json", "")
        tx_hashes: list[str] = []
        if blob_json_str:
            try:
                blob_data = json.loads(blob_json_str)
                tx_hashes = blob_data.get("tx_hashes", [])
            except json.JSONDecodeError:
                pass

        return {
            "hash": block_header.get("hash", ""),
            "height": block_header.get("height"),
            "timestamp": block_header.get("timestamp"),
            "tx_count": block_header.get("num_txes", len(tx_hashes)),
            "tx_hashes": tx_hashes,
            "size": block_header.get("block_size", block_header.get("size", 0)),
            "difficulty": block_header.get("difficulty"),
            "reward": block_header.get("reward", 0),
            "previous_block_hash": block_header.get("prev_hash", ""),
        }

    def _fetch_block_from_explorer(self, block_id: int | str) -> dict:
        """Fetch a block from the xmrchain.net explorer API.

        ``GET /api/block/{height_or_hash}``
        """
        resp = self._explorer.get(f"/api/block/{block_id}")
        resp.raise_for_status()

        if resp.status_code != 200:
            raise RuntimeError(
                f"xmrchain.net returned HTTP {resp.status_code} for "
                f"block {block_id}"
            )

        data = resp.json()
        block_data = data.get("data", data)

        block_header = block_data.get("block_header", block_data)
        tx_hashes = block_data.get("txs", block_data.get("tx_hashes", []))

        # tx_hashes might be a list of dicts with a "tx_hash" key.
        if tx_hashes and isinstance(tx_hashes[0], dict):
            tx_hashes = [t.get("tx_hash", "") for t in tx_hashes]

        return {
            "hash": block_header.get("hash", ""),
            "height": block_header.get("height"),
            "timestamp": block_header.get("timestamp"),
            "tx_count": block_header.get("num_txes", len(tx_hashes)),
            "tx_hashes": tx_hashes,
            "size": block_header.get("block_size", block_header.get("size", 0)),
            "difficulty": block_header.get("difficulty"),
            "reward": block_header.get("reward", 0),
            "previous_block_hash": block_header.get("prev_hash", ""),
        }


# ---------------------------------------------------------------------------
# MoneroSampleAdapter -- offline / demo mode
# ---------------------------------------------------------------------------

class MoneroSampleAdapter(ChainAdapter):
    """Offline adapter that serves pre-recorded Monero data from local JSON
    files.

    This is useful for demos, tests, and development without hitting live
    daemon or explorer APIs.  The expected directory layout under
    *sample_data_dir* is::

        sample_data/
            monero/
                transactions/
                    <txhash>.json       -- individual transaction files
                blocks/
                    <height>.json       -- block metadata

    Note that address-centric files (``addresses/``) are intentionally
    omitted because Monero does not support address-based queries without
    a view key.

    Parameters
    ----------
    config :
        Optional configuration.  The ``sample_data_dir`` field controls
        where data is loaded from.
    sample_data_dir :
        Explicit override for the data directory.  Takes precedence over
        the config value when both are provided.
    """

    @property
    def chain_name(self) -> str:  # noqa: D401
        return "monero"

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
            self._base_dir = Path(sample_data_dir) / "monero"
        else:
            self._base_dir = Path(self._config.sample_data_dir) / "monero"

        self._tx_dir = self._base_dir / "transactions"
        self._block_dir = self._base_dir / "blocks"

        logger.info("MoneroSampleAdapter initialised -- data_dir=%s", self._base_dir)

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
        if not _is_valid_monero_address(addr):
            raise ValueError(f"Invalid Monero address: {addr!r}")
        return addr

    # ---- transaction -----------------------------------------------------

    def get_transaction(self, txid: str) -> dict:
        txid = txid.strip().lower()
        path = self._tx_dir / f"{txid}.json"
        return self._load_json(path)

    # ---- address transactions (NOT POSSIBLE) -----------------------------

    def get_address_transactions(self, address: str, limit: int = 50) -> list[dict]:
        """Always returns ``[]`` -- see :meth:`MoneroAdapter.get_address_transactions`."""
        logger.warning(
            "MoneroSampleAdapter.get_address_transactions() -- not possible "
            "without wallet view key. Returning empty list."
        )
        return []

    # ---- UTXOs (NOT POSSIBLE) --------------------------------------------

    def get_utxos(self, address: str) -> list[dict]:
        """Always returns ``[]`` -- see :meth:`MoneroAdapter.get_utxos`."""
        return []

    # ---- block -----------------------------------------------------------

    def get_block(self, block_id: int | str) -> dict:
        block_id_str = str(block_id).strip().lower()
        path = self._block_dir / f"{block_id_str}.json"
        return self._load_json(path)

    # ---- batch -----------------------------------------------------------

    def get_transaction_batch(self, txids: list[str]) -> list[dict]:
        results: list[dict] = []
        for txid in txids:
            try:
                results.append(self.get_transaction(txid))
            except FileNotFoundError:
                logger.warning("Sample data missing for Monero tx %s", txid)
        return results

    # ---- address info (NOT POSSIBLE) ------------------------------------

    def get_address_info(self, address: str) -> dict:
        addr = self.normalize_address(address)
        return {
            "address": addr,
            "address_type": _classify_address(addr),
            "chain": "monero",
            "note": (
                "Monero address info is not available without the wallet's "
                "private view key."
            ),
            "tx_count": None,
            "balance": None,
        }
