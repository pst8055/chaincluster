"""Sui blockchain adapter using the Sui JSON-RPC API.

This module provides two concrete adapters:

* **SuiAdapter** -- live adapter that queries the Sui mainnet fullnode
  JSON-RPC API at ``https://fullnode.mainnet.sui.io``.
* **SuiSampleAdapter** -- offline / demo adapter that reads pre-recorded
  transaction data from local JSON files so the clustering engine can be
  exercised without network access.

Both implement the :class:`~chaincluster.adapters.base.ChainAdapter` interface.

Sui Architecture Notes
----------------------
Sui uses an **object-based model** inspired by Move's resource-oriented design:

- Every piece of on-chain state is an **object** with a unique ID (32-byte
  hex, displayed as ``0x`` + 64 hex chars).
- Coins are objects of type ``0x2::coin::Coin<T>`` owned by an address.
- Addresses are 32-byte identifiers displayed as ``0x`` + 64 hex chars.
- Transactions consume **input objects** and produce **output objects** (or
  mutate existing ones).  This is conceptually similar to UTXO but at the
  object level rather than currency unit level.

SUI (the native token) is represented as ``Coin<0x2::sui::SUI>`` objects.
An address may own many SUI coin objects whose values can be merged or split.

Transaction identification:
- Each transaction is identified by a **digest** -- a base58-encoded hash.
- Transactions declare the objects they read/write, enabling parallel
  execution of non-conflicting transactions.

Move packages:
- Smart contracts are written in Move and deployed as **packages** (identified
  by object IDs).  Each package contains one or more **modules**, and each
  module exports **functions** that can be called in transactions.

API endpoint
------------
- Sui Mainnet JSON-RPC: https://fullnode.mainnet.sui.io

Rate limits
-----------
The public fullnode endpoint has moderate rate limits.  For production use
a dedicated RPC provider (e.g. Shinami, Blockeden, ZettaBlock) is recommended.

Protocol
--------
All calls use JSON-RPC 2.0 via HTTP POST.  Key methods:
    sui_getTransactionBlock, suix_queryTransactionBlocks,
    suix_getOwnedObjects, suix_getCoins, sui_getObject.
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

DEFAULT_RPC_URL = "https://fullnode.mainnet.sui.io"
DEFAULT_RPS = 10.0

# Sui addresses are 0x-prefixed 64-character hex strings (32 bytes).
# The special address 0x0 is padded to 0x0000...0000.
_SUI_ADDR_RE = re.compile(r"^0x[0-9a-fA-F]{1,64}$")

# SUI coin type
SUI_COIN_TYPE = "0x2::sui::SUI"

# Well-known framework packages
SUI_FRAMEWORK = "0x0000000000000000000000000000000000000000000000000000000000000002"
MOVE_STDLIB = "0x0000000000000000000000000000000000000000000000000000000000000001"
SUI_SYSTEM = "0x0000000000000000000000000000000000000000000000000000000000000003"

# MIST (smallest SUI unit) to SUI conversion: 1 SUI = 10^9 MIST
MIST = 1_000_000_000


def _is_valid_sui_address(address: str) -> bool:
    """Return True if *address* is a valid Sui address format.

    Sui addresses are 0x-prefixed hex strings up to 64 characters
    (32 bytes).  Shorter addresses are valid but should be zero-padded
    for canonical form.
    """
    return bool(_SUI_ADDR_RE.match(address))


def _normalize_sui_address(address: str) -> str:
    """Normalize a Sui address to the canonical 0x + 64 hex char form.

    Short-form addresses (e.g. ``0x2``) are zero-padded on the left to
    the full 64-character hex representation.

    Parameters
    ----------
    address:
        Sui address in any valid format.

    Returns
    -------
    str
        Canonical address: ``0x`` followed by exactly 64 lowercase hex chars.

    Raises
    ------
    ValueError
        If the address does not match the expected format.
    """
    if not _is_valid_sui_address(address):
        raise ValueError(
            f"Invalid Sui address: {address!r}. "
            "Expected 0x-prefixed hex string (up to 64 chars)."
        )

    # Remove 0x prefix, pad to 64 chars, lowercase
    hex_part = address[2:].lower()
    padded = hex_part.zfill(64)
    return f"0x{padded}"


# ---------------------------------------------------------------------------
# SuiAdapter -- live network adapter
# ---------------------------------------------------------------------------

class SuiAdapter(ChainAdapter):
    """Live Sui adapter backed by JSON-RPC 2.0 over HTTP POST.

    Parameters
    ----------
    config:
        Optional :class:`ChainClusterConfig`.  When *None*, the default
        configuration is loaded via :func:`load_config`.
    rpc_url:
        Explicit override for the RPC endpoint URL.  Takes precedence
        over the config value.
    rps:
        Requests-per-second rate limit for the RPC endpoint.
    """

    # ---- ChainAdapter identity -------------------------------------------

    @property
    def chain_name(self) -> str:  # noqa: D401
        return "sui"

    @property
    def is_available(self) -> bool:
        """Check reachability by requesting the latest checkpoint."""
        try:
            result = self._rpc_call("sui_getLatestCheckpointSequenceNumber", [])
            return isinstance(result, (int, str))
        except Exception:
            return False

    # ---- construction ----------------------------------------------------

    def __init__(
        self,
        config: Optional[ChainClusterConfig] = None,
        rpc_url: Optional[str] = None,
        rps: Optional[float] = None,
    ) -> None:
        self._config = config or load_config()

        url = rpc_url or getattr(self._config.api, "sui_rpc_url", DEFAULT_RPC_URL)
        rate = rps or getattr(self._config.api, "sui_rps", DEFAULT_RPS)

        self._session = RateLimitedSession(
            base_url=url,
            rps=rate,
        )
        self._rpc_id = 0

        logger.info(
            "SuiAdapter initialised -- rpc=%s  rps=%.1f",
            url,
            rate,
        )

    # ---- JSON-RPC transport ----------------------------------------------

    def _next_id(self) -> int:
        """Generate a monotonically increasing JSON-RPC request id."""
        self._rpc_id += 1
        return self._rpc_id

    def _rpc_call(self, method: str, params: list) -> Any:
        """Execute a single JSON-RPC 2.0 call and return the ``result`` field.

        Raises
        ------
        RuntimeError
            On RPC-level errors (non-200 status or JSON-RPC error object).
        """
        payload = {
            "jsonrpc": "2.0",
            "id": self._next_id(),
            "method": method,
            "params": params,
        }

        resp = self._session.post("", json=payload)

        if resp.status_code == 429:
            logger.warning("Sui RPC rate limit hit (429), backing off...")
            time.sleep(2)
            return self._rpc_call(method, params)

        if resp.status_code != 200:
            raise RuntimeError(
                f"Sui RPC returned HTTP {resp.status_code} for {method}"
            )

        data = resp.json()

        if "error" in data and data["error"]:
            err = data["error"]
            code = err.get("code", "?")
            msg = err.get("message", str(err))
            raise RuntimeError(f"Sui RPC error {code}: {msg}")

        return data.get("result")

    def _rpc_batch(self, calls: List[tuple]) -> List[Any]:
        """Execute a JSON-RPC batch request.

        Parameters
        ----------
        calls:
            List of ``(method, params)`` tuples.

        Returns
        -------
        list
            Ordered list of ``result`` values (None for failures).
        """
        if not calls:
            return []

        payloads = []
        for method, params in calls:
            payloads.append({
                "jsonrpc": "2.0",
                "id": self._next_id(),
                "method": method,
                "params": params,
            })

        resp = self._session.post("", json=payloads)

        if resp.status_code != 200:
            logger.error("Batch RPC returned HTTP %d", resp.status_code)
            return [None] * len(calls)

        data = resp.json()

        if isinstance(data, list):
            result_map = {}
            for item in data:
                rid = item.get("id")
                if "error" in item and item["error"]:
                    logger.debug("Batch item %s error: %s", rid, item["error"])
                    result_map[rid] = None
                else:
                    result_map[rid] = item.get("result")

            results = []
            for payload in payloads:
                results.append(result_map.get(payload["id"]))
            return results

        return [data.get("result")]

    # ---- address helpers -------------------------------------------------

    def normalize_address(self, address: str) -> str:
        """Validate and return the canonical form of a Sui address.

        Sui addresses are 0x-prefixed 32-byte (64 hex char) identifiers.
        Short-form addresses are zero-padded to the canonical length.

        Parameters
        ----------
        address:
            Sui address string.

        Returns
        -------
        str
            Canonical ``0x`` + 64 lowercase hex chars.

        Raises
        ------
        ValueError
            If the address does not match the expected hex format.
        """
        if not isinstance(address, str) or not address.strip():
            raise ValueError("Address must be a non-empty string")

        return _normalize_sui_address(address.strip())

    # ---- single transaction ----------------------------------------------

    def get_transaction(self, txid: str) -> dict:
        """Fetch a transaction by its digest and return a normalised dict.

        Uses ``sui_getTransactionBlock`` with all show options enabled to
        obtain full transaction data including inputs, effects, events,
        and object changes.

        Parameters
        ----------
        txid:
            Transaction digest (base58-encoded hash).

        Returns
        -------
        dict
            Normalised transaction with keys: ``txid``, ``timestamp``,
            ``sender``, ``gas_used``, ``status``, ``inputs``, ``outputs``,
            ``events``, ``object_changes``, ``move_calls``, ``commands``.
        """
        txid = txid.strip()

        raw = self._rpc_call("sui_getTransactionBlock", [
            txid,
            {
                "showInput": True,
                "showEffects": True,
                "showEvents": True,
                "showObjectChanges": True,
                "showBalanceChanges": True,
            },
        ])

        if not raw:
            return {}

        return self._normalize_tx(txid, raw)

    # ---- address transactions --------------------------------------------

    def get_address_transactions(
        self, address: str, limit: int = 50
    ) -> list[dict]:
        """Return up to *limit* transactions involving *address*.

        Uses ``suix_queryTransactionBlocks`` with a ``FromAddress`` filter
        to find transactions sent by the address, then optionally also
        queries ``ToAddress`` to find incoming transactions.

        Parameters
        ----------
        address:
            Sui address in any valid format.
        limit:
            Maximum number of transactions to return.

        Returns
        -------
        list[dict]
            List of normalised transaction dicts.
        """
        address = self.normalize_address(address)

        all_txs: list[dict] = []
        seen_digests: set = set()

        # Fetch transactions FROM this address
        from_txs = self._query_transaction_blocks(
            {"FromAddress": address},
            limit=limit,
        )
        for tx in from_txs:
            digest = tx.get("txid", "")
            if digest not in seen_digests:
                seen_digests.add(digest)
                all_txs.append(tx)

        # Fetch transactions TO this address if we need more
        remaining = limit - len(all_txs)
        if remaining > 0:
            to_txs = self._query_transaction_blocks(
                {"ToAddress": address},
                limit=remaining,
            )
            for tx in to_txs:
                digest = tx.get("txid", "")
                if digest not in seen_digests:
                    seen_digests.add(digest)
                    all_txs.append(tx)

        # Sort by timestamp (most recent first)
        all_txs.sort(
            key=lambda t: t.get("timestamp", 0) or 0,
            reverse=True,
        )

        return all_txs[:limit]

    def _query_transaction_blocks(
        self,
        query_filter: dict,
        limit: int = 50,
    ) -> list[dict]:
        """Internal helper to query transaction blocks with pagination.

        Parameters
        ----------
        query_filter:
            Filter dict for ``suix_queryTransactionBlocks`` (e.g.
            ``{"FromAddress": "0x..."}``).
        limit:
            Maximum number of transactions to return.

        Returns
        -------
        list[dict]
            Normalised transaction dicts.
        """
        all_txs: list[dict] = []
        cursor: Optional[str] = None
        remaining = limit

        while remaining > 0:
            batch_size = min(remaining, 50)  # Sui max per request

            result = self._rpc_call("suix_queryTransactionBlocks", [
                {"filter": query_filter},
                cursor,
                batch_size,
                True,  # descending order (most recent first)
            ])

            if not result or not isinstance(result, dict):
                break

            data_list = result.get("data", [])
            if not data_list:
                break

            # Batch-fetch full transaction details
            digests = [
                item.get("digest", "") for item in data_list if item.get("digest")
            ]

            if digests:
                calls = [
                    ("sui_getTransactionBlock", [
                        digest,
                        {
                            "showInput": True,
                            "showEffects": True,
                            "showEvents": True,
                            "showObjectChanges": True,
                            "showBalanceChanges": True,
                        },
                    ])
                    for digest in digests
                ]

                batch_size_rpc = 10
                for i in range(0, len(calls), batch_size_rpc):
                    batch = calls[i:i + batch_size_rpc]
                    batch_results = self._rpc_batch(batch)

                    for digest, raw in zip(
                        digests[i:i + batch_size_rpc], batch_results
                    ):
                        if raw:
                            try:
                                all_txs.append(self._normalize_tx(digest, raw))
                            except Exception as exc:
                                logger.debug(
                                    "Failed to normalize Sui tx %s: %s",
                                    digest, exc,
                                )

            remaining -= len(data_list)

            # Check for more pages
            if not result.get("hasNextPage"):
                break
            cursor = result.get("nextCursor")
            if not cursor:
                break

        return all_txs

    # ---- UTXOs / Coin objects --------------------------------------------

    def get_utxos(self, address: str) -> list[dict]:
        """Fetch SUI coin objects owned by *address*.

        In Sui's object model, coins are ``Coin<0x2::sui::SUI>`` objects.
        Each coin object has a balance value.  This is analogous to UTXOs
        in Bitcoin -- each coin object is an independent "unit" of value
        that must be consumed or merged in transactions.

        Uses ``suix_getCoins`` to enumerate all SUI coin objects owned by
        the address.

        Returns
        -------
        list[dict]
            List of coin objects with keys: ``object_id``, ``version``,
            ``digest``, ``balance``, ``coin_type``, ``previous_transaction``.
        """
        address = self.normalize_address(address)

        all_coins: list[dict] = []
        cursor: Optional[str] = None

        while True:
            result = self._rpc_call("suix_getCoins", [
                address,
                SUI_COIN_TYPE,
                cursor,
                50,  # max per page
            ])

            if not result or not isinstance(result, dict):
                break

            data_list = result.get("data", [])
            for coin in data_list:
                all_coins.append({
                    "object_id": coin.get("coinObjectId", ""),
                    "version": coin.get("version", ""),
                    "digest": coin.get("digest", ""),
                    "balance": int(coin.get("balance", 0)),
                    "coin_type": coin.get("coinType", SUI_COIN_TYPE),
                    "previous_transaction": coin.get("previousTransaction", ""),
                })

            if not result.get("hasNextPage"):
                break
            cursor = result.get("nextCursor")
            if not cursor:
                break

        return all_coins

    def get_owned_objects(
        self,
        address: str,
        object_type: Optional[str] = None,
        limit: int = 50,
    ) -> list[dict]:
        """Fetch objects owned by *address*, optionally filtered by type.

        Uses ``suix_getOwnedObjects`` with optional ``StructType`` filter.

        Parameters
        ----------
        address:
            Owner address.
        object_type:
            Optional Move struct type to filter by (e.g.
            ``0x2::coin::Coin<0x2::sui::SUI>``).
        limit:
            Maximum number of objects to return.

        Returns
        -------
        list[dict]
            List of object summaries with keys: ``object_id``, ``version``,
            ``digest``, ``type``, ``owner``.
        """
        address = self.normalize_address(address)

        query: Dict[str, Any] = {}
        if object_type:
            query["filter"] = {"StructType": object_type}
        query["options"] = {
            "showType": True,
            "showOwner": True,
        }

        all_objects: list[dict] = []
        cursor: Optional[str] = None

        while len(all_objects) < limit:
            batch_size = min(limit - len(all_objects), 50)

            result = self._rpc_call("suix_getOwnedObjects", [
                address,
                query,
                cursor,
                batch_size,
            ])

            if not result or not isinstance(result, dict):
                break

            data_list = result.get("data", [])
            for item in data_list:
                obj_data = item.get("data", {})
                if not obj_data:
                    continue
                all_objects.append({
                    "object_id": obj_data.get("objectId", ""),
                    "version": obj_data.get("version", ""),
                    "digest": obj_data.get("digest", ""),
                    "type": obj_data.get("type", ""),
                    "owner": obj_data.get("owner", {}),
                })

            if not result.get("hasNextPage"):
                break
            cursor = result.get("nextCursor")
            if not cursor:
                break

        return all_objects[:limit]

    # ---- block info ------------------------------------------------------

    def get_block(self, block_id) -> dict:
        """Fetch checkpoint information by sequence number.

        In Sui, the equivalent of a "block" is a **checkpoint** -- an
        ordered collection of certified transaction effects.

        Parameters
        ----------
        block_id:
            Checkpoint sequence number.

        Returns
        -------
        dict
            Checkpoint metadata including ``sequence_number``, ``digest``,
            ``timestamp``, ``epoch``, ``tx_count``.
        """
        seq = str(block_id)

        raw = self._rpc_call("sui_getCheckpoint", [seq])

        if not raw or not isinstance(raw, dict):
            return {}

        return {
            "sequence_number": raw.get("sequenceNumber", seq),
            "digest": raw.get("digest", ""),
            "timestamp": raw.get("timestampMs", 0),
            "epoch": raw.get("epoch", ""),
            "previous_digest": raw.get("previousDigest", ""),
            "tx_count": len(raw.get("transactions", [])),
            "network_total_transactions": raw.get("networkTotalTransactions", 0),
            "epoch_rolling_gas_cost_summary": raw.get("epochRollingGasCostSummary", {}),
        }

    # ---- address info ----------------------------------------------------

    def get_address_info(self, address: str) -> dict:
        """Return balance and owned object summary for *address*.

        Combines ``suix_getBalance`` for the SUI balance with
        ``suix_getAllBalances`` for token balances.

        Returns
        -------
        dict
            Keys: ``address``, ``balance_mist``, ``balance_sui``,
            ``coin_object_count``, ``all_balances``.
        """
        address = self.normalize_address(address)

        # Get SUI balance
        try:
            sui_balance = self._rpc_call("suix_getBalance", [
                address,
                SUI_COIN_TYPE,
            ])
        except RuntimeError:
            sui_balance = None

        # Get all token balances
        try:
            all_balances = self._rpc_call("suix_getAllBalances", [address])
        except RuntimeError:
            all_balances = None

        balance_mist = 0
        coin_count = 0

        if sui_balance and isinstance(sui_balance, dict):
            balance_mist = int(sui_balance.get("totalBalance", 0))
            coin_count = int(sui_balance.get("coinObjectCount", 0))

        balance_entries = []
        if all_balances and isinstance(all_balances, list):
            for entry in all_balances:
                balance_entries.append({
                    "coin_type": entry.get("coinType", ""),
                    "total_balance": int(entry.get("totalBalance", 0)),
                    "coin_object_count": int(entry.get("coinObjectCount", 0)),
                })

        return {
            "address": address,
            "balance_mist": balance_mist,
            "balance_sui": balance_mist / MIST,
            "coin_object_count": coin_count,
            "all_balances": balance_entries,
        }

    # ---- object info -----------------------------------------------------

    def get_object(self, object_id: str) -> dict:
        """Fetch a single object by its ID.

        Uses ``sui_getObject`` with display, content, and owner options.

        Parameters
        ----------
        object_id:
            The object ID (0x-prefixed hex).

        Returns
        -------
        dict
            Object data including ``object_id``, ``version``, ``type``,
            ``owner``, ``content``.
        """
        object_id = _normalize_sui_address(object_id)

        raw = self._rpc_call("sui_getObject", [
            object_id,
            {
                "showType": True,
                "showOwner": True,
                "showContent": True,
                "showDisplay": True,
                "showPreviousTransaction": True,
            },
        ])

        if not raw or not isinstance(raw, dict):
            return {}

        data = raw.get("data", {})
        if not data:
            error = raw.get("error", {})
            if error:
                logger.debug("Object %s error: %s", object_id, error)
            return {}

        return {
            "object_id": data.get("objectId", object_id),
            "version": data.get("version", ""),
            "digest": data.get("digest", ""),
            "type": data.get("type", ""),
            "owner": data.get("owner", {}),
            "content": data.get("content", {}),
            "display": data.get("display", {}),
            "previous_transaction": data.get("previousTransaction", ""),
        }

    # ---- batch fetch (override) ------------------------------------------

    def get_transaction_batch(self, txids: list[str]) -> list[dict]:
        """Fetch multiple transactions using batched RPC calls.

        Failed fetches are logged and skipped rather than raising.
        """
        calls = [
            ("sui_getTransactionBlock", [
                txid.strip(),
                {
                    "showInput": True,
                    "showEffects": True,
                    "showEvents": True,
                    "showObjectChanges": True,
                    "showBalanceChanges": True,
                },
            ])
            for txid in txids
        ]

        batch_size = 10
        results: list[dict] = []

        for i in range(0, len(calls), batch_size):
            batch = calls[i:i + batch_size]
            batch_results = self._rpc_batch(batch)

            for txid, raw in zip(txids[i:i + batch_size], batch_results):
                if raw:
                    try:
                        results.append(self._normalize_tx(txid.strip(), raw))
                    except Exception as exc:
                        logger.warning(
                            "Failed to normalize Sui tx %s: %s", txid, exc
                        )

        return results

    # ---- mempool ---------------------------------------------------------

    def get_mempool_txs(self, address: str) -> list[dict]:
        """Sui does not have a traditional mempool.  Always returns ``[]``."""
        return []

    # ---- internal: normalise raw tx --------------------------------------

    @staticmethod
    def _normalize_tx(digest: str, raw: dict) -> dict:
        """Convert a raw ``sui_getTransactionBlock`` response into the
        ChainCluster internal representation.

        The Sui RPC response has the shape::

            {
                "digest": "...",
                "timestampMs": "1700000000000",
                "transaction": {
                    "data": {
                        "sender": "0x...",
                        "gasData": {
                            "payment": [...],
                            "owner": "0x...",
                            "price": "1000",
                            "budget": "10000000",
                        },
                        "transaction": {
                            "kind": "ProgrammableTransaction",
                            "inputs": [...],
                            "transactions": [
                                {"MoveCall": {
                                    "package": "0x...",
                                    "module": "swap",
                                    "function": "swap_exact",
                                    "arguments": [...],
                                    "type_arguments": [...],
                                }},
                                ...
                            ],
                        },
                    },
                },
                "effects": {
                    "status": {"status": "success"},
                    "gasUsed": {
                        "computationCost": "...",
                        "storageCost": "...",
                        "storageRebate": "...",
                    },
                    "created": [{...}],
                    "mutated": [{...}],
                    "deleted": [{...}],
                },
                "events": [...],
                "objectChanges": [...],
                "balanceChanges": [...],
            }
        """
        tx_data = raw.get("transaction", {}).get("data", {})
        effects = raw.get("effects", {})
        events = raw.get("events", []) or []
        object_changes = raw.get("objectChanges", []) or []
        balance_changes = raw.get("balanceChanges", []) or []

        sender = tx_data.get("sender", "")

        # Gas information
        gas_data = tx_data.get("gasData", {})
        gas_used_raw = effects.get("gasUsed", {})
        computation_cost = int(gas_used_raw.get("computationCost", 0))
        storage_cost = int(gas_used_raw.get("storageCost", 0))
        storage_rebate = int(gas_used_raw.get("storageRebate", 0))
        total_gas = computation_cost + storage_cost - storage_rebate

        # Transaction status
        status_obj = effects.get("status", {})
        status = status_obj.get("status", "unknown")
        error_msg = status_obj.get("error", "")

        # Parse programmable transaction commands (Move calls)
        ptx = tx_data.get("transaction", {})
        tx_kind = ptx.get("kind", "")

        move_calls: list[dict] = []
        commands: list[dict] = []

        if tx_kind == "ProgrammableTransaction":
            for cmd in ptx.get("transactions", []):
                if isinstance(cmd, dict):
                    if "MoveCall" in cmd:
                        mc = cmd["MoveCall"]
                        move_calls.append({
                            "package": mc.get("package", ""),
                            "module": mc.get("module", ""),
                            "function": mc.get("function", ""),
                            "type_arguments": mc.get("type_arguments", []),
                        })
                        commands.append({
                            "type": "MoveCall",
                            "package": mc.get("package", ""),
                            "module": mc.get("module", ""),
                            "function": mc.get("function", ""),
                        })
                    elif "TransferObjects" in cmd:
                        commands.append({
                            "type": "TransferObjects",
                            "data": cmd["TransferObjects"],
                        })
                    elif "SplitCoins" in cmd:
                        commands.append({
                            "type": "SplitCoins",
                            "data": cmd["SplitCoins"],
                        })
                    elif "MergeCoins" in cmd:
                        commands.append({
                            "type": "MergeCoins",
                            "data": cmd["MergeCoins"],
                        })
                    elif "Publish" in cmd:
                        commands.append({
                            "type": "Publish",
                            "data": cmd["Publish"],
                        })
                    elif "MakeMoveVec" in cmd:
                        commands.append({
                            "type": "MakeMoveVec",
                            "data": cmd["MakeMoveVec"],
                        })
                    else:
                        commands.append({
                            "type": "Unknown",
                            "data": cmd,
                        })

        # Build inputs/outputs from balance changes
        inputs: list[dict] = []
        outputs: list[dict] = []

        for bc in balance_changes:
            owner = bc.get("owner", {})
            owner_addr = ""
            if isinstance(owner, dict):
                owner_addr = owner.get("AddressOwner", "")
            elif isinstance(owner, str):
                owner_addr = owner

            amount = int(bc.get("amount", 0))
            coin_type = bc.get("coinType", "")

            if amount < 0:
                inputs.append({
                    "address": owner_addr,
                    "value": abs(amount),
                    "coin_type": coin_type,
                })
            elif amount > 0:
                outputs.append({
                    "address": owner_addr,
                    "value": amount,
                    "coin_type": coin_type,
                })

        # Process object changes for ownership tracking
        created_objects: list[dict] = []
        mutated_objects: list[dict] = []
        deleted_objects: list[dict] = []

        for oc in object_changes:
            change_type = oc.get("type", "")
            obj_entry = {
                "object_id": oc.get("objectId", ""),
                "object_type": oc.get("objectType", ""),
                "version": oc.get("version", ""),
                "digest": oc.get("digest", ""),
                "sender": oc.get("sender", ""),
            }

            owner = oc.get("owner", {})
            if isinstance(owner, dict):
                obj_entry["owner"] = owner.get("AddressOwner", owner.get("ObjectOwner", ""))
            elif isinstance(owner, str):
                obj_entry["owner"] = owner

            if change_type == "created":
                created_objects.append(obj_entry)
            elif change_type == "mutated":
                obj_entry["previous_version"] = oc.get("previousVersion", "")
                mutated_objects.append(obj_entry)
            elif change_type == "deleted":
                deleted_objects.append(obj_entry)

        # Parse events
        parsed_events: list[dict] = []
        for event in events:
            parsed_events.append({
                "id": event.get("id", {}),
                "package_id": event.get("packageId", ""),
                "transaction_module": event.get("transactionModule", ""),
                "sender": event.get("sender", ""),
                "type": event.get("type", ""),
                "parsed_json": event.get("parsedJson", {}),
                "bcs": event.get("bcs", ""),
                "timestamp": event.get("timestampMs", ""),
            })

        # Collect all unique addresses
        addresses_involved: list[str] = []
        for addr in [sender]:
            if addr and addr not in addresses_involved:
                addresses_involved.append(addr)
        for entry in inputs + outputs:
            addr = entry.get("address", "")
            if addr and addr not in addresses_involved:
                addresses_involved.append(addr)
        for obj in created_objects + mutated_objects:
            owner = obj.get("owner", "")
            if owner and owner not in addresses_involved:
                addresses_involved.append(owner)

        # Timestamp: Sui provides milliseconds
        timestamp_ms = raw.get("timestampMs")
        block_time = int(timestamp_ms) // 1000 if timestamp_ms else 0

        return {
            "txid": digest,
            "digest": digest,
            "block_time": block_time,
            "timestamp_ms": int(timestamp_ms) if timestamp_ms else 0,
            "sender": sender,
            "gas_used": total_gas,
            "computation_cost": computation_cost,
            "storage_cost": storage_cost,
            "storage_rebate": storage_rebate,
            "gas_budget": int(gas_data.get("budget", 0)),
            "gas_price": int(gas_data.get("price", 0)),
            "status": status,
            "error": error_msg,
            "tx_kind": tx_kind,
            "inputs": inputs,
            "outputs": outputs,
            "move_calls": move_calls,
            "commands": commands,
            "events": parsed_events,
            "object_changes": {
                "created": created_objects,
                "mutated": mutated_objects,
                "deleted": deleted_objects,
            },
            "balance_changes": balance_changes,
            "addresses_involved": addresses_involved,
        }


# ---------------------------------------------------------------------------
# SuiSampleAdapter -- offline / demo mode
# ---------------------------------------------------------------------------

class SuiSampleAdapter(ChainAdapter):
    """Offline adapter that serves pre-recorded Sui data from local JSON files.

    This is useful for demos, tests, and development without hitting the
    live RPC endpoint.  The expected directory layout under
    *sample_data_dir* is::

        sample_data/
            sui/
                transactions/
                    <digest>.json
                addresses/
                    <address>.json
                objects/
                    <object_id>.json
                blocks/
                    <sequence_number>.json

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
        return "sui"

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
            self._base_dir = Path(sample_data_dir) / "sui"
        else:
            self._base_dir = Path(self._config.sample_data_dir) / "sui"

        self._tx_dir = self._base_dir / "transactions"
        self._addr_dir = self._base_dir / "addresses"
        self._obj_dir = self._base_dir / "objects"
        self._block_dir = self._base_dir / "blocks"

        logger.info(
            "SuiSampleAdapter initialised -- data_dir=%s", self._base_dir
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
        if not isinstance(address, str) or not address.strip():
            raise ValueError("Address must be a non-empty string")
        return _normalize_sui_address(address.strip())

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
        txs = data.get("transactions", data.get("txs", []))
        return txs[:limit]

    # ---- UTXOs (coin objects) --------------------------------------------

    def get_utxos(self, address: str) -> list[dict]:
        """Load pre-recorded SUI coin objects for *address*."""
        address = self.normalize_address(address)
        path = self._addr_dir / f"{address}.json"
        try:
            data = self._load_json(path)
        except FileNotFoundError:
            return []
        return data.get("coins", data.get("utxos", []))

    # ---- block -----------------------------------------------------------

    def get_block(self, block_id) -> dict:
        seq_str = str(block_id).strip()
        path = self._block_dir / f"{seq_str}.json"
        return self._load_json(path)

    # ---- address info ----------------------------------------------------

    def get_address_info(self, address: str) -> dict:
        address = self.normalize_address(address)
        path = self._addr_dir / f"{address}.json"
        try:
            data = self._load_json(path)
        except FileNotFoundError:
            return {
                "address": address,
                "balance_mist": 0,
                "balance_sui": 0.0,
                "coin_object_count": 0,
            }

        info = data.get("info", data.get("account_info", {}))
        balance = int(info.get("balance_mist", info.get("balance", 0)))
        return {
            "address": address,
            "balance_mist": balance,
            "balance_sui": balance / MIST,
            "coin_object_count": info.get("coin_object_count", 0),
            "all_balances": info.get("all_balances", []),
        }

    # ---- batch -----------------------------------------------------------

    def get_transaction_batch(self, txids: list[str]) -> list[dict]:
        results: list[dict] = []
        for txid in txids:
            try:
                results.append(self.get_transaction(txid))
            except FileNotFoundError:
                logger.warning("Sample data missing for Sui tx %s", txid)
        return results

    # ---- mempool ---------------------------------------------------------

    def get_mempool_txs(self, address: str) -> list[dict]:
        return []  # Sui does not have a traditional mempool
