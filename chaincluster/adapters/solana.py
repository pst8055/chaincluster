"""Solana blockchain adapter using the public JSON-RPC endpoint.

This module provides two concrete adapters:

* **SolanaAdapter** -- live adapter that queries the Solana mainnet-beta
  JSON-RPC API (POST-based, not REST/GET).
* **SolanaSampleAdapter** -- offline / demo adapter that reads pre-recorded
  transaction data from local JSON files so the clustering engine can be
  exercised without network access.

Both implement the :class:`~chaincluster.adapters.base.ChainAdapter` interface.

API endpoint
------------
- Solana Mainnet-Beta RPC: https://api.mainnet-beta.solana.com

Rate limits
-----------
The public RPC endpoint enforces approximately 10 requests per second.
Authenticated RPC providers (Helius, QuickNode, etc.) allow higher rates.

RPC protocol
------------
All calls use JSON-RPC 2.0 via HTTP POST.  Key methods:
    getTransaction, getSignaturesForAddress, getAccountInfo, getBlock.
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

DEFAULT_RPC_URL = "https://api.mainnet-beta.solana.com"
DEFAULT_RPS = 10.0

# Solana addresses are base58-encoded ed25519 public keys (32-44 characters).
_BASE58_ALPHABET = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
_SOLANA_ADDR_RE = re.compile(
    r"^[" + re.escape(_BASE58_ALPHABET) + r"]{32,44}$"
)

# Well-known program IDs for classification
SYSTEM_PROGRAM = "11111111111111111111111111111111"
TOKEN_PROGRAM = "TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA"
TOKEN_2022_PROGRAM = "TokenzQdBNbLqP5VEhdkAS6EPFLC1PHnBqCXEpPxuEb"
ASSOCIATED_TOKEN_PROGRAM = "ATokenGPvbdGVxr1b2hvZbsiqW5xWH25efTNsLJA8knL"
COMPUTE_BUDGET_PROGRAM = "ComputeBudget111111111111111111111111111111"
MEMO_PROGRAM = "MemoSq4gqABAXKb96qnH8TysNcWxMyWCqXgDLGmfcHr"

COMMON_PROGRAMS = frozenset({
    SYSTEM_PROGRAM,
    TOKEN_PROGRAM,
    TOKEN_2022_PROGRAM,
    ASSOCIATED_TOKEN_PROGRAM,
    COMPUTE_BUDGET_PROGRAM,
    MEMO_PROGRAM,
    "Vote111111111111111111111111111111111111111",
    "Stake11111111111111111111111111111111111111",
})


def _is_valid_solana_address(address: str) -> bool:
    """Return True if *address* has valid base58 format for Solana.

    This is a format-only check (charset + length).  It does not verify
    the address is a valid ed25519 public key on the curve.
    """
    return bool(_SOLANA_ADDR_RE.match(address))


# ---------------------------------------------------------------------------
# SolanaAdapter -- live network adapter
# ---------------------------------------------------------------------------

class SolanaAdapter(ChainAdapter):
    """Live Solana adapter backed by JSON-RPC 2.0 over HTTP POST.

    Parameters
    ----------
    config:
        Optional :class:`ChainClusterConfig`.  When *None*, the default
        configuration is loaded via :func:`load_config`.
    rpc_url:
        Explicit override for the RPC endpoint URL.  Takes precedence
        over the config / environment variable.
    rps:
        Requests-per-second rate limit for the RPC endpoint.
    """

    # ---- ChainAdapter identity -------------------------------------------

    @property
    def chain_name(self) -> str:  # noqa: D401
        return "solana"

    @property
    def is_available(self) -> bool:
        """Check reachability by requesting the latest slot height."""
        try:
            result = self._rpc_call("getSlot", [])
            return isinstance(result, int)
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

        url = rpc_url or DEFAULT_RPC_URL
        rate = rps or DEFAULT_RPS

        self._session = RateLimitedSession(
            base_url=url,
            rps=rate,
        )
        self._rpc_id = 0

        logger.info(
            "SolanaAdapter initialised -- rpc=%s  rps=%.1f",
            url,
            rate,
        )

    # ---- JSON-RPC transport ----------------------------------------------

    def _next_id(self) -> int:
        """Generate a monotonically increasing JSON-RPC request id."""
        self._rpc_id += 1
        return self._rpc_id

    def _rpc_call(self, method: str, params: list) -> Any:
        """Execute a single JSON-RPC 2.0 call and return the ``result``
        field.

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
            logger.warning("Solana RPC rate limit hit (429), backing off...")
            time.sleep(2)
            return self._rpc_call(method, params)

        if resp.status_code != 200:
            raise RuntimeError(
                f"Solana RPC returned HTTP {resp.status_code} for {method}"
            )

        data = resp.json()

        if "error" in data and data["error"]:
            err = data["error"]
            code = err.get("code", "?")
            msg = err.get("message", str(err))
            raise RuntimeError(f"Solana RPC error {code}: {msg}")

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

        # The RPC may return results out of order; index by id
        if isinstance(data, list):
            result_map = {}
            for item in data:
                rid = item.get("id")
                if "error" in item and item["error"]:
                    logger.debug(
                        "Batch item %s error: %s", rid, item["error"]
                    )
                    result_map[rid] = None
                else:
                    result_map[rid] = item.get("result")

            # Reconstruct in original order
            results = []
            for payload in payloads:
                results.append(result_map.get(payload["id"]))
            return results

        # Single response (shouldn't happen for batch, but be safe)
        return [data.get("result")]

    # ---- address helpers -------------------------------------------------

    def normalize_address(self, address: str) -> str:
        """Validate and return the canonical form of a Solana address.

        Solana addresses are base58-encoded ed25519 public keys, 32-44
        characters long.  They are case-sensitive so no case folding is
        performed.

        Raises
        ------
        ValueError
            If the address does not match the expected base58 format.
        """
        if not isinstance(address, str) or not address.strip():
            raise ValueError("Address must be a non-empty string")

        addr = address.strip()

        if not _is_valid_solana_address(addr):
            raise ValueError(
                f"Invalid Solana address: {addr!r} "
                "(expected 32-44 character base58-encoded string)"
            )
        return addr

    # ---- single transaction ----------------------------------------------

    def get_transaction(self, txid: str) -> dict:
        """Fetch a transaction by its signature and return a normalised dict.

        Uses the ``getTransaction`` RPC method with ``jsonParsed`` encoding
        to obtain decoded instruction data.

        Returns
        -------
        dict
            Normalised transaction with keys: ``txid`` (signature),
            ``block_height`` (slot), ``block_time``, ``fee`` (lamports),
            ``inputs``, ``outputs``, ``program_ids``, ``instructions``.
        """
        txid = txid.strip()
        raw = self._rpc_call("getTransaction", [
            txid,
            {
                "encoding": "jsonParsed",
                "maxSupportedTransactionVersion": 0,
            },
        ])

        if not raw:
            return {}

        return self._normalize_tx(txid, raw)

    # ---- address transactions --------------------------------------------

    def get_address_transactions(
        self, address: str, limit: int = 50
    ) -> list[dict]:
        """Return up to *limit* transactions for *address*.

        Uses ``getSignaturesForAddress`` to discover recent signatures,
        then batch-fetches the full transaction data.
        """
        address = self.normalize_address(address)

        # Step 1: Get signatures
        sigs_result = self._rpc_call("getSignaturesForAddress", [
            address,
            {"limit": min(limit, 1000)},
        ])

        if not sigs_result:
            return []

        signatures = [
            entry["signature"]
            for entry in sigs_result
            if entry.get("signature") and entry.get("err") is None
        ][:limit]

        if not signatures:
            return []

        # Step 2: Batch-fetch transactions
        calls = [
            ("getTransaction", [
                sig,
                {
                    "encoding": "jsonParsed",
                    "maxSupportedTransactionVersion": 0,
                },
            ])
            for sig in signatures
        ]

        # Batch in groups of 10 to respect rate limits
        batch_size = 10
        results: list[dict] = []

        for i in range(0, len(calls), batch_size):
            batch = calls[i:i + batch_size]
            batch_results = self._rpc_batch(batch)

            for sig, raw in zip(
                signatures[i:i + batch_size], batch_results
            ):
                if raw:
                    try:
                        results.append(self._normalize_tx(sig, raw))
                    except Exception as exc:
                        logger.debug(
                            "Failed to normalize tx %s: %s", sig, exc
                        )

        return results

    # ---- UTXOs (not applicable) ------------------------------------------

    def get_utxos(self, address: str) -> list[dict]:
        """Solana uses an account model, not UTXOs.  Always returns []."""
        return []

    # ---- block info ------------------------------------------------------

    def get_block(self, block_id) -> dict:
        """Fetch block (slot) metadata by slot number.

        Returns
        -------
        dict
            Keys: ``slot``, ``block_height``, ``block_time``,
            ``parent_slot``, ``tx_count``, ``blockhash``.
        """
        slot = int(block_id)
        raw = self._rpc_call("getBlock", [
            slot,
            {
                "encoding": "jsonParsed",
                "transactionDetails": "none",
                "rewards": False,
                "maxSupportedTransactionVersion": 0,
            },
        ])

        if not raw:
            return {}

        return {
            "slot": slot,
            "block_height": raw.get("blockHeight"),
            "block_time": raw.get("blockTime"),
            "parent_slot": raw.get("parentSlot"),
            "tx_count": len(raw.get("transactions", [])),
            "blockhash": raw.get("blockhash", ""),
            "previous_blockhash": raw.get("previousBlockhash", ""),
        }

    # ---- address info ----------------------------------------------------

    def get_address_info(self, address: str) -> dict:
        """Return account information for *address*.

        Returns
        -------
        dict
            Keys: ``address``, ``balance_lamports``, ``balance_sol``,
            ``owner``, ``executable``, ``rent_epoch``, ``data_size``.
        """
        address = self.normalize_address(address)
        raw = self._rpc_call("getAccountInfo", [
            address,
            {"encoding": "jsonParsed"},
        ])

        if not raw or not raw.get("value"):
            return {
                "address": address,
                "balance_lamports": 0,
                "balance_sol": 0.0,
                "owner": "",
                "executable": False,
                "rent_epoch": 0,
                "data_size": 0,
            }

        value = raw["value"]
        lamports = value.get("lamports", 0)

        data = value.get("data", {})
        if isinstance(data, dict):
            data_size = data.get("space", 0)
        elif isinstance(data, list) and len(data) >= 1:
            # Raw encoding: [base64_string, "base64"]
            data_size = len(data[0]) if isinstance(data[0], str) else 0
        else:
            data_size = 0

        return {
            "address": address,
            "balance_lamports": lamports,
            "balance_sol": lamports / 1_000_000_000,
            "owner": value.get("owner", ""),
            "executable": value.get("executable", False),
            "rent_epoch": value.get("rentEpoch", 0),
            "data_size": data_size,
        }

    # ---- batch fetch (override) ------------------------------------------

    def get_transaction_batch(self, txids: list[str]) -> list[dict]:
        """Fetch multiple transactions using batched RPC calls.

        Failed fetches are logged and skipped rather than raising.
        """
        calls = [
            ("getTransaction", [
                txid.strip(),
                {
                    "encoding": "jsonParsed",
                    "maxSupportedTransactionVersion": 0,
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
                        logger.warning("Failed to normalize tx %s: %s", txid, exc)

        return results

    # ---- internal: normalise raw tx --------------------------------------

    @staticmethod
    def _normalize_tx(signature: str, raw: dict) -> dict:
        """Convert a raw ``getTransaction`` response into the ChainCluster
        internal representation.

        The Solana RPC ``getTransaction`` response (jsonParsed) has the shape::

            {
                "slot": 123456789,
                "blockTime": 1700000000,
                "transaction": {
                    "message": {
                        "accountKeys": [
                            {"pubkey": "...", "signer": true, "writable": true},
                            ...
                        ],
                        "instructions": [ ... ],
                    },
                    "signatures": ["..."],
                },
                "meta": {
                    "fee": 5000,
                    "preBalances": [1000000, ...],
                    "postBalances": [995000, ...],
                    "innerInstructions": [...],
                    "logMessages": [...],
                    "computeUnitsConsumed": 12345,
                    ...
                }
            }
        """
        tx_data = raw.get("transaction", {})
        meta = raw.get("meta", {}) or {}
        message = tx_data.get("message", {})

        # Account keys
        account_keys_raw = message.get("accountKeys", [])
        account_keys: List[Dict[str, Any]] = []
        for ak in account_keys_raw:
            if isinstance(ak, dict):
                account_keys.append({
                    "pubkey": ak.get("pubkey", ""),
                    "signer": ak.get("signer", False),
                    "writable": ak.get("writable", False),
                })
            elif isinstance(ak, str):
                account_keys.append({
                    "pubkey": ak,
                    "signer": False,
                    "writable": False,
                })

        # Balance changes
        pre_balances = meta.get("preBalances", [])
        post_balances = meta.get("postBalances", [])

        inputs: List[Dict[str, Any]] = []
        outputs: List[Dict[str, Any]] = []

        for idx, ak in enumerate(account_keys):
            pre = pre_balances[idx] if idx < len(pre_balances) else 0
            post = post_balances[idx] if idx < len(post_balances) else 0
            delta = post - pre
            pubkey = ak["pubkey"]

            if delta < 0:
                # Account was debited (sender / fee payer)
                inputs.append({
                    "address": pubkey,
                    "value": abs(delta),
                    "signer": ak.get("signer", False),
                })
            elif delta > 0:
                # Account was credited (receiver)
                outputs.append({
                    "address": pubkey,
                    "value": delta,
                })

        # Program IDs invoked
        program_ids: List[str] = []
        instructions_parsed: List[dict] = []

        for ix in message.get("instructions", []):
            prog_id = ix.get("programId", "")
            if prog_id and prog_id not in program_ids:
                program_ids.append(prog_id)

            parsed = ix.get("parsed")
            if isinstance(parsed, dict):
                instructions_parsed.append({
                    "program_id": prog_id,
                    "type": parsed.get("type", ""),
                    "info": parsed.get("info", {}),
                })
            else:
                instructions_parsed.append({
                    "program_id": prog_id,
                    "data": ix.get("data", ""),
                    "accounts": ix.get("accounts", []),
                })

        # Also gather inner instructions
        for inner_group in meta.get("innerInstructions", []):
            for ix in inner_group.get("instructions", []):
                prog_id = ix.get("programId", "")
                if prog_id and prog_id not in program_ids:
                    program_ids.append(prog_id)

                parsed = ix.get("parsed")
                if isinstance(parsed, dict):
                    instructions_parsed.append({
                        "program_id": prog_id,
                        "type": parsed.get("type", ""),
                        "info": parsed.get("info", {}),
                        "inner": True,
                    })

        # Token balance changes
        pre_token = meta.get("preTokenBalances", [])
        post_token = meta.get("postTokenBalances", [])
        token_transfers = SolanaAdapter._extract_token_transfers(
            pre_token, post_token, account_keys
        )

        # Compute units consumed
        compute_units = meta.get("computeUnitsConsumed", 0)

        return {
            "txid": signature,
            "block_height": raw.get("slot"),
            "block_time": raw.get("blockTime"),
            "fee": meta.get("fee", 0),
            "inputs": inputs,
            "outputs": outputs,
            "account_keys": account_keys,
            "program_ids": program_ids,
            "instructions": instructions_parsed,
            "token_transfers": token_transfers,
            "compute_units": compute_units,
            "log_messages": meta.get("logMessages", []),
            "err": meta.get("err"),
        }

    @staticmethod
    def _extract_token_transfers(
        pre_token: list, post_token: list, account_keys: list
    ) -> List[dict]:
        """Compute SPL token balance deltas between pre and post states.

        Returns a list of dicts with keys: ``mint``, ``owner``,
        ``account_index``, ``delta`` (positive = credited, negative = debited).
        """
        # Build lookup: (accountIndex) -> pre-balance info
        pre_map: Dict[int, dict] = {}
        for entry in pre_token:
            idx = entry.get("accountIndex", -1)
            ui_amount = entry.get("uiTokenAmount", {})
            pre_map[idx] = {
                "mint": entry.get("mint", ""),
                "owner": entry.get("owner", ""),
                "amount": int(ui_amount.get("amount", "0")),
                "decimals": ui_amount.get("decimals", 0),
            }

        transfers: List[dict] = []

        for entry in post_token:
            idx = entry.get("accountIndex", -1)
            ui_amount = entry.get("uiTokenAmount", {})
            post_amount = int(ui_amount.get("amount", "0"))
            mint = entry.get("mint", "")
            owner = entry.get("owner", "")

            pre_info = pre_map.get(idx, {})
            pre_amount = pre_info.get("amount", 0)

            delta = post_amount - pre_amount
            if delta != 0:
                account_addr = ""
                if idx < len(account_keys):
                    account_addr = account_keys[idx].get("pubkey", "")

                transfers.append({
                    "mint": mint,
                    "owner": owner or pre_info.get("owner", ""),
                    "token_account": account_addr,
                    "account_index": idx,
                    "delta": delta,
                    "decimals": ui_amount.get("decimals", 0),
                })

        # Also check pre-balances that vanished entirely in post
        post_indices = {e.get("accountIndex", -1) for e in post_token}
        for idx, info in pre_map.items():
            if idx not in post_indices and info["amount"] != 0:
                account_addr = ""
                if idx < len(account_keys):
                    account_addr = account_keys[idx].get("pubkey", "")
                transfers.append({
                    "mint": info["mint"],
                    "owner": info["owner"],
                    "token_account": account_addr,
                    "account_index": idx,
                    "delta": -info["amount"],
                    "decimals": info.get("decimals", 0),
                })

        return transfers


# ---------------------------------------------------------------------------
# SolanaSampleAdapter -- offline / demo mode
# ---------------------------------------------------------------------------

class SolanaSampleAdapter(ChainAdapter):
    """Offline adapter that serves pre-recorded Solana data from local JSON
    files.

    This is useful for demos, tests, and development without hitting the
    live RPC endpoint.  The expected directory layout under
    *sample_data_dir* is::

        sample_data/
            solana/
                transactions/
                    <signature>.json
                addresses/
                    <address>.json
                blocks/
                    <slot>.json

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
        return "solana"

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
            self._base_dir = Path(sample_data_dir) / "solana"
        else:
            self._base_dir = Path(self._config.sample_data_dir) / "solana"

        self._tx_dir = self._base_dir / "transactions"
        self._addr_dir = self._base_dir / "addresses"
        self._block_dir = self._base_dir / "blocks"

        logger.info(
            "SolanaSampleAdapter initialised -- data_dir=%s", self._base_dir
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
        addr = address.strip()
        if not _is_valid_solana_address(addr):
            raise ValueError(f"Invalid Solana address: {addr!r}")
        return addr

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

    # ---- UTXOs -----------------------------------------------------------

    def get_utxos(self, address: str) -> list[dict]:
        return []  # Solana uses account model

    # ---- block -----------------------------------------------------------

    def get_block(self, block_id) -> dict:
        slot_str = str(block_id).strip()
        path = self._block_dir / f"{slot_str}.json"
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
                "balance_lamports": 0,
                "balance_sol": 0.0,
                "owner": "",
            }

        info = data.get("info", data.get("account_info", {}))
        lamports = info.get("lamports", info.get("balance_lamports", 0))
        return {
            "address": address,
            "balance_lamports": lamports,
            "balance_sol": lamports / 1_000_000_000,
            "owner": info.get("owner", ""),
            "executable": info.get("executable", False),
            "rent_epoch": info.get("rentEpoch", 0),
            "data_size": info.get("data_size", 0),
        }

    # ---- batch -----------------------------------------------------------

    def get_transaction_batch(self, txids: list[str]) -> list[dict]:
        results: list[dict] = []
        for txid in txids:
            try:
                results.append(self.get_transaction(txid))
            except FileNotFoundError:
                logger.warning("Sample data missing for tx %s", txid)
        return results

    # ---- mempool ---------------------------------------------------------

    def get_mempool_txs(self, address: str) -> list[dict]:
        return []  # Solana does not have a public mempool view
