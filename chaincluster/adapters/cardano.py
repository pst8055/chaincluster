"""Cardano blockchain adapter using the Blockfrost API.

This module provides two concrete adapters:

* **CardanoAdapter** -- live adapter that queries the Blockfrost
  ``/api/v0`` endpoints on Cardano mainnet.  Blockfrost provides a
  RESTful interface to Cardano node data, returning JSON with rich
  UTXO, stake, and metadata information.
* **CardanoSampleAdapter** -- offline / demo adapter that reads
  pre-recorded transaction data from local JSON files.

Both implement the :class:`~chaincluster.adapters.base.ChainAdapter` interface.

Cardano architecture
--------------------
Cardano uses an **Extended UTXO** (EUTXO) model.  Each transaction output
can carry not only ADA (the native currency, denominated in lovelace where
1 ADA = 1,000,000 lovelace) but also an arbitrary bundle of **native tokens**
identified by (policy_id, asset_name).  This means a single UTXO may hold
multiple assets -- a fundamentally different model from Bitcoin single-asset
UTXOs.

Cardano addresses come in several forms:

- **Base addresses** (``addr1...``) embed both a payment credential and a
  stake credential.  The stake credential links the address to a staking
  key, which is critical for clustering.
- **Stake addresses** (``stake1...``) represent pure stake credentials and
  are used for delegation.
- **Enterprise addresses** (``addr1...`` with null stake part) have no
  staking capability.
- **Testnet addresses** (``addr_test1...``) are for testnets.

All addresses use Bech32 encoding with the ``addr`` or ``stake`` human-
readable prefix (HRP).

API endpoint
------------
- Blockfrost: https://cardano-mainnet.blockfrost.io/api/v0

Authentication
--------------
Blockfrost requires a ``project_id`` header for every request.  Free tier
allows 50,000 requests/day with a 10 rps rate limit.

Rate limits
-----------
Default: 10 requests per second (free tier).  Configurable via
``config.api.blockfrost_rps``.

Blockfrost transaction format (abbreviated)
-------------------------------------------
``GET /txs/{hash}``::

    {
        "hash": "abc123...",
        "block": "def456...",
        "block_height": 9000000,
        "block_time": 1700000000,
        "slot": 100000000,
        "index": 5,
        "fees": "180000",
        "deposit": "0",
        "size": 400,
        "valid_contract": true,
        "script_size": 0
    }

``GET /txs/{hash}/utxos``::

    {
        "hash": "abc123...",
        "inputs": [
            {
                "address": "addr1q...",
                "amount": [
                    {"unit": "lovelace", "quantity": "5000000"},
                    {"unit": "<policy_id><asset_hex>", "quantity": "1"}
                ],
                "tx_hash": "prev...",
                "output_index": 0,
                "data_hash": null,
                "inline_datum": null,
                "reference_script_hash": null,
                "collateral": false
            }
        ],
        "outputs": [
            {
                "address": "addr1q...",
                "amount": [
                    {"unit": "lovelace", "quantity": "3000000"}
                ],
                "output_index": 0
            }
        ]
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

_BECH32_CHARSET = set("qpzry9x8gf2tvdw0s3jn54khce6mua7l")

_BASE_ADDR_RE = re.compile(
    r"^addr1[qpzry9x8gf2tvdw0s3jn54khce6mua7l]{50,120}$", re.IGNORECASE,
)
_STAKE_ADDR_RE = re.compile(
    r"^stake1[qpzry9x8gf2tvdw0s3jn54khce6mua7l]{48,65}$", re.IGNORECASE,
)
_TESTNET_ADDR_RE = re.compile(
    r"^addr_test1[qpzry9x8gf2tvdw0s3jn54khce6mua7l]{50,120}$", re.IGNORECASE,
)
_TESTNET_STAKE_RE = re.compile(
    r"^stake_test1[qpzry9x8gf2tvdw0s3jn54khce6mua7l]{48,65}$", re.IGNORECASE,
)


def _is_valid_cardano_address(address: str) -> bool:
    """Return True if *address* looks like a plausible Cardano address.

    Supports mainnet base addresses (``addr1...``), mainnet stake
    addresses (``stake1...``), and testnet variants.  Format-only check;
    does NOT verify the Bech32 checksum.
    """
    if not address or not isinstance(address, str):
        return False
    addr = address.strip().lower()
    return bool(
        _BASE_ADDR_RE.match(addr)
        or _STAKE_ADDR_RE.match(addr)
        or _TESTNET_ADDR_RE.match(addr)
        or _TESTNET_STAKE_RE.match(addr)
    )


def _get_address_type(address: str) -> str:
    """Classify a Cardano address: base, stake, testnet, testnet_stake, unknown."""
    addr = address.strip().lower()
    if addr.startswith("stake_test1"):
        return "testnet_stake"
    if addr.startswith("stake1"):
        return "stake"
    if addr.startswith("addr_test1"):
        return "testnet"
    if addr.startswith("addr1"):
        return "base"
    return "unknown"


def _normalize_cardano_address(address: str) -> str:
    """Return the canonical lowercase form of a Cardano address."""
    return address.strip().lower()


# ---------------------------------------------------------------------------
# Amount / token parsing helpers
# ---------------------------------------------------------------------------

def _parse_amount_list(amount_list: list[dict]) -> dict:
    """Parse a Blockfrost amount list into structured form.

    Returns dict with keys ``lovelace`` (int) and ``native_tokens`` (list).
    """
    lovelace = 0
    native_tokens: list[dict] = []

    for item in (amount_list or []):
        unit = item.get("unit", "")
        quantity = int(item.get("quantity", 0))
        if unit == "lovelace":
            lovelace = quantity
        else:
            policy_id = unit[:56] if len(unit) >= 56 else unit
            asset_name_hex = unit[56:] if len(unit) > 56 else ""
            asset_name = ""
            if asset_name_hex:
                try:
                    asset_name = bytes.fromhex(asset_name_hex).decode("utf-8")
                except (ValueError, UnicodeDecodeError):
                    asset_name = asset_name_hex
            native_tokens.append({
                "policy_id": policy_id,
                "asset_name": asset_name,
                "asset_name_hex": asset_name_hex,
                "quantity": quantity,
                "unit": unit,
            })

    return {"lovelace": lovelace, "native_tokens": native_tokens}


# ---------------------------------------------------------------------------
# CardanoAdapter -- live network adapter
# ---------------------------------------------------------------------------

class CardanoAdapter(ChainAdapter):
    """Live Cardano adapter backed by the Blockfrost API.

    Blockfrost provides rich access to Cardano on-chain data including
    transactions, UTXOs, stake addresses, delegation certificates, and
    native token metadata.  The normalisation layer translates Blockfrost
    JSON into the ChainCluster internal representation.

    Parameters
    ----------
    config : ChainClusterConfig, optional
        Configuration object.
    base_url : str, optional
        Override the default Blockfrost API base URL.
    rps : float, optional
        Override the default rate limit (requests per second).
    project_id : str, optional
        Blockfrost project ID for authentication.
    """

    @property
    def chain_name(self) -> str:
        return "cardano"

    @property
    def is_available(self) -> bool:
        try:
            resp = self._session.get("/", headers=self._headers())
            return resp.status_code == 200
        except Exception:
            return False

    def __init__(
        self,
        config: Optional[ChainClusterConfig] = None,
        base_url: Optional[str] = None,
        rps: Optional[float] = None,
        project_id: Optional[str] = None,
    ) -> None:
        self._config = config or load_config()
        self._base_url = base_url or self._config.api.blockfrost_url
        self._rps = rps if rps is not None else self._config.api.blockfrost_rps
        self._project_id = project_id or self._config.api.blockfrost_key

        if not self._project_id:
            logger.warning(
                "CardanoAdapter: No Blockfrost project_id configured. "
                "Set BLOCKFROST_API_KEY env var or config.api.blockfrost_key."
            )

        self._session = RateLimitedSession(base_url=self._base_url, rps=self._rps)
        logger.info(
            "CardanoAdapter initialised -- base_url=%s  rps=%.2f  project_id=%s",
            self._base_url, self._rps, "set" if self._project_id else "none",
        )

    # ---- address helpers -------------------------------------------------

    def normalize_address(self, address: str) -> str:
        """Validate and return the canonical form of a Cardano address.

        Accepts Bech32-encoded mainnet (``addr1...``, ``stake1...``) and
        testnet (``addr_test1...``, ``stake_test1...``) addresses.

        Raises ValueError if the address is not recognised.
        """
        if not isinstance(address, str) or not address.strip():
            raise ValueError("Address must be a non-empty string")
        addr = _normalize_cardano_address(address)
        if not _is_valid_cardano_address(addr):
            raise ValueError(
                f"Invalid Cardano address: {addr!r} "
                "(expected addr1..., stake1..., addr_test1..., or stake_test1...)"
            )
        return addr

    def _headers(self) -> dict:
        """Return request headers including the Blockfrost project_id."""
        h: dict[str, str] = {}
        if self._project_id:
            h["project_id"] = self._project_id
        return h

    # ---- internal: fetch -------------------------------------------------

    def _fetch(self, endpoint: str, params: Optional[dict] = None) -> Any:
        """Perform a rate-limited GET and return decoded JSON."""
        try:
            resp = self._session.get(endpoint, headers=self._headers(), params=params or {})
            if resp.status_code == 200:
                return resp.json()
            if resp.status_code == 404:
                raise RuntimeError(f"Blockfrost resource not found: {endpoint}")
            if resp.status_code == 402:
                raise RuntimeError("Blockfrost usage limit exceeded.")
            if resp.status_code == 403:
                raise RuntimeError("Blockfrost authentication failed -- check project_id.")
            if resp.status_code == 429:
                raise RuntimeError("Blockfrost rate limit exceeded -- reduce rps.")
            try:
                error_msg = resp.json().get("message", resp.text[:200])
            except Exception:
                error_msg = resp.text[:200]
            raise RuntimeError(f"Blockfrost HTTP {resp.status_code} for {endpoint}: {error_msg}")
        except RuntimeError:
            raise
        except Exception as exc:
            raise RuntimeError(f"Blockfrost request failed for {endpoint}: {exc}") from exc

    def _fetch_paginated(self, endpoint: str, limit: int = 100, max_pages: int = 10) -> list:
        """Fetch a paginated Blockfrost endpoint, accumulating results."""
        results: list = []
        page = 1
        while page <= max_pages and len(results) < limit:
            page_count = min(limit - len(results), 100)
            data = self._fetch(endpoint, params={"count": page_count, "page": page, "order": "desc"})
            if not data or not isinstance(data, list):
                break
            results.extend(data)
            if len(data) < page_count:
                break
            page += 1
        return results[:limit]

    # ---- single transaction ----------------------------------------------

    def get_transaction(self, txid: str) -> dict:
        """Fetch a transaction by hash and return a normalised dict.

        Makes two Blockfrost calls (GET /txs/{hash} and GET /txs/{hash}/utxos)
        plus optional metadata, delegation, and stake certificate fetches.
        """
        txid = txid.strip().lower()
        tx_info = self._fetch(f"/txs/{txid}")
        utxo_info = self._fetch(f"/txs/{txid}/utxos")

        metadata: list = []
        try:
            md = self._fetch(f"/txs/{txid}/metadata")
            metadata = md if isinstance(md, list) else []
        except RuntimeError:
            pass

        delegations: list = []
        try:
            dl = self._fetch(f"/txs/{txid}/delegations")
            delegations = dl if isinstance(dl, list) else []
        except RuntimeError:
            pass

        stakes: list = []
        try:
            st = self._fetch(f"/txs/{txid}/stakes")
            stakes = st if isinstance(st, list) else []
        except RuntimeError:
            pass

        return self._normalize_transaction(tx_info, utxo_info, metadata, delegations, stakes)

    # ---- address transactions --------------------------------------------

    def get_address_transactions(self, address: str, limit: int = 50) -> list[dict]:
        """Return up to *limit* normalised transactions for *address*."""
        address = self.normalize_address(address)
        tx_records = self._fetch_paginated(f"/addresses/{address}/transactions", limit=limit)
        if not tx_records:
            return []
        results: list[dict] = []
        for record in tx_records:
            tx_hash = record.get("tx_hash", "") if isinstance(record, dict) else str(record)
            if not tx_hash:
                continue
            try:
                results.append(self.get_transaction(tx_hash))
            except Exception as exc:
                logger.warning("Failed to fetch Cardano tx %s: %s", tx_hash, exc)
        return results

    # ---- UTXOs -----------------------------------------------------------

    def get_utxos(self, address: str) -> list[dict]:
        """Return the UTXO set for *address* (multi-asset aware)."""
        address = self.normalize_address(address)
        raw_utxos = self._fetch_paginated(f"/addresses/{address}/utxos", limit=500, max_pages=5)
        utxos: list[dict] = []
        for u in raw_utxos:
            parsed = _parse_amount_list(u.get("amount", []))
            utxos.append({
                "txid": u.get("tx_hash", ""),
                "vout": u.get("output_index", u.get("tx_index", 0)),
                "lovelace": parsed["lovelace"],
                "native_tokens": parsed["native_tokens"],
                "value": parsed["lovelace"],
                "block_height": u.get("block"),
                "data_hash": u.get("data_hash"),
                "inline_datum": u.get("inline_datum"),
                "reference_script_hash": u.get("reference_script_hash"),
                "confirmed": True,
            })
        return utxos

    # ---- block info ------------------------------------------------------

    def get_block(self, block_id: str | int) -> dict:
        raw = self._fetch(f"/blocks/{block_id}")
        return {
            "hash": raw.get("hash", str(block_id)),
            "height": raw.get("height"), "slot": raw.get("slot"),
            "epoch": raw.get("epoch"), "timestamp": raw.get("time"),
            "tx_count": raw.get("tx_count"), "size": raw.get("size"),
            "previous_block_hash": raw.get("previous_block"),
            "next_block_hash": raw.get("next_block"),
        }

    # ---- address info (with stake address linkage) -----------------------

    def get_address_info(self, address: str) -> dict:
        """Return aggregate information including the linked stake_address."""
        address = self.normalize_address(address)
        raw = self._fetch(f"/addresses/{address}")
        parsed = _parse_amount_list(raw.get("amount", []))
        return {
            "address": address,
            "stake_address": raw.get("stake_address"),
            "address_type": raw.get("type", _get_address_type(address)),
            "balance": parsed["lovelace"],
            "tx_count": raw.get("tx_count", 0),
            "native_tokens": parsed["native_tokens"],
            "script": raw.get("script", False),
        }

    # ---- stake address info ----------------------------------------------

    def get_stake_address_info(self, stake_address: str) -> dict:
        """Fetch stake address details including delegation and rewards."""
        stake_address = self.normalize_address(stake_address)
        raw = self._fetch(f"/accounts/{stake_address}")
        return {
            "stake_address": raw.get("stake_address", stake_address),
            "active": raw.get("active", False),
            "pool_id": raw.get("pool_id"),
            "active_epoch": raw.get("active_epoch"),
            "controlled_amount": int(raw.get("controlled_amount", 0)),
            "rewards_sum": int(raw.get("rewards_sum", 0)),
            "withdrawals_sum": int(raw.get("withdrawals_sum", 0)),
            "reserves_sum": int(raw.get("reserves_sum", 0)),
        }

    def get_stake_associated_addresses(self, stake_address: str, limit: int = 100) -> list[str]:
        """Return payment addresses sharing the same stake credential."""
        stake_address = self.normalize_address(stake_address)
        raw = self._fetch_paginated(f"/accounts/{stake_address}/addresses", limit=limit)
        return [e.get("address", "") for e in raw if e.get("address")]

    # ---- asset info ------------------------------------------------------

    def get_asset_info(self, asset_id: str) -> dict:
        """Fetch metadata for a native asset (policy_id + asset_name_hex)."""
        raw = self._fetch(f"/assets/{asset_id}")
        return {
            "asset": raw.get("asset", asset_id),
            "policy_id": raw.get("policy_id", ""),
            "asset_name": raw.get("asset_name", ""),
            "fingerprint": raw.get("fingerprint", ""),
            "quantity": int(raw.get("quantity", 0)),
            "initial_mint_tx_hash": raw.get("initial_mint_tx_hash", ""),
            "mint_or_burn_count": raw.get("mint_or_burn_count", 0),
            "onchain_metadata": raw.get("onchain_metadata"),
        }

    # ---- batch / mempool -------------------------------------------------

    def get_transaction_batch(self, txids: list[str]) -> list[dict]:
        results: list[dict] = []
        for txid in txids:
            try:
                results.append(self.get_transaction(txid))
            except Exception as exc:
                logger.warning("Failed to fetch Cardano tx %s: %s", txid, exc)
        return results

    def get_mempool_txs(self, address: str) -> list[dict]:
        address = self.normalize_address(address)
        try:
            raw = self._fetch(f"/mempool/addresses/{address}", params={"count": 20, "page": 1})
            if not isinstance(raw, list):
                return []
            results: list[dict] = []
            for entry in raw:
                tx_hash = entry.get("tx", {}).get("hash", "") if isinstance(entry, dict) else ""
                if tx_hash:
                    try:
                        results.append(self.get_transaction(tx_hash))
                    except Exception:
                        pass
            return results
        except RuntimeError:
            return []

    # ---- internal: normalise transaction ---------------------------------

    @staticmethod
    def _normalize_transaction(
        tx_info: dict, utxo_info: dict, metadata: list, delegations: list, stakes: list,
    ) -> dict:
        """Convert Blockfrost tx data into ChainCluster internal format."""
        txid = tx_info.get("hash", "")
        block_height = tx_info.get("block_height")
        block_time = tx_info.get("block_time")
        fee = int(tx_info.get("fees", 0))
        deposit = int(tx_info.get("deposit", 0))
        size = tx_info.get("size", 0)
        slot = tx_info.get("slot")
        is_valid_contract = tx_info.get("valid_contract", True)
        script_size = tx_info.get("script_size", 0)
        has_scripts = script_size > 0 or not is_valid_contract

        # -- inputs --------------------------------------------------------
        inputs: list[dict] = []
        input_addresses: set[str] = set()
        all_tokens_in: list[dict] = []
        for inp in utxo_info.get("inputs", []):
            if inp.get("collateral", False):
                continue
            address = inp.get("address", "")
            pa = _parse_amount_list(inp.get("amount", []))
            inputs.append({
                "address": address,
                "lovelace": pa["lovelace"], "value": pa["lovelace"],
                "native_tokens": pa["native_tokens"],
                "prev_txid": inp.get("tx_hash", ""),
                "prev_vout": inp.get("output_index", inp.get("tx_index", 0)),
                "data_hash": inp.get("data_hash"),
                "inline_datum": inp.get("inline_datum"),
                "reference_script_hash": inp.get("reference_script_hash"),
            })
            if address:
                input_addresses.add(address.lower())
            all_tokens_in.extend(pa["native_tokens"])

        # -- outputs -------------------------------------------------------
        outputs: list[dict] = []
        output_addresses: set[str] = set()
        all_tokens_out: list[dict] = []
        for idx, out in enumerate(utxo_info.get("outputs", [])):
            if out.get("collateral", False):
                continue
            address = out.get("address", "")
            pa = _parse_amount_list(out.get("amount", []))
            outputs.append({
                "address": address,
                "lovelace": pa["lovelace"], "value": pa["lovelace"],
                "native_tokens": pa["native_tokens"],
                "output_index": out.get("output_index", idx),
                "data_hash": out.get("data_hash"),
                "inline_datum": out.get("inline_datum"),
                "reference_script_hash": out.get("reference_script_hash"),
            })
            if address:
                output_addresses.add(address.lower())
            all_tokens_out.extend(pa["native_tokens"])

        # -- metadata ------------------------------------------------------
        parsed_metadata = [
            {"label": m.get("label", ""), "json_metadata": m.get("json_metadata")}
            for m in (metadata or [])
        ]

        # -- certificates --------------------------------------------------
        certificates: list[dict] = []
        for d in (delegations or []):
            certificates.append({
                "type": "delegation", "index": d.get("index", 0),
                "cert_index": d.get("cert_index", 0),
                "address": d.get("address", ""),
                "pool_id": d.get("pool_id", ""),
                "active_epoch": d.get("active_epoch"),
            })
        for sc in (stakes or []):
            ct = "stake_deregistration" if sc.get("action") == "deregistered" else "stake_registration"
            certificates.append({
                "type": ct, "cert_index": sc.get("cert_index", 0),
                "address": sc.get("address", ""),
            })

        # -- stake addresses from certificates -----------------------------
        stake_addresses: list[str] = []
        seen_sa: set[str] = set()
        for c in certificates:
            a = c.get("address", "")
            if a and a.lower().startswith("stake1") and a.lower() not in seen_sa:
                seen_sa.add(a.lower())
                stake_addresses.append(a)

        # -- native tokens moved -------------------------------------------
        native_tokens_moved: list[dict] = []
        token_set: set[str] = set()
        for t in all_tokens_in + all_tokens_out:
            u = t.get("unit", "")
            if u and u not in token_set:
                token_set.add(u)
                native_tokens_moved.append(t)

        return {
            "txid": txid, "block_height": block_height, "block_time": block_time,
            "block_hash": tx_info.get("block", ""), "slot": slot,
            "fee": fee, "deposit": deposit, "size": size,
            "inputs": inputs, "outputs": outputs,
            "input_addresses": sorted(input_addresses),
            "output_addresses": sorted(output_addresses),
            "is_coinbase": len(inputs) == 0,
            "is_valid_contract": is_valid_contract,
            "has_scripts": has_scripts, "script_size": script_size,
            "metadata": parsed_metadata, "certificates": certificates,
            "stake_addresses": stake_addresses,
            "native_tokens_moved": native_tokens_moved,
        }


# ---------------------------------------------------------------------------
# CardanoSampleAdapter -- offline / demo mode
# ---------------------------------------------------------------------------

class CardanoSampleAdapter(ChainAdapter):
    """Offline adapter that serves pre-recorded Cardano data from local JSON files.

    Expected directory layout::

        sample_data/cardano/
            transactions/<txid>.json
            addresses/<address>.json
            blocks/<hash_or_height>.json
            assets/<asset_id>.json
    """

    @property
    def chain_name(self) -> str:
        return "cardano"

    @property
    def is_available(self) -> bool:
        return self._base_dir.is_dir()

    def __init__(self, config: Optional[ChainClusterConfig] = None, sample_data_dir: Optional[str] = None) -> None:
        self._config = config or load_config()
        if sample_data_dir is not None:
            self._base_dir = Path(sample_data_dir) / "cardano"
        else:
            self._base_dir = Path(self._config.sample_data_dir) / "cardano"
        self._tx_dir = self._base_dir / "transactions"
        self._addr_dir = self._base_dir / "addresses"
        self._block_dir = self._base_dir / "blocks"
        self._asset_dir = self._base_dir / "assets"
        logger.info("CardanoSampleAdapter initialised -- data_dir=%s", self._base_dir)

    def _load_json(self, path: Path) -> Any:
        if not path.exists():
            raise FileNotFoundError(f"Sample data not found: {path}")
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)

    def normalize_address(self, address: str) -> str:
        addr = _normalize_cardano_address(address)
        if not _is_valid_cardano_address(addr):
            raise ValueError(f"Invalid Cardano address: {addr!r}")
        return addr

    def get_transaction(self, txid: str) -> dict:
        txid = txid.strip().lower()
        raw = self._load_json(self._tx_dir / f"{txid}.json")
        return CardanoAdapter._normalize_transaction(
            raw.get("tx_info", raw), raw.get("utxo_info", raw),
            raw.get("metadata", []), raw.get("delegations", []), raw.get("stakes", []),
        )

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
                results.append(CardanoAdapter._normalize_transaction(
                    raw_tx.get("tx_info", raw_tx), raw_tx.get("utxo_info", raw_tx),
                    raw_tx.get("metadata", []), raw_tx.get("delegations", []),
                    raw_tx.get("stakes", []),
                ))
        return results

    def get_utxos(self, address: str) -> list[dict]:
        address = self.normalize_address(address)
        data = self._load_json(self._addr_dir / f"{address}.json")
        utxos: list[dict] = []
        for u in data.get("utxos", data.get("utxo", [])):
            pa = _parse_amount_list(u.get("amount", []))
            lv = pa["lovelace"] or u.get("lovelace", u.get("value", 0))
            utxos.append({
                "txid": u.get("tx_hash", u.get("txid", "")),
                "vout": u.get("output_index", u.get("vout", u.get("tx_index", 0))),
                "lovelace": lv, "native_tokens": pa["native_tokens"], "value": lv,
                "block_height": u.get("block", u.get("block_height")),
                "data_hash": u.get("data_hash"), "inline_datum": u.get("inline_datum"),
                "reference_script_hash": u.get("reference_script_hash"), "confirmed": True,
            })
        return utxos

    def get_block(self, block_id: str | int) -> dict:
        raw = self._load_json(self._block_dir / f"{str(block_id).strip().lower()}.json")
        return {
            "hash": raw.get("hash", str(block_id)), "height": raw.get("height"),
            "slot": raw.get("slot"), "epoch": raw.get("epoch"),
            "timestamp": raw.get("time", raw.get("timestamp")),
            "tx_count": raw.get("tx_count"), "size": raw.get("size"),
            "previous_block_hash": raw.get("previous_block"),
            "next_block_hash": raw.get("next_block"),
        }

    def get_address_info(self, address: str) -> dict:
        address = self.normalize_address(address)
        data = self._load_json(self._addr_dir / f"{address}.json")
        info = data.get("info", data)
        pa = _parse_amount_list(info.get("amount", []))
        return {
            "address": address, "stake_address": info.get("stake_address"),
            "address_type": info.get("type", _get_address_type(address)),
            "balance": pa["lovelace"] or info.get("balance", 0),
            "tx_count": info.get("tx_count", 0),
            "native_tokens": pa["native_tokens"], "script": info.get("script", False),
        }

    def get_transaction_batch(self, txids: list[str]) -> list[dict]:
        results: list[dict] = []
        for txid in txids:
            try:
                results.append(self.get_transaction(txid))
            except FileNotFoundError:
                logger.warning("Sample data missing for Cardano tx %s", txid)
        return results

    def get_mempool_txs(self, address: str) -> list[dict]:
        return []
