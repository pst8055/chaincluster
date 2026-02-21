"""Polkadot blockchain adapter using the Subscan API.

This module provides two concrete adapters:

* **PolkadotAdapter** -- live adapter that queries the Subscan API
  (``https://polkadot.api.subscan.io``) for extrinsic, account,
  transfer, and staking data.
* **PolkadotSampleAdapter** -- offline / demo adapter that reads
  pre-recorded Polkadot data from local JSON files so the clustering
  engine can be exercised without network access.

Both implement the :class:`~chaincluster.adapters.base.ChainAdapter`
interface.

API endpoints
-------------
- Subscan API: https://polkadot.api.subscan.io

Subscan provides a POST-based JSON API for querying Polkadot (and
other Substrate-based) chain data.  An API key is passed via the
``X-API-Key`` HTTP header.

Transaction model
-----------------
Polkadot uses *extrinsics* -- signed or unsigned transactions that
contain *calls* to *pallets* (runtime modules).  Key pallets include:

- ``Balances`` -- transfer, transfer_keep_alive, transfer_all
- ``Staking`` -- bond, nominate, unbond, chill, payout_stakers
- ``Identity`` -- set_identity, set_subs, clear_identity
- ``XCM`` / ``XcmPallet`` -- reserve_transfer_assets, limited_teleport_assets
- ``Utility`` -- batch, batch_all (multi-call transactions)

Address format
--------------
Polkadot uses SS58-encoded addresses.  Polkadot mainnet addresses
start with ``1`` (network prefix 0) and are typically 47-48 characters.
Generic Substrate addresses start with ``5`` (prefix 42).

Rate limits
-----------
Subscan free tier: 5 requests/second with an API key.
Controlled by ``subscan_rps`` from the configuration.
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
# Polkadot constants
# ---------------------------------------------------------------------------

# 1 DOT = 10,000,000,000 planck (10^10)
PLANCK_PER_DOT = 10_000_000_000

# ---------------------------------------------------------------------------
# Address validation
# ---------------------------------------------------------------------------

# Polkadot SS58 addresses: start with 1 (network prefix 0), 47-48 chars.
# Base58 charset (no 0, O, I, l).
_POLKADOT_ADDRESS_RE = re.compile(
    r"^1[1-9A-HJ-NP-Za-km-z]{46,47}$"
)

# Generic Substrate SS58: start with 5, 47-48 chars.
_SUBSTRATE_ADDRESS_RE = re.compile(
    r"^5[1-9A-HJ-NP-Za-km-z]{46,47}$"
)


def _is_valid_polkadot_address(address: str) -> bool:
    """Return True if *address* looks like a valid Polkadot SS58 address.

    Supports Polkadot mainnet addresses (starting with 1) and
    generic Substrate addresses (starting with 5).

    This is a format-only check -- it does NOT verify the SS58 checksum.
    """
    if _POLKADOT_ADDRESS_RE.match(address):
        return True
    if _SUBSTRATE_ADDRESS_RE.match(address):
        return True
    return False


def _planck_to_dot(planck: int | str) -> float:
    """Convert planck (smallest DOT unit) to DOT."""
    return int(planck) / PLANCK_PER_DOT


def _parse_timestamp(timestamp) -> int | None:
    """Parse a Subscan timestamp (Unix seconds) to int."""
    if timestamp is None:
        return None
    try:
        return int(timestamp)
    except (ValueError, TypeError):
        return None


# ---------------------------------------------------------------------------
# PolkadotAdapter -- live network adapter
# ---------------------------------------------------------------------------

class PolkadotAdapter(ChainAdapter):
    """Live Polkadot adapter backed by the Subscan API.

    All data is fetched via HTTP POST requests to the Subscan endpoint.
    Authentication is via the ``X-API-Key`` header.

    Parameters
    ----------
    config:
        Optional :class:`ChainClusterConfig`.  When *None*, the default
        configuration is loaded via :func:`load_config`.
    base_url:
        Override the Subscan API base URL.
    api_key:
        Override the Subscan API key.
    """

    DEFAULT_BASE_URL = "https://polkadot.api.subscan.io"
    DEFAULT_RPS = 5.0

    @property
    def chain_name(self) -> str:
        return "polkadot"

    @property
    def is_available(self) -> bool:
        """Check reachability by fetching chain metadata."""
        try:
            resp = self._session.post("/api/scan/metadata", json={})
            if resp.status_code == 200:
                data = resp.json()
                return data.get("code", -1) == 0
        except Exception:
            pass
        return False

    def __init__(
        self,
        config: Optional[ChainClusterConfig] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
    ) -> None:
        self._config = config or load_config()
        self._base_url = base_url or getattr(
            self._config.api, "subscan_url", self.DEFAULT_BASE_URL
        )
        self._api_key = api_key or getattr(
            self._config.api, "subscan_key", ""
        )
        rps = getattr(self._config.api, "subscan_rps", self.DEFAULT_RPS)

        self._session = RateLimitedSession(
            base_url=self._base_url, rps=rps,
        )
        # Set auth header
        if self._api_key:
            self._session._session.headers.update({
                "X-API-Key": self._api_key,
            })
        self._session._session.headers.update({
            "Content-Type": "application/json",
        })

        logger.info(
            "PolkadotAdapter initialised -- base_url=%s  rps=%.1f  "
            "api_key=%s",
            self._base_url, rps,
            "configured" if self._api_key else "not set",
        )

    # ---- API helpers -----------------------------------------------------

    def _post(self, path: str, payload: dict) -> dict:
        """Execute a POST request and return the parsed response data.

        Raises RuntimeError on HTTP errors or Subscan API errors.
        """
        resp = self._session.post(path, json=payload)

        if resp.status_code != 200:
            raise RuntimeError(
                f"Subscan API HTTP {resp.status_code} for path={path}"
            )

        data = resp.json()
        code = data.get("code", -1)
        if code != 0:
            message = data.get("message", "Unknown error")
            raise RuntimeError(
                f"Subscan API error for path={path}: code={code} msg={message}"
            )

        return data.get("data", {})

    # ---- address helpers -------------------------------------------------

    def normalize_address(self, address: str) -> str:
        """Validate and return the canonical form of a Polkadot SS58 address.

        Polkadot addresses are case-sensitive (Base58).
        Supports Polkadot mainnet (1...) and generic Substrate (5...).

        Raises ValueError if the address is invalid.
        """
        if not isinstance(address, str) or not address.strip():
            raise ValueError("Address must be a non-empty string")
        addr = address.strip()
        if not _is_valid_polkadot_address(addr):
            raise ValueError(
                f"Invalid Polkadot address: {addr!r} "
                "(expected SS58 address starting with 1 or 5, 47-48 chars)"
            )
        return addr

    # ---- single transaction (extrinsic) ----------------------------------

    def get_transaction(self, txid: str) -> dict:
        """Fetch an extrinsic by its hash and return a normalised dict.

        Uses ``POST /api/scan/extrinsic`` with ``{"hash": txid}``.
        Also supports extrinsic_index format ("block-index").
        """
        txid = txid.strip()

        # Determine if this is a hash or an extrinsic index
        if "-" in txid and txid.replace("-", "").isdigit():
            payload = {"extrinsic_index": txid}
        else:
            payload = {"hash": txid}

        data = self._post("/api/scan/extrinsic", payload)
        return self._normalize_extrinsic(data)

    # ---- address transactions (transfers) --------------------------------

    def get_address_transactions(
        self, address: str, limit: int = 50
    ) -> list[dict]:
        """Return up to *limit* transfers for *address*.

        Uses ``POST /api/v2/scan/transfers`` with pagination.
        """
        address = self.normalize_address(address)
        result_txs: list[dict] = []
        page = 0
        page_size = min(limit, 25)  # Subscan default max row

        while len(result_txs) < limit:
            payload = {
                "address": address,
                "row": page_size,
                "page": page,
            }
            try:
                data = self._post("/api/v2/scan/transfers", payload)
            except RuntimeError as exc:
                logger.warning(
                    "Failed to fetch Polkadot transfers for %s: %s",
                    address, exc,
                )
                break

            transfers = data.get("transfers", [])
            if not transfers:
                break

            for transfer in transfers:
                if len(result_txs) >= limit:
                    break
                result_txs.append(self._normalize_transfer(transfer))

            if len(transfers) < page_size:
                break
            page += 1

        return result_txs

    # ---- UTXOs (not applicable) ------------------------------------------

    def get_utxos(self, address: str) -> list[dict]:
        """Polkadot uses an account model, not UTXOs.  Always returns ``[]``."""
        return []

    # ---- block info ------------------------------------------------------

    def get_block(self, block_id: str | int) -> dict:
        """Fetch block metadata by number or hash.

        Uses ``POST /api/scan/block`` with ``{"block_num": id}`` or
        ``{"block_hash": id}``.
        """
        block_id_str = str(block_id).strip()

        if block_id_str.startswith("0x") or (
            len(block_id_str) == 66 and block_id_str.isalnum()
        ):
            payload = {"block_hash": block_id_str}
        else:
            payload = {"block_num": int(block_id_str)}

        data = self._post("/api/scan/block", payload)

        return {
            "hash": data.get("hash", ""),
            "height": data.get("block_num"),
            "timestamp": _parse_timestamp(data.get("block_timestamp")),
            "tx_count": data.get("extrinsics_count", 0),
            "event_count": data.get("event_count", 0),
            "validator": data.get("validator", ""),
            "parent_hash": data.get("parent_hash", ""),
            "state_root": data.get("state_root", ""),
            "finalized": data.get("finalized", False),
        }

    # ---- address info ----------------------------------------------------

    def get_address_info(self, address: str) -> dict:
        """Return account information for *address*.

        Uses ``POST /api/v2/scan/search`` for account overview.
        """
        address = self.normalize_address(address)

        data = self._post("/api/v2/scan/search", {"key": address})

        account = data.get("account", {})
        balance_planck = int(account.get("balance", "0").replace(",", "") or "0")
        locked_planck = int(account.get("balance_lock", "0").replace(",", "") or "0")

        return {
            "address": address,
            "balance": balance_planck,
            "balance_dot": _planck_to_dot(balance_planck),
            "locked": locked_planck,
            "locked_dot": _planck_to_dot(locked_planck),
            "nonce": account.get("nonce", 0),
            "display": account.get("display", ""),
            "judgements": account.get("judgements", []),
            "account_index": account.get("account_index", ""),
            "is_nominator": account.get("is_nominator", False),
            "is_validator": account.get("is_validator", False),
        }

    # ---- staking nominations ---------------------------------------------

    def get_nominations(self, address: str) -> list[dict]:
        """Return the list of validators nominated by *address*.

        Uses ``POST /api/scan/staking/nominator`` to get nomination targets.
        """
        address = self.normalize_address(address)
        try:
            data = self._post("/api/scan/staking/nominator", {"address": address})
        except RuntimeError as exc:
            logger.warning(
                "Failed to fetch nominations for %s: %s", address, exc,
            )
            return []

        targets = data.get("targets", [])
        if isinstance(targets, list):
            return [
                {
                    "validator_address": t if isinstance(t, str) else t.get("address", ""),
                    "validator_display": "" if isinstance(t, str) else t.get("display", ""),
                }
                for t in targets
            ]
        return []

    # ---- identity --------------------------------------------------------

    def get_identity(self, address: str) -> dict:
        """Return on-chain identity for *address*.

        Uses ``POST /api/scan/account/identity`` if available, or
        falls back to the identity fields from account search.
        """
        address = self.normalize_address(address)
        try:
            data = self._post("/api/v2/scan/search", {"key": address})
        except RuntimeError:
            return {}

        account = data.get("account", {})
        return {
            "display": account.get("display", ""),
            "legal": account.get("legal", ""),
            "web": account.get("web", ""),
            "email": account.get("email", ""),
            "twitter": account.get("twitter", ""),
            "riot": account.get("riot", ""),
            "judgements": account.get("judgements", []),
            "sub_accounts": account.get("sub_accounts", []),
            "parent_address": account.get("parent", {}).get("address", ""),
            "parent_display": account.get("parent", {}).get("display", ""),
        }

    # ---- batch fetch -----------------------------------------------------

    def get_transaction_batch(self, txids: list[str]) -> list[dict]:
        """Fetch multiple extrinsics sequentially with rate limiting."""
        results: list[dict] = []
        for txid in txids:
            try:
                results.append(self.get_transaction(txid))
            except Exception as exc:
                logger.warning(
                    "Failed to fetch Polkadot extrinsic %s: %s", txid, exc
                )
        return results

    # ---- internal: normalise extrinsic -----------------------------------

    @staticmethod
    def _normalize_extrinsic(data: dict) -> dict:
        """Convert a Subscan extrinsic response to ChainCluster format."""
        extrinsic_hash = data.get("extrinsic_hash", data.get("hash", ""))
        block_num = data.get("block_num")
        block_time = _parse_timestamp(data.get("block_timestamp"))

        # Fee
        fee = int(data.get("fee", "0") or "0")

        # Success
        success = data.get("success", False)

        # Call info
        call_module = data.get("call_module", "")
        call_module_function = data.get("call_module_function", "")
        tx_type = f"{call_module}.{call_module_function}" if call_module else ""

        # Sender (signer)
        sender = data.get("account_id", data.get("from", ""))

        # Build inputs/outputs from transfer info if present
        inputs: list[dict] = []
        outputs: list[dict] = []

        # For transfer-type extrinsics
        transfer = data.get("transfer", {})
        if transfer:
            from_addr = transfer.get("from", sender)
            to_addr = transfer.get("to", "")
            amount = int(transfer.get("amount", "0") or "0")
            if from_addr:
                inputs.append({"address": from_addr, "value": amount})
            if to_addr:
                outputs.append({"address": to_addr, "value": amount})

        # Params (extrinsic call parameters)
        params = data.get("params", [])
        if isinstance(params, str):
            try:
                params = json.loads(params)
            except (json.JSONDecodeError, TypeError):
                params = []

        # Events
        events = data.get("event", data.get("events", []))

        return {
            "txid": extrinsic_hash,
            "extrinsic_index": data.get("extrinsic_index", ""),
            "block_height": block_num,
            "block_time": block_time,
            "fee": fee,
            "fee_dot": _planck_to_dot(fee),
            "inputs": inputs,
            "outputs": outputs,
            "tx_type": tx_type,
            "call_module": call_module,
            "call_function": call_module_function,
            "sender": sender,
            "success": success,
            "params": params,
            "events": events,
            "nonce": data.get("nonce", 0),
            "metadata": {
                "signature": data.get("signature", ""),
                "lifetime": data.get("lifetime", {}),
            },
        }

    @staticmethod
    def _normalize_transfer(transfer: dict) -> dict:
        """Convert a Subscan transfer record to ChainCluster format."""
        from_addr = transfer.get("from", "")
        to_addr = transfer.get("to", "")
        amount = int(transfer.get("amount", "0").replace(",", "") or "0")
        fee = int(transfer.get("fee", "0").replace(",", "") or "0")
        block_time = _parse_timestamp(transfer.get("block_timestamp"))

        inputs = [{"address": from_addr, "value": amount}] if from_addr else []
        outputs = [{"address": to_addr, "value": amount}] if to_addr else []

        return {
            "txid": transfer.get("hash", ""),
            "extrinsic_index": transfer.get("extrinsic_index", ""),
            "block_height": transfer.get("block_num"),
            "block_time": block_time,
            "fee": fee,
            "fee_dot": _planck_to_dot(fee),
            "inputs": inputs,
            "outputs": outputs,
            "tx_type": f"{transfer.get('module', 'Balances')}.transfer",
            "call_module": transfer.get("module", "Balances"),
            "call_function": "transfer",
            "sender": from_addr,
            "destination": to_addr,
            "amount": amount,
            "amount_dot": _planck_to_dot(amount),
            "success": transfer.get("success", True),
            "asset_symbol": transfer.get("asset_symbol", "DOT"),
            "metadata": {
                "event_idx": transfer.get("event_idx"),
            },
        }


# ---------------------------------------------------------------------------
# PolkadotSampleAdapter -- offline / demo mode
# ---------------------------------------------------------------------------

class PolkadotSampleAdapter(ChainAdapter):
    """Offline adapter that serves pre-recorded Polkadot data from
    local JSON files.

    Expected directory layout under *sample_data_dir*::

        sample_data/polkadot/
            transactions/<hash>.json
            addresses/<address>.json
            blocks/<height>.json
    """

    @property
    def chain_name(self) -> str:
        return "polkadot"

    @property
    def is_available(self) -> bool:
        return self._base_dir.is_dir()

    def __init__(
        self,
        config: Optional[ChainClusterConfig] = None,
        sample_data_dir: Optional[str] = None,
    ) -> None:
        self._config = config or load_config()
        if sample_data_dir is not None:
            self._base_dir = Path(sample_data_dir) / "polkadot"
        else:
            self._base_dir = Path(self._config.sample_data_dir) / "polkadot"
        self._tx_dir = self._base_dir / "transactions"
        self._addr_dir = self._base_dir / "addresses"
        self._block_dir = self._base_dir / "blocks"
        logger.info(
            "PolkadotSampleAdapter initialised -- data_dir=%s", self._base_dir
        )

    def _load_json(self, path: Path) -> Any:
        if not path.exists():
            raise FileNotFoundError(f"Sample data not found: {path}")
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)

    def normalize_address(self, address: str) -> str:
        addr = address.strip()
        if not _is_valid_polkadot_address(addr):
            raise ValueError(f"Invalid Polkadot address: {addr!r}")
        return addr

    def get_transaction(self, txid: str) -> dict:
        txid = txid.strip()
        path = self._tx_dir / f"{txid}.json"
        raw = self._load_json(path)
        data = raw.get("data", raw)
        return PolkadotAdapter._normalize_extrinsic(data)

    def get_address_transactions(
        self, address: str, limit: int = 50
    ) -> list[dict]:
        address = self.normalize_address(address)
        path = self._addr_dir / f"{address}.json"
        data = self._load_json(path)
        raw_transfers = data.get("transfers", data.get("transactions", []))
        result: list[dict] = []
        for transfer in raw_transfers[:limit]:
            result.append(PolkadotAdapter._normalize_transfer(transfer))
        return result

    def get_utxos(self, address: str) -> list[dict]:
        return []

    def get_block(self, block_id: str | int) -> dict:
        block_id_str = str(block_id).strip()
        path = self._block_dir / f"{block_id_str}.json"
        raw = self._load_json(path)
        data = raw.get("data", raw)
        return {
            "hash": data.get("hash", ""),
            "height": data.get("block_num"),
            "timestamp": _parse_timestamp(data.get("block_timestamp")),
            "tx_count": data.get("extrinsics_count", 0),
            "event_count": data.get("event_count", 0),
            "validator": data.get("validator", ""),
            "parent_hash": data.get("parent_hash", ""),
            "state_root": data.get("state_root", ""),
            "finalized": data.get("finalized", False),
        }

    def get_address_info(self, address: str) -> dict:
        address = self.normalize_address(address)
        path = self._addr_dir / f"{address}.json"
        data = self._load_json(path)
        account = data.get("account", data.get("info", {}))
        balance_planck = int(
            account.get("balance", "0").replace(",", "") or "0"
        )
        locked_planck = int(
            account.get("balance_lock", "0").replace(",", "") or "0"
        )
        return {
            "address": address,
            "balance": balance_planck,
            "balance_dot": _planck_to_dot(balance_planck),
            "locked": locked_planck,
            "locked_dot": _planck_to_dot(locked_planck),
            "nonce": account.get("nonce", 0),
            "display": account.get("display", ""),
            "judgements": account.get("judgements", []),
            "account_index": account.get("account_index", ""),
            "is_nominator": account.get("is_nominator", False),
            "is_validator": account.get("is_validator", False),
        }

    def get_nominations(self, address: str) -> list[dict]:
        """Load nominations from sample data."""
        address = self.normalize_address(address)
        path = self._addr_dir / f"{address}.json"
        try:
            data = self._load_json(path)
        except FileNotFoundError:
            return []
        targets = data.get("nominations", data.get("targets", []))
        return [
            {
                "validator_address": t if isinstance(t, str)
                    else t.get("address", ""),
                "validator_display": "" if isinstance(t, str)
                    else t.get("display", ""),
            }
            for t in targets
        ]

    def get_identity(self, address: str) -> dict:
        """Load identity from sample data."""
        address = self.normalize_address(address)
        path = self._addr_dir / f"{address}.json"
        try:
            data = self._load_json(path)
        except FileNotFoundError:
            return {}
        identity = data.get("identity", {})
        return {
            "display": identity.get("display", ""),
            "legal": identity.get("legal", ""),
            "web": identity.get("web", ""),
            "email": identity.get("email", ""),
            "twitter": identity.get("twitter", ""),
            "riot": identity.get("riot", ""),
            "judgements": identity.get("judgements", []),
            "sub_accounts": identity.get("sub_accounts", []),
            "parent_address": identity.get("parent", {}).get("address", ""),
            "parent_display": identity.get("parent", {}).get("display", ""),
        }

    def get_transaction_batch(self, txids: list[str]) -> list[dict]:
        results: list[dict] = []
        for txid in txids:
            try:
                results.append(self.get_transaction(txid))
            except FileNotFoundError:
                logger.warning(
                    "Sample data missing for Polkadot extrinsic %s", txid
                )
        return results

    def get_mempool_txs(self, address: str) -> list[dict]:
        return []
