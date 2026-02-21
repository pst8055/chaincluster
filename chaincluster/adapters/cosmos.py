"""Cosmos Hub blockchain adapter using the Cosmos REST (LCD) API.

This module provides two concrete adapters:

* **CosmosAdapter** -- live adapter that queries the Cosmos Hub REST
  endpoint (``https://rest.cosmos.directory/cosmoshub``) for transaction,
  account, balance, and staking data.
* **CosmosSampleAdapter** -- offline / demo adapter that reads
  pre-recorded Cosmos Hub data from local JSON files so the clustering
  engine can be exercised without network access.

Both implement the :class:`~chaincluster.adapters.base.ChainAdapter`
interface.

API endpoints
-------------
- Primary REST LCD: https://rest.cosmos.directory/cosmoshub
- Fallback LCD:     https://lcd-cosmoshub.keplr.app

The LCD (Light Client Daemon) API exposes RESTful endpoints for
querying the Cosmos Hub application state, including transactions,
accounts, balances, staking delegations, governance proposals, and
IBC (Inter-Blockchain Communication) transfers.

Transaction model
-----------------
Cosmos uses a *message-based* transaction model.  Each transaction
contains one or more ``messages`` (abbreviated ``msg``), each of which
is an action such as:

- ``/cosmos.bank.v1beta1.MsgSend`` -- token transfer
- ``/cosmos.staking.v1beta1.MsgDelegate`` -- stake delegation
- ``/cosmos.staking.v1beta1.MsgUndelegate`` -- un-stake
- ``/cosmos.gov.v1beta1.MsgVote`` -- governance vote
- ``/ibc.applications.transfer.v1.MsgTransfer`` -- IBC cross-chain transfer

Denomination
------------
The native token on Cosmos Hub is ATOM.  The smallest unit is
``uatom`` (micro-ATOM): 1 ATOM = 1,000,000 uatom.

Rate limits
-----------
Public LCD nodes generally allow 5-10 requests per second.
We default to ``cosmos_rps`` from the configuration.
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
# Cosmos constants
# ---------------------------------------------------------------------------

# 1 ATOM = 1,000,000 uatom
UATOM_PER_ATOM = 1_000_000

# Well-known Cosmos message type URLs
MSG_SEND = "/cosmos.bank.v1beta1.MsgSend"
MSG_MULTI_SEND = "/cosmos.bank.v1beta1.MsgMultiSend"
MSG_DELEGATE = "/cosmos.staking.v1beta1.MsgDelegate"
MSG_UNDELEGATE = "/cosmos.staking.v1beta1.MsgUndelegate"
MSG_BEGIN_REDELEGATE = "/cosmos.staking.v1beta1.MsgBeginRedelegate"
MSG_VOTE = "/cosmos.gov.v1beta1.MsgVote"
MSG_VOTE_V1 = "/cosmos.gov.v1.MsgVote"
MSG_DEPOSIT = "/cosmos.gov.v1beta1.MsgDeposit"
MSG_IBC_TRANSFER = "/ibc.applications.transfer.v1.MsgTransfer"
MSG_IBC_RECV = "/ibc.core.channel.v1.MsgRecvPacket"
MSG_IBC_ACK = "/ibc.core.channel.v1.MsgAcknowledgement"
MSG_WITHDRAW_REWARD = "/cosmos.distribution.v1beta1.MsgWithdrawDelegatorReward"
MSG_EXEC = "/cosmos.authz.v1beta1.MsgExec"
MSG_GRANT = "/cosmos.authz.v1beta1.MsgGrant"

# Known message type short names for display
MSG_TYPE_SHORT = {
    MSG_SEND: "MsgSend",
    MSG_MULTI_SEND: "MsgMultiSend",
    MSG_DELEGATE: "MsgDelegate",
    MSG_UNDELEGATE: "MsgUndelegate",
    MSG_BEGIN_REDELEGATE: "MsgBeginRedelegate",
    MSG_VOTE: "MsgVote",
    MSG_VOTE_V1: "MsgVote",
    MSG_DEPOSIT: "MsgDeposit",
    MSG_IBC_TRANSFER: "MsgTransfer",
    MSG_IBC_RECV: "MsgRecvPacket",
    MSG_IBC_ACK: "MsgAcknowledgement",
    MSG_WITHDRAW_REWARD: "MsgWithdrawDelegatorReward",
    MSG_EXEC: "MsgExec",
    MSG_GRANT: "MsgGrant",
}

# ---------------------------------------------------------------------------
# Address validation
# ---------------------------------------------------------------------------

_COSMOS_ADDRESS_RE = re.compile(r"^cosmos1[a-z0-9]{38}$")
_COSMOS_VALOPER_RE = re.compile(r"^cosmosvaloper1[a-z0-9]{38}$")
_COSMOS_VALCONS_RE = re.compile(r"^cosmosvalcons1[a-z0-9]{38}$")


def _is_valid_cosmos_address(address: str) -> bool:
    """Return True if *address* looks like a valid Cosmos Hub address.

    Supports standard account addresses (cosmos1...),
    validator operator addresses (cosmosvaloper1...), and
    validator consensus addresses (cosmosvalcons1...).

    This is a format-only check (prefix + length + charset) -- it
    does NOT verify the Bech32 checksum.
    """
    if _COSMOS_ADDRESS_RE.match(address):
        return True
    if _COSMOS_VALOPER_RE.match(address):
        return True
    if _COSMOS_VALCONS_RE.match(address):
        return True
    return False


def _uatom_to_atom(uatom: int | str) -> float:
    """Convert uatom (micro-ATOM) to ATOM."""
    return int(uatom) / UATOM_PER_ATOM


def _parse_cosmos_amount(coin: dict) -> dict:
    """Parse a Cosmos SDK ``Coin`` object (``{denom, amount}``).

    Returns a dict with value, denom, is_native, and value_atom fields.
    """
    denom = coin.get("denom", "")
    amount = int(coin.get("amount", "0"))
    is_native = denom == "uatom"
    return {
        "value": amount,
        "denom": denom,
        "is_native": is_native,
        "value_atom": _uatom_to_atom(amount) if is_native else None,
    }


def _extract_msg_type(type_url: str) -> str:
    """Extract the short message type name from a full protobuf type URL."""
    return MSG_TYPE_SHORT.get(type_url, type_url.rsplit(".", 1)[-1])


def _parse_timestamp(timestamp_str: str) -> int | None:
    """Parse an RFC 3339 timestamp string to Unix epoch seconds.

    Cosmos REST API returns timestamps like ``2024-01-15T12:34:56Z``
    or ``2024-01-15T12:34:56.123456789Z``.
    """
    if not timestamp_str:
        return None
    try:
        ts = timestamp_str.rstrip("Z")
        if "." in ts:
            date_part, frac = ts.split(".", 1)
            frac = frac[:6]
            ts = f"{date_part}.{frac}"
        from datetime import datetime, timezone
        dt = datetime.fromisoformat(ts).replace(tzinfo=timezone.utc)
        return int(dt.timestamp())
    except (ValueError, AttributeError):
        return None


# ---------------------------------------------------------------------------
# CosmosAdapter -- live network adapter
# ---------------------------------------------------------------------------

class CosmosAdapter(ChainAdapter):
    """Live Cosmos Hub adapter backed by the Cosmos REST (LCD) API.

    All data is fetched via HTTP GET requests to the LCD endpoint.
    A fallback endpoint is tried when the primary is unavailable.

    Parameters
    ----------
    config:
        Optional :class:`ChainClusterConfig`.  When *None*, the default
        configuration is loaded via :func:`load_config`.
    primary_url:
        Override the primary REST LCD endpoint URL.
    fallback_url:
        Override the fallback REST LCD endpoint URL.
    """

    DEFAULT_PRIMARY_URL = "https://rest.cosmos.directory/cosmoshub"
    DEFAULT_FALLBACK_URL = "https://lcd-cosmoshub.keplr.app"
    DEFAULT_RPS = 5.0

    @property
    def chain_name(self) -> str:
        return "cosmos"

    @property
    def is_available(self) -> bool:
        """Check reachability by requesting the latest block height."""
        try:
            resp = self._primary.get(
                "/cosmos/base/tendermint/v1beta1/blocks/latest"
            )
            if resp.status_code == 200:
                data = resp.json()
                height = data.get("block", {}).get("header", {}).get("height")
                return height is not None
        except Exception:
            pass
        try:
            resp = self._fallback.get(
                "/cosmos/base/tendermint/v1beta1/blocks/latest"
            )
            if resp.status_code == 200:
                data = resp.json()
                height = data.get("block", {}).get("header", {}).get("height")
                return height is not None
        except Exception:
            pass
        return False

    def __init__(
        self,
        config: Optional[ChainClusterConfig] = None,
        primary_url: Optional[str] = None,
        fallback_url: Optional[str] = None,
    ) -> None:
        self._config = config or load_config()
        self._primary_url = primary_url or self.DEFAULT_PRIMARY_URL
        self._fallback_url = fallback_url or self.DEFAULT_FALLBACK_URL
        rps = getattr(self._config.api, "cosmos_rps", self.DEFAULT_RPS)
        self._primary = RateLimitedSession(
            base_url=self._primary_url, rps=rps,
        )
        self._fallback = RateLimitedSession(
            base_url=self._fallback_url, rps=rps,
        )
        logger.info(
            "CosmosAdapter initialised -- primary=%s  fallback=%s  rps=%.1f",
            self._primary_url, self._fallback_url, rps,
        )

    # ---- HTTP helpers ----------------------------------------------------

    def _get_with_fallback(self, path: str, **kwargs: Any) -> dict:
        """Execute a GET request against primary, fall back on failure."""
        try:
            resp = self._primary.get(path, **kwargs)
            if resp.status_code == 200:
                return resp.json()
            logger.debug(
                "Primary Cosmos LCD returned HTTP %d for %s, trying fallback",
                resp.status_code, path,
            )
        except Exception as exc:
            logger.debug(
                "Primary Cosmos LCD failed for %s: %s, trying fallback",
                path, exc,
            )
        try:
            resp = self._fallback.get(path, **kwargs)
            if resp.status_code == 200:
                return resp.json()
            raise RuntimeError(
                f"Cosmos LCD HTTP {resp.status_code} for path={path}"
            )
        except RuntimeError:
            raise
        except Exception as exc:
            raise RuntimeError(
                f"Both Cosmos LCD endpoints failed for path={path}: {exc}"
            ) from exc

    # ---- address helpers -------------------------------------------------

    def normalize_address(self, address: str) -> str:
        """Validate and return the canonical form of a Cosmos address.

        Accepted prefixes:
        - ``cosmos1`` -- standard account (44 chars)
        - ``cosmosvaloper1`` -- validator operator (52 chars)
        - ``cosmosvalcons1`` -- validator consensus (52 chars)

        Raises ValueError if the address does not match.
        """
        if not isinstance(address, str) or not address.strip():
            raise ValueError("Address must be a non-empty string")
        addr = address.strip().lower()
        if not _is_valid_cosmos_address(addr):
            raise ValueError(
                f"Invalid Cosmos address: {addr!r} "
                "(expected cosmos1... [44 chars] or "
                "cosmosvaloper1... [52 chars])"
            )
        return addr

    # ---- single transaction ----------------------------------------------

    def get_transaction(self, txid: str) -> dict:
        """Fetch a transaction by its hash and return a normalised dict.

        Uses the Cosmos LCD ``/cosmos/tx/v1beta1/txs/{hash}`` endpoint.
        """
        txid = txid.strip().upper()
        data = self._get_with_fallback(f"/cosmos/tx/v1beta1/txs/{txid}")
        tx_response = data.get("tx_response", data)
        tx_body = data.get("tx", {}).get("body", {})
        return self._normalize_tx(tx_response, tx_body=tx_body)

    # ---- address transactions (paginated) --------------------------------

    def get_address_transactions(
        self, address: str, limit: int = 50
    ) -> list[dict]:
        """Return up to *limit* transactions for *address*.

        Uses the ``/cosmos/tx/v1beta1/txs`` endpoint with event filters
        for both sent and received transactions.
        """
        address = self.normalize_address(address)
        result_txs: list[dict] = []
        seen_txids: set[str] = set()

        self._fetch_address_txs(
            address, event_key="message.sender",
            result_txs=result_txs, seen_txids=seen_txids, limit=limit,
        )
        remaining = limit - len(result_txs)
        if remaining > 0:
            self._fetch_address_txs(
                address, event_key="transfer.recipient",
                result_txs=result_txs, seen_txids=seen_txids, limit=remaining,
            )

        result_txs.sort(
            key=lambda t: t.get("block_height", 0) or 0, reverse=True,
        )
        return result_txs[:limit]

    def _fetch_address_txs(
        self, address: str, event_key: str,
        result_txs: list[dict], seen_txids: set[str], limit: int,
    ) -> None:
        """Fetch transactions matching the given event filter."""
        offset = 0
        page_size = min(limit, 100)

        while len(result_txs) < limit + offset:
            params = {
                "events": f"{event_key}=\'{address}\'",
                "pagination.offset": str(offset),
                "pagination.limit": str(page_size),
                "order_by": "ORDER_BY_DESC",
            }
            try:
                data = self._get_with_fallback(
                    "/cosmos/tx/v1beta1/txs", params=params,
                )
            except RuntimeError as exc:
                logger.warning(
                    "Failed to fetch Cosmos txs for %s (event=%s): %s",
                    address, event_key, exc,
                )
                break

            tx_responses = data.get("tx_responses", [])
            txs = data.get("txs", [])
            if not tx_responses:
                break

            for i, tx_response in enumerate(tx_responses):
                txid = tx_response.get("txhash", "")
                if txid in seen_txids:
                    continue
                seen_txids.add(txid)
                tx_body = {}
                if i < len(txs):
                    tx_body = txs[i].get("body", {})
                normalized = self._normalize_tx(tx_response, tx_body=tx_body)
                result_txs.append(normalized)
                if len(result_txs) >= limit:
                    return

            total = data.get("pagination", {}).get("total")
            if total is not None:
                total = int(total)
                if offset + page_size >= total:
                    break
            offset += page_size
            if len(tx_responses) < page_size:
                break

    # ---- UTXOs (not applicable) ------------------------------------------

    def get_utxos(self, address: str) -> list[dict]:
        """Cosmos uses an account model, not UTXOs.  Always returns ``[]``."""
        return []

    # ---- block info ------------------------------------------------------

    def get_block(self, block_id: str | int) -> dict:
        """Fetch block metadata by height."""
        height = str(block_id).strip()
        data = self._get_with_fallback(
            f"/cosmos/base/tendermint/v1beta1/blocks/{height}"
        )
        block = data.get("block", {})
        header = block.get("header", {})
        block_id_obj = data.get("block_id", {})
        timestamp_str = header.get("time", "")
        tx_count = len(block.get("data", {}).get("txs", []))
        return {
            "hash": block_id_obj.get("hash", ""),
            "height": int(header.get("height", height)),
            "timestamp": _parse_timestamp(timestamp_str),
            "timestamp_raw": timestamp_str,
            "tx_count": tx_count,
            "proposer_address": header.get("proposer_address", ""),
            "chain_id": header.get("chain_id", "cosmoshub-4"),
        }

    # ---- address info ----------------------------------------------------

    def get_address_info(self, address: str) -> dict:
        """Return account information for *address*.

        Fetches account type and sequence from
        ``/cosmos/auth/v1beta1/accounts/{address}`` and balances from
        ``/cosmos/bank/v1beta1/balances/{address}``.
        """
        address = self.normalize_address(address)

        account_data = {}
        try:
            auth_data = self._get_with_fallback(
                f"/cosmos/auth/v1beta1/accounts/{address}"
            )
            account_data = auth_data.get("account", {})
        except RuntimeError as exc:
            logger.warning(
                "Failed to fetch Cosmos account info for %s: %s", address, exc
            )

        balances = []
        balance_uatom = 0
        try:
            balance_data = self._get_with_fallback(
                f"/cosmos/bank/v1beta1/balances/{address}"
            )
            raw_balances = balance_data.get("balances", [])
            for bal in raw_balances:
                parsed = _parse_cosmos_amount(bal)
                balances.append(parsed)
                if parsed["is_native"]:
                    balance_uatom += parsed["value"]
        except RuntimeError as exc:
            logger.warning(
                "Failed to fetch Cosmos balances for %s: %s", address, exc
            )

        account_type = account_data.get("@type", "unknown")
        base_account = account_data.get("base_account", account_data)

        return {
            "address": address,
            "account_type": account_type,
            "sequence": int(base_account.get("sequence", "0")),
            "account_number": int(base_account.get("account_number", "0")),
            "balances": balances,
            "balance_uatom": balance_uatom,
            "balance_atom": _uatom_to_atom(balance_uatom),
        }

    # ---- delegations -----------------------------------------------------

    def get_delegations(self, address: str) -> list[dict]:
        """Return active staking delegations for *address*.

        Uses ``/cosmos/staking/v1beta1/delegations/{address}``.
        """
        address = self.normalize_address(address)
        try:
            data = self._get_with_fallback(
                f"/cosmos/staking/v1beta1/delegations/{address}"
            )
        except RuntimeError as exc:
            logger.warning(
                "Failed to fetch Cosmos delegations for %s: %s", address, exc
            )
            return []

        delegations = []
        for entry in data.get("delegation_responses", []):
            delegation = entry.get("delegation", {})
            balance = entry.get("balance", {})
            delegations.append({
                "validator_address": delegation.get("validator_address", ""),
                "shares": delegation.get("shares", "0"),
                "balance_denom": balance.get("denom", "uatom"),
                "balance_amount": int(balance.get("amount", "0")),
            })
        return delegations

    # ---- IBC channels (informational) ------------------------------------

    def get_ibc_channels(self, limit: int = 100) -> list[dict]:
        """Return a list of open IBC channels.

        Uses ``/ibc/core/channel/v1/channels``.  Primarily informational
        for mapping channel IDs to counterparty chains.
        """
        try:
            data = self._get_with_fallback(
                "/ibc/core/channel/v1/channels",
                params={"pagination.limit": str(limit)},
            )
        except RuntimeError as exc:
            logger.warning("Failed to fetch IBC channels: %s", exc)
            return []

        channels = []
        for ch in data.get("channels", []):
            counterparty = ch.get("counterparty", {})
            channels.append({
                "channel_id": ch.get("channel_id", ""),
                "port_id": ch.get("port_id", ""),
                "state": ch.get("state", ""),
                "counterparty_channel_id": counterparty.get("channel_id", ""),
                "counterparty_port_id": counterparty.get("port_id", ""),
                "connection_hops": ch.get("connection_hops", []),
            })
        return channels

    # ---- batch fetch -----------------------------------------------------

    def get_transaction_batch(self, txids: list[str]) -> list[dict]:
        """Fetch multiple transactions sequentially with rate limiting."""
        results: list[dict] = []
        for txid in txids:
            try:
                results.append(self.get_transaction(txid))
            except Exception as exc:
                logger.warning("Failed to fetch Cosmos tx %s: %s", txid, exc)
        return results

    # ---- internal: normalise raw tx --------------------------------------

    @staticmethod
    def _normalize_tx(
        tx_response: dict,
        *,
        tx_body: Optional[dict] = None,
    ) -> dict:
        """Convert a Cosmos LCD tx_response dict to the ChainCluster
        internal representation."""
        txid = tx_response.get("txhash", "")
        height = tx_response.get("height")
        if height is not None:
            height = int(height)

        timestamp_str = tx_response.get("timestamp", "")
        block_time = _parse_timestamp(timestamp_str)

        code = tx_response.get("code", 0)
        success = code == 0

        gas_wanted = int(tx_response.get("gas_wanted", "0"))
        gas_used = int(tx_response.get("gas_used", "0"))

        fee_amounts = []
        auth_info = tx_response.get("tx", {}).get("auth_info", {})
        fee_obj = auth_info.get("fee", {})
        for coin in fee_obj.get("amount", []):
            fee_amounts.append(_parse_cosmos_amount(coin))

        fee_uatom = 0
        for fa in fee_amounts:
            if fa.get("is_native"):
                fee_uatom = fa["value"]
                break

        memo = ""
        if tx_body:
            memo = tx_body.get("memo", "")
        if not memo:
            memo = (
                tx_response.get("tx", {}).get("body", {}).get("memo", "")
            )

        messages = []
        raw_messages = []
        if tx_body and tx_body.get("messages"):
            raw_messages = tx_body["messages"]
        else:
            raw_messages = (
                tx_response.get("tx", {}).get("body", {}).get("messages", [])
            )

        inputs: list[dict] = []
        outputs: list[dict] = []
        sender = ""
        primary_msg_type = ""

        for msg in raw_messages:
            type_url = msg.get("@type", "")
            msg_type_short = _extract_msg_type(type_url)
            if not primary_msg_type:
                primary_msg_type = msg_type_short

            parsed_msg = {"type_url": type_url, "type": msg_type_short}

            if type_url == MSG_SEND:
                from_addr = msg.get("from_address", "")
                to_addr = msg.get("to_address", "")
                amounts = [
                    _parse_cosmos_amount(c) for c in msg.get("amount", [])
                ]
                parsed_msg.update({
                    "from_address": from_addr, "to_address": to_addr,
                    "amounts": amounts,
                })
                if not sender:
                    sender = from_addr
                total_uatom = sum(
                    a["value"] for a in amounts if a.get("is_native")
                )
                inputs.append({"address": from_addr, "value": total_uatom})
                outputs.append({"address": to_addr, "value": total_uatom})

            elif type_url == MSG_MULTI_SEND:
                multi_inputs = msg.get("inputs", [])
                multi_outputs = msg.get("outputs", [])
                parsed_msg["inputs"] = multi_inputs
                parsed_msg["outputs"] = multi_outputs
                for mi in multi_inputs:
                    addr = mi.get("address", "")
                    coins = [_parse_cosmos_amount(c) for c in mi.get("coins", [])]
                    total = sum(c["value"] for c in coins if c.get("is_native"))
                    inputs.append({"address": addr, "value": total})
                    if not sender:
                        sender = addr
                for mo in multi_outputs:
                    addr = mo.get("address", "")
                    coins = [_parse_cosmos_amount(c) for c in mo.get("coins", [])]
                    total = sum(c["value"] for c in coins if c.get("is_native"))
                    outputs.append({"address": addr, "value": total})

            elif type_url == MSG_DELEGATE:
                delegator = msg.get("delegator_address", "")
                validator = msg.get("validator_address", "")
                amount = _parse_cosmos_amount(msg.get("amount", {}))
                parsed_msg.update({
                    "delegator_address": delegator,
                    "validator_address": validator, "amount": amount,
                })
                if not sender:
                    sender = delegator

            elif type_url == MSG_UNDELEGATE:
                delegator = msg.get("delegator_address", "")
                validator = msg.get("validator_address", "")
                amount = _parse_cosmos_amount(msg.get("amount", {}))
                parsed_msg.update({
                    "delegator_address": delegator,
                    "validator_address": validator, "amount": amount,
                })
                if not sender:
                    sender = delegator

            elif type_url == MSG_BEGIN_REDELEGATE:
                delegator = msg.get("delegator_address", "")
                src_val = msg.get("validator_src_address", "")
                dst_val = msg.get("validator_dst_address", "")
                amount = _parse_cosmos_amount(msg.get("amount", {}))
                parsed_msg.update({
                    "delegator_address": delegator,
                    "validator_src_address": src_val,
                    "validator_dst_address": dst_val, "amount": amount,
                })
                if not sender:
                    sender = delegator

            elif type_url in (MSG_VOTE, MSG_VOTE_V1):
                voter = msg.get("voter", "")
                proposal_id = msg.get("proposal_id", "")
                option = msg.get("option", "")
                parsed_msg.update({
                    "voter": voter, "proposal_id": proposal_id,
                    "option": option,
                })
                if not sender:
                    sender = voter

            elif type_url == MSG_IBC_TRANSFER:
                ibc_sender = msg.get("sender", "")
                receiver = msg.get("receiver", "")
                token = _parse_cosmos_amount(msg.get("token", {}))
                source_port = msg.get("source_port", "")
                source_channel = msg.get("source_channel", "")
                timeout_height = msg.get("timeout_height", {})
                timeout_timestamp = msg.get("timeout_timestamp", "")
                parsed_msg.update({
                    "sender": ibc_sender, "receiver": receiver,
                    "token": token, "source_port": source_port,
                    "source_channel": source_channel,
                    "timeout_height": timeout_height,
                    "timeout_timestamp": timeout_timestamp,
                    "memo": msg.get("memo", ""),
                })
                if not sender:
                    sender = ibc_sender
                inputs.append({"address": ibc_sender, "value": token["value"]})
                outputs.append({"address": receiver, "value": token["value"]})

            elif type_url == MSG_WITHDRAW_REWARD:
                delegator = msg.get("delegator_address", "")
                validator = msg.get("validator_address", "")
                parsed_msg.update({
                    "delegator_address": delegator,
                    "validator_address": validator,
                })
                if not sender:
                    sender = delegator

            else:
                for key in ("sender", "from_address", "delegator_address",
                            "voter", "proposer", "authority"):
                    val = msg.get(key, "")
                    if val:
                        parsed_msg["sender"] = val
                        if not sender:
                            sender = val
                        break

            messages.append(parsed_msg)

        if not primary_msg_type and messages:
            primary_msg_type = messages[0].get("type", "unknown")

        log_events = []
        for log_entry in tx_response.get("logs", tx_response.get("events", [])):
            if isinstance(log_entry, dict):
                events = log_entry.get("events", [log_entry])
                for ev in events:
                    log_events.append({
                        "type": ev.get("type", ""),
                        "attributes": [
                            {"key": attr.get("key", ""), "value": attr.get("value", "")}
                            for attr in ev.get("attributes", [])
                        ],
                    })

        return {
            "txid": txid, "block_height": height,
            "block_time": block_time, "timestamp_raw": timestamp_str,
            "fee": fee_uatom, "fee_amounts": fee_amounts,
            "gas_wanted": gas_wanted, "gas_used": gas_used,
            "inputs": inputs, "outputs": outputs,
            "messages": messages, "tx_type": primary_msg_type,
            "sender": sender, "memo": memo,
            "success": success, "code": code,
            "log_events": log_events,
            "raw_log": tx_response.get("raw_log", ""),
            "metadata": {"message_count": len(messages)},
        }


# ---------------------------------------------------------------------------
# CosmosSampleAdapter -- offline / demo mode
# ---------------------------------------------------------------------------

class CosmosSampleAdapter(ChainAdapter):
    """Offline adapter that serves pre-recorded Cosmos Hub data from
    local JSON files.

    Expected directory layout under *sample_data_dir*::

        sample_data/cosmos/
            transactions/<hash>.json
            addresses/<address>.json
            blocks/<height>.json
    """

    @property
    def chain_name(self) -> str:
        return "cosmos"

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
            self._base_dir = Path(sample_data_dir) / "cosmos"
        else:
            self._base_dir = Path(self._config.sample_data_dir) / "cosmos"
        self._tx_dir = self._base_dir / "transactions"
        self._addr_dir = self._base_dir / "addresses"
        self._block_dir = self._base_dir / "blocks"
        logger.info("CosmosSampleAdapter initialised -- data_dir=%s", self._base_dir)

    def _load_json(self, path: Path) -> Any:
        if not path.exists():
            raise FileNotFoundError(f"Sample data not found: {path}")
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)

    def normalize_address(self, address: str) -> str:
        addr = address.strip().lower()
        if not _is_valid_cosmos_address(addr):
            raise ValueError(f"Invalid Cosmos address: {addr!r}")
        return addr

    def get_transaction(self, txid: str) -> dict:
        txid = txid.strip().upper()
        path = self._tx_dir / f"{txid}.json"
        raw = self._load_json(path)
        tx_response = raw.get("tx_response", raw)
        tx_body = raw.get("tx", {}).get("body", {})
        return CosmosAdapter._normalize_tx(tx_response, tx_body=tx_body)

    def get_address_transactions(
        self, address: str, limit: int = 50
    ) -> list[dict]:
        address = self.normalize_address(address)
        path = self._addr_dir / f"{address}.json"
        data = self._load_json(path)
        raw_txs = data.get("transactions", data.get("tx_responses", []))
        result: list[dict] = []
        for raw_tx in raw_txs[:limit]:
            tx_response = raw_tx.get("tx_response", raw_tx)
            tx_body = raw_tx.get("tx", {}).get("body", {})
            result.append(
                CosmosAdapter._normalize_tx(tx_response, tx_body=tx_body)
            )
        return result

    def get_utxos(self, address: str) -> list[dict]:
        return []

    def get_block(self, block_id: str | int) -> dict:
        block_id_str = str(block_id).strip()
        path = self._block_dir / f"{block_id_str}.json"
        raw = self._load_json(path)
        block = raw.get("block", raw)
        header = block.get("header", {})
        timestamp_str = header.get("time", "")
        return {
            "hash": raw.get("block_id", {}).get("hash", ""),
            "height": int(header.get("height", block_id_str)),
            "timestamp": _parse_timestamp(timestamp_str),
            "timestamp_raw": timestamp_str,
            "tx_count": len(block.get("data", {}).get("txs", [])),
            "proposer_address": header.get("proposer_address", ""),
            "chain_id": header.get("chain_id", "cosmoshub-4"),
        }

    def get_address_info(self, address: str) -> dict:
        address = self.normalize_address(address)
        path = self._addr_dir / f"{address}.json"
        data = self._load_json(path)
        account_data = data.get("account", data.get("info", {}))
        base_account = account_data.get("base_account", account_data)
        balances = data.get("balances", [])
        parsed_balances = [_parse_cosmos_amount(b) for b in balances]
        balance_uatom = sum(
            b["value"] for b in parsed_balances if b.get("is_native")
        )
        return {
            "address": address,
            "account_type": account_data.get("@type", "unknown"),
            "sequence": int(base_account.get("sequence", "0")),
            "account_number": int(base_account.get("account_number", "0")),
            "balances": parsed_balances,
            "balance_uatom": balance_uatom,
            "balance_atom": _uatom_to_atom(balance_uatom),
        }

    def get_delegations(self, address: str) -> list[dict]:
        """Load delegations from sample data."""
        address = self.normalize_address(address)
        path = self._addr_dir / f"{address}.json"
        try:
            data = self._load_json(path)
        except FileNotFoundError:
            return []
        delegations = data.get("delegations", [])
        return [
            {
                "validator_address": d.get("delegation", d).get(
                    "validator_address", d.get("validator_address", "")),
                "shares": d.get("delegation", d).get("shares", d.get("shares", "0")),
                "balance_denom": d.get("balance", d).get(
                    "denom", d.get("balance_denom", "uatom")),
                "balance_amount": int(d.get("balance", d).get(
                    "amount", d.get("balance_amount", "0"))),
            }
            for d in delegations
        ]

    def get_transaction_batch(self, txids: list[str]) -> list[dict]:
        results: list[dict] = []
        for txid in txids:
            try:
                results.append(self.get_transaction(txid))
            except FileNotFoundError:
                logger.warning("Sample data missing for Cosmos tx %s", txid)
        return results

    def get_mempool_txs(self, address: str) -> list[dict]:
        return []
