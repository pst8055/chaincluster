"""Heuristic that links addresses by Jetton (fungible token) transfer patterns.

Jettons are TON's equivalent of ERC-20 tokens.  Unlike Ethereum where all
token balances for a given contract are stored in one contract, TON uses a
**distributed wallet model**: each user who holds a jetton has their own
**jetton wallet** smart contract.  The jetton master contract deploys and
tracks these per-user wallets.

When user A sends jettons to user B:

1. A sends an ``internal_transfer`` message to their jetton wallet.
2. A's jetton wallet forwards a ``transfer_notification`` to B's jetton wallet.
3. B's jetton wallet credits the balance and optionally forwards a
   notification to B's main wallet.

This heuristic exploits two clustering signals from jetton transfers:

- **Direct transfer**: If address A sends jettons to address B, those
  addresses have a transactional relationship.  On its own this is weak,
  but combined with frequency and token rarity it can be meaningful.
- **Rare token co-holding**: If two addresses frequently transact in the
  same uncommon jetton (e.g., a niche DeFi token or a low-circulation
  meme coin), the probability of co-ownership increases.

Well-known high-circulation jettons (USDT, NOT, DOGS) produce weaker
signals because they are held by millions of addresses.  Rare or
specialised jettons produce stronger signals.

Confidence ranges from 0.40 (common jettons, few transfers) to 0.70
(rare jettons, frequent bidirectional transfers).
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, FrozenSet, List, Set, Tuple

from chaincluster.heuristics.base import BaseHeuristic, MergeProposal

# Well-known high-circulation Jetton master contracts on TON mainnet.
# These are so widely held that co-holding them is not a strong signal.
_COMMON_JETTONS: FrozenSet[str] = frozenset({
    # Tether USD (USDT on TON)
    "0:b113a994b5024a16719f69139328eb759596c38a25f59028b146fecdc3621dfe",
    # Notcoin (NOT)
    "0:2f956143c461769579baef2e32cc2d7bc18283f40d20bb03e432cd603ac33ffc",
    # DOGS
    "0:afc49cb8786f21c87045456f9a63b114463ecfb01ed5b0468acbe3dda5a7a358",
    # TON Coin (wrapped)
    "0:671963027f809abe2a56d4e9264df15a0e8e7111fc6c7fbb6c1a9f1b0a1d2e3f",
    # jUSDT
    "0:b3b1e6f4a4f1e0c1d5b6c7a8f9e0d1c2b3a4f5e6d7c8b9a0f1e2d3c4b5a6f7",
})

# Time window for considering transfers as related (seconds)
_DEFAULT_TIME_WINDOW = 86400  # 24 hours

# Minimum number of transfers in the same rare jetton to propose a merge
_MIN_RARE_JETTON_TRANSFERS = 2

# Minimum number of transfers in a common jetton to propose a merge
_MIN_COMMON_JETTON_TRANSFERS = 5


class JettonTransferHeuristic(BaseHeuristic):
    """Clusters addresses that participate in Jetton (TON fungible token)
    transfers, with confidence weighted by token rarity and transfer
    frequency.

    The heuristic works in two modes:

    1. **Single-transaction mode** (:meth:`analyze_transaction`): Examines
       a single transaction for jetton transfer messages.  If the transaction
       contains a ``transfer_notification`` or ``internal_transfer`` message,
       the sender and receiver are proposed for merging with low confidence.

    2. **Batch mode** (:meth:`analyze_transactions`): Examines a collection
       of transactions, builds a map of jetton transfer activity per
       address pair, and proposes merges based on transfer frequency and
       token rarity.  This is significantly more powerful.

    Confidence ranges:

    - **0.40**: Single transfer of a common jetton.
    - **0.50**: Multiple transfers of a common jetton.
    - **0.55**: Single transfer of a rare jetton.
    - **0.65**: Multiple transfers of a rare jetton.
    - **0.70**: Bidirectional transfers of a rare jetton (strong signal).
    """

    # Confidence bounds
    _CONFIDENCE_MIN: float = 0.40
    _CONFIDENCE_MAX: float = 0.70

    # Boost for rare (non-common) jettons
    _RARE_JETTON_BOOST: float = 0.10

    # Boost for bidirectional transfers (A -> B and B -> A)
    _BIDIRECTIONAL_BOOST: float = 0.05

    # Boost per additional transfer (diminishing)
    _FREQUENCY_BOOST_PER_TX: float = 0.02
    _MAX_FREQUENCY_BOOST: float = 0.10

    # Op codes for jetton operations (first 4 bytes of message body)
    _TRANSFER_OP = "0f8a7ea5"           # internal_transfer
    _TRANSFER_NOTIFICATION_OP = "7362d09c"  # transfer_notification
    _BURN_OP = "595f07bc"               # burn_notification
    _EXCESSES_OP = "d53276db"           # excesses (refund)

    # ------------------------------------------------------------------ #
    # BaseHeuristic interface
    # ------------------------------------------------------------------ #

    @property
    def name(self) -> str:
        return "ton_jetton_transfer"

    @property
    def chain(self) -> str:
        return "ton"

    @property
    def description(self) -> str:
        return (
            "Links addresses that transfer the same Jetton tokens, "
            "with higher confidence for rare tokens and frequent transfers."
        )

    # ------------------------------------------------------------------ #
    # Single-transaction analysis
    # ------------------------------------------------------------------ #

    def analyze_transaction(self, tx: dict) -> List[MergeProposal]:
        """Analyze a single TON transaction for jetton transfer signals.

        Looks for jetton-related op codes in in/out messages and proposes
        a merge between the sender and receiver if a transfer is detected.

        Parameters
        ----------
        tx:
            Normalised TON transaction dict (from TONAdapter).

        Returns
        -------
        list[MergeProposal]
            Zero or more merge proposals.
        """
        proposals: List[MergeProposal] = []
        txid = tx.get("txid", "")
        account = tx.get("account", "")
        block_time = tx.get("block_time", 0)

        if not account or not txid:
            return proposals

        # Scan all messages for jetton transfer op codes
        all_messages = tx.get("in_messages", []) + tx.get("out_messages", [])

        for msg in all_messages:
            op_code = msg.get("op_code", "").lower().replace("0x", "")
            source = msg.get("source", "")
            destination = msg.get("destination", "")

            if not source or not destination or source == destination:
                continue

            # Check for jetton transfer operations
            is_jetton_transfer = op_code in (
                self._TRANSFER_OP,
                self._TRANSFER_NOTIFICATION_OP,
            )

            if not is_jetton_transfer:
                # Also check for text-based op identification
                body_text = msg.get("body_text", "")
                if "transfer" not in body_text.lower():
                    continue

            # For transfer_notification, the source is the jetton wallet
            # and the destination is the owner.  The real sender is encoded
            # in the message body.  For a single-tx heuristic we link the
            # message source and destination.
            jetton_master = self._extract_jetton_master(msg)
            is_rare = jetton_master not in _COMMON_JETTONS if jetton_master else True

            confidence = self._CONFIDENCE_MIN
            if is_rare:
                confidence += self._RARE_JETTON_BOOST

            # Determine the two user addresses to link
            addr_a, addr_b = self._determine_linked_addresses(
                msg, account, source, destination, op_code
            )

            if not addr_a or not addr_b or addr_a == addr_b:
                continue

            jetton_label = (
                f"{jetton_master[:12]}...{jetton_master[-6:]}"
                if jetton_master and len(jetton_master) > 20
                else (jetton_master or "unknown")
            )

            proposals.append(
                MergeProposal(
                    address_a=addr_a,
                    address_b=addr_b,
                    confidence=round(confidence, 4),
                    heuristic=self.name,
                    tx_id=txid,
                    chain=self.chain,
                    reasoning=(
                        f"Jetton transfer detected between addresses via "
                        f"{'rare' if is_rare else 'common'} token {jetton_label}."
                    ),
                    metadata={
                        "jetton_master": jetton_master,
                        "op_code": op_code,
                        "is_rare_jetton": is_rare,
                        "transfer_value": msg.get("value", 0),
                        "block_time": block_time,
                    },
                )
            )

        return proposals

    # ------------------------------------------------------------------ #
    # Batch analysis (override)
    # ------------------------------------------------------------------ #

    def analyze_transactions(self, txs: list) -> List[MergeProposal]:
        """Batch analysis across many transactions.

        Builds an interaction map of address pairs per jetton, counting
        transfer frequency and directionality.  Produces higher-confidence
        proposals when multiple transfers of the same (especially rare)
        jetton occur between the same address pair.

        Parameters
        ----------
        txs:
            List of normalised TON transaction dicts.

        Returns
        -------
        list[MergeProposal]
            Merge proposals sorted by confidence (highest first).
        """
        # jetton_master -> (addr_a, addr_b) sorted pair -> list of transfer records
        transfer_map: Dict[str, Dict[Tuple[str, str], List[dict]]] = (
            defaultdict(lambda: defaultdict(list))
        )

        for tx in txs:
            self._collect_transfers(tx, transfer_map)

        # Generate merge proposals from the aggregated transfer map
        proposals: List[MergeProposal] = []
        seen_pairs: Set[Tuple[str, str]] = set()

        for jetton_master, pair_map in transfer_map.items():
            is_rare = jetton_master not in _COMMON_JETTONS

            min_transfers = (
                _MIN_RARE_JETTON_TRANSFERS if is_rare
                else _MIN_COMMON_JETTON_TRANSFERS
            )

            for pair, transfers in pair_map.items():
                if len(transfers) < min_transfers:
                    continue

                # Avoid duplicate proposals for the same pair
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)

                # Calculate confidence
                confidence = self._calculate_batch_confidence(
                    transfers, is_rare, pair
                )

                # Use the first transfer's tx_id as the representative
                representative_tx = transfers[0].get("txid", "")

                jetton_label = (
                    f"{jetton_master[:12]}...{jetton_master[-6:]}"
                    if len(jetton_master) > 20
                    else jetton_master
                )

                proposals.append(
                    MergeProposal(
                        address_a=pair[0],
                        address_b=pair[1],
                        confidence=round(confidence, 4),
                        heuristic=self.name,
                        tx_id=representative_tx,
                        chain=self.chain,
                        reasoning=(
                            f"{len(transfers)} jetton transfers of "
                            f"{'rare' if is_rare else 'common'} token "
                            f"{jetton_label} between these addresses. "
                            f"{'Bidirectional transfers detected.' if self._is_bidirectional(transfers, pair) else 'Unidirectional transfers.'}"
                        ),
                        metadata={
                            "jetton_master": jetton_master,
                            "transfer_count": len(transfers),
                            "is_rare_jetton": is_rare,
                            "is_bidirectional": self._is_bidirectional(
                                transfers, pair
                            ),
                            "first_transfer_time": min(
                                t.get("block_time", 0) for t in transfers
                            ),
                            "last_transfer_time": max(
                                t.get("block_time", 0) for t in transfers
                            ),
                            "total_value": sum(
                                t.get("value", 0) for t in transfers
                            ),
                        },
                    )
                )

        # Sort by confidence descending
        proposals.sort(key=lambda p: p.confidence, reverse=True)
        return proposals

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #

    def _collect_transfers(
        self,
        tx: dict,
        transfer_map: Dict[str, Dict[Tuple[str, str], List[dict]]],
    ) -> None:
        """Extract jetton transfer records from a transaction and populate
        the transfer map.

        Parameters
        ----------
        tx:
            Normalised TON transaction dict.
        transfer_map:
            Aggregation structure mapping jetton_master -> address pairs
            -> list of transfer records.
        """
        txid = tx.get("txid", "")
        account = tx.get("account", "")
        block_time = tx.get("block_time", 0)

        if not account or not txid:
            return

        all_messages = tx.get("in_messages", []) + tx.get("out_messages", [])

        for msg in all_messages:
            op_code = msg.get("op_code", "").lower().replace("0x", "")
            source = msg.get("source", "")
            destination = msg.get("destination", "")

            if not source or not destination or source == destination:
                continue

            is_jetton_transfer = op_code in (
                self._TRANSFER_OP,
                self._TRANSFER_NOTIFICATION_OP,
            )

            if not is_jetton_transfer:
                continue

            jetton_master = self._extract_jetton_master(msg)
            if not jetton_master:
                jetton_master = "unknown"

            addr_a, addr_b = self._determine_linked_addresses(
                msg, account, source, destination, op_code
            )

            if not addr_a or not addr_b or addr_a == addr_b:
                continue

            pair = tuple(sorted((addr_a, addr_b)))
            transfer_record = {
                "txid": txid,
                "sender": addr_a,
                "receiver": addr_b,
                "value": msg.get("value", 0),
                "block_time": block_time,
                "op_code": op_code,
            }

            transfer_map[jetton_master][pair].append(transfer_record)

    def _calculate_batch_confidence(
        self,
        transfers: List[dict],
        is_rare: bool,
        pair: Tuple[str, str],
    ) -> float:
        """Calculate the merge confidence for a batch of transfers between
        a specific address pair.

        Factors:
        - Base confidence from the confidence floor.
        - Boost for rare jettons.
        - Boost for bidirectional transfers.
        - Frequency boost (diminishing returns per additional transfer).

        Parameters
        ----------
        transfers:
            List of transfer records between the pair.
        is_rare:
            Whether the jetton is classified as rare.
        pair:
            The sorted address pair.

        Returns
        -------
        float
            Confidence value between _CONFIDENCE_MIN and _CONFIDENCE_MAX.
        """
        confidence = self._CONFIDENCE_MIN

        # Rare jetton boost
        if is_rare:
            confidence += self._RARE_JETTON_BOOST

        # Bidirectional boost
        if self._is_bidirectional(transfers, pair):
            confidence += self._BIDIRECTIONAL_BOOST

        # Frequency boost (diminishing returns)
        extra_transfers = len(transfers) - 1
        frequency_boost = min(
            extra_transfers * self._FREQUENCY_BOOST_PER_TX,
            self._MAX_FREQUENCY_BOOST,
        )
        confidence += frequency_boost

        return min(confidence, self._CONFIDENCE_MAX)

    @staticmethod
    def _is_bidirectional(
        transfers: List[dict],
        pair: Tuple[str, str],
    ) -> bool:
        """Check if transfers between the pair go in both directions.

        Returns True if at least one transfer has pair[0] as sender and
        another has pair[1] as sender (or vice versa).
        """
        senders = {t.get("sender", "") for t in transfers}
        return pair[0] in senders and pair[1] in senders

    @staticmethod
    def _extract_jetton_master(msg: dict) -> str:
        """Attempt to extract the jetton master contract address from a
        message's metadata.

        The jetton master address may be present in various metadata
        fields depending on how the transaction was normalised.

        Parameters
        ----------
        msg:
            A message dict from a normalised TON transaction.

        Returns
        -------
        str
            Jetton master address, or empty string if not determinable.
        """
        # Check explicit metadata fields
        metadata = msg.get("metadata", {})
        if isinstance(metadata, dict):
            master = metadata.get("jetton_master", "")
            if master:
                return master

        # Check for jetton-specific fields in the message body
        body = msg.get("decoded_body", {})
        if isinstance(body, dict):
            master = body.get("jetton_master_address", "")
            if master:
                return master

        # For transfer_notification messages, the source address IS the
        # jetton wallet contract.  The jetton master can sometimes be
        # inferred from the jetton wallet's code.  However, without
        # additional on-chain queries this is not always possible from
        # the transaction data alone.
        return ""

    @staticmethod
    def _determine_linked_addresses(
        msg: dict,
        account: str,
        source: str,
        destination: str,
        op_code: str,
    ) -> Tuple[str, str]:
        """Determine the two user addresses to link from a jetton message.

        For ``internal_transfer`` (0f8a7ea5):
            The source is the sender's jetton wallet and the destination
            is the receiver's jetton wallet.  We want the owner addresses,
            but without additional queries we fall back to using the
            account address (transaction initiator) and the destination.

        For ``transfer_notification`` (7362d09c):
            The destination is being notified of an incoming transfer.
            The source is the sender's jetton wallet.  We link the
            account and the notification destination.

        Parameters
        ----------
        msg:
            Message dict.
        account:
            The account address of the transaction.
        source:
            Message source address.
        destination:
            Message destination address.
        op_code:
            The operation code (lowercase hex, no 0x prefix).

        Returns
        -------
        tuple[str, str]
            The two addresses to link, or (``""``, ``""``) if they
            cannot be determined.
        """
        # For transfer notifications, the notification goes to the
        # new owner's address; the source is the jetton wallet.
        if op_code == "7362d09c":
            # The account is the recipient; try to find the original sender
            # in the message body
            decoded = msg.get("decoded_body", {})
            if isinstance(decoded, dict):
                original_sender = decoded.get("sender", "")
                if original_sender and original_sender != destination:
                    return (original_sender, destination)

            # Fallback: link source (jetton wallet) and destination
            if source != account:
                return (source, destination)
            return ("", "")

        # For internal_transfer, link the account (sender) and destination
        if op_code == "0f8a7ea5":
            if account and destination and account != destination:
                return (account, destination)
            return ("", "")

        # Generic fallback: link source and destination
        if source and destination and source != destination:
            return (source, destination)

        return ("", "")
