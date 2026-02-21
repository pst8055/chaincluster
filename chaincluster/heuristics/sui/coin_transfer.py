"""Heuristic that links addresses by SUI coin transfer patterns.

In Sui's object model, SUI coins are ``Coin<0x2::sui::SUI>`` objects, each
with an independent balance.  An address may own many coin objects.  This
creates distinctive patterns that can reveal wallet clustering:

- **Consolidation**: Many coin objects merged into a single address.  This
  pattern occurs when an entity collects funds from multiple sources (e.g.,
  exchange hot wallet collecting from deposit addresses).

- **Distribution**: A single coin object split and sent to multiple
  addresses.  This pattern occurs when an entity distributes funds (e.g.,
  payroll, airdrop distribution, exchange withdrawals).

- **Pass-through**: An address receives a coin and immediately forwards
  a similar amount to another address, suggesting an intermediary wallet
  controlled by the same entity.

These patterns are analogous to Bitcoin's UTXO consolidation/peeling
heuristics but adapted for Sui's object model where the "split" and
"merge" operations are explicit transaction commands (``SplitCoins``,
``MergeCoins``).

Confidence ranges from 0.40 (single transfer pattern) to 0.70
(strong consolidation/distribution pattern with multiple signals).
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Set, Tuple

from chaincluster.heuristics.base import BaseHeuristic, MergeProposal

# SUI coin type identifier
_SUI_COIN_TYPE = "0x2::sui::SUI"

# Pass-through detection: maximum time between receive and send (seconds)
_PASSTHROUGH_TIME_WINDOW = 300  # 5 minutes

# Pass-through detection: maximum relative difference in amounts
# (e.g., 0.05 = 5% tolerance for fees)
_PASSTHROUGH_AMOUNT_TOLERANCE = 0.05

# Minimum number of addresses in a consolidation/distribution pattern
_MIN_PATTERN_SIZE = 3


class SuiCoinTransferHeuristic(BaseHeuristic):
    """Clusters Sui addresses that exhibit coin transfer patterns suggesting
    common ownership: consolidation, distribution, and pass-through.

    The heuristic analyzes ``SplitCoins``, ``MergeCoins``, and
    ``TransferObjects`` commands along with balance changes to identify:

    1. **Consolidation**: Multiple addresses sending coins to one address.
    2. **Distribution**: One address sending coins to multiple addresses.
    3. **Pass-through**: Address receives then immediately forwards coins.

    Confidence ranges:

    - **0.40**: Weak pattern (few addresses, common amounts).
    - **0.50**: Moderate consolidation/distribution pattern.
    - **0.55**: Pass-through detected with tight timing.
    - **0.65**: Strong consolidation/distribution with many addresses.
    - **0.70**: Combined patterns (consolidation + pass-through).
    """

    # Confidence bounds
    _CONFIDENCE_MIN: float = 0.40
    _CONFIDENCE_MAX: float = 0.70

    # Boost amounts
    _CONSOLIDATION_BASE: float = 0.45
    _DISTRIBUTION_BASE: float = 0.45
    _PASSTHROUGH_BASE: float = 0.55
    _SIZE_BOOST_PER_ADDR: float = 0.02
    _MAX_SIZE_BOOST: float = 0.10
    _AMOUNT_MATCH_BOOST: float = 0.05

    # ------------------------------------------------------------------ #
    # BaseHeuristic interface
    # ------------------------------------------------------------------ #

    @property
    def name(self) -> str:
        return "sui_coin_transfer"

    @property
    def chain(self) -> str:
        return "sui"

    @property
    def description(self) -> str:
        return (
            "Detects consolidation, distribution, and pass-through patterns "
            "in SUI coin transfers to link related addresses."
        )

    # ------------------------------------------------------------------ #
    # Single-transaction analysis
    # ------------------------------------------------------------------ #

    def analyze_transaction(self, tx: dict) -> List[MergeProposal]:
        """Analyze a single Sui transaction for coin transfer patterns.

        Examines balance changes, SplitCoins/MergeCoins commands, and
        TransferObjects to detect consolidation, distribution, and
        pass-through patterns within a single transaction.

        Parameters
        ----------
        tx:
            Normalised Sui transaction dict (from SuiAdapter).

        Returns
        -------
        list[MergeProposal]
            Zero or more merge proposals.
        """
        proposals: List[MergeProposal] = []
        txid = tx.get("txid", tx.get("digest", ""))
        sender = tx.get("sender", "")
        block_time = tx.get("block_time", 0)

        if not sender or not txid:
            return proposals

        # Analyze balance changes
        senders_set: Set[str] = set()
        receivers_set: Set[str] = set()
        balance_by_addr: Dict[str, int] = defaultdict(int)

        for entry in tx.get("inputs", []):
            addr = entry.get("address", "")
            coin_type = entry.get("coin_type", "")
            value = entry.get("value", 0)
            if addr and (coin_type == _SUI_COIN_TYPE or "sui::SUI" in coin_type or not coin_type):
                senders_set.add(addr)
                balance_by_addr[addr] -= value

        for entry in tx.get("outputs", []):
            addr = entry.get("address", "")
            coin_type = entry.get("coin_type", "")
            value = entry.get("value", 0)
            if addr and (coin_type == _SUI_COIN_TYPE or "sui::SUI" in coin_type or not coin_type):
                receivers_set.add(addr)
                balance_by_addr[addr] += value

        # Detect distribution: sender splits coins to multiple receivers
        other_receivers = receivers_set - {sender}
        if len(other_receivers) >= _MIN_PATTERN_SIZE:
            proposals.extend(
                self._propose_distribution(
                    sender, other_receivers, txid, block_time, balance_by_addr
                )
            )

        # For single-tx analysis, also link sender to each receiver
        # as a basic transfer signal
        for receiver in other_receivers:
            if receiver == sender:
                continue

            # Check for significant SUI transfers
            received_amount = balance_by_addr.get(receiver, 0)
            if received_amount <= 0:
                continue

            proposals.append(
                MergeProposal(
                    address_a=sender,
                    address_b=receiver,
                    confidence=round(self._CONFIDENCE_MIN, 4),
                    heuristic=self.name,
                    tx_id=txid,
                    chain=self.chain,
                    reasoning=(
                        f"SUI coin transfer from sender to receiver: "
                        f"{received_amount} MIST."
                    ),
                    metadata={
                        "pattern": "direct_transfer",
                        "amount_mist": received_amount,
                        "block_time": block_time,
                    },
                )
            )

        # Detect SplitCoins and MergeCoins commands for structural analysis
        commands = tx.get("commands", [])
        has_split = any(c.get("type") == "SplitCoins" for c in commands)
        has_merge = any(c.get("type") == "MergeCoins" for c in commands)

        if has_split and len(other_receivers) >= 2:
            # Explicit split-and-send pattern: boost confidence
            for proposal in proposals:
                if proposal.metadata.get("pattern") == "distribution":
                    proposal.confidence = min(
                        proposal.confidence + 0.05,
                        self._CONFIDENCE_MAX,
                    )
                    proposal.reasoning += " Explicit SplitCoins command detected."

        if has_merge and len(senders_set) >= 2:
            # Explicit merge pattern: suggests consolidation within one tx
            # Link all senders together
            sender_list = sorted(senders_set)
            for i in range(len(sender_list)):
                for j in range(i + 1, len(sender_list)):
                    proposals.append(
                        MergeProposal(
                            address_a=sender_list[i],
                            address_b=sender_list[j],
                            confidence=round(self._CONSOLIDATION_BASE, 4),
                            heuristic=self.name,
                            tx_id=txid,
                            chain=self.chain,
                            reasoning=(
                                f"Coin merge from multiple source addresses "
                                f"in single transaction. MergeCoins command with "
                                f"{len(senders_set)} input addresses."
                            ),
                            metadata={
                                "pattern": "consolidation",
                                "source_count": len(senders_set),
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

        In addition to per-transaction analysis, this method detects
        cross-transaction patterns:

        - **Consolidation**: Multiple transactions sending to the same
          address from different source addresses.
        - **Pass-through**: Address receives in one transaction and sends
          a similar amount in a subsequent transaction within a short
          time window.

        Parameters
        ----------
        txs:
            List of normalised Sui transaction dicts.

        Returns
        -------
        list[MergeProposal]
            Merge proposals sorted by confidence (highest first).
        """
        # First, collect per-transaction proposals
        proposals: List[MergeProposal] = []
        for tx in txs:
            proposals.extend(self.analyze_transaction(tx))

        # Build receive/send timeline per address for pass-through detection
        # addr -> [(timestamp, amount, direction, txid)]
        timeline: Dict[str, List[Tuple[int, int, str, str]]] = defaultdict(list)

        for tx in txs:
            txid = tx.get("txid", tx.get("digest", ""))
            block_time = tx.get("block_time", 0)

            for entry in tx.get("inputs", []):
                addr = entry.get("address", "")
                value = entry.get("value", 0)
                if addr and value > 0:
                    timeline[addr].append((block_time, value, "send", txid))

            for entry in tx.get("outputs", []):
                addr = entry.get("address", "")
                value = entry.get("value", 0)
                if addr and value > 0:
                    timeline[addr].append((block_time, value, "receive", txid))

        # Detect pass-through patterns
        proposals.extend(self._detect_passthrough(timeline, txs))

        # Detect cross-transaction consolidation
        proposals.extend(self._detect_consolidation(txs))

        # Deduplicate proposals by address pair
        proposals = self._deduplicate_proposals(proposals)

        proposals.sort(key=lambda p: p.confidence, reverse=True)
        return proposals

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #

    def _propose_distribution(
        self,
        sender: str,
        receivers: Set[str],
        txid: str,
        block_time: int,
        balance_by_addr: Dict[str, int],
    ) -> List[MergeProposal]:
        """Generate proposals for a distribution pattern.

        Links all receivers to the sender and to each other as likely
        related addresses.
        """
        proposals: List[MergeProposal] = []
        receiver_list = sorted(receivers)

        size_boost = min(
            (len(receiver_list) - _MIN_PATTERN_SIZE) * self._SIZE_BOOST_PER_ADDR,
            self._MAX_SIZE_BOOST,
        )
        confidence = min(
            round(self._DISTRIBUTION_BASE + size_boost, 4),
            self._CONFIDENCE_MAX,
        )

        # Link all receivers to each other (they likely belong to the same
        # entity if they all received from the same distribution tx)
        for i in range(len(receiver_list)):
            for j in range(i + 1, len(receiver_list)):
                proposals.append(
                    MergeProposal(
                        address_a=receiver_list[i],
                        address_b=receiver_list[j],
                        confidence=confidence,
                        heuristic=self.name,
                        tx_id=txid,
                        chain=self.chain,
                        reasoning=(
                            f"Distribution pattern: both addresses received "
                            f"SUI from the same sender in a single transaction "
                            f"with {len(receiver_list)} recipients."
                        ),
                        metadata={
                            "pattern": "distribution",
                            "distributor": sender,
                            "recipient_count": len(receiver_list),
                            "block_time": block_time,
                        },
                    )
                )

        return proposals

    def _detect_passthrough(
        self,
        timeline: Dict[str, List[Tuple[int, int, str, str]]],
        txs: list,
    ) -> List[MergeProposal]:
        """Detect pass-through patterns: address receives then quickly
        sends a similar amount.

        When detected, links the original sender, the pass-through address,
        and the final recipient.
        """
        proposals: List[MergeProposal] = []

        for addr, events in timeline.items():
            if len(events) < 2:
                continue

            events.sort(key=lambda e: e[0])

            for i, (ts_recv, amt_recv, dir_recv, txid_recv) in enumerate(events):
                if dir_recv != "receive":
                    continue

                # Look for a subsequent send within the time window
                for j in range(i + 1, len(events)):
                    ts_send, amt_send, dir_send, txid_send = events[j]

                    if dir_send != "send":
                        continue

                    time_diff = ts_send - ts_recv
                    if time_diff > _PASSTHROUGH_TIME_WINDOW:
                        break
                    if time_diff < 0:
                        continue

                    # Check amount similarity (within tolerance)
                    if amt_recv == 0:
                        continue
                    amount_ratio = abs(amt_send - amt_recv) / amt_recv
                    if amount_ratio > _PASSTHROUGH_AMOUNT_TOLERANCE:
                        continue

                    # This is a pass-through pattern.
                    # Find the actual sender and receiver from the transactions
                    source_addr = self._find_counterparty(
                        txid_recv, addr, "sender", txs
                    )
                    dest_addr = self._find_counterparty(
                        txid_send, addr, "receiver", txs
                    )

                    if source_addr and dest_addr and source_addr != dest_addr:
                        proposals.append(
                            MergeProposal(
                                address_a=source_addr,
                                address_b=dest_addr,
                                confidence=round(self._PASSTHROUGH_BASE, 4),
                                heuristic=self.name,
                                tx_id=txid_recv,
                                chain=self.chain,
                                reasoning=(
                                    f"Pass-through pattern: {addr[:16]}... "
                                    f"received {amt_recv} MIST then sent "
                                    f"{amt_send} MIST within {time_diff}s "
                                    f"(amount match: {(1-amount_ratio)*100:.1f}%). "
                                    f"Links original sender to final recipient."
                                ),
                                metadata={
                                    "pattern": "passthrough",
                                    "intermediary": addr,
                                    "receive_amount": amt_recv,
                                    "send_amount": amt_send,
                                    "time_delta_seconds": time_diff,
                                    "amount_match_pct": round(
                                        (1 - amount_ratio) * 100, 2
                                    ),
                                    "tx_receive": txid_recv,
                                    "tx_send": txid_send,
                                },
                            )
                        )

                    # Also link the intermediary to both ends
                    if source_addr and source_addr != addr:
                        proposals.append(
                            MergeProposal(
                                address_a=addr,
                                address_b=source_addr,
                                confidence=round(
                                    self._PASSTHROUGH_BASE - 0.05, 4
                                ),
                                heuristic=self.name,
                                tx_id=txid_recv,
                                chain=self.chain,
                                reasoning=(
                                    f"Pass-through intermediary linked to "
                                    f"source address."
                                ),
                                metadata={
                                    "pattern": "passthrough_source",
                                    "intermediary": addr,
                                },
                            )
                        )

                    break  # Only match the first qualifying send

        return proposals

    def _detect_consolidation(self, txs: list) -> List[MergeProposal]:
        """Detect cross-transaction consolidation: multiple transactions
        from different senders all going to the same recipient.

        Parameters
        ----------
        txs:
            List of normalised Sui transaction dicts.

        Returns
        -------
        list[MergeProposal]
            Proposals linking source addresses of consolidation.
        """
        # receiver_addr -> [(sender, amount, txid, block_time)]
        inflows: Dict[str, List[Tuple[str, int, str, int]]] = defaultdict(list)

        for tx in txs:
            txid = tx.get("txid", tx.get("digest", ""))
            sender = tx.get("sender", "")
            block_time = tx.get("block_time", 0)

            for entry in tx.get("outputs", []):
                addr = entry.get("address", "")
                value = entry.get("value", 0)
                coin_type = entry.get("coin_type", "")

                if not addr or addr == sender:
                    continue

                is_sui = (
                    coin_type == _SUI_COIN_TYPE
                    or "sui::SUI" in coin_type
                    or not coin_type
                )

                if is_sui and value > 0 and sender:
                    inflows[addr].append((sender, value, txid, block_time))

        proposals: List[MergeProposal] = []

        for receiver, sources in inflows.items():
            unique_senders = list({s[0] for s in sources})
            if len(unique_senders) < _MIN_PATTERN_SIZE:
                continue

            size_boost = min(
                (len(unique_senders) - _MIN_PATTERN_SIZE) * self._SIZE_BOOST_PER_ADDR,
                self._MAX_SIZE_BOOST,
            )
            confidence = min(
                round(self._CONSOLIDATION_BASE + size_boost, 4),
                self._CONFIDENCE_MAX,
            )

            representative_tx = sources[0][2]

            for i in range(len(unique_senders)):
                for j in range(i + 1, len(unique_senders)):
                    proposals.append(
                        MergeProposal(
                            address_a=unique_senders[i],
                            address_b=unique_senders[j],
                            confidence=confidence,
                            heuristic=self.name,
                            tx_id=representative_tx,
                            chain=self.chain,
                            reasoning=(
                                f"Consolidation pattern: both addresses sent "
                                f"SUI to {receiver[:16]}... across "
                                f"{len(sources)} transactions from "
                                f"{len(unique_senders)} unique senders."
                            ),
                            metadata={
                                "pattern": "consolidation",
                                "consolidation_target": receiver,
                                "source_count": len(unique_senders),
                                "total_inflow_count": len(sources),
                            },
                        )
                    )

        return proposals

    @staticmethod
    def _find_counterparty(
        txid: str,
        address: str,
        role: str,
        txs: list,
    ) -> str:
        """Find the counterparty address in a transaction.

        Parameters
        ----------
        txid:
            The transaction ID to search.
        address:
            The known address in the transaction.
        role:
            Either ``"sender"`` (find who sent to address) or
            ``"receiver"`` (find who address sent to).
        txs:
            List of all transactions to search through.

        Returns
        -------
        str
            The counterparty address, or empty string if not found.
        """
        for tx in txs:
            if tx.get("txid", tx.get("digest", "")) != txid:
                continue

            if role == "sender":
                # Find who sent to this address
                sender = tx.get("sender", "")
                if sender and sender != address:
                    return sender
                for entry in tx.get("inputs", []):
                    addr = entry.get("address", "")
                    if addr and addr != address:
                        return addr
            elif role == "receiver":
                # Find who this address sent to
                for entry in tx.get("outputs", []):
                    addr = entry.get("address", "")
                    if addr and addr != address:
                        return addr

            break

        return ""

    @staticmethod
    def _deduplicate_proposals(
        proposals: List[MergeProposal],
    ) -> List[MergeProposal]:
        """Deduplicate proposals by address pair, keeping the highest
        confidence for each pair.
        """
        best: Dict[Tuple[str, str], MergeProposal] = {}
        for proposal in proposals:
            pair = tuple(sorted((proposal.address_a, proposal.address_b)))
            existing = best.get(pair)
            if existing is None or proposal.confidence > existing.confidence:
                best[pair] = proposal
        return list(best.values())
