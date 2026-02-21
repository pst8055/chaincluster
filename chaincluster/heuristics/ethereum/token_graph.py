"""Heuristic that clusters addresses based on ERC-20/721 transfer patterns."""

from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple

from chaincluster.heuristics.base import BaseHeuristic, MergeProposal


class TokenGraphHeuristic(BaseHeuristic):
    """Clusters addresses based on token transfer graph analysis.

    Detects pass-through patterns (A -> B -> C in rapid succession),
    consolidation patterns (many -> one), and distribution patterns
    (one -> many) in ERC-20 and ERC-721 transfers.
    """

    PASSTHROUGH_WINDOW_SECONDS = 300  # 5 minutes
    CONSOLIDATION_MIN_SENDERS = 3

    # ------------------------------------------------------------------ #
    # BaseHeuristic interface
    # ------------------------------------------------------------------ #

    @property
    def name(self) -> str:
        return "token_transfer_clustering"

    @property
    def chain(self) -> str:
        return "ethereum"

    @property
    def description(self) -> str:
        return (
            "Clusters addresses via ERC-20/721 transfer patterns "
            "including pass-through, consolidation, and distribution."
        )

    # ------------------------------------------------------------------ #
    # Single-transaction analysis
    # ------------------------------------------------------------------ #

    def analyze_transaction(self, tx: dict) -> List[MergeProposal]:
        """Minimal single-tx analysis.

        A single transfer cannot reveal pass-through chains on its own,
        so this method returns an empty list.  Use
        :meth:`analyze_token_transfers` for meaningful results.
        """
        return []

    # ------------------------------------------------------------------ #
    # Batch / token-specific analysis
    # ------------------------------------------------------------------ #

    def analyze_transactions(self, txs: list) -> List[MergeProposal]:
        """Override batch analysis to treat every tx dict as a token
        transfer record and delegate to :meth:`analyze_token_transfers`."""
        return self.analyze_token_transfers(txs)

    def analyze_token_transfers(self, transfers: list) -> List[MergeProposal]:
        """Primary entry point for token transfer analysis.

        Each element of *transfers* should be a dict with at least:
        from_addr, to_addr, token_address, value / token_id,
        timestamp, tx_hash.

        Returns merge proposals from pass-through detection,
        consolidation detection, and distribution detection.
        """
        proposals: List[MergeProposal] = []
        proposals.extend(self._detect_passthrough_chains(transfers))
        proposals.extend(self._detect_token_consolidation(transfers))
        proposals.extend(self._detect_token_distribution(transfers))
        return proposals

    # ------------------------------------------------------------------ #
    # Pass-through detection (A -> B -> C)
    # ------------------------------------------------------------------ #

    def _detect_passthrough_chains(
        self, transfers: list
    ) -> List[MergeProposal]:
        """Detect A -> B -> C chains where B receives then sends the same
        token within a short window, proposing an A-C link."""
        # Group transfers by token
        token_groups: Dict[str, List[dict]] = defaultdict(list)
        for t in transfers:
            token = t.get("token_address", "").lower()
            if token:
                token_groups[token].append(t)

        proposals: List[MergeProposal] = []
        seen_pairs: Set[Tuple[str, str]] = set()

        for token, group in token_groups.items():
            # Build inbound/outbound maps for each address
            inbound: Dict[str, List[dict]] = defaultdict(list)
            outbound: Dict[str, List[dict]] = defaultdict(list)

            for t in group:
                sender = t.get("from_addr", "").lower()
                receiver = t.get("to_addr", "").lower()
                if sender:
                    outbound[sender].append(t)
                if receiver:
                    inbound[receiver].append(t)

            # For every address that appears as both receiver and sender
            intermediaries = set(inbound.keys()) & set(outbound.keys())
            for mid in intermediaries:
                for in_tx in inbound[mid]:
                    in_ts = int(in_tx.get("timestamp", 0))
                    addr_a = in_tx.get("from_addr", "").lower()

                    for out_tx in outbound[mid]:
                        out_ts = int(out_tx.get("timestamp", 0))
                        addr_c = out_tx.get("to_addr", "").lower()

                        # Must flow in order: A -> B -> C
                        if out_ts < in_ts:
                            continue
                        if out_ts - in_ts > self.PASSTHROUGH_WINDOW_SECONDS:
                            continue
                        if addr_a == addr_c or not addr_a or not addr_c:
                            continue

                        pair = tuple(sorted((addr_a, addr_c)))
                        if pair in seen_pairs:
                            continue
                        seen_pairs.add(pair)

                        proposals.append(
                            MergeProposal(
                                address_a=pair[0],
                                address_b=pair[1],
                                confidence=0.4,
                                heuristic=self.name,
                                tx_id=in_tx.get("tx_hash", ""),
                                chain=self.chain,
                                reasoning=(
                                    f"Pass-through pattern: {addr_a[:10]}.. "
                                    f"-> {mid[:10]}.. -> {addr_c[:10]}.. "
                                    f"for token {token[:10]}.. within "
                                    f"{out_ts - in_ts}s."
                                ),
                                metadata={
                                    "pattern": "passthrough",
                                    "token": token,
                                    "intermediary": mid,
                                    "time_delta_seconds": out_ts - in_ts,
                                },
                            )
                        )

        return proposals

    # ------------------------------------------------------------------ #
    # Consolidation detection (many -> one)
    # ------------------------------------------------------------------ #

    def _detect_token_consolidation(
        self, transfers: list
    ) -> List[MergeProposal]:
        """Detect multiple addresses sending the same token to a single
        address (consolidation = likely same owner).  Confidence 0.6."""
        # token -> receiver -> set of senders
        receiver_map: Dict[str, Dict[str, Set[str]]] = defaultdict(
            lambda: defaultdict(set)
        )

        for t in transfers:
            token = t.get("token_address", "").lower()
            sender = t.get("from_addr", "").lower()
            receiver = t.get("to_addr", "").lower()
            if token and sender and receiver:
                receiver_map[token][receiver].add(sender)

        proposals: List[MergeProposal] = []
        seen_pairs: Set[Tuple[str, str]] = set()

        for token, receivers in receiver_map.items():
            for receiver, senders in receivers.items():
                if len(senders) < self.CONSOLIDATION_MIN_SENDERS:
                    continue

                sorted_senders = sorted(senders)
                for i in range(len(sorted_senders)):
                    for j in range(i + 1, len(sorted_senders)):
                        pair = (sorted_senders[i], sorted_senders[j])
                        if pair in seen_pairs:
                            continue
                        seen_pairs.add(pair)

                        proposals.append(
                            MergeProposal(
                                address_a=pair[0],
                                address_b=pair[1],
                                confidence=0.6,
                                heuristic=self.name,
                                tx_id="",
                                chain=self.chain,
                                reasoning=(
                                    f"Consolidation: {len(senders)} addresses "
                                    f"sent token {token[:10]}.. to "
                                    f"{receiver[:10]}.."
                                ),
                                metadata={
                                    "pattern": "consolidation",
                                    "token": token,
                                    "consolidation_address": receiver,
                                    "sender_count": len(senders),
                                },
                            )
                        )

        return proposals

    # ------------------------------------------------------------------ #
    # Distribution detection (one -> many)
    # ------------------------------------------------------------------ #

    def _detect_token_distribution(
        self, transfers: list
    ) -> List[MergeProposal]:
        """Detect a single address distributing a token to many recipients
        (airdrop / payroll pattern).  Low confidence 0.2 since it may be
        a legitimate service rather than same-owner."""
        # token -> sender -> set of receivers
        sender_map: Dict[str, Dict[str, Set[str]]] = defaultdict(
            lambda: defaultdict(set)
        )

        for t in transfers:
            token = t.get("token_address", "").lower()
            sender = t.get("from_addr", "").lower()
            receiver = t.get("to_addr", "").lower()
            if token and sender and receiver:
                sender_map[token][sender].add(receiver)

        proposals: List[MergeProposal] = []
        seen_pairs: Set[Tuple[str, str]] = set()

        for token, senders in sender_map.items():
            for sender, receivers in senders.items():
                if len(receivers) < self.CONSOLIDATION_MIN_SENDERS:
                    continue

                sorted_receivers = sorted(receivers)
                for i in range(len(sorted_receivers)):
                    for j in range(i + 1, len(sorted_receivers)):
                        pair = (sorted_receivers[i], sorted_receivers[j])
                        if pair in seen_pairs:
                            continue
                        seen_pairs.add(pair)

                        proposals.append(
                            MergeProposal(
                                address_a=pair[0],
                                address_b=pair[1],
                                confidence=0.2,
                                heuristic=self.name,
                                tx_id="",
                                chain=self.chain,
                                reasoning=(
                                    f"Distribution: {sender[:10]}.. sent "
                                    f"token {token[:10]}.. to "
                                    f"{len(receivers)} addresses."
                                ),
                                metadata={
                                    "pattern": "distribution",
                                    "token": token,
                                    "distributor": sender,
                                    "recipient_count": len(receivers),
                                },
                            )
                        )

        return proposals
