"""Heuristic that clusters addresses based on TRC-20 token transfer patterns.

TRC-20 tokens (especially USDT-TRC20) dominate Tron network activity.
This heuristic analyses transfer graphs to detect:

1. **Pass-through patterns** (A -> B -> C): Address B acts as an
   intermediary, receiving tokens and forwarding them quickly.  This
   suggests A and C may share common ownership, with B serving as a
   mixing or relay address.

2. **Consolidation patterns** (many -> one): Multiple addresses deposit
   tokens to a single address, typical of exchange deposit flows or
   wallet consolidation by the same entity.

3. **Distribution patterns** (one -> many): A single address distributes
   tokens to many recipients -- exchange withdrawals, payroll, or
   airdrop operations that may link the recipients.

Confidence range: 0.3 - 0.6
"""

from collections import defaultdict
from typing import Dict, List, Set, Tuple

from chaincluster.heuristics.base import BaseHeuristic, MergeProposal


# Well-known TRC-20 contract addresses on Tron mainnet
USDT_TRC20 = "TR7NHqjeKQxGTCi8q8ZY4pL8otSzgjLj6t"
USDC_TRC20 = "TEkxiTehnzSmSe2XqrBj4w32RUN966rdz8"
USDD_TRC20 = "TPYmHEhy5n8TCEfYGqW2rPxsghSfzghPDn"

HIGH_VOLUME_TOKENS = {USDT_TRC20, USDC_TRC20, USDD_TRC20}


class TRC20TransferHeuristic(BaseHeuristic):
    """Clusters addresses based on TRC-20 token transfer graph analysis.

    Detects pass-through patterns (A -> B -> C in rapid succession),
    consolidation patterns (many -> one), and distribution patterns
    (one -> many) in TRC-20 transfers -- with particular attention to
    USDT which accounts for the majority of Tron network activity.
    """

    PASSTHROUGH_WINDOW_SECONDS = 600  # 10 minutes (Tron blocks ~3s)
    CONSOLIDATION_MIN_SENDERS = 3
    DISTRIBUTION_MIN_RECEIVERS = 3

    # USDT pass-through gets a confidence boost because USDT dominates
    # Tron usage and pass-through patterns there are highly indicative.
    USDT_CONFIDENCE_BOOST = 0.05

    # ------------------------------------------------------------------ #
    # BaseHeuristic interface
    # ------------------------------------------------------------------ #

    @property
    def name(self) -> str:
        return "trc20_transfer_clustering"

    @property
    def chain(self) -> str:
        return "tron"

    @property
    def description(self) -> str:
        return (
            "Clusters addresses via TRC-20 transfer patterns including "
            "pass-through, consolidation, and distribution -- with "
            "emphasis on USDT-TRC20."
        )

    # ------------------------------------------------------------------ #
    # Single-transaction analysis
    # ------------------------------------------------------------------ #

    def analyze_transaction(self, tx: dict) -> List[MergeProposal]:
        """Minimal single-tx analysis.

        A single transfer cannot reveal pass-through chains on its own.
        For TRC-20 analysis use :meth:`analyze_trc20_transfers` or
        the batch :meth:`analyze_transactions`.
        """
        # If the transaction carries embedded TRC-20 transfer data we
        # can still extract the sender/receiver pair for basic tracking.
        return []

    # ------------------------------------------------------------------ #
    # Batch analysis
    # ------------------------------------------------------------------ #

    def analyze_transactions(self, txs: list) -> List[MergeProposal]:
        """Override batch analysis to treat every dict as a TRC-20
        transfer record and run full graph analysis."""
        return self.analyze_trc20_transfers(txs)

    def analyze_trc20_transfers(
        self, transfers: list
    ) -> List[MergeProposal]:
        """Primary entry point for TRC-20 transfer analysis.

        Each element of *transfers* should be a dict with at least:
        ``from_addr``, ``to_addr``, ``contract_address`` (or
        ``token_address``), ``value``, ``block_timestamp`` (or
        ``timestamp``), ``txid`` (or ``transaction_id``).

        Returns merge proposals from pass-through detection,
        consolidation detection, and distribution detection.
        """
        proposals: List[MergeProposal] = []
        proposals.extend(self._detect_passthrough_chains(transfers))
        proposals.extend(self._detect_consolidation(transfers))
        proposals.extend(self._detect_distribution(transfers))
        return proposals

    # ------------------------------------------------------------------ #
    # Pass-through detection (A -> B -> C)
    # ------------------------------------------------------------------ #

    def _detect_passthrough_chains(
        self, transfers: list
    ) -> List[MergeProposal]:
        """Detect A -> B -> C chains where B receives then sends the same
        TRC-20 token within a short window, proposing an A-C link.

        Confidence: 0.4 base, 0.45 for USDT/stablecoin transfers.
        """
        # Group transfers by token contract
        token_groups: Dict[str, List[dict]] = defaultdict(list)
        for t in transfers:
            token = (
                t.get("contract_address", "")
                or t.get("token_address", "")
            )
            if token:
                token_groups[token].append(t)

        proposals: List[MergeProposal] = []
        seen_pairs: Set[Tuple[str, str]] = set()

        for token, group in token_groups.items():
            inbound: Dict[str, List[dict]] = defaultdict(list)
            outbound: Dict[str, List[dict]] = defaultdict(list)

            for t in group:
                sender = t.get("from_addr", "")
                receiver = t.get("to_addr", "")
                if sender:
                    outbound[sender].append(t)
                if receiver:
                    inbound[receiver].append(t)

            # Find intermediaries that appear as both receiver and sender
            intermediaries = set(inbound.keys()) & set(outbound.keys())

            for mid in intermediaries:
                for in_tx in inbound[mid]:
                    in_ts = self._get_timestamp(in_tx)
                    addr_a = in_tx.get("from_addr", "")
                    in_value = int(in_tx.get("value", 0))

                    for out_tx in outbound[mid]:
                        out_ts = self._get_timestamp(out_tx)
                        addr_c = out_tx.get("to_addr", "")
                        out_value = int(out_tx.get("value", 0))

                        # Must flow in order: A -> B -> C
                        if out_ts < in_ts:
                            continue
                        delta = out_ts - in_ts
                        if delta > self.PASSTHROUGH_WINDOW_SECONDS * 1000:
                            # Timestamps are in milliseconds on Tron
                            continue
                        if addr_a == addr_c or not addr_a or not addr_c:
                            continue
                        if addr_a == mid or addr_c == mid:
                            continue

                        pair = tuple(sorted((addr_a, addr_c)))
                        if pair in seen_pairs:
                            continue
                        seen_pairs.add(pair)

                        # Value similarity check (allow 5% tolerance for fees)
                        value_match = self._values_similar(
                            in_value, out_value
                        )

                        base_confidence = 0.4
                        if token in HIGH_VOLUME_TOKENS:
                            base_confidence += self.USDT_CONFIDENCE_BOOST
                        if value_match:
                            base_confidence += 0.05

                        delta_seconds = delta / 1000 if delta > 1000 else delta
                        tx_id = (
                            in_tx.get("txid", "")
                            or in_tx.get("transaction_id", "")
                        )

                        proposals.append(
                            MergeProposal(
                                address_a=pair[0],
                                address_b=pair[1],
                                confidence=round(
                                    min(base_confidence, 0.6), 4
                                ),
                                heuristic=self.name,
                                tx_id=tx_id,
                                chain=self.chain,
                                reasoning=(
                                    f"TRC-20 pass-through: "
                                    f"{addr_a[:10]}.. -> {mid[:10]}.. -> "
                                    f"{addr_c[:10]}.. for token "
                                    f"{token[:10]}.. within "
                                    f"{delta_seconds:.0f}s."
                                ),
                                metadata={
                                    "pattern": "passthrough",
                                    "token": token,
                                    "intermediary": mid,
                                    "time_delta_ms": delta,
                                    "is_stablecoin": token
                                    in HIGH_VOLUME_TOKENS,
                                    "value_match": value_match,
                                },
                            )
                        )

        return proposals

    # ------------------------------------------------------------------ #
    # Consolidation detection (many -> one)
    # ------------------------------------------------------------------ #

    def _detect_consolidation(
        self, transfers: list
    ) -> List[MergeProposal]:
        """Detect multiple addresses sending the same TRC-20 token to a
        single address (consolidation = likely same entity depositing to
        an exchange or consolidating wallets).

        Confidence: 0.5 base for stablecoins, 0.4 for other tokens.
        """
        # token -> receiver -> set of senders
        receiver_map: Dict[str, Dict[str, Set[str]]] = defaultdict(
            lambda: defaultdict(set)
        )

        for t in transfers:
            token = (
                t.get("contract_address", "")
                or t.get("token_address", "")
            )
            sender = t.get("from_addr", "")
            receiver = t.get("to_addr", "")
            if token and sender and receiver:
                receiver_map[token][receiver].add(sender)

        proposals: List[MergeProposal] = []
        seen_pairs: Set[Tuple[str, str]] = set()

        for token, receivers in receiver_map.items():
            for receiver, senders in receivers.items():
                if len(senders) < self.CONSOLIDATION_MIN_SENDERS:
                    continue

                sorted_senders = sorted(senders)
                base_confidence = (
                    0.5 if token in HIGH_VOLUME_TOKENS else 0.4
                )
                # Scale slightly with sender count (more senders = stronger)
                sender_bonus = min(
                    (len(senders) - self.CONSOLIDATION_MIN_SENDERS)
                    * 0.02,
                    0.1,
                )
                confidence = round(
                    min(base_confidence + sender_bonus, 0.6), 4
                )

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
                                confidence=confidence,
                                heuristic=self.name,
                                tx_id="",
                                chain=self.chain,
                                reasoning=(
                                    f"TRC-20 consolidation: "
                                    f"{len(senders)} addresses sent "
                                    f"token {token[:10]}.. to "
                                    f"{receiver[:10]}.. "
                                    f"(likely exchange deposit or "
                                    f"wallet consolidation)."
                                ),
                                metadata={
                                    "pattern": "consolidation",
                                    "token": token,
                                    "consolidation_address": receiver,
                                    "sender_count": len(senders),
                                    "is_stablecoin": token
                                    in HIGH_VOLUME_TOKENS,
                                },
                            )
                        )

        return proposals

    # ------------------------------------------------------------------ #
    # Distribution detection (one -> many)
    # ------------------------------------------------------------------ #

    def _detect_distribution(
        self, transfers: list
    ) -> List[MergeProposal]:
        """Detect a single address distributing a TRC-20 token to many
        recipients (exchange withdrawal / payroll pattern).

        Confidence: 0.3 (low -- distributor may be a service, not
        indicative of shared ownership among recipients).
        """
        # token -> sender -> set of receivers
        sender_map: Dict[str, Dict[str, Set[str]]] = defaultdict(
            lambda: defaultdict(set)
        )

        for t in transfers:
            token = (
                t.get("contract_address", "")
                or t.get("token_address", "")
            )
            sender = t.get("from_addr", "")
            receiver = t.get("to_addr", "")
            if token and sender and receiver:
                sender_map[token][sender].add(receiver)

        proposals: List[MergeProposal] = []
        seen_pairs: Set[Tuple[str, str]] = set()

        for token, senders in sender_map.items():
            for sender, receivers in senders.items():
                if len(receivers) < self.DISTRIBUTION_MIN_RECEIVERS:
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
                                confidence=0.3,
                                heuristic=self.name,
                                tx_id="",
                                chain=self.chain,
                                reasoning=(
                                    f"TRC-20 distribution: "
                                    f"{sender[:10]}.. sent token "
                                    f"{token[:10]}.. to "
                                    f"{len(receivers)} addresses "
                                    f"(possible exchange withdrawal "
                                    f"or payroll)."
                                ),
                                metadata={
                                    "pattern": "distribution",
                                    "token": token,
                                    "distributor": sender,
                                    "recipient_count": len(receivers),
                                    "is_stablecoin": token
                                    in HIGH_VOLUME_TOKENS,
                                },
                            )
                        )

        return proposals

    # ------------------------------------------------------------------ #
    # Utility helpers
    # ------------------------------------------------------------------ #

    @staticmethod
    def _get_timestamp(transfer: dict) -> int:
        """Extract timestamp from a transfer dict.

        Tron timestamps are in milliseconds.  Normalise to milliseconds
        if the value looks like seconds (< 10^12).
        """
        ts = int(
            transfer.get("block_timestamp", 0)
            or transfer.get("timestamp", 0)
        )
        # If timestamp looks like seconds, convert to milliseconds
        if 0 < ts < 1e12:
            ts = ts * 1000
        return ts

    @staticmethod
    def _values_similar(
        value_a: int, value_b: int, tolerance: float = 0.05
    ) -> bool:
        """Return True if two values are within *tolerance* (5%) of each
        other, accounting for possible fee deductions."""
        if value_a == 0 and value_b == 0:
            return True
        if value_a == 0 or value_b == 0:
            return False
        ratio = min(value_a, value_b) / max(value_a, value_b)
        return ratio >= (1.0 - tolerance)
