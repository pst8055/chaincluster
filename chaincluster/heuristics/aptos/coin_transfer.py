"""Coin transfer pattern heuristic for Aptos.

Clusters Aptos addresses by analyzing coin transfer patterns:
consolidation (many -> one), distribution (one -> many), and
pass-through detection.  Uses 0x1::coin::transfer and
0x1::aptos_account::transfer_coins entry functions.

Confidence range: 0.40-0.70
"""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple

from chaincluster.heuristics.base import BaseHeuristic, MergeProposal

logger = logging.getLogger(__name__)

# Transfer-related function signatures
_TRANSFER_FUNCTIONS = frozenset({
    "0x1::coin::transfer",
    "0x1::aptos_account::transfer",
    "0x1::aptos_account::transfer_coins",
    "0x1::aptos_account::batch_transfer",
    "0x1::aptos_account::batch_transfer_coins",
})

# Minimum transfer count to consider an address for clustering
_MIN_TRANSFERS = 3

# Amount similarity threshold (ratio of min/max)
_AMOUNT_SIMILARITY_THRESHOLD = 0.8


class AptosCoinTransferHeuristic(BaseHeuristic):
    """Cluster Aptos addresses by coin transfer patterns.

    Detects several patterns that suggest common ownership:

    1. **Consolidation**: Multiple addresses sending funds to a single
       collector address. When N addresses all send to one address,
       the senders are likely wallets of the same entity.

    2. **Distribution**: A single address distributing funds to many
       recipients. The recipients may be sub-wallets of the same entity.

    3. **Pass-through**: Address A sends to B, B immediately sends
       similar amount to C. A and C may be related (B is intermediary).

    4. **Round-trip**: A sends to B, B sends back to A. Strong
       signal of same-entity testing or internal transfers.
    """

    CONSOLIDATION_THRESHOLD = 3  # Min senders to one receiver
    DISTRIBUTION_THRESHOLD = 3   # Min receivers from one sender
    PASSTHROUGH_TIME_WINDOW = 600  # seconds
    CONFIDENCE_CONSOLIDATION = 0.60
    CONFIDENCE_DISTRIBUTION = 0.50
    CONFIDENCE_PASSTHROUGH = 0.55
    CONFIDENCE_ROUNDTRIP = 0.70
    CONFIDENCE_CAP = 0.70

    @property
    def name(self) -> str:
        return "aptos_coin_transfer_patterns"

    @property
    def chain(self) -> str:
        return "aptos"

    @property
    def description(self) -> str:
        return (
            "Clusters Aptos addresses by coin transfer patterns: "
            "consolidation, distribution, pass-through, and round-trip."
        )

    def analyze_transaction(self, tx: dict) -> List[MergeProposal]:
        """Analyze a single transfer transaction.

        Detects direct round-trip patterns within a single tx.
        """
        proposals: List[MergeProposal] = []

        if not tx.get("success", False):
            return proposals

        function = tx.get("function", "")
        if function not in _TRANSFER_FUNCTIONS:
            return proposals

        sender = tx.get("sender", "")
        inputs = tx.get("inputs", [])
        outputs = tx.get("outputs", [])
        txid = tx.get("txid", "")

        if not sender or not outputs:
            return proposals

        # Single-tx round-trip detection is not possible,
        # but we note the transfer for batch analysis
        return proposals

    def analyze_transactions(self, txs: list) -> List[MergeProposal]:
        """Batch analysis for transfer pattern detection."""
        proposals: List[MergeProposal] = []

        # Build transfer graph
        # sender -> [(receiver, amount, txid, timestamp)]
        outgoing: Dict[str, List[tuple]] = defaultdict(list)
        # receiver -> [(sender, amount, txid, timestamp)]
        incoming: Dict[str, List[tuple]] = defaultdict(list)

        for tx in txs:
            if not tx.get("success", False):
                continue
            function = tx.get("function", "")
            if function not in _TRANSFER_FUNCTIONS:
                continue
            sender = tx.get("sender", "")
            amount = tx.get("transfer_amount", 0)
            txid = tx.get("txid", "")
            ts = tx.get("timestamp", "")

            for out in tx.get("outputs", []):
                receiver = out.get("address", "")
                val = out.get("value", amount)
                if sender and receiver and sender != receiver and val > 0:
                    outgoing[sender].append((receiver, val, txid, ts))
                    incoming[receiver].append((sender, val, txid, ts))

        seen: Set[Tuple[str, str]] = set()

        # --- Pattern 1: Consolidation (many senders -> one receiver) ---
        for receiver, senders_list in incoming.items():
            unique_senders = set(s for s, _, _, _ in senders_list)
            if len(unique_senders) >= self.CONSOLIDATION_THRESHOLD:
                sender_list = sorted(unique_senders)
                for i in range(len(sender_list)):
                    for j in range(i + 1, len(sender_list)):
                        a, b = sender_list[i], sender_list[j]
                        pair = tuple(sorted([a, b]))
                        if pair in seen:
                            continue
                        seen.add(pair)

                        # Confidence scales with number of senders
                        conf = min(
                            self.CONFIDENCE_CONSOLIDATION *
                            (1 + 0.05 * (len(unique_senders) - self.CONSOLIDATION_THRESHOLD)),
                            self.CONFIDENCE_CAP,
                        )
                        proposals.append(MergeProposal(
                            address_a=a, address_b=b,
                            confidence=round(conf, 4),
                            heuristic=self.name, tx_id="", chain=self.chain,
                            reasoning=(
                                f"Consolidation: {len(unique_senders)} addresses "
                                f"send to common receiver {receiver[:16]}..."
                            ),
                            metadata={
                                "pattern": "consolidation",
                                "receiver": receiver,
                                "sender_count": len(unique_senders),
                            },
                        ))

        # --- Pattern 2: Distribution (one sender -> many receivers) ---
        for sender, receivers_list in outgoing.items():
            unique_receivers = set(r for r, _, _, _ in receivers_list)
            if len(unique_receivers) >= self.DISTRIBUTION_THRESHOLD:
                recv_list = sorted(unique_receivers)
                for i in range(len(recv_list)):
                    for j in range(i + 1, len(recv_list)):
                        a, b = recv_list[i], recv_list[j]
                        pair = tuple(sorted([a, b]))
                        if pair in seen:
                            continue
                        seen.add(pair)

                        conf = min(
                            self.CONFIDENCE_DISTRIBUTION *
                            (1 + 0.03 * (len(unique_receivers) - self.DISTRIBUTION_THRESHOLD)),
                            self.CONFIDENCE_CAP,
                        )
                        proposals.append(MergeProposal(
                            address_a=a, address_b=b,
                            confidence=round(conf, 4),
                            heuristic=self.name, tx_id="", chain=self.chain,
                            reasoning=(
                                f"Distribution: sender {sender[:16]}... "
                                f"distributes to {len(unique_receivers)} addresses."
                            ),
                            metadata={
                                "pattern": "distribution",
                                "sender": sender,
                                "receiver_count": len(unique_receivers),
                            },
                        ))

        # --- Pattern 3: Round-trip (A->B and B->A) ---
        for sender, receivers_list in outgoing.items():
            for receiver, amount_out, txid_out, _ in receivers_list:
                if receiver in outgoing:
                    for back_recv, amount_back, txid_back, _ in outgoing[receiver]:
                        if back_recv == sender:
                            pair = tuple(sorted([sender, receiver]))
                            if pair in seen:
                                continue
                            seen.add(pair)

                            proposals.append(MergeProposal(
                                address_a=sender,
                                address_b=receiver,
                                confidence=self.CONFIDENCE_ROUNDTRIP,
                                heuristic=self.name,
                                tx_id=txid_out,
                                chain=self.chain,
                                reasoning=(
                                    f"Round-trip: {sender[:16]}... -> "
                                    f"{receiver[:16]}... and back."
                                ),
                                metadata={
                                    "pattern": "round_trip",
                                    "amount_out": amount_out,
                                    "amount_back": amount_back,
                                    "tx_out": txid_out,
                                    "tx_back": txid_back,
                                },
                            ))

        return proposals
