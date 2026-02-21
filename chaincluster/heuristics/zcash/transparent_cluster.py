"""Transparent clustering heuristics for Zcash.

For fully transparent Zcash transactions (those using only t-addresses
with no shielded components), the same clustering logic that works for
Bitcoin applies directly:

1. **Common Input Ownership (CIO)**: if multiple distinct t-addresses
   appear as inputs in the same transaction, they are almost certainly
   controlled by the same entity.

2. **Change Detection**: in a 2-output transparent transaction, the
   non-payment output is likely change sent back to the sender's wallet.

These heuristics are applied *only* to transactions whose
``pool_transition`` is ``"transparent"`` -- i.e., transactions with
zero shielded spends and zero shielded outputs.  Mixed transactions
(those with both transparent and shielded components) are excluded
because the shielded side introduces ambiguity about who controls
the transparent addresses.

The confidence for CIO is set to 0.90 (vs. 0.95 for Bitcoin) because
Zcash users are self-selected for higher privacy awareness and are
more likely to use multi-party protocols or privacy-enhancing tools
even in the transparent pool.
"""

from itertools import combinations
from typing import Dict, List, Optional, Set

from chaincluster.heuristics.base import BaseHeuristic, MergeProposal


class TransparentClusterHeuristic(BaseHeuristic):
    """Cluster transparent Zcash addresses using Bitcoin-style heuristics.

    Applies Common Input Ownership and change detection to fully
    transparent Zcash transactions.  Transactions with any shielded
    components are skipped to avoid false positives.

    Parameters
    ----------
    address_history : dict, optional
        Mapping ``address -> int`` giving the number of prior on-chain
        appearances.  Used by the change-detection scoring to identify
        first-time addresses.
    """

    # CIO confidence -- slightly lower than Bitcoin (0.95) because
    # Zcash transparent users tend to be more privacy-conscious.
    CIO_CONFIDENCE = 0.90

    # Change detection scoring weights (same signals as Bitcoin)
    SCORE_ROUND_NUMBER = 0.3
    SCORE_ADDRESS_REUSE = 0.9
    SCORE_SCRIPT_TYPE_MATCH = 0.4
    SCORE_SMALLEST_OUTPUT = 0.2
    SCORE_FIRST_TIME_ADDRESS = 0.3

    MAX_POSSIBLE_SCORE = (
        SCORE_ROUND_NUMBER
        + SCORE_ADDRESS_REUSE
        + SCORE_SCRIPT_TYPE_MATCH
        + SCORE_SMALLEST_OUTPUT
        + SCORE_FIRST_TIME_ADDRESS
    )

    MIN_CHANGE_SCORE = 0.5
    MAX_CHANGE_CONFIDENCE = 0.85

    def __init__(self, address_history: Optional[Dict[str, int]] = None):
        self._address_history = address_history or {}

    # ------------------------------------------------------------------
    # BaseHeuristic interface
    # ------------------------------------------------------------------

    @property
    def name(self) -> str:
        return "zcash_transparent_cluster"

    @property
    def chain(self) -> str:
        return "zcash"

    @property
    def description(self) -> str:
        return (
            "Clusters transparent Zcash t-addresses using Common Input "
            "Ownership and change detection, applied only to fully "
            "transparent transactions with no shielded components."
        )

    # ------------------------------------------------------------------
    # Core analysis
    # ------------------------------------------------------------------

    def analyze_transaction(self, tx: dict) -> List[MergeProposal]:
        """Analyze a single Zcash transaction for transparent clustering.

        Skips any transaction that has shielded spends, shielded outputs,
        or a non-zero value_balance (indicating shielded pool interaction).

        Returns merge proposals from both CIO and change detection.
        """
        # Only process fully transparent transactions
        if not self._is_fully_transparent(tx):
            return []

        txid = tx.get("txid", "")
        inputs = tx.get("transparent_inputs", tx.get("inputs", []))
        outputs = tx.get("transparent_outputs", tx.get("outputs", []))

        # Skip coinbase
        if tx.get("is_coinbase", False):
            return []

        proposals: List[MergeProposal] = []

        # ---- Common Input Ownership ----
        proposals.extend(self._analyze_cio(txid, inputs))

        # ---- Change Detection ----
        proposals.extend(self._analyze_change(txid, inputs, outputs))

        return proposals

    # ------------------------------------------------------------------
    # CIO sub-heuristic
    # ------------------------------------------------------------------

    def _analyze_cio(self, txid: str, inputs: list) -> List[MergeProposal]:
        """Apply Common Input Ownership to transparent inputs.

        If multiple distinct t-addresses appear as inputs in the same
        transaction, they are assumed to belong to the same entity.
        """
        input_addresses = self._extract_input_addresses(inputs)

        if len(input_addresses) < 2:
            return []

        proposals: List[MergeProposal] = []
        sorted_addrs = sorted(input_addresses)

        for addr_a, addr_b in combinations(sorted_addrs, 2):
            proposals.append(
                MergeProposal(
                    address_a=addr_a,
                    address_b=addr_b,
                    confidence=self.CIO_CONFIDENCE,
                    heuristic=self.name,
                    tx_id=txid,
                    chain=self.chain,
                    reasoning=(
                        f"Transparent t-addresses co-spent as inputs in "
                        f"Zcash tx {txid}"
                    ),
                    metadata={
                        "sub_heuristic": "common_input_ownership",
                        "total_inputs": len(inputs),
                        "unique_input_addresses": len(input_addresses),
                    },
                )
            )

        return proposals

    # ------------------------------------------------------------------
    # Change detection sub-heuristic
    # ------------------------------------------------------------------

    def _analyze_change(
        self, txid: str, inputs: list, outputs: list
    ) -> List[MergeProposal]:
        """Detect the change output in a 2-output transparent transaction.

        Uses five scoring signals (identical to the Bitcoin change
        detection heuristic) to identify the most likely change output
        and link it back to the sender's input addresses.
        """
        if len(outputs) < 2:
            return []

        input_addresses = self._extract_input_addresses(inputs)
        input_script_types = self._extract_input_script_types(inputs)

        if not input_addresses:
            return []

        # Score each output
        scores: Dict[int, float] = {}
        for idx, out in enumerate(outputs):
            score = 0.0
            addr = out.get("address")
            value = out.get("value", 0)
            script_type = out.get("script_type", "")

            # 1. Round number -- non-round outputs are more likely change
            if value > 0 and value % 10_000 != 0:
                score += self.SCORE_ROUND_NUMBER

            # 2. Address reuse -- output to an input address
            if addr and addr in input_addresses:
                score += self.SCORE_ADDRESS_REUSE

            # 3. Script type match -- same type as inputs
            if script_type and script_type in input_script_types:
                score += self.SCORE_SCRIPT_TYPE_MATCH

            # 4. Smallest output (meaningful for 2-output txs)
            if len(outputs) == 2:
                other_value = outputs[1 - idx].get("value", 0)
                if value < other_value:
                    score += self.SCORE_SMALLEST_OUTPUT

            # 5. First-time address -- no prior history
            if addr and self._address_history.get(addr, 0) == 0:
                score += self.SCORE_FIRST_TIME_ADDRESS

            scores[idx] = score

        if not scores:
            return []

        best_idx = max(scores, key=scores.get)
        best_score = scores[best_idx]

        if best_score < self.MIN_CHANGE_SCORE:
            return []

        change_address = outputs[best_idx].get("address")
        if not change_address:
            return []

        first_input = sorted(input_addresses)[0]

        # Avoid self-merge
        if change_address == first_input:
            remaining = sorted(input_addresses - {change_address})
            if not remaining:
                return []
            first_input = remaining[0]

        confidence = min(
            best_score / self.MAX_POSSIBLE_SCORE, self.MAX_CHANGE_CONFIDENCE
        )

        return [
            MergeProposal(
                address_a=first_input,
                address_b=change_address,
                confidence=round(confidence, 4),
                heuristic=self.name,
                tx_id=txid,
                chain=self.chain,
                reasoning=(
                    f"Output #{best_idx} ({change_address}) identified as "
                    f"likely change in transparent Zcash tx {txid} with "
                    f"combined score {best_score:.2f}/{self.MAX_POSSIBLE_SCORE:.2f}"
                ),
                metadata={
                    "sub_heuristic": "change_detection",
                    "change_output_index": best_idx,
                    "combined_score": round(best_score, 4),
                    "max_possible_score": self.MAX_POSSIBLE_SCORE,
                },
            )
        ]

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _is_fully_transparent(tx: dict) -> bool:
        """Return True if the transaction has no shielded components."""
        if tx.get("shielded_spends", 0) > 0:
            return False
        if tx.get("shielded_outputs", 0) > 0:
            return False
        if tx.get("value_balance", 0) != 0:
            return False
        # Also check the pool_transition classification if available
        pt = tx.get("pool_transition", "")
        if pt and pt != "transparent":
            return False
        return True

    @staticmethod
    def _extract_input_addresses(inputs: list) -> Set[str]:
        """Return the set of unique addresses from transparent inputs."""
        addresses: Set[str] = set()
        for inp in inputs:
            addr = inp.get("address")
            if addr:
                addresses.add(addr)
        return addresses

    @staticmethod
    def _extract_input_script_types(inputs: list) -> Set[str]:
        """Return the set of script types from transparent inputs.

        The Zcash adapter stores script types on outputs, not inputs, so
        we fall back to inferring the type from the address prefix.
        """
        types: Set[str] = set()
        for inp in inputs:
            addr = inp.get("address", "")
            if addr.startswith("t1"):
                types.add("p2pkh")
            elif addr.startswith("t3"):
                types.add("p2sh")
        return types
