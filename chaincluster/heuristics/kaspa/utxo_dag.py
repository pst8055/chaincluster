"""Bitcoin-style UTXO clustering adapted for Kaspa blockDAG.

Kaspa uses a UTXO model identical to Bitcoin in its transaction structure,
but the consensus layer is a blockDAG rather than a blockchain.  Blocks
can reference multiple parents, and transactions can be included in
multiple blocks simultaneously.

For clustering purposes, the DAG structure does **not** affect the UTXO
logic -- Common Input Ownership and change detection work exactly as they
do on Bitcoin.  The main differences are:

- **1-second block times**: much higher transaction throughput, more data
  to process.
- **No smart contracts**: simplifies analysis -- every transaction is a
  simple value transfer.
- **Mass-based fees**: Kaspa uses "mass" (a measure of transaction
  computational cost) rather than byte-based fees.

Confidence levels
-----------------
- Common Input Ownership:   0.90
- Change detection:          0.60 - 0.75
"""

from __future__ import annotations

import logging
from typing import List, Optional, Set

from chaincluster.heuristics.base import BaseHeuristic, MergeProposal

logger = logging.getLogger(__name__)

# Confidence constants
CIO_CONFIDENCE = 0.90
CHANGE_HIGH_CONFIDENCE = 0.75
CHANGE_MEDIUM_CONFIDENCE = 0.65
CHANGE_LOW_CONFIDENCE = 0.60

# Maximum outputs before we suspect batch/distribution
MAX_OUTPUTS_FOR_CHANGE = 10

# KAS amounts considered "round" (in sompi -- 1 KAS = 100,000,000 sompi)
ROUND_KAS_AMOUNTS = {
    100_000_000,            # 1 KAS
    200_000_000,            # 2 KAS
    500_000_000,            # 5 KAS
    1_000_000_000,          # 10 KAS
    2_000_000_000,          # 20 KAS
    5_000_000_000,          # 50 KAS
    10_000_000_000,         # 100 KAS
    50_000_000_000,         # 500 KAS
    100_000_000_000,        # 1,000 KAS
    500_000_000_000,        # 5,000 KAS
    1_000_000_000_000,      # 10,000 KAS
}


class KaspaUTXOHeuristic(BaseHeuristic):
    """Apply Bitcoin-style CIO and change detection to Kaspa UTXO transactions.

    Kaspa's pure UTXO model (no scripts, no multi-asset) makes this
    heuristic straightforward.  The DAG structure does not affect UTXO
    clustering logic.

    Parameters
    ----------
    min_inputs_for_cio : int
        Minimum distinct input addresses for CIO (default: 2).
    """

    def __init__(self, min_inputs_for_cio: int = 2) -> None:
        self._min_inputs = min_inputs_for_cio
        self._known_addresses: Set[str] = set()

    @property
    def name(self) -> str:
        return "kaspa_utxo_dag"

    @property
    def chain(self) -> str:
        return "kaspa"

    @property
    def description(self) -> str:
        return (
            "Applies Common Input Ownership and change detection heuristics "
            "to Kaspa UTXO transactions within the blockDAG."
        )

    # ------------------------------------------------------------------ #
    # Single-transaction analysis
    # ------------------------------------------------------------------ #

    def analyze_transaction(self, tx: dict) -> List[MergeProposal]:
        """Analyze a Kaspa transaction for CIO and change patterns."""
        proposals: List[MergeProposal] = []
        txid = tx.get("txid", "")

        if tx.get("is_coinbase", False):
            return proposals

        # 1. Common Input Ownership
        proposals.extend(self._apply_cio(tx))

        # 2. Change detection
        proposals.extend(self._detect_change(tx))

        return proposals

    # ------------------------------------------------------------------ #
    # Common Input Ownership
    # ------------------------------------------------------------------ #

    def _apply_cio(self, tx: dict) -> List[MergeProposal]:
        """All distinct input addresses in a tx belong to the same entity."""
        txid = tx.get("txid", "")
        input_addrs = self._unique_input_addresses(tx)

        if len(input_addrs) < self._min_inputs:
            return []

        proposals: List[MergeProposal] = []
        for i in range(len(input_addrs) - 1):
            proposals.append(MergeProposal(
                address_a=input_addrs[i],
                address_b=input_addrs[i + 1],
                confidence=CIO_CONFIDENCE,
                heuristic=self.name,
                tx_id=txid,
                chain=self.chain,
                reasoning=(
                    f"Common Input Ownership: {len(input_addrs)} distinct inputs "
                    f"co-signed Kaspa tx {txid[:16]}..."
                ),
                metadata={
                    "pattern": "common_input_ownership",
                    "input_count": len(input_addrs),
                    "block_hashes": tx.get("block_hashes", []),
                },
            ))

        for addr in input_addrs:
            self._known_addresses.add(addr.lower())

        return proposals

    # ------------------------------------------------------------------ #
    # Change detection
    # ------------------------------------------------------------------ #

    def _detect_change(self, tx: dict) -> List[MergeProposal]:
        """Identify the likely change output and link it to the sender.

        Change signals for Kaspa:
        - Output address appears in inputs (address reuse)
        - Non-round KAS amount
        - Single "new" address among outputs
        - Smaller value than other outputs

        Kaspa-specific considerations:
        - No native tokens to complicate analysis
        - Fast block times mean rapid UTXO churn
        """
        txid = tx.get("txid", "")
        inputs = tx.get("inputs", [])
        outputs = tx.get("outputs", [])

        if len(outputs) > MAX_OUTPUTS_FOR_CHANGE or len(outputs) < 2:
            return []

        input_addrs = set(
            inp.get("address", "").lower()
            for inp in inputs if inp.get("address")
        )
        if not input_addrs:
            return []

        # Score each output
        best_score = -1.0
        best_output: Optional[dict] = None

        for out in outputs:
            addr = out.get("address", "").lower()
            if not addr:
                continue

            score = 0.0

            # Address reuse (strongest signal)
            if addr in input_addrs:
                score += 3.0

            # Non-round amount
            value = out.get("value", 0)
            if value not in ROUND_KAS_AMOUNTS and value > 0:
                score += 1.0

            # New address (not previously known)
            if addr not in self._known_addresses:
                score += 0.5

            # Smaller value than the largest output (change tends to be smaller)
            max_output_value = max(
                (o.get("value", 0) for o in outputs), default=0
            )
            if value < max_output_value:
                score += 0.5

            if score > best_score:
                best_score = score
                best_output = out

        if best_output is None or best_score < 1.0:
            return []

        change_addr = best_output.get("address", "")
        if not change_addr:
            return []

        first_input = inputs[0].get("address", "")
        if not first_input or first_input.lower() == change_addr.lower():
            return []

        if best_score >= 4.0:
            confidence = CHANGE_HIGH_CONFIDENCE
        elif best_score >= 2.5:
            confidence = CHANGE_MEDIUM_CONFIDENCE
        else:
            confidence = CHANGE_LOW_CONFIDENCE

        self._known_addresses.add(change_addr.lower())

        return [MergeProposal(
            address_a=first_input,
            address_b=change_addr,
            confidence=confidence,
            heuristic=self.name,
            tx_id=txid,
            chain=self.chain,
            reasoning=(
                f"Change detection: output to {change_addr[:20]}... "
                f"scored {best_score:.1f} in Kaspa tx {txid[:16]}..."
            ),
            metadata={
                "pattern": "change_detection",
                "change_score": best_score,
                "change_value": best_output.get("value", 0),
            },
        )]

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #

    def _unique_input_addresses(self, tx: dict) -> List[str]:
        seen: set[str] = set()
        result: list[str] = []
        for inp in tx.get("inputs", []):
            addr = inp.get("address", "")
            if addr and addr.lower() not in seen:
                seen.add(addr.lower())
                result.append(addr)
        return result

    def add_known_address(self, address: str) -> None:
        """Register an address as previously seen."""
        self._known_addresses.add(address.lower())
