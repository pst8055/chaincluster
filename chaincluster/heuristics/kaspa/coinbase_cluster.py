"""Coinbase (mining reward) clustering heuristic for Kaspa.

Kaspa's 1-second block time and solo-friendly mining ecosystem create a
unique clustering opportunity.  With blocks produced every second, active
miners accumulate coinbase rewards at an extremely high rate.  If the same
address receives multiple coinbase rewards, those rewards trivially belong
to the same miner.

More interestingly, miners often consolidate rewards from multiple coinbase
addresses into a single wallet.  When coinbase outputs from different
addresses are spent together in a consolidation transaction, Common Input
Ownership applies.

Forensic insight
----------------
1. **Same-address coinbase rewards**: If address A receives coinbase
   outputs in multiple blocks, all those outputs belong to the same miner.
   Confidence: 0.95 (trivially same entity).

2. **Coinbase consolidation**: If coinbase outputs from addresses A and B
   are spent in the same non-coinbase transaction, A and B belong to the
   same miner.  Confidence: 0.85.

3. **Temporal mining patterns**: If addresses A and B mine blocks in a
   consistent alternating pattern (suggesting pool address rotation),
   they may belong to the same mining operation.  Confidence: 0.70.

Confidence levels
-----------------
- Same-address coinbase:    0.95
- Coinbase consolidation:   0.85
- Temporal pattern:         0.70
"""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Dict, List, Set, Tuple

from chaincluster.heuristics.base import BaseHeuristic, MergeProposal

logger = logging.getLogger(__name__)

# Confidence constants
SAME_ADDRESS_COINBASE_CONFIDENCE = 0.95
COINBASE_CONSOLIDATION_CONFIDENCE = 0.85
TEMPORAL_PATTERN_CONFIDENCE = 0.70

# Minimum coinbase txs for temporal analysis
MIN_COINBASE_FOR_TEMPORAL = 10

# Maximum time gap between blocks for "alternating" pattern (seconds)
MAX_TEMPORAL_GAP = 30


class CoinbaseClusterHeuristic(BaseHeuristic):
    """Cluster Kaspa mining reward addresses.

    Detects coinbase transactions and links coinbase output addresses
    through consolidation patterns and temporal mining analysis.

    The heuristic maintains state across transactions to build up a
    picture of mining behaviour over time.
    """

    def __init__(self) -> None:
        # address -> list of (block_time, txid) for coinbase rewards
        self._coinbase_history: Dict[str, List[Tuple[int, str]]] = defaultdict(list)
        # Set of known coinbase addresses
        self._coinbase_addresses: Set[str] = set()

    @property
    def name(self) -> str:
        return "kaspa_coinbase_cluster"

    @property
    def chain(self) -> str:
        return "kaspa"

    @property
    def description(self) -> str:
        return (
            "Clusters Kaspa mining reward addresses by detecting coinbase "
            "transactions and analyzing consolidation and temporal patterns."
        )

    # ------------------------------------------------------------------ #
    # Single-transaction analysis
    # ------------------------------------------------------------------ #

    def analyze_transaction(self, tx: dict) -> List[MergeProposal]:
        """Analyze a Kaspa transaction for coinbase clustering signals.

        If the transaction IS a coinbase, record the reward address.
        If the transaction SPENDS coinbase outputs, check for
        consolidation patterns.

        Parameters
        ----------
        tx : dict
            Normalised Kaspa transaction.

        Returns
        -------
        List[MergeProposal]
        """
        proposals: List[MergeProposal] = []
        txid = tx.get("txid", "")
        is_coinbase = tx.get("is_coinbase", False)

        if is_coinbase:
            self._record_coinbase(tx)
            return proposals

        # For non-coinbase transactions, check if inputs come from
        # known coinbase addresses (consolidation pattern)
        proposals.extend(self._detect_consolidation(tx))

        return proposals

    # ------------------------------------------------------------------ #
    # Batch analysis with temporal patterns
    # ------------------------------------------------------------------ #

    def analyze_transactions(self, txs: list) -> List[MergeProposal]:
        """Analyze a batch of transactions including temporal patterns.

        First processes all transactions individually, then looks for
        temporal mining patterns across the accumulated history.
        """
        proposals: List[MergeProposal] = []

        for tx in txs:
            proposals.extend(self.analyze_transaction(tx))

        # After processing all transactions, check temporal patterns
        proposals.extend(self._detect_temporal_patterns())

        return proposals

    # ------------------------------------------------------------------ #
    # Internal: record coinbase rewards
    # ------------------------------------------------------------------ #

    def _record_coinbase(self, tx: dict) -> None:
        """Record a coinbase transaction's reward address and timestamp."""
        txid = tx.get("txid", "")
        block_time = tx.get("block_time")

        for out in tx.get("outputs", []):
            addr = out.get("address", "")
            if addr:
                addr_lower = addr.lower()
                self._coinbase_addresses.add(addr_lower)
                self._coinbase_history[addr_lower].append(
                    (block_time or 0, txid)
                )

    # ------------------------------------------------------------------ #
    # Internal: detect consolidation
    # ------------------------------------------------------------------ #

    def _detect_consolidation(self, tx: dict) -> List[MergeProposal]:
        """Detect when coinbase outputs from different addresses are spent together."""
        txid = tx.get("txid", "")
        inputs = tx.get("inputs", [])

        # Find input addresses that are known coinbase addresses
        coinbase_inputs: List[str] = []
        for inp in inputs:
            addr = inp.get("address", "")
            if addr and addr.lower() in self._coinbase_addresses:
                if addr not in coinbase_inputs:
                    coinbase_inputs.append(addr)

        if len(coinbase_inputs) < 2:
            return []

        # Multiple coinbase addresses spending together = same miner
        proposals: List[MergeProposal] = []
        for i in range(len(coinbase_inputs) - 1):
            proposals.append(MergeProposal(
                address_a=coinbase_inputs[i],
                address_b=coinbase_inputs[i + 1],
                confidence=COINBASE_CONSOLIDATION_CONFIDENCE,
                heuristic=self.name,
                tx_id=txid,
                chain=self.chain,
                reasoning=(
                    f"Coinbase consolidation: mining reward addresses "
                    f"{coinbase_inputs[i][:16]}... and "
                    f"{coinbase_inputs[i+1][:16]}... spent together in "
                    f"tx {txid[:16]}... -- same miner."
                ),
                metadata={
                    "pattern": "coinbase_consolidation",
                    "coinbase_input_count": len(coinbase_inputs),
                    "all_coinbase_inputs": coinbase_inputs,
                },
            ))

        # Also link coinbase inputs with non-coinbase inputs (the miner's
        # regular wallet addresses)
        non_coinbase_inputs: List[str] = []
        for inp in inputs:
            addr = inp.get("address", "")
            if addr and addr.lower() not in self._coinbase_addresses:
                if addr not in non_coinbase_inputs:
                    non_coinbase_inputs.append(addr)

        for cb_addr in coinbase_inputs:
            for ncb_addr in non_coinbase_inputs:
                proposals.append(MergeProposal(
                    address_a=cb_addr,
                    address_b=ncb_addr,
                    confidence=COINBASE_CONSOLIDATION_CONFIDENCE,
                    heuristic=self.name,
                    tx_id=txid,
                    chain=self.chain,
                    reasoning=(
                        f"Miner address {cb_addr[:16]}... co-spent with "
                        f"wallet address {ncb_addr[:16]}... in tx {txid[:16]}..."
                    ),
                    metadata={
                        "pattern": "coinbase_wallet_link",
                    },
                ))

        return proposals

    # ------------------------------------------------------------------ #
    # Internal: temporal pattern detection
    # ------------------------------------------------------------------ #

    def _detect_temporal_patterns(self) -> List[MergeProposal]:
        """Detect mining addresses that alternate in a consistent pattern.

        If two addresses mine blocks in rapid succession with a consistent
        alternating or round-robin pattern, they likely belong to the same
        mining operation (e.g., a miner rotating addresses).
        """
        proposals: List[MergeProposal] = []

        # Need enough data for meaningful analysis
        addresses_with_data = [
            addr for addr, history in self._coinbase_history.items()
            if len(history) >= MIN_COINBASE_FOR_TEMPORAL
        ]

        if len(addresses_with_data) < 2:
            return proposals

        seen_pairs: Set[Tuple[str, str]] = set()

        for i in range(len(addresses_with_data)):
            for j in range(i + 1, len(addresses_with_data)):
                addr_a = addresses_with_data[i]
                addr_b = addresses_with_data[j]

                pair = tuple(sorted((addr_a, addr_b)))
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)

                if self._is_temporal_match(addr_a, addr_b):
                    # Use the first txid from each as reference
                    ref_txid = self._coinbase_history[addr_a][0][1]

                    proposals.append(MergeProposal(
                        address_a=addr_a,
                        address_b=addr_b,
                        confidence=TEMPORAL_PATTERN_CONFIDENCE,
                        heuristic=self.name,
                        tx_id=ref_txid,
                        chain=self.chain,
                        reasoning=(
                            f"Temporal mining pattern: addresses "
                            f"{addr_a[:16]}... and {addr_b[:16]}... "
                            f"mine blocks in rapid alternating succession, "
                            f"suggesting same mining operation."
                        ),
                        metadata={
                            "pattern": "temporal_mining",
                            "blocks_a": len(self._coinbase_history[addr_a]),
                            "blocks_b": len(self._coinbase_history[addr_b]),
                        },
                    ))

        return proposals

    def _is_temporal_match(self, addr_a: str, addr_b: str) -> bool:
        """Check if two addresses show a temporal mining correlation."""
        times_a = sorted(t for t, _ in self._coinbase_history[addr_a] if t)
        times_b = sorted(t for t, _ in self._coinbase_history[addr_b] if t)

        if not times_a or not times_b:
            return False

        # Count how many times blocks from A and B are within MAX_TEMPORAL_GAP
        close_count = 0
        b_idx = 0
        for t_a in times_a:
            while b_idx < len(times_b) and times_b[b_idx] < t_a - MAX_TEMPORAL_GAP:
                b_idx += 1
            if b_idx < len(times_b) and abs(times_b[b_idx] - t_a) <= MAX_TEMPORAL_GAP:
                close_count += 1

        # If more than 30% of blocks are temporally close, it is a match
        min_blocks = min(len(times_a), len(times_b))
        return close_count >= min_blocks * 0.3

    def is_coinbase_address(self, address: str) -> bool:
        """Return True if the address has received coinbase rewards."""
        return address.lower() in self._coinbase_addresses
