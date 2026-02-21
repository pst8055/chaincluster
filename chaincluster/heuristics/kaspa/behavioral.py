"""Behavioral fingerprinting heuristic for Kaspa.

Kaspa's unique characteristics -- 1-second block times, mass-based fees,
and pure UTXO model -- create distinctive behavioural patterns that can
be used to fingerprint wallets and link addresses.

This is a **low-confidence** heuristic suitable for generating leads
rather than definitive clusters.  It should be used in conjunction with
higher-confidence heuristics (CIO, coinbase clustering) to provide
corroborating evidence.

Behavioural signals
-------------------
1. **Transaction frequency**: Kaspa's fast blocks enable much higher
   tx rates than Bitcoin.  Consistent tx frequency patterns between
   addresses suggest the same wallet software or operator.

2. **Fee patterns**: Kaspa uses a mass-based fee model where fees scale
   with transaction "mass" (a measure of computational cost).  Different
   wallets may use different fee estimation strategies.

3. **UTXO consolidation**: patterns of consolidating many small UTXOs
   into larger ones, and the timing/frequency of consolidation.

4. **Value distribution**: characteristic amounts and splitting patterns
   in outputs.

Confidence levels
-----------------
- Strong behavioural match (multiple signals):    0.45 - 0.55
- Moderate behavioural match:                     0.35 - 0.45
- Weak behavioural match:                         0.30 - 0.35
"""

from __future__ import annotations

import logging
import math
from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple

from chaincluster.heuristics.base import BaseHeuristic, MergeProposal

logger = logging.getLogger(__name__)

# Confidence constants
STRONG_BEHAVIORAL_CONFIDENCE = 0.55
MODERATE_BEHAVIORAL_CONFIDENCE = 0.45
WEAK_BEHAVIORAL_CONFIDENCE = 0.35

# Minimum transactions for meaningful behavioral analysis
MIN_TX_FOR_ANALYSIS = 5

# Time bucket size for frequency analysis (seconds)
FREQUENCY_BUCKET_SIZE = 3600  # 1 hour

# Mass (fee) similarity threshold (ratio)
MASS_SIMILARITY_THRESHOLD = 0.15  # 15% deviation


class KaspaBehavioralHeuristic(BaseHeuristic):
    """Fingerprint Kaspa wallets by transaction behaviour.

    Builds behavioural profiles for addresses and compares them to find
    addresses that exhibit statistically similar patterns, suggesting
    they may be the same entity.

    This heuristic is stateful: call ``analyze_transaction`` or
    ``analyze_transactions`` to build profiles, then call
    ``compare_profiles`` to generate merge proposals.

    Parameters
    ----------
    min_txs : int
        Minimum transactions per address for profiling (default: 5).
    """

    def __init__(self, min_txs: int = MIN_TX_FOR_ANALYSIS) -> None:
        self._min_txs = min_txs
        # Per-address behavioural data
        self._profiles: Dict[str, _AddressProfile] = {}

    @property
    def name(self) -> str:
        return "kaspa_behavioral"

    @property
    def chain(self) -> str:
        return "kaspa"

    @property
    def description(self) -> str:
        return (
            "Fingerprints Kaspa wallets by transaction frequency, fee patterns, "
            "and UTXO consolidation behaviour to identify same-entity addresses."
        )

    # ------------------------------------------------------------------ #
    # Single-transaction analysis
    # ------------------------------------------------------------------ #

    def analyze_transaction(self, tx: dict) -> List[MergeProposal]:
        """Ingest a transaction to build behavioural profiles.

        Single transactions do not produce proposals; use
        ``compare_profiles()`` after ingesting a batch.

        Returns
        -------
        List[MergeProposal]
            Always empty for single-tx analysis.  Call compare_profiles()
            after ingesting sufficient data.
        """
        if tx.get("is_coinbase", False):
            return []

        self._ingest_tx(tx)
        return []

    # ------------------------------------------------------------------ #
    # Batch analysis
    # ------------------------------------------------------------------ #

    def analyze_transactions(self, txs: list) -> List[MergeProposal]:
        """Ingest a batch of transactions and then compare profiles."""
        for tx in txs:
            if not tx.get("is_coinbase", False):
                self._ingest_tx(tx)

        return self.compare_profiles()

    # ------------------------------------------------------------------ #
    # Profile comparison
    # ------------------------------------------------------------------ #

    def compare_profiles(self) -> List[MergeProposal]:
        """Compare all address profiles and generate merge proposals.

        Compares each pair of addresses with sufficient transaction
        history and scores their behavioural similarity.
        """
        proposals: List[MergeProposal] = []

        # Filter to addresses with enough data
        eligible = [
            (addr, prof) for addr, prof in self._profiles.items()
            if prof.tx_count >= self._min_txs
        ]

        if len(eligible) < 2:
            return proposals

        seen_pairs: Set[Tuple[str, str]] = set()

        for i in range(len(eligible)):
            addr_a, prof_a = eligible[i]
            for j in range(i + 1, len(eligible)):
                addr_b, prof_b = eligible[j]

                pair = tuple(sorted((addr_a, addr_b)))
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)

                score, signals = self._compute_similarity(prof_a, prof_b)

                if score < WEAK_BEHAVIORAL_CONFIDENCE:
                    continue

                # Determine confidence tier
                if score >= STRONG_BEHAVIORAL_CONFIDENCE:
                    confidence = min(score, STRONG_BEHAVIORAL_CONFIDENCE)
                elif score >= MODERATE_BEHAVIORAL_CONFIDENCE:
                    confidence = score
                else:
                    confidence = max(score, WEAK_BEHAVIORAL_CONFIDENCE - 0.05)

                proposals.append(MergeProposal(
                    address_a=addr_a,
                    address_b=addr_b,
                    confidence=round(confidence, 3),
                    heuristic=self.name,
                    tx_id="",  # No single tx reference
                    chain=self.chain,
                    reasoning=(
                        f"Behavioral similarity score {score:.2f} between "
                        f"{addr_a[:16]}... ({prof_a.tx_count} txs) and "
                        f"{addr_b[:16]}... ({prof_b.tx_count} txs). "
                        f"Matching signals: {', '.join(signals)}."
                    ),
                    metadata={
                        "pattern": "behavioral_fingerprint",
                        "similarity_score": round(score, 3),
                        "signals": signals,
                        "tx_count_a": prof_a.tx_count,
                        "tx_count_b": prof_b.tx_count,
                    },
                ))

        return proposals

    # ------------------------------------------------------------------ #
    # Internal: ingest transaction data
    # ------------------------------------------------------------------ #

    def _ingest_tx(self, tx: dict) -> None:
        """Extract behavioural features from a transaction."""
        block_time = tx.get("block_time")
        mass = tx.get("mass", 0)
        fee = tx.get("fee", 0)
        inputs = tx.get("inputs", [])
        outputs = tx.get("outputs", [])

        # Process each input address
        for inp in inputs:
            addr = inp.get("address", "")
            if not addr:
                continue
            addr_lower = addr.lower()
            if addr_lower not in self._profiles:
                self._profiles[addr_lower] = _AddressProfile()
            prof = self._profiles[addr_lower]
            prof.tx_count += 1
            if block_time:
                prof.tx_times.append(block_time)
            prof.masses.append(mass)
            prof.fees.append(fee)
            prof.input_counts.append(len(inputs))
            prof.output_counts.append(len(outputs))

            # Track consolidation: many inputs, few outputs
            if len(inputs) >= 3 and len(outputs) <= 2:
                prof.consolidation_count += 1

            # Track output value distribution
            for out in outputs:
                prof.output_values.append(out.get("value", 0))

    # ------------------------------------------------------------------ #
    # Internal: compute similarity between two profiles
    # ------------------------------------------------------------------ #

    def _compute_similarity(
        self,
        a: _AddressProfile,
        b: _AddressProfile,
    ) -> Tuple[float, List[str]]:
        """Compute behavioural similarity between two address profiles.

        Returns (score, list_of_matching_signals).
        """
        score = 0.0
        signals: List[str] = []

        # 1. Transaction frequency similarity
        freq_sim = self._frequency_similarity(a.tx_times, b.tx_times)
        if freq_sim > 0.6:
            score += 0.15
            signals.append(f"tx_frequency({freq_sim:.2f})")

        # 2. Mass/fee pattern similarity
        mass_sim = self._value_list_similarity(a.masses, b.masses)
        if mass_sim > 0.7:
            score += 0.15
            signals.append(f"mass_pattern({mass_sim:.2f})")

        # 3. Fee similarity
        fee_sim = self._value_list_similarity(a.fees, b.fees)
        if fee_sim > 0.7:
            score += 0.10
            signals.append(f"fee_pattern({fee_sim:.2f})")

        # 4. Consolidation pattern similarity
        consol_a = a.consolidation_count / max(a.tx_count, 1)
        consol_b = b.consolidation_count / max(b.tx_count, 1)
        if abs(consol_a - consol_b) < 0.1 and (consol_a > 0.1 or consol_b > 0.1):
            score += 0.10
            signals.append(f"consolidation({consol_a:.2f}/{consol_b:.2f})")

        # 5. Input/output count distribution similarity
        io_sim = self._value_list_similarity(a.input_counts, b.input_counts)
        if io_sim > 0.7:
            score += 0.05
            signals.append(f"io_pattern({io_sim:.2f})")

        return score, signals

    # ------------------------------------------------------------------ #
    # Statistical comparison helpers
    # ------------------------------------------------------------------ #

    @staticmethod
    def _frequency_similarity(times_a: List[int], times_b: List[int]) -> float:
        """Compare transaction frequency distributions using hourly buckets."""
        if not times_a or not times_b:
            return 0.0

        def _to_buckets(times: List[int]) -> Dict[int, int]:
            buckets: Dict[int, int] = defaultdict(int)
            for t in times:
                bucket = t // FREQUENCY_BUCKET_SIZE
                buckets[bucket] += 1
            return buckets

        buckets_a = _to_buckets(times_a)
        buckets_b = _to_buckets(times_b)

        # Compare average rate (txs per active hour)
        rate_a = len(times_a) / max(len(buckets_a), 1)
        rate_b = len(times_b) / max(len(buckets_b), 1)

        if max(rate_a, rate_b) == 0:
            return 0.0

        return 1.0 - abs(rate_a - rate_b) / max(rate_a, rate_b)

    @staticmethod
    def _value_list_similarity(list_a: List[int], list_b: List[int]) -> float:
        """Compare two lists of values by their statistical distribution."""
        if not list_a or not list_b:
            return 0.0

        mean_a = sum(list_a) / len(list_a)
        mean_b = sum(list_b) / len(list_b)

        if max(mean_a, mean_b) == 0:
            return 1.0 if min(mean_a, mean_b) == 0 else 0.0

        # Mean similarity
        mean_sim = 1.0 - abs(mean_a - mean_b) / max(mean_a, mean_b)

        # Variance similarity
        var_a = sum((x - mean_a) ** 2 for x in list_a) / len(list_a)
        var_b = sum((x - mean_b) ** 2 for x in list_b) / len(list_b)
        std_a = math.sqrt(var_a) if var_a > 0 else 0.0
        std_b = math.sqrt(var_b) if var_b > 0 else 0.0

        if max(std_a, std_b) == 0:
            std_sim = 1.0
        else:
            std_sim = 1.0 - abs(std_a - std_b) / max(std_a, std_b)

        return 0.6 * mean_sim + 0.4 * std_sim


# ---------------------------------------------------------------------------
# Internal data class for address profiles
# ---------------------------------------------------------------------------

class _AddressProfile:
    """Behavioural profile for a single address."""

    __slots__ = (
        "tx_count", "tx_times", "masses", "fees",
        "input_counts", "output_counts", "output_values",
        "consolidation_count",
    )

    def __init__(self) -> None:
        self.tx_count: int = 0
        self.tx_times: List[int] = []
        self.masses: List[int] = []
        self.fees: List[int] = []
        self.input_counts: List[int] = []
        self.output_counts: List[int] = []
        self.output_values: List[int] = []
        self.consolidation_count: int = 0
