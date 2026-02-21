"""Behavioral fingerprinting heuristic for Zcash forensics.

This heuristic exploits the fact that real users exhibit patterns in
how they interact with the Zcash shielded pool.  Even though the
shielded pool hides addresses, amounts, and linkage, the *transparent
side* of each pool transition is visible, and behavioural patterns on
that visible side can fingerprint users across multiple shield/deshield
cycles.

Signals analysed:

1. **Repeated denomination patterns**: If the same wallet shields the
   same amounts (or the same sequence of amounts) repeatedly, and the
   same pattern appears on the deshielding side, the transparent
   addresses on both sides are weakly linked.

2. **Fee pattern analysis**: Zcash shielding transactions have
   characteristic fee structures (the standard 10000 zatoshi fee is
   common, but wallets may use non-standard fees).  Consistent use of
   the same non-standard fee across shield/deshield pairs is a weak
   but distinguishing signal.

3. **Timing analysis**: If shields and deshields consistently happen at
   the same time of day or on the same day of the week, this temporal
   fingerprint narrows the anonymity set.  Humans are creatures of
   habit -- a user who always transacts between 09:00-10:00 UTC on
   weekdays is distinguishable from one who transacts at 03:00 UTC on
   weekends.

Confidence range: 0.20 - 0.40 (weak signal -- these are behavioural
correlations, not cryptographic proofs).
"""

import math
from collections import Counter
from typing import Dict, List, Optional

from chaincluster.heuristics.base import BaseHeuristic, MergeProposal


class ZcashFingerprintingHeuristic(BaseHeuristic):
    """Behavioral fingerprinting across Zcash pool transitions.

    Accumulates shield/deshield events and looks for behavioural
    patterns (denomination habits, fee fingerprints, timing patterns)
    that link transparent addresses across the shielded pool.

    Parameters
    ----------
    min_events : int
        Minimum number of events per address before fingerprinting is
        attempted.  Default ``3``.
    timing_bucket_hours : int
        Size of the time-of-day bucket in hours for timing analysis.
        Default ``2`` (12 buckets per day).
    min_confidence : float
        Floor confidence.  Default ``0.20``.
    max_confidence : float
        Ceiling confidence.  Default ``0.40``.
    """

    DEFAULT_MIN_EVENTS = 3
    DEFAULT_TIMING_BUCKET_HOURS = 2
    DEFAULT_MIN_CONFIDENCE = 0.20
    DEFAULT_MAX_CONFIDENCE = 0.40

    # Weights for each fingerprinting signal
    WEIGHT_DENOMINATION = 0.35
    WEIGHT_FEE_PATTERN = 0.25
    WEIGHT_TIMING = 0.40

    def __init__(
        self,
        min_events: int = DEFAULT_MIN_EVENTS,
        timing_bucket_hours: int = DEFAULT_TIMING_BUCKET_HOURS,
        min_confidence: float = DEFAULT_MIN_CONFIDENCE,
        max_confidence: float = DEFAULT_MAX_CONFIDENCE,
    ) -> None:
        self._min_events = min_events
        self._timing_bucket_hours = timing_bucket_hours
        self._min_confidence = min_confidence
        self._max_confidence = max_confidence

        # Accumulated events keyed by address.
        # Each value is a list of dicts with: amount, fee, block_time, txid
        self._shield_events: Dict[str, List[dict]] = {}
        self._deshield_events: Dict[str, List[dict]] = {}

    # ------------------------------------------------------------------
    # BaseHeuristic interface
    # ------------------------------------------------------------------

    @property
    def name(self) -> str:
        return "zcash_fingerprinting"

    @property
    def chain(self) -> str:
        return "zcash"

    @property
    def description(self) -> str:
        return (
            "Behavioral fingerprinting of Zcash pool transitions using "
            "denomination habits, fee patterns, and timing analysis to "
            "weakly link transparent addresses across the shielded pool."
        )

    # ------------------------------------------------------------------
    # Per-transaction analysis (accumulation phase)
    # ------------------------------------------------------------------

    def analyze_transaction(self, tx: dict) -> List[MergeProposal]:
        """Accumulate pool transition events from a single transaction.

        This method does not emit proposals on its own -- it only
        records events.  Proposals are generated during batch analysis
        (via :meth:`analyze_transactions`) after enough events have
        been accumulated to compute meaningful fingerprints.

        For immediate single-tx analysis, returns an empty list.
        """
        pool_transition = tx.get("pool_transition", "")
        block_time = tx.get("block_time")
        txid = tx.get("txid", "")
        fee = tx.get("fee", 0)
        value_balance = tx.get("value_balance", 0)

        if pool_transition in ("t_to_z", "mixed") and value_balance > 0:
            inputs = tx.get("transparent_inputs", tx.get("inputs", []))
            for inp in inputs:
                addr = inp.get("address")
                if not addr:
                    continue
                event = {
                    "amount": value_balance,
                    "fee": fee,
                    "block_time": block_time,
                    "txid": txid,
                }
                self._shield_events.setdefault(addr, []).append(event)

        if pool_transition in ("z_to_t", "mixed") and value_balance < 0:
            outputs = tx.get("transparent_outputs", tx.get("outputs", []))
            for out in outputs:
                addr = out.get("address")
                amount = out.get("value", 0)
                if not addr or amount <= 0:
                    continue
                event = {
                    "amount": amount,
                    "fee": fee,
                    "block_time": block_time,
                    "txid": txid,
                }
                self._deshield_events.setdefault(addr, []).append(event)

        return []

    # ------------------------------------------------------------------
    # Batch analysis (fingerprint matching phase)
    # ------------------------------------------------------------------

    def analyze_transactions(self, txs: list) -> List[MergeProposal]:
        """Accumulate events from all transactions, then run fingerprint
        matching across shield/deshield address groups.
        """
        # Accumulation phase
        for tx in txs:
            self.analyze_transaction(tx)

        # Matching phase
        return self._match_fingerprints()

    def _match_fingerprints(self) -> List[MergeProposal]:
        """Compare fingerprints of shielding addresses against those of
        deshielding addresses and propose weak links.
        """
        proposals: List[MergeProposal] = []

        # Only consider addresses with enough events
        shield_candidates = {
            addr: events
            for addr, events in self._shield_events.items()
            if len(events) >= self._min_events
        }
        deshield_candidates = {
            addr: events
            for addr, events in self._deshield_events.items()
            if len(events) >= self._min_events
        }

        if not shield_candidates or not deshield_candidates:
            return []

        # Build fingerprints for each candidate
        shield_fps = {
            addr: self._build_fingerprint(events)
            for addr, events in shield_candidates.items()
        }
        deshield_fps = {
            addr: self._build_fingerprint(events)
            for addr, events in deshield_candidates.items()
        }

        # Compare all pairs
        for s_addr, s_fp in shield_fps.items():
            for d_addr, d_fp in deshield_fps.items():
                if s_addr == d_addr:
                    continue

                similarity = self._compare_fingerprints(s_fp, d_fp)
                if similarity < 0.5:
                    continue

                confidence = self._min_confidence + similarity * (
                    self._max_confidence - self._min_confidence
                )
                confidence = min(confidence, self._max_confidence)

                s_txids = [e["txid"] for e in shield_candidates[s_addr]]
                d_txids = [e["txid"] for e in deshield_candidates[d_addr]]

                proposals.append(
                    MergeProposal(
                        address_a=s_addr,
                        address_b=d_addr,
                        confidence=round(confidence, 4),
                        heuristic=self.name,
                        tx_id=f"{s_txids[0]}:{d_txids[0]}",
                        chain=self.chain,
                        reasoning=(
                            f"Behavioral fingerprint match between shielding "
                            f"address {s_addr} ({len(s_txids)} events) and "
                            f"deshielding address {d_addr} ({len(d_txids)} "
                            f"events). Combined similarity: {similarity:.2%}."
                        ),
                        metadata={
                            "shield_address": s_addr,
                            "deshield_address": d_addr,
                            "shield_event_count": len(s_txids),
                            "deshield_event_count": len(d_txids),
                            "similarity": round(similarity, 4),
                            "shield_fingerprint": s_fp,
                            "deshield_fingerprint": d_fp,
                        },
                    )
                )

        return proposals

    # ------------------------------------------------------------------
    # Fingerprint construction
    # ------------------------------------------------------------------

    def _build_fingerprint(self, events: List[dict]) -> dict:
        """Build a multi-signal fingerprint from a list of events.

        Returns a dict with keys:
        - ``denomination_dist``: normalised Counter of amount buckets
        - ``fee_dist``: normalised Counter of fee values
        - ``timing_dist``: normalised Counter of hour-of-day buckets
        - ``day_of_week_dist``: normalised Counter of day-of-week values
        """
        denomination_counts: Counter = Counter()
        fee_counts: Counter = Counter()
        hour_counts: Counter = Counter()
        dow_counts: Counter = Counter()

        for event in events:
            # Denomination bucket: round to nearest 0.01 ZEC (1_000_000 zatoshi)
            amount = event.get("amount", 0)
            bucket = amount // 1_000_000
            denomination_counts[bucket] += 1

            # Fee value (exact)
            fee = event.get("fee", 0)
            fee_counts[fee] += 1

            # Timing: hour-of-day bucket and day-of-week
            block_time = event.get("block_time")
            if block_time is not None:
                try:
                    from datetime import datetime, timezone
                    dt = datetime.fromtimestamp(block_time, tz=timezone.utc)
                    hour_bucket = dt.hour // self._timing_bucket_hours
                    hour_counts[hour_bucket] += 1
                    dow_counts[dt.weekday()] += 1
                except (OSError, ValueError, OverflowError):
                    pass

        return {
            "denomination_dist": self._normalize_counter(denomination_counts),
            "fee_dist": self._normalize_counter(fee_counts),
            "timing_dist": self._normalize_counter(hour_counts),
            "day_of_week_dist": self._normalize_counter(dow_counts),
        }

    # ------------------------------------------------------------------
    # Fingerprint comparison
    # ------------------------------------------------------------------

    def _compare_fingerprints(self, fp_a: dict, fp_b: dict) -> float:
        """Compare two fingerprints and return a combined similarity in [0, 1].

        Each signal's similarity is computed via cosine similarity of
        the normalised distribution vectors, then combined using the
        class-level weights.
        """
        denom_sim = self._distribution_similarity(
            fp_a.get("denomination_dist", {}),
            fp_b.get("denomination_dist", {}),
        )
        fee_sim = self._distribution_similarity(
            fp_a.get("fee_dist", {}),
            fp_b.get("fee_dist", {}),
        )
        timing_sim = self._distribution_similarity(
            fp_a.get("timing_dist", {}),
            fp_b.get("timing_dist", {}),
        )
        dow_sim = self._distribution_similarity(
            fp_a.get("day_of_week_dist", {}),
            fp_b.get("day_of_week_dist", {}),
        )

        # Combine timing and day-of-week into a single timing score
        timing_combined = 0.6 * timing_sim + 0.4 * dow_sim

        # Weighted combination
        total = (
            self.WEIGHT_DENOMINATION * denom_sim
            + self.WEIGHT_FEE_PATTERN * fee_sim
            + self.WEIGHT_TIMING * timing_combined
        )

        return total

    # ------------------------------------------------------------------
    # Utility methods
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize_counter(counter: Counter) -> Dict[str, float]:
        """Normalise a Counter into a probability distribution dict.

        Keys are stringified for JSON serialisation.
        """
        total = sum(counter.values())
        if total == 0:
            return {}
        return {str(k): v / total for k, v in counter.items()}

    @staticmethod
    def _distribution_similarity(
        dist_a: Dict[str, float], dist_b: Dict[str, float]
    ) -> float:
        """Compute cosine similarity between two normalised distributions.

        Returns 0.0 if either distribution is empty.
        """
        if not dist_a or not dist_b:
            return 0.0

        all_keys = set(dist_a.keys()) | set(dist_b.keys())

        dot_product = 0.0
        norm_a = 0.0
        norm_b = 0.0

        for key in all_keys:
            a = dist_a.get(key, 0.0)
            b = dist_b.get(key, 0.0)
            dot_product += a * b
            norm_a += a * a
            norm_b += b * b

        if norm_a == 0 or norm_b == 0:
            return 0.0

        return dot_product / (math.sqrt(norm_a) * math.sqrt(norm_b))

    # ------------------------------------------------------------------
    # State management
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """Clear all accumulated events."""
        self._shield_events.clear()
        self._deshield_events.clear()

    @property
    def shield_address_count(self) -> int:
        """Return the number of distinct shielding addresses tracked."""
        return len(self._shield_events)

    @property
    def deshield_address_count(self) -> int:
        """Return the number of distinct deshielding addresses tracked."""
        return len(self._deshield_events)

    @property
    def total_event_count(self) -> int:
        """Return the total number of events accumulated."""
        shield_total = sum(len(v) for v in self._shield_events.values())
        deshield_total = sum(len(v) for v in self._deshield_events.values())
        return shield_total + deshield_total
