"""Heuristic that fingerprints TON wallets by behavioral patterns.

This heuristic looks for distinctive behavioral signatures across TON
addresses that may indicate common ownership.  Rather than analyzing
direct transactional links, it builds a behavioral profile for each
address and proposes merges between addresses with similar profiles.

Behavioral dimensions analysed:

- **Message patterns**: Preference for bounce vs. non-bounce messages,
  use of text comments vs. raw binary payloads.
- **Gas/fee patterns**: Typical fee amounts, storage fee ratios, and
  gas budgeting behavior.
- **Activity timing**: Time-of-day and day-of-week activity distributions,
  inter-transaction timing patterns.
- **Workchain preferences**: Interactions primarily with workchain 0
  (basechain) vs. workchain -1 (masterchain) contracts.
- **Message volume**: Typical number of outgoing messages per transaction,
  ratio of in/out messages.

This is a weak heuristic (confidence 0.25-0.50) because behavioral
patterns alone are circumstantial.  However, it can provide useful
corroborating evidence when combined with stronger heuristics.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple

from chaincluster.heuristics.base import BaseHeuristic, MergeProposal

# Minimum number of transactions needed to build a reliable profile
_MIN_TX_COUNT = 5

# Number of time-of-day buckets (4-hour windows)
_TIME_BUCKETS = 6

# Number of day-of-week buckets
_DAY_BUCKETS = 7

# Similarity threshold for proposing a merge (0.0 to 1.0)
_SIMILARITY_THRESHOLD = 0.70


class TONBehavioralHeuristic(BaseHeuristic):
    """Clusters TON addresses that exhibit similar behavioral fingerprints.

    Builds a multi-dimensional behavioral profile for each address from
    a batch of transactions, then compares profiles to find addresses
    with suspiciously similar behavior.

    Confidence ranges from 0.25 (moderate behavioral similarity) to 0.50
    (strong match across multiple behavioral dimensions).

    This heuristic is designed for batch analysis via
    :meth:`analyze_transactions`.  Single-transaction analysis returns
    empty proposals.
    """

    # Confidence bounds
    _CONFIDENCE_MIN: float = 0.25
    _CONFIDENCE_MAX: float = 0.50

    # Weights for each behavioral dimension in the similarity calculation
    _WEIGHT_TIMING: float = 0.25
    _WEIGHT_FEE: float = 0.20
    _WEIGHT_MESSAGE: float = 0.25
    _WEIGHT_WORKCHAIN: float = 0.15
    _WEIGHT_VOLUME: float = 0.15

    # ------------------------------------------------------------------ #
    # BaseHeuristic interface
    # ------------------------------------------------------------------ #

    @property
    def name(self) -> str:
        return "ton_behavioral"

    @property
    def chain(self) -> str:
        return "ton"

    @property
    def description(self) -> str:
        return (
            "Fingerprints TON wallets by behavioral patterns including "
            "timing, fees, message types, and workchain preferences."
        )

    # ------------------------------------------------------------------ #
    # Single-transaction analysis
    # ------------------------------------------------------------------ #

    def analyze_transaction(self, tx: dict) -> List[MergeProposal]:
        """Single transactions are insufficient for behavioral fingerprinting.
        Returns an empty list.

        Use :meth:`analyze_transactions` for meaningful results.
        """
        return []

    # ------------------------------------------------------------------ #
    # Batch analysis (override)
    # ------------------------------------------------------------------ #

    def analyze_transactions(self, txs: list) -> List[MergeProposal]:
        """Batch analysis that builds behavioral profiles and compares them.

        Groups transactions by account address, builds a multi-dimensional
        behavioral profile for each address, and proposes merges between
        addresses with profiles that exceed the similarity threshold.

        Parameters
        ----------
        txs:
            List of normalised TON transaction dicts.

        Returns
        -------
        list[MergeProposal]
            Merge proposals sorted by confidence (highest first).
        """
        # Group transactions by account address
        addr_txs: Dict[str, list] = defaultdict(list)
        for tx in txs:
            account = tx.get("account", "")
            if account:
                addr_txs[account].append(tx)

        # Build profiles for addresses with enough transactions
        profiles: Dict[str, _BehavioralProfile] = {}
        for addr, addr_tx_list in addr_txs.items():
            if len(addr_tx_list) >= _MIN_TX_COUNT:
                profile = self._build_profile(addr, addr_tx_list)
                if profile is not None:
                    profiles[addr] = profile

        if len(profiles) < 2:
            return []

        # Compare all profile pairs
        proposals: List[MergeProposal] = []
        addresses = list(profiles.keys())

        for i in range(len(addresses)):
            for j in range(i + 1, len(addresses)):
                addr_a = addresses[i]
                addr_b = addresses[j]
                profile_a = profiles[addr_a]
                profile_b = profiles[addr_b]

                similarity = self._compute_similarity(profile_a, profile_b)

                if similarity < _SIMILARITY_THRESHOLD:
                    continue

                # Map similarity to confidence
                confidence = self._similarity_to_confidence(similarity)

                # Find a representative transaction
                representative_tx = (
                    addr_txs[addr_a][0].get("txid", "") if addr_txs[addr_a]
                    else ""
                )

                # Build detailed similarity breakdown
                dimension_scores = self._compute_dimension_scores(
                    profile_a, profile_b
                )

                proposals.append(
                    MergeProposal(
                        address_a=addr_a,
                        address_b=addr_b,
                        confidence=round(confidence, 4),
                        heuristic=self.name,
                        tx_id=representative_tx,
                        chain=self.chain,
                        reasoning=(
                            f"Behavioral similarity score {similarity:.3f} "
                            f"across {profile_a.tx_count}+{profile_b.tx_count} "
                            f"transactions. Strongest matches: "
                            f"{self._format_dimension_scores(dimension_scores)}."
                        ),
                        metadata={
                            "similarity_score": round(similarity, 4),
                            "dimension_scores": dimension_scores,
                            "tx_count_a": profile_a.tx_count,
                            "tx_count_b": profile_b.tx_count,
                            "timing_similarity": dimension_scores.get("timing", 0),
                            "fee_similarity": dimension_scores.get("fee", 0),
                            "message_similarity": dimension_scores.get("message", 0),
                        },
                    )
                )

        proposals.sort(key=lambda p: p.confidence, reverse=True)
        return proposals

    # ------------------------------------------------------------------ #
    # Profile building
    # ------------------------------------------------------------------ #

    def _build_profile(
        self, address: str, txs: list
    ) -> Optional["_BehavioralProfile"]:
        """Build a behavioral profile from a list of transactions for one
        address.

        Parameters
        ----------
        address:
            The address being profiled.
        txs:
            List of normalised TON transactions for this address.

        Returns
        -------
        _BehavioralProfile or None
            The computed profile, or None if there is insufficient data.
        """
        if not txs:
            return None

        profile = _BehavioralProfile(address=address, tx_count=len(txs))

        fees: List[int] = []
        storage_fees: List[int] = []
        timestamps: List[int] = []
        out_msg_counts: List[int] = []
        in_msg_counts: List[int] = []
        bounce_count = 0
        non_bounce_count = 0
        text_msg_count = 0
        raw_msg_count = 0
        workchain_0_count = 0
        workchain_m1_count = 0

        for tx in txs:
            # Fee analysis
            fee = tx.get("fee", 0)
            storage_fee = tx.get("storage_fee", 0)
            if fee > 0:
                fees.append(fee)
            if storage_fee > 0:
                storage_fees.append(storage_fee)

            # Timing analysis
            block_time = tx.get("block_time", 0)
            if block_time > 0:
                timestamps.append(block_time)

            # Message pattern analysis
            out_msgs = tx.get("out_messages", [])
            in_msgs = tx.get("in_messages", [])
            out_msg_counts.append(len(out_msgs))
            in_msg_counts.append(len(in_msgs))

            for msg in out_msgs + in_msgs:
                # Bounce preference
                if msg.get("bounce"):
                    bounce_count += 1
                else:
                    non_bounce_count += 1

                # Message data type preference
                data_type = msg.get("msg_data_type", "")
                if data_type == "msg.dataText":
                    text_msg_count += 1
                elif data_type == "msg.dataRaw":
                    raw_msg_count += 1

                # Workchain analysis from destination addresses
                dest = msg.get("destination", "")
                if dest.startswith("-1:"):
                    workchain_m1_count += 1
                elif dest.startswith("0:") or ":" in dest:
                    workchain_0_count += 1

        # Compute profile features

        # Fee statistics
        if fees:
            profile.avg_fee = sum(fees) / len(fees)
            profile.median_fee = sorted(fees)[len(fees) // 2]
            profile.fee_stddev = _stddev(fees)
        if storage_fees and fees:
            profile.storage_fee_ratio = sum(storage_fees) / max(sum(fees), 1)

        # Timing distribution (time-of-day buckets)
        if timestamps:
            profile.time_distribution = self._compute_time_distribution(timestamps)
            profile.day_distribution = self._compute_day_distribution(timestamps)
            if len(timestamps) >= 2:
                intervals = [
                    timestamps[i + 1] - timestamps[i]
                    for i in range(len(timestamps) - 1)
                    if timestamps[i + 1] > timestamps[i]
                ]
                if intervals:
                    profile.avg_interval = sum(intervals) / len(intervals)
                    profile.interval_stddev = _stddev(intervals)

        # Message patterns
        total_msgs = bounce_count + non_bounce_count
        if total_msgs > 0:
            profile.bounce_ratio = bounce_count / total_msgs

        total_data_msgs = text_msg_count + raw_msg_count
        if total_data_msgs > 0:
            profile.text_msg_ratio = text_msg_count / total_data_msgs

        if out_msg_counts:
            profile.avg_out_msgs = sum(out_msg_counts) / len(out_msg_counts)
        if in_msg_counts:
            profile.avg_in_msgs = sum(in_msg_counts) / len(in_msg_counts)

        # Workchain preference
        total_wc = workchain_0_count + workchain_m1_count
        if total_wc > 0:
            profile.workchain_0_ratio = workchain_0_count / total_wc

        return profile

    @staticmethod
    def _compute_time_distribution(timestamps: List[int]) -> List[float]:
        """Compute the time-of-day distribution as a histogram over
        _TIME_BUCKETS equal-width buckets (24 / _TIME_BUCKETS hours each).

        Returns
        -------
        list[float]
            Normalised histogram (sums to 1.0) over time-of-day buckets.
        """
        bucket_size = 24 // _TIME_BUCKETS
        buckets = [0] * _TIME_BUCKETS

        for ts in timestamps:
            hour = (ts % 86400) // 3600
            bucket_idx = min(hour // bucket_size, _TIME_BUCKETS - 1)
            buckets[bucket_idx] += 1

        total = sum(buckets) or 1
        return [b / total for b in buckets]

    @staticmethod
    def _compute_day_distribution(timestamps: List[int]) -> List[float]:
        """Compute the day-of-week distribution as a histogram.

        Uses a simple modular approach: ``(timestamp // 86400) % 7``.

        Returns
        -------
        list[float]
            Normalised histogram over 7 day-of-week buckets.
        """
        buckets = [0] * _DAY_BUCKETS

        for ts in timestamps:
            # Approximate day-of-week (0=Thursday from Unix epoch, but
            # relative consistency is what matters for comparison)
            day = (ts // 86400) % _DAY_BUCKETS
            buckets[day] += 1

        total = sum(buckets) or 1
        return [b / total for b in buckets]

    # ------------------------------------------------------------------ #
    # Similarity computation
    # ------------------------------------------------------------------ #

    def _compute_similarity(
        self,
        a: "_BehavioralProfile",
        b: "_BehavioralProfile",
    ) -> float:
        """Compute the overall weighted similarity between two profiles.

        Returns a value between 0.0 (completely different) and 1.0
        (identical behavior).
        """
        scores = self._compute_dimension_scores(a, b)

        weighted_sum = (
            self._WEIGHT_TIMING * scores.get("timing", 0)
            + self._WEIGHT_FEE * scores.get("fee", 0)
            + self._WEIGHT_MESSAGE * scores.get("message", 0)
            + self._WEIGHT_WORKCHAIN * scores.get("workchain", 0)
            + self._WEIGHT_VOLUME * scores.get("volume", 0)
        )

        return weighted_sum

    def _compute_dimension_scores(
        self,
        a: "_BehavioralProfile",
        b: "_BehavioralProfile",
    ) -> Dict[str, float]:
        """Compute per-dimension similarity scores.

        Returns
        -------
        dict[str, float]
            Similarity scores for each behavioral dimension (0.0 to 1.0).
        """
        scores: Dict[str, float] = {}

        # Timing similarity (histogram comparison using cosine similarity)
        if a.time_distribution and b.time_distribution:
            time_sim = _cosine_similarity(a.time_distribution, b.time_distribution)
            day_sim = _cosine_similarity(a.day_distribution, b.day_distribution)
            interval_sim = _scalar_similarity(a.avg_interval, b.avg_interval)
            scores["timing"] = 0.4 * time_sim + 0.3 * day_sim + 0.3 * interval_sim
        else:
            scores["timing"] = 0.0

        # Fee similarity
        fee_avg_sim = _scalar_similarity(a.avg_fee, b.avg_fee)
        fee_std_sim = _scalar_similarity(a.fee_stddev, b.fee_stddev)
        storage_sim = _scalar_similarity(a.storage_fee_ratio, b.storage_fee_ratio)
        scores["fee"] = 0.4 * fee_avg_sim + 0.3 * fee_std_sim + 0.3 * storage_sim

        # Message pattern similarity
        bounce_sim = _scalar_similarity(a.bounce_ratio, b.bounce_ratio)
        text_sim = _scalar_similarity(a.text_msg_ratio, b.text_msg_ratio)
        scores["message"] = 0.5 * bounce_sim + 0.5 * text_sim

        # Workchain preference similarity
        scores["workchain"] = _scalar_similarity(
            a.workchain_0_ratio, b.workchain_0_ratio
        )

        # Volume similarity
        out_sim = _scalar_similarity(a.avg_out_msgs, b.avg_out_msgs)
        in_sim = _scalar_similarity(a.avg_in_msgs, b.avg_in_msgs)
        scores["volume"] = 0.5 * out_sim + 0.5 * in_sim

        return {k: round(v, 4) for k, v in scores.items()}

    def _similarity_to_confidence(self, similarity: float) -> float:
        """Map a similarity score (0.0-1.0) to a confidence value
        within the heuristic's bounds.

        Parameters
        ----------
        similarity:
            Overall similarity score.

        Returns
        -------
        float
            Confidence value between _CONFIDENCE_MIN and _CONFIDENCE_MAX.
        """
        # Linear mapping from [_SIMILARITY_THRESHOLD, 1.0] to
        # [_CONFIDENCE_MIN, _CONFIDENCE_MAX]
        range_sim = 1.0 - _SIMILARITY_THRESHOLD
        if range_sim <= 0:
            return self._CONFIDENCE_MIN

        normalized = (similarity - _SIMILARITY_THRESHOLD) / range_sim
        normalized = max(0.0, min(1.0, normalized))

        return (
            self._CONFIDENCE_MIN
            + normalized * (self._CONFIDENCE_MAX - self._CONFIDENCE_MIN)
        )

    @staticmethod
    def _format_dimension_scores(scores: Dict[str, float]) -> str:
        """Format dimension scores as a human-readable summary."""
        sorted_dims = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        parts = [f"{dim}={score:.2f}" for dim, score in sorted_dims[:3]]
        return ", ".join(parts)


# ---------------------------------------------------------------------------
# Internal data structures
# ---------------------------------------------------------------------------

class _BehavioralProfile:
    """Internal behavioral profile for a single TON address.

    Captures statistical summaries of behavioral dimensions across
    multiple transactions.
    """

    __slots__ = (
        "address",
        "tx_count",
        "avg_fee",
        "median_fee",
        "fee_stddev",
        "storage_fee_ratio",
        "time_distribution",
        "day_distribution",
        "avg_interval",
        "interval_stddev",
        "bounce_ratio",
        "text_msg_ratio",
        "avg_out_msgs",
        "avg_in_msgs",
        "workchain_0_ratio",
    )

    def __init__(self, address: str, tx_count: int) -> None:
        self.address = address
        self.tx_count = tx_count

        # Fee features
        self.avg_fee: float = 0.0
        self.median_fee: float = 0.0
        self.fee_stddev: float = 0.0
        self.storage_fee_ratio: float = 0.0

        # Timing features
        self.time_distribution: List[float] = []
        self.day_distribution: List[float] = []
        self.avg_interval: float = 0.0
        self.interval_stddev: float = 0.0

        # Message features
        self.bounce_ratio: float = 0.5
        self.text_msg_ratio: float = 0.5

        # Volume features
        self.avg_out_msgs: float = 0.0
        self.avg_in_msgs: float = 0.0

        # Workchain preference
        self.workchain_0_ratio: float = 1.0


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------

def _stddev(values: List[int]) -> float:
    """Compute the population standard deviation of a list of integers."""
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    variance = sum((v - mean) ** 2 for v in values) / len(values)
    return math.sqrt(variance)


def _cosine_similarity(a: List[float], b: List[float]) -> float:
    """Compute cosine similarity between two vectors.

    Returns a value between 0.0 and 1.0 (assuming non-negative inputs).
    """
    if len(a) != len(b) or not a:
        return 0.0

    dot_product = sum(x * y for x, y in zip(a, b))
    mag_a = math.sqrt(sum(x * x for x in a))
    mag_b = math.sqrt(sum(x * x for x in b))

    if mag_a == 0 or mag_b == 0:
        return 0.0

    return dot_product / (mag_a * mag_b)


def _scalar_similarity(a: float, b: float) -> float:
    """Compute similarity between two non-negative scalar values.

    Uses the formula: ``1 - |a - b| / max(a, b)`` which yields 1.0
    for identical values and approaches 0.0 as the values diverge.

    For zero-valued inputs (both are 0), returns 1.0 (both are the same).
    """
    if a == 0 and b == 0:
        return 1.0
    max_val = max(abs(a), abs(b))
    if max_val == 0:
        return 1.0
    return 1.0 - abs(a - b) / max_val
