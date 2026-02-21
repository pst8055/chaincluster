"""CoinJoin detection heuristics for Bitcoin transactions.

Identifies Wasabi Wallet (v1/v2), Samourai Whirlpool, and JoinMarket
CoinJoin patterns.  When a transaction is flagged as a CoinJoin, the
clustering engine should suppress common-input-ownership merges because
inputs in a CoinJoin belong to *different* entities.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Tuple

from chaincluster.heuristics.base import BaseHeuristic, MergeProposal

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

WASABI_MIN_PARTICIPANTS: int = 10
"""Wasabi CoinJoin typically requires at least this many participants."""

WHIRLPOOL_POOL_SIZES: List[int] = [
    100_000,       # 0.001 BTC
    1_000_000,     # 0.01  BTC
    5_000_000,     # 0.05  BTC
    50_000_000,    # 0.5   BTC
]
"""Samourai Whirlpool fixed pool denominations (satoshis)."""

WHIRLPOOL_PARTICIPANTS: int = 5
"""Whirlpool always has exactly this many participants per mix."""

JOINMARKET_MIN_PARTICIPANTS: int = 3
"""JoinMarket requires at least this many equal-value outputs (makers)."""

EQUAL_VALUE_TOLERANCE: int = 100
"""Two output values are considered equal when they differ by at most
this many satoshis."""


class CoinJoinDetector(BaseHeuristic):
    """Detect CoinJoin transactions across Wasabi, Whirlpool, and JoinMarket.

    CoinJoin detection *suppresses* clustering rather than proposing merges.
    When a CoinJoin is detected the heuristic annotates the transaction
    with ``tx["_coinjoin"]`` metadata and returns an empty proposal list so
    that common-input-ownership is not applied.
    """

    # ------------------------------------------------------------------
    # BaseHeuristic interface
    # ------------------------------------------------------------------

    @property
    def name(self) -> str:
        return "coinjoin_detection"

    @property
    def chain(self) -> str:
        return "bitcoin"

    @property
    def description(self) -> str:
        return "Detect Wasabi, Whirlpool, and JoinMarket CoinJoin patterns"

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def is_coinjoin(self, tx: dict) -> Tuple[bool, str, float]:
        """Run all CoinJoin detectors and return the best match.

        Returns:
            ``(is_coinjoin, coinjoin_type, confidence)`` where
            *coinjoin_type* is ``"wasabi"``, ``"whirlpool"``,
            ``"joinmarket"``, or ``""`` when no pattern matches.
        """
        results: List[Tuple[str, float]] = [
            ("whirlpool", self._detect_whirlpool(tx)),
            ("wasabi", self._detect_wasabi(tx)),
            ("joinmarket", self._detect_joinmarket(tx)),
        ]
        best_type, best_score = max(results, key=lambda r: r[1])
        if best_score > 0.0:
            return True, best_type, best_score
        return False, "", 0.0

    def analyze_transaction(self, tx: dict) -> List[MergeProposal]:
        """Analyze *tx* for CoinJoin patterns.

        CoinJoin detection never proposes merges -- it only annotates the
        transaction so the clustering engine knows to skip
        common-input-ownership.

        Returns:
            An empty list (always).
        """
        detected, cj_type, confidence = self.is_coinjoin(tx)

        tx.setdefault("_coinjoin", {})
        tx["_coinjoin"]["detected"] = detected
        tx["_coinjoin"]["type"] = cj_type
        tx["_coinjoin"]["confidence"] = confidence

        if detected:
            logger.info(
                "CoinJoin detected in tx %s -- type=%s confidence=%.2f",
                tx.get("txid", "?"), cj_type, confidence,
            )
        return []

    # ------------------------------------------------------------------
    # Wasabi Wallet detection
    # ------------------------------------------------------------------

    def _detect_wasabi(self, tx: dict) -> float:
        """Score the likelihood that *tx* is a Wasabi CoinJoin.

        Characteristics: large number of inputs (50-100+), many outputs
        sharing an equal coordinator denomination, ratio of equal-value
        outputs to total outputs exceeding 0.4.
        """
        outputs: list = tx.get("outputs", [])
        inputs: list = tx.get("inputs", [])

        if len(inputs) < WASABI_MIN_PARTICIPANTS:
            return 0.0
        if len(outputs) < WASABI_MIN_PARTICIPANTS:
            return 0.0

        dominant_value, dominant_count = self._get_dominant_output_value(tx)
        if dominant_count < WASABI_MIN_PARTICIPANTS:
            return 0.0

        total_outputs = len(outputs)
        ratio = dominant_count / total_outputs
        if ratio <= 0.4:
            return 0.0

        # Scale: 0.4 ratio -> ~0.50, 0.7+ ratio -> ~0.90
        score = min(0.95, 0.50 + (ratio - 0.4) * (0.45 / 0.3))

        # Boost for very large mixes (100+ inputs).
        if len(inputs) >= 100:
            score = min(0.98, score + 0.05)

        return round(score, 4)

    # ------------------------------------------------------------------
    # Samourai Whirlpool detection
    # ------------------------------------------------------------------

    def _detect_whirlpool(self, tx: dict) -> float:
        """Score the likelihood that *tx* is a Samourai Whirlpool mix.

        Characteristics: exactly 5 inputs and 5 outputs, all outputs
        identical in value, denomination matches a known pool size.
        """
        outputs: list = tx.get("outputs", [])
        inputs: list = tx.get("inputs", [])

        if len(inputs) != WHIRLPOOL_PARTICIPANTS:
            return 0.0
        if len(outputs) != WHIRLPOOL_PARTICIPANTS:
            return 0.0

        values = [out.get("value", 0) for out in outputs]
        base_value = values[0]

        for v in values[1:]:
            if abs(v - base_value) > EQUAL_VALUE_TOLERANCE:
                return 0.0

        matches_pool = any(
            abs(base_value - pool) <= EQUAL_VALUE_TOLERANCE
            for pool in WHIRLPOOL_POOL_SIZES
        )
        return 0.95 if matches_pool else 0.80

    # ------------------------------------------------------------------
    # JoinMarket detection
    # ------------------------------------------------------------------

    def _detect_joinmarket(self, tx: dict) -> float:
        """Score the likelihood that *tx* is a JoinMarket CoinJoin.

        Characteristics: multiple equal-value maker outputs alongside 1-2
        different-value taker outputs, typically 3-9 participants, and the
        equal denomination is NOT a Whirlpool pool size.
        """
        outputs: list = tx.get("outputs", [])
        inputs: list = tx.get("inputs", [])

        if len(outputs) < JOINMARKET_MIN_PARTICIPANTS + 1:
            return 0.0

        dominant_value, dominant_count = self._get_dominant_output_value(tx)
        if dominant_count < JOINMARKET_MIN_PARTICIPANTS:
            return 0.0

        # Exclude Whirlpool denominations when input count also matches.
        is_whirlpool_denom = any(
            abs(dominant_value - pool) <= EQUAL_VALUE_TOLERANCE
            for pool in WHIRLPOOL_POOL_SIZES
        )
        if is_whirlpool_denom and len(inputs) == WHIRLPOOL_PARTICIPANTS:
            return 0.0

        total_outputs = len(outputs)
        non_equal = total_outputs - dominant_count
        if non_equal > 3:
            return 0.0

        ratio = dominant_count / total_outputs
        if ratio < 0.5:
            return 0.0

        score = 0.40 + ratio * 0.40
        if JOINMARKET_MIN_PARTICIPANTS <= dominant_count <= 9:
            score = min(0.90, score + 0.10)
        if len(inputs) < dominant_count:
            score *= 0.7

        return round(min(0.95, score), 4)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _count_equal_outputs(self, tx: dict) -> Dict[int, int]:
        """Return ``{output_value: count}`` with tolerance-aware bucketing."""
        raw_values = sorted(out.get("value", 0) for out in tx.get("outputs", []))
        buckets: Dict[int, int] = {}

        for val in raw_values:
            matched = False
            for bucket_key in buckets:
                if abs(val - bucket_key) <= EQUAL_VALUE_TOLERANCE:
                    buckets[bucket_key] += 1
                    matched = True
                    break
            if not matched:
                buckets[val] = 1
        return buckets

    def _get_dominant_output_value(self, tx: dict) -> Tuple[int, int]:
        """Return ``(value, count)`` for the most common output amount."""
        buckets = self._count_equal_outputs(tx)
        if not buckets:
            return 0, 0
        return max(buckets.items(), key=lambda item: item[1])
