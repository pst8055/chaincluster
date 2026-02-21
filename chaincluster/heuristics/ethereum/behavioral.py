"""Heuristic that fingerprints address behaviour via gas prices, timing,
and method-call patterns."""

import statistics
from typing import Dict, List, Set, Tuple

from chaincluster.heuristics.base import BaseHeuristic, MergeProposal


class BehavioralHeuristic(BaseHeuristic):
    """Gas price, nonce, and temporal-pattern fingerprinting.

    Compares the *behavioural profiles* of addresses to find pairs that
    exhibit statistically similar on-chain habits.  Because behavioural
    similarity alone is a relatively weak signal (many users share
    similar gas settings), merge confidence is capped.
    """

    SIMILARITY_THRESHOLD = 0.7
    CONFIDENCE_MULTIPLIER = 0.6  # cap because behavioral alone is weak

    # Weights for the composite similarity score
    _W_GAS = 0.3
    _W_TIME = 0.3
    _W_METHOD = 0.2
    _W_FREQ = 0.2

    # ------------------------------------------------------------------ #
    # BaseHeuristic interface
    # ------------------------------------------------------------------ #

    @property
    def name(self) -> str:
        return "behavioral_fingerprinting"

    @property
    def chain(self) -> str:
        return "ethereum"

    @property
    def description(self) -> str:
        return (
            "Fingerprints addresses by gas-price distribution, active "
            "hours, and method-call patterns to detect behavioural twins."
        )

    def analyze_transaction(self, tx: dict) -> List[MergeProposal]:
        """Single transactions carry negligible behavioural signal."""
        return []

    # ------------------------------------------------------------------ #
    # Profile construction
    # ------------------------------------------------------------------ #

    def analyze_address_behavior(
        self, address: str, txs: list
    ) -> dict:
        """Build a behavioural fingerprint for *address* from its
        historical transactions.

        Returns a dict with keys:
            avg_gas_price, gas_price_std, preferred_gas_multiple,
            avg_time_between_txs, active_hours (set), active_days (set),
            common_method_ids (list), nonce_gaps (list).
        """
        gas_prices: List[float] = []
        timestamps: List[int] = []
        hours: Set[int] = set()
        days: Set[int] = set()
        method_ids: List[str] = []
        nonces: List[int] = []

        for tx in txs:
            sender = tx.get("from_addr", tx.get("from", "")).lower()
            if sender != address.lower():
                continue

            gp = tx.get("gas_price", tx.get("gasPrice"))
            if gp is not None:
                gas_prices.append(float(gp))

            ts = tx.get("timestamp", tx.get("block_timestamp"))
            if ts is not None:
                ts = int(ts)
                timestamps.append(ts)
                hour = (ts // 3600) % 24
                day = (ts // 86400) % 7
                hours.add(hour)
                days.add(day)

            input_data = tx.get("input_data", tx.get("input", ""))
            if input_data and len(input_data) >= 10:
                method_ids.append(input_data[:10].lower())

            nonce = tx.get("nonce")
            if nonce is not None:
                nonces.append(int(nonce))

        # Compute derived metrics
        avg_gas = statistics.mean(gas_prices) if gas_prices else 0.0
        std_gas = (
            statistics.stdev(gas_prices) if len(gas_prices) > 1 else 0.0
        )
        preferred_multiple = (
            statistics.median(gas_prices) / avg_gas if avg_gas > 0 else 1.0
        )

        timestamps.sort()
        deltas = [
            timestamps[i + 1] - timestamps[i]
            for i in range(len(timestamps) - 1)
        ]
        avg_time_between = statistics.mean(deltas) if deltas else 0.0

        # Nonce gaps
        nonces.sort()
        nonce_gaps = [
            nonces[i + 1] - nonces[i] - 1
            for i in range(len(nonces) - 1)
            if nonces[i + 1] - nonces[i] > 1
        ]

        # Most common method IDs (deduplicated, preserving frequency order)
        method_freq: Dict[str, int] = {}
        for m in method_ids:
            method_freq[m] = method_freq.get(m, 0) + 1
        common_methods = sorted(
            method_freq, key=lambda k: method_freq[k], reverse=True
        )

        return {
            "avg_gas_price": avg_gas,
            "gas_price_std": std_gas,
            "preferred_gas_multiple": preferred_multiple,
            "avg_time_between_txs": avg_time_between,
            "active_hours": hours,
            "active_days": days,
            "common_method_ids": common_methods,
            "nonce_gaps": nonce_gaps,
        }

    # ------------------------------------------------------------------ #
    # Profile comparison
    # ------------------------------------------------------------------ #

    def compare_behaviors(
        self, profile_a: dict, profile_b: dict
    ) -> float:
        """Return a composite similarity score in [0.0, 1.0]."""
        gas_sim = self._calculate_gas_similarity(profile_a, profile_b)
        time_sim = self._calculate_time_similarity(profile_a, profile_b)
        method_sim = self._calculate_method_similarity(profile_a, profile_b)
        freq_sim = self._calculate_frequency_similarity(profile_a, profile_b)

        score = (
            self._W_GAS * gas_sim
            + self._W_TIME * time_sim
            + self._W_METHOD * method_sim
            + self._W_FREQ * freq_sim
        )
        return min(max(score, 0.0), 1.0)

    # ------------------------------------------------------------------ #
    # Clustering
    # ------------------------------------------------------------------ #

    def cluster_by_behavior(
        self, address_profiles: Dict[str, dict]
    ) -> List[MergeProposal]:
        """Compare all address-profile pairs and propose merges where
        similarity exceeds the threshold."""
        proposals: List[MergeProposal] = []
        addresses = sorted(address_profiles.keys())
        seen: set = set()

        for i in range(len(addresses)):
            for j in range(i + 1, len(addresses)):
                addr_a = addresses[i]
                addr_b = addresses[j]
                pair = (addr_a, addr_b)
                if pair in seen:
                    continue
                seen.add(pair)

                prof_a = address_profiles[addr_a]
                prof_b = address_profiles[addr_b]

                similarity = self.compare_behaviors(prof_a, prof_b)

                if similarity < self.SIMILARITY_THRESHOLD:
                    continue

                confidence = min(
                    similarity * self.CONFIDENCE_MULTIPLIER, 1.0
                )

                gas_sim = self._calculate_gas_similarity(prof_a, prof_b)
                time_sim = self._calculate_time_similarity(prof_a, prof_b)
                meth_sim = self._calculate_method_similarity(prof_a, prof_b)

                proposals.append(
                    MergeProposal(
                        address_a=addr_a,
                        address_b=addr_b,
                        confidence=round(confidence, 4),
                        heuristic=self.name,
                        tx_id="",
                        chain=self.chain,
                        reasoning=(
                            "Behavioural similarity {:.2f} "
                            "(gas={:.2f}, time={:.2f}, "
                            "methods={:.2f}).".format(
                                similarity, gas_sim, time_sim, meth_sim
                            )
                        ),
                        metadata={
                            "similarity": round(similarity, 4),
                            "gas_similarity": round(gas_sim, 4),
                            "time_similarity": round(time_sim, 4),
                            "method_similarity": round(meth_sim, 4),
                        },
                    )
                )

        return proposals

    # ------------------------------------------------------------------ #
    # Similarity sub-metrics
    # ------------------------------------------------------------------ #

    @staticmethod
    def _calculate_gas_similarity(a: dict, b: dict) -> float:
        """Compare gas-price distributions.  Returns 1.0 when identical
        and approaches 0.0 as they diverge."""
        avg_a = a.get("avg_gas_price", 0.0)
        avg_b = b.get("avg_gas_price", 0.0)
        if avg_a == 0 and avg_b == 0:
            return 1.0
        if avg_a == 0 or avg_b == 0:
            return 0.0
        ratio = min(avg_a, avg_b) / max(avg_a, avg_b)

        # Also factor in standard deviation similarity
        std_a = a.get("gas_price_std", 0.0)
        std_b = b.get("gas_price_std", 0.0)
        max_std = max(std_a, std_b)
        if max_std > 0:
            std_ratio = 1.0 - abs(std_a - std_b) / max_std
        else:
            std_ratio = 1.0

        return 0.6 * ratio + 0.4 * std_ratio

    @staticmethod
    def _calculate_time_similarity(a: dict, b: dict) -> float:
        """Jaccard similarity of active hours."""
        hours_a: Set[int] = a.get("active_hours", set())
        hours_b: Set[int] = b.get("active_hours", set())
        if not hours_a and not hours_b:
            return 1.0
        if not hours_a or not hours_b:
            return 0.0
        intersection = hours_a & hours_b
        union = hours_a | hours_b
        return len(intersection) / len(union) if union else 0.0

    @staticmethod
    def _calculate_method_similarity(a: dict, b: dict) -> float:
        """Jaccard similarity of frequently-used method selectors."""
        methods_a: Set[str] = set(a.get("common_method_ids", []))
        methods_b: Set[str] = set(b.get("common_method_ids", []))
        if not methods_a and not methods_b:
            return 1.0
        if not methods_a or not methods_b:
            return 0.0
        intersection = methods_a & methods_b
        union = methods_a | methods_b
        return len(intersection) / len(union) if union else 0.0

    @staticmethod
    def _calculate_frequency_similarity(a: dict, b: dict) -> float:
        """Compare average time-between-transactions."""
        freq_a = a.get("avg_time_between_txs", 0.0)
        freq_b = b.get("avg_time_between_txs", 0.0)
        if freq_a == 0 and freq_b == 0:
            return 1.0
        if freq_a == 0 or freq_b == 0:
            return 0.0
        return min(freq_a, freq_b) / max(freq_a, freq_b)
