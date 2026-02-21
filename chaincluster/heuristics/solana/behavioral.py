"""Behavioural fingerprinting heuristic for Solana addresses.

Analyses compute-unit preferences, priority-fee patterns, and transaction
timing to build a behavioural profile for each address.  Addresses with
statistically similar profiles are proposed for merging.

Because behavioural similarity alone is a relatively weak signal (many
users share similar fee settings or use the same wallet software),
merge confidence is capped at 0.5.
"""

import statistics
from collections import defaultdict
from typing import Dict, List, Set, Tuple

from chaincluster.heuristics.base import BaseHeuristic, MergeProposal


class SolanaBehavioralHeuristic(BaseHeuristic):
    """Compute-unit, priority-fee, and temporal-pattern fingerprinting
    for Solana addresses.

    Compares the *behavioural profiles* of addresses to find pairs that
    exhibit statistically similar on-chain habits.

    Confidence is capped at 0.5 since behavioural similarity alone is
    a weak signal that should be corroborated by other heuristics.
    """

    SIMILARITY_THRESHOLD = 0.7
    CONFIDENCE_CAP = 0.5

    # Weights for the composite similarity score
    _W_COMPUTE = 0.25
    _W_FEE = 0.25
    _W_TIME = 0.25
    _W_PROGRAM = 0.25

    # ------------------------------------------------------------------ #
    # BaseHeuristic interface
    # ------------------------------------------------------------------ #

    @property
    def name(self) -> str:
        return "solana_behavioral_fingerprinting"

    @property
    def chain(self) -> str:
        return "solana"

    @property
    def description(self) -> str:
        return (
            "Fingerprints Solana addresses by compute-unit usage, "
            "priority-fee distribution, active hours, and program-call "
            "patterns to detect behavioural twins."
        )

    def analyze_transaction(self, tx: dict) -> List[MergeProposal]:
        """Single transactions carry negligible behavioural signal."""
        return []

    # ------------------------------------------------------------------ #
    # Profile construction
    # ------------------------------------------------------------------ #

    def build_profile(self, address: str, txs: list) -> dict:
        """Build a behavioural fingerprint for *address* from its
        historical transactions.

        Returns a dict with keys:
            avg_compute_units, compute_std, avg_fee, fee_std,
            avg_time_between_txs, active_hours (set), active_days (set),
            common_programs (list), priority_fee_preference (str),
            tx_count.
        """
        compute_units: List[float] = []
        fees: List[float] = []
        timestamps: List[int] = []
        hours: Set[int] = set()
        days: Set[int] = set()
        program_freq: Dict[str, int] = defaultdict(int)
        priority_fees: List[float] = []

        for tx in txs:
            # Identify if this address is a signer (sender) in the tx
            is_signer = self._is_address_signer(address, tx)
            if not is_signer:
                continue

            # Compute units
            cu = tx.get("compute_units", 0)
            if cu and cu > 0:
                compute_units.append(float(cu))

            # Fee (lamports)
            fee = tx.get("fee", 0)
            if fee > 0:
                fees.append(float(fee))

            # Extract priority fee from compute budget instructions
            pf = self._extract_priority_fee(tx)
            if pf is not None:
                priority_fees.append(pf)

            # Timestamp
            ts = tx.get("block_time", tx.get("block_timestamp"))
            if ts is not None:
                ts = int(ts)
                timestamps.append(ts)
                hour = (ts // 3600) % 24
                day = (ts // 86400) % 7
                hours.add(hour)
                days.add(day)

            # Program interaction pattern
            for prog in tx.get("program_ids", []):
                if prog:
                    program_freq[prog] += 1

        # Compute derived metrics
        avg_cu = statistics.mean(compute_units) if compute_units else 0.0
        std_cu = (
            statistics.stdev(compute_units) if len(compute_units) > 1 else 0.0
        )
        avg_fee = statistics.mean(fees) if fees else 0.0
        std_fee = statistics.stdev(fees) if len(fees) > 1 else 0.0

        timestamps.sort()
        deltas = [
            timestamps[i + 1] - timestamps[i]
            for i in range(len(timestamps) - 1)
        ]
        avg_time_between = statistics.mean(deltas) if deltas else 0.0

        # Priority fee preference classification
        if priority_fees:
            avg_pf = statistics.mean(priority_fees)
            if avg_pf == 0:
                pf_pref = "none"
            elif avg_pf < 1000:
                pf_pref = "low"
            elif avg_pf < 100000:
                pf_pref = "medium"
            else:
                pf_pref = "high"
        else:
            pf_pref = "unknown"

        # Most common programs (sorted by frequency)
        common_programs = sorted(
            program_freq, key=lambda k: program_freq[k], reverse=True
        )

        return {
            "avg_compute_units": avg_cu,
            "compute_std": std_cu,
            "avg_fee": avg_fee,
            "fee_std": std_fee,
            "avg_time_between_txs": avg_time_between,
            "active_hours": hours,
            "active_days": days,
            "common_programs": common_programs,
            "program_freq": dict(program_freq),
            "priority_fee_preference": pf_pref,
            "avg_priority_fee": (
                statistics.mean(priority_fees) if priority_fees else 0.0
            ),
            "tx_count": len(timestamps),
        }

    # ------------------------------------------------------------------ #
    # Profile comparison
    # ------------------------------------------------------------------ #

    def compare_profiles(self, profile_a: dict, profile_b: dict) -> float:
        """Return a composite similarity score in [0.0, 1.0]."""
        compute_sim = self._compute_unit_similarity(profile_a, profile_b)
        fee_sim = self._fee_similarity(profile_a, profile_b)
        time_sim = self._time_similarity(profile_a, profile_b)
        program_sim = self._program_similarity(profile_a, profile_b)

        score = (
            self._W_COMPUTE * compute_sim
            + self._W_FEE * fee_sim
            + self._W_TIME * time_sim
            + self._W_PROGRAM * program_sim
        )
        return min(max(score, 0.0), 1.0)

    # ------------------------------------------------------------------ #
    # Clustering
    # ------------------------------------------------------------------ #

    def cluster_by_behavior(
        self, address_profiles: Dict[str, dict]
    ) -> List[MergeProposal]:
        """Compare all address-profile pairs and propose merges where
        similarity exceeds the threshold.

        Confidence is capped at :attr:`CONFIDENCE_CAP` (0.5).
        """
        proposals: List[MergeProposal] = []
        addresses = sorted(address_profiles.keys())
        seen: Set[Tuple[str, str]] = set()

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

                # Skip if either profile has too few transactions
                if prof_a.get("tx_count", 0) < 3 or prof_b.get("tx_count", 0) < 3:
                    continue

                similarity = self.compare_profiles(prof_a, prof_b)

                if similarity < self.SIMILARITY_THRESHOLD:
                    continue

                confidence = min(
                    similarity * self.CONFIDENCE_CAP, self.CONFIDENCE_CAP
                )
                confidence = round(confidence, 4)

                compute_sim = self._compute_unit_similarity(prof_a, prof_b)
                fee_sim = self._fee_similarity(prof_a, prof_b)
                time_sim = self._time_similarity(prof_a, prof_b)
                program_sim = self._program_similarity(prof_a, prof_b)

                proposals.append(
                    MergeProposal(
                        address_a=addr_a,
                        address_b=addr_b,
                        confidence=confidence,
                        heuristic=self.name,
                        tx_id="",
                        chain=self.chain,
                        reasoning=(
                            "Behavioural similarity {:.2f} "
                            "(compute={:.2f}, fee={:.2f}, "
                            "time={:.2f}, programs={:.2f}).".format(
                                similarity, compute_sim, fee_sim,
                                time_sim, program_sim,
                            )
                        ),
                        metadata={
                            "similarity": round(similarity, 4),
                            "compute_similarity": round(compute_sim, 4),
                            "fee_similarity": round(fee_sim, 4),
                            "time_similarity": round(time_sim, 4),
                            "program_similarity": round(program_sim, 4),
                            "priority_fee_a": prof_a.get(
                                "priority_fee_preference", "unknown"
                            ),
                            "priority_fee_b": prof_b.get(
                                "priority_fee_preference", "unknown"
                            ),
                        },
                    )
                )

        return proposals

    # ------------------------------------------------------------------ #
    # Similarity sub-metrics
    # ------------------------------------------------------------------ #

    @staticmethod
    def _compute_unit_similarity(a: dict, b: dict) -> float:
        """Compare compute-unit distributions."""
        avg_a = a.get("avg_compute_units", 0.0)
        avg_b = b.get("avg_compute_units", 0.0)
        if avg_a == 0 and avg_b == 0:
            return 1.0
        if avg_a == 0 or avg_b == 0:
            return 0.0
        ratio = min(avg_a, avg_b) / max(avg_a, avg_b)

        std_a = a.get("compute_std", 0.0)
        std_b = b.get("compute_std", 0.0)
        max_std = max(std_a, std_b)
        if max_std > 0:
            std_ratio = 1.0 - abs(std_a - std_b) / max_std
        else:
            std_ratio = 1.0

        return 0.6 * ratio + 0.4 * std_ratio

    @staticmethod
    def _fee_similarity(a: dict, b: dict) -> float:
        """Compare fee distributions and priority-fee preferences."""
        avg_a = a.get("avg_fee", 0.0)
        avg_b = b.get("avg_fee", 0.0)

        if avg_a == 0 and avg_b == 0:
            fee_ratio = 1.0
        elif avg_a == 0 or avg_b == 0:
            fee_ratio = 0.0
        else:
            fee_ratio = min(avg_a, avg_b) / max(avg_a, avg_b)

        # Bonus for matching priority-fee preference
        pf_a = a.get("priority_fee_preference", "unknown")
        pf_b = b.get("priority_fee_preference", "unknown")
        pf_match = 1.0 if pf_a == pf_b and pf_a != "unknown" else 0.0

        return 0.7 * fee_ratio + 0.3 * pf_match

    @staticmethod
    def _time_similarity(a: dict, b: dict) -> float:
        """Jaccard similarity of active hours and days."""
        hours_a: Set[int] = a.get("active_hours", set())
        hours_b: Set[int] = b.get("active_hours", set())

        if not hours_a and not hours_b:
            hour_sim = 1.0
        elif not hours_a or not hours_b:
            hour_sim = 0.0
        else:
            intersection = hours_a & hours_b
            union = hours_a | hours_b
            hour_sim = len(intersection) / len(union) if union else 0.0

        days_a: Set[int] = a.get("active_days", set())
        days_b: Set[int] = b.get("active_days", set())

        if not days_a and not days_b:
            day_sim = 1.0
        elif not days_a or not days_b:
            day_sim = 0.0
        else:
            intersection = days_a & days_b
            union = days_a | days_b
            day_sim = len(intersection) / len(union) if union else 0.0

        # Also compare tx frequency
        freq_a = a.get("avg_time_between_txs", 0.0)
        freq_b = b.get("avg_time_between_txs", 0.0)
        if freq_a == 0 and freq_b == 0:
            freq_sim = 1.0
        elif freq_a == 0 or freq_b == 0:
            freq_sim = 0.0
        else:
            freq_sim = min(freq_a, freq_b) / max(freq_a, freq_b)

        return 0.4 * hour_sim + 0.3 * day_sim + 0.3 * freq_sim

    @staticmethod
    def _program_similarity(a: dict, b: dict) -> float:
        """Jaccard similarity of commonly-used program IDs."""
        programs_a: Set[str] = set(a.get("common_programs", []))
        programs_b: Set[str] = set(b.get("common_programs", []))

        if not programs_a and not programs_b:
            return 1.0
        if not programs_a or not programs_b:
            return 0.0

        intersection = programs_a & programs_b
        union = programs_a | programs_b
        return len(intersection) / len(union) if union else 0.0

    # ------------------------------------------------------------------ #
    # Utility helpers
    # ------------------------------------------------------------------ #

    @staticmethod
    def _is_address_signer(address: str, tx: dict) -> bool:
        """Check whether *address* is a signer in the transaction."""
        for ak in tx.get("account_keys", []):
            if isinstance(ak, dict) and ak.get("signer"):
                if ak.get("pubkey", "") == address:
                    return True

        # Fallback: check inputs
        for inp in tx.get("inputs", []):
            if inp.get("address") == address and inp.get("signer"):
                return True

        return False

    @staticmethod
    def _extract_priority_fee(tx: dict) -> float | None:
        """Extract priority fee (micro-lamports per compute unit) from
        ComputeBudget instructions, if present."""
        for ix in tx.get("instructions", []):
            prog_id = ix.get("program_id", "")
            if prog_id != "ComputeBudget111111111111111111111111111":
                continue

            ix_type = ix.get("type", "")
            info = ix.get("info", {})

            if ix_type == "setComputeUnitPrice":
                return float(info.get("microLamports", 0))

        return None
