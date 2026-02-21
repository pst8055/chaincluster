"""Heuristic that clusters addresses based on Tron energy and bandwidth patterns.

Tron replaces the EVM gas model with a dual-resource system:

* **Energy** -- consumed when executing smart contracts.  Users can acquire
  energy by staking TRX (Stake 2.0) or by delegating/receiving energy from
  other addresses.
* **Bandwidth** -- consumed by every transaction for data serialisation.
  Free bandwidth is granted to every account; additional bandwidth is
  acquired by staking.

Forensic signals:

1. **Energy delegation** -- When address A delegates energy to address B,
   it is a strong signal they are controlled by the same entity (or at
   least have a direct trust relationship).  Legitimate delegation to
   third parties exists but is less common.

2. **Bandwidth consumption fingerprinting** -- Addresses controlled by the
   same software or operator tend to exhibit similar bandwidth/energy
   consumption patterns (e.g. consistent resource ratios, similar
   transaction cadence, same resource acquisition strategy).

Confidence range: 0.3 - 0.6
"""

import statistics
from collections import defaultdict
from typing import Dict, List, Set, Tuple

from chaincluster.heuristics.base import BaseHeuristic, MergeProposal

# Contract types related to resource management
DELEGATE_RESOURCE_TYPE = "DelegateResourceContract"
UNDELEGATE_RESOURCE_TYPE = "UnDelegateResourceContract"
FREEZE_V2_TYPE = "FreezeBalanceV2Contract"
UNFREEZE_V2_TYPE = "UnfreezeBalanceV2Contract"

RESOURCE_CONTRACT_TYPES = {
    DELEGATE_RESOURCE_TYPE,
    UNDELEGATE_RESOURCE_TYPE,
    FREEZE_V2_TYPE,
    UNFREEZE_V2_TYPE,
}


class EnergyPatternHeuristic(BaseHeuristic):
    """Clusters addresses based on Tron energy delegation and bandwidth
    consumption patterns.

    Energy delegation is an explicit on-chain link: if A delegates energy
    to B, they likely share control.  Bandwidth/energy consumption
    fingerprinting is a weaker behavioural signal based on resource
    usage similarity.
    """

    # Behavioural similarity threshold (0-1)
    SIMILARITY_THRESHOLD = 0.65

    # Maximum confidence for behavioural fingerprinting alone
    BEHAVIORAL_CONFIDENCE_CAP = 0.5

    # ------------------------------------------------------------------ #
    # BaseHeuristic interface
    # ------------------------------------------------------------------ #

    @property
    def name(self) -> str:
        return "tron_energy_pattern"

    @property
    def chain(self) -> str:
        return "tron"

    @property
    def description(self) -> str:
        return (
            "Clusters addresses via energy delegation links and "
            "bandwidth/energy consumption fingerprinting on Tron."
        )

    # ------------------------------------------------------------------ #
    # Single-transaction analysis
    # ------------------------------------------------------------------ #

    def analyze_transaction(self, tx: dict) -> List[MergeProposal]:
        """Analyse a single transaction for energy delegation signals.

        If the transaction is a ``DelegateResourceContract``, it
        immediately proposes a merge between the delegator and receiver.
        """
        contract_type = tx.get("contract_type", "")

        if contract_type == DELEGATE_RESOURCE_TYPE:
            return self._analyze_delegation(tx)

        if contract_type == UNDELEGATE_RESOURCE_TYPE:
            return self._analyze_undelegation(tx)

        return []

    # ------------------------------------------------------------------ #
    # Batch analysis
    # ------------------------------------------------------------------ #

    def analyze_transactions(self, txs: list) -> List[MergeProposal]:
        """Batch analysis across many transactions.

        Combines per-transaction delegation detection with cross-address
        resource-usage fingerprinting.
        """
        proposals: List[MergeProposal] = []

        # Phase 1: Direct delegation links
        for tx in txs:
            proposals.extend(self.analyze_transaction(tx))

        # Phase 2: Behavioural fingerprinting
        proposals.extend(self._fingerprint_resource_usage(txs))

        return proposals

    # ------------------------------------------------------------------ #
    # Energy delegation analysis
    # ------------------------------------------------------------------ #

    def _analyze_delegation(self, tx: dict) -> List[MergeProposal]:
        """Produce a merge proposal from a DelegateResourceContract tx.

        When address A delegates energy (or bandwidth) to address B, it
        is a moderate-to-strong signal of common control.

        Confidence: 0.5 for bandwidth delegation, 0.6 for energy
        delegation (energy is more valuable and typically only delegated
        to own accounts).
        """
        metadata = tx.get("metadata", {})
        inputs = tx.get("inputs", [])
        outputs = tx.get("outputs", [])

        delegator = (
            inputs[0].get("address", "") if inputs else ""
        )
        receiver = (
            outputs[0].get("address", "") if outputs else ""
        )

        if not delegator or not receiver or delegator == receiver:
            return []

        resource = metadata.get("resource", "BANDWIDTH")
        balance = metadata.get("delegated_balance", 0)

        # Energy delegation is a stronger signal than bandwidth
        if resource == "ENERGY":
            confidence = 0.6
        else:
            confidence = 0.5

        pair = tuple(sorted((delegator, receiver)))

        return [
            MergeProposal(
                address_a=pair[0],
                address_b=pair[1],
                confidence=confidence,
                heuristic=self.name,
                tx_id=tx.get("txid", ""),
                chain=self.chain,
                reasoning=(
                    f"Energy delegation: {delegator[:10]}.. delegated "
                    f"{balance} SUN of {resource} to "
                    f"{receiver[:10]}.. -- likely same entity."
                ),
                metadata={
                    "pattern": "energy_delegation",
                    "resource": resource,
                    "delegated_balance": balance,
                    "delegator": delegator,
                    "receiver": receiver,
                },
            )
        ]

    def _analyze_undelegation(self, tx: dict) -> List[MergeProposal]:
        """Produce a merge proposal from an UnDelegateResourceContract tx.

        Undelegation is a slightly weaker signal than delegation (the
        party may be reclaiming resources from a third-party service),
        but still noteworthy.

        Confidence: 0.4 for energy, 0.35 for bandwidth.
        """
        metadata = tx.get("metadata", {})
        inputs = tx.get("inputs", [])
        outputs = tx.get("outputs", [])

        delegator = (
            inputs[0].get("address", "") if inputs else ""
        )
        receiver = (
            outputs[0].get("address", "") if outputs else ""
        )

        if not delegator or not receiver or delegator == receiver:
            return []

        resource = metadata.get("resource", "BANDWIDTH")
        balance = metadata.get("delegated_balance", 0)

        if resource == "ENERGY":
            confidence = 0.4
        else:
            confidence = 0.35

        pair = tuple(sorted((delegator, receiver)))

        return [
            MergeProposal(
                address_a=pair[0],
                address_b=pair[1],
                confidence=round(confidence, 4),
                heuristic=self.name,
                tx_id=tx.get("txid", ""),
                chain=self.chain,
                reasoning=(
                    f"Resource undelegation: {delegator[:10]}.. reclaimed "
                    f"{balance} SUN of {resource} from "
                    f"{receiver[:10]}.. -- possible same entity."
                ),
                metadata={
                    "pattern": "energy_undelegation",
                    "resource": resource,
                    "delegated_balance": balance,
                    "delegator": delegator,
                    "receiver": receiver,
                },
            )
        ]

    # ------------------------------------------------------------------ #
    # Resource-usage fingerprinting
    # ------------------------------------------------------------------ #

    def _fingerprint_resource_usage(
        self, txs: list
    ) -> List[MergeProposal]:
        """Compare energy and bandwidth usage profiles across addresses.

        Builds a resource-usage profile for each address (average energy
        per tx, average bandwidth per tx, energy/bandwidth ratio, staking
        behaviour) and proposes merges for behaviourally similar pairs.

        Confidence: 0.3 - 0.5 (capped by BEHAVIORAL_CONFIDENCE_CAP).
        """
        # Build per-address resource profiles
        profiles: Dict[str, dict] = self._build_resource_profiles(txs)

        if len(profiles) < 2:
            return []

        proposals: List[MergeProposal] = []
        addresses = sorted(profiles.keys())
        seen_pairs: Set[Tuple[str, str]] = set()

        for i in range(len(addresses)):
            for j in range(i + 1, len(addresses)):
                addr_a = addresses[i]
                addr_b = addresses[j]
                pair = (addr_a, addr_b)
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)

                similarity = self._compare_resource_profiles(
                    profiles[addr_a], profiles[addr_b]
                )

                if similarity < self.SIMILARITY_THRESHOLD:
                    continue

                confidence = round(
                    min(
                        0.3 + 0.2 * similarity,
                        self.BEHAVIORAL_CONFIDENCE_CAP,
                    ),
                    4,
                )

                proposals.append(
                    MergeProposal(
                        address_a=addr_a,
                        address_b=addr_b,
                        confidence=confidence,
                        heuristic=self.name,
                        tx_id="",
                        chain=self.chain,
                        reasoning=(
                            f"Resource-usage fingerprint similarity "
                            f"{similarity:.2f} between {addr_a[:10]}.. "
                            f"and {addr_b[:10]}.. (energy/bandwidth "
                            f"consumption patterns match)."
                        ),
                        metadata={
                            "pattern": "resource_fingerprint",
                            "similarity": round(similarity, 4),
                            "profile_a": self._summarise_profile(
                                profiles[addr_a]
                            ),
                            "profile_b": self._summarise_profile(
                                profiles[addr_b]
                            ),
                        },
                    )
                )

        return proposals

    def _build_resource_profiles(
        self, txs: list
    ) -> Dict[str, dict]:
        """Build energy/bandwidth usage profiles per address."""
        # address -> list of (energy, bandwidth, timestamp)
        address_data: Dict[str, List[Tuple[int, int, int]]] = defaultdict(
            list
        )

        for tx in txs:
            # Determine the originating address
            inputs = tx.get("inputs", [])
            if not inputs:
                continue
            address = inputs[0].get("address", "")
            if not address:
                continue

            energy = tx.get("energy_usage", 0)
            bandwidth = tx.get("bandwidth_usage", 0)
            timestamp = tx.get("block_time", 0)

            address_data[address].append((energy, bandwidth, timestamp))

        # Build profiles from raw data
        profiles: Dict[str, dict] = {}

        for address, records in address_data.items():
            if len(records) < 3:
                # Need minimum sample size for meaningful fingerprinting
                continue

            energies = [r[0] for r in records]
            bandwidths = [r[1] for r in records]
            timestamps = sorted([r[2] for r in records if r[2] > 0])

            avg_energy = statistics.mean(energies)
            avg_bandwidth = statistics.mean(bandwidths)
            std_energy = (
                statistics.stdev(energies)
                if len(energies) > 1
                else 0.0
            )
            std_bandwidth = (
                statistics.stdev(bandwidths)
                if len(bandwidths) > 1
                else 0.0
            )

            # Energy-to-bandwidth ratio (characteristic of usage pattern)
            total_energy = sum(energies)
            total_bandwidth = sum(bandwidths)
            if total_bandwidth > 0:
                energy_bw_ratio = total_energy / total_bandwidth
            else:
                energy_bw_ratio = 0.0

            # Transaction frequency (avg time between txs)
            deltas = [
                timestamps[k + 1] - timestamps[k]
                for k in range(len(timestamps) - 1)
                if timestamps[k + 1] > timestamps[k]
            ]
            avg_delta = statistics.mean(deltas) if deltas else 0.0

            # Fraction of transactions that use energy (= contract calls)
            contract_tx_ratio = (
                sum(1 for e in energies if e > 0) / len(energies)
            )

            profiles[address] = {
                "avg_energy": avg_energy,
                "std_energy": std_energy,
                "avg_bandwidth": avg_bandwidth,
                "std_bandwidth": std_bandwidth,
                "energy_bw_ratio": energy_bw_ratio,
                "avg_tx_interval": avg_delta,
                "contract_tx_ratio": contract_tx_ratio,
                "tx_count": len(records),
            }

        return profiles

    def _compare_resource_profiles(
        self, profile_a: dict, profile_b: dict
    ) -> float:
        """Compute composite similarity between two resource profiles.

        Returns a score in [0.0, 1.0].
        """
        # Weight distribution for sub-metrics
        w_energy = 0.25
        w_bandwidth = 0.20
        w_ratio = 0.25
        w_frequency = 0.15
        w_contract = 0.15

        energy_sim = self._ratio_similarity(
            profile_a.get("avg_energy", 0),
            profile_b.get("avg_energy", 0),
        )
        bandwidth_sim = self._ratio_similarity(
            profile_a.get("avg_bandwidth", 0),
            profile_b.get("avg_bandwidth", 0),
        )
        ratio_sim = self._ratio_similarity(
            profile_a.get("energy_bw_ratio", 0),
            profile_b.get("energy_bw_ratio", 0),
        )
        freq_sim = self._ratio_similarity(
            profile_a.get("avg_tx_interval", 0),
            profile_b.get("avg_tx_interval", 0),
        )
        contract_sim = 1.0 - abs(
            profile_a.get("contract_tx_ratio", 0)
            - profile_b.get("contract_tx_ratio", 0)
        )

        score = (
            w_energy * energy_sim
            + w_bandwidth * bandwidth_sim
            + w_ratio * ratio_sim
            + w_frequency * freq_sim
            + w_contract * contract_sim
        )

        return min(max(score, 0.0), 1.0)

    @staticmethod
    def _ratio_similarity(a: float, b: float) -> float:
        """Return a similarity score in [0.0, 1.0] based on the ratio
        of two non-negative values.  Returns 1.0 if both are zero."""
        if a == 0.0 and b == 0.0:
            return 1.0
        if a == 0.0 or b == 0.0:
            return 0.0
        return min(a, b) / max(a, b)

    @staticmethod
    def _summarise_profile(profile: dict) -> dict:
        """Return a compact summary of a resource profile for metadata."""
        return {
            "avg_energy": round(profile.get("avg_energy", 0), 2),
            "avg_bandwidth": round(profile.get("avg_bandwidth", 0), 2),
            "energy_bw_ratio": round(
                profile.get("energy_bw_ratio", 0), 4
            ),
            "contract_tx_ratio": round(
                profile.get("contract_tx_ratio", 0), 4
            ),
            "tx_count": profile.get("tx_count", 0),
        }
