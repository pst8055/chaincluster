"""Heuristic that clusters principals by NNS neuron staking patterns.

The Internet Computer uses the **Network Nervous System (NNS)** for
on-chain governance.  Users stake ICP tokens in *neurons* to participate
in proposal voting and earn maturity rewards.

Key properties of neurons:

* **Dissolve delay** -- a configurable timer (seconds) that must elapse
  before a neuron can be dissolved and its ICP withdrawn.  Longer
  dissolve delays earn higher voting rewards.  Common values: 15768000
  (6 months), 31536000 (1 year), 252288000 (8 years / max).
* **Neuron ID** -- a unique uint64 identifier for each neuron.
* **Hotkeys** -- additional principals authorised to vote or manage the
  neuron without being the full controller.  This is a *strong* link:
  if principal A controls a neuron and principal B is a hotkey, they are
  very likely the same entity.
* **Followees** -- neurons can follow other neurons on specific proposal
  topics, automatically voting the same way.  Shared followee
  configurations across neurons controlled by different principals are
  a moderate signal of common ownership.

Forensic signals:

1. **Hotkey sharing** -- If two principals manage the same neuron (one
   as controller, one as hotkey), they are very likely the same entity.
   Confidence: 0.75 - 0.80.

2. **Identical dissolve delays** -- Neurons controlled by different
   principals with the exact same non-standard dissolve delay are
   suspicious.  Standard delays (6mo, 1yr, 8yr) are weaker signals.
   Confidence: 0.45 - 0.60.

3. **Synchronized staking** -- Multiple principals staking similar
   amounts within a short time window.  Confidence: 0.50 - 0.65.

4. **Matching followee patterns** -- Two neurons following the same set
   of followees on the same topics.  Confidence: 0.40 - 0.55.

5. **Neuron management operations** -- Correlated START_DISSOLVING /
   STOP_DISSOLVING / DISBURSE operations across neurons controlled by
   different principals.  Confidence: 0.50 - 0.65.

Confidence range: 0.50 - 0.80
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, FrozenSet, List, Optional, Set, Tuple

from chaincluster.heuristics.base import BaseHeuristic, MergeProposal

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# NNS Governance canister principal
NNS_GOVERNANCE_CANISTER = "rkp4c-7iaaa-aaaaa-aaaca-cai"

# Standard dissolve delays (seconds) -- these are so common that matching
# on them alone is a weak signal.
STANDARD_DISSOLVE_DELAYS: Set[int] = {
    15768000,    # ~6 months
    31536000,    # 1 year
    63072000,    # 2 years
    126144000,   # 4 years
    252288000,   # 8 years (maximum)
}

# Staking-related operation types
STAKING_OPERATIONS: Set[str] = {
    "STAKE",
    "START_DISSOLVING",
    "STOP_DISSOLVING",
    "DISBURSE",
    "SET_DISSOLVE_TIMESTAMP",
    "CHANGE_AUTO_STAKE_MATURITY",
    "MERGE_MATURITY",
    "SPAWN",
}

# Hotkey-related operation types
HOTKEY_OPERATIONS: Set[str] = {
    "ADD_HOTKEY",
    "REMOVE_HOTKEY",
}

# Voting operation types
VOTING_OPERATIONS: Set[str] = {
    "REGISTER_VOTE",
}

# 1 ICP = 10^8 e8s
E8S_PER_ICP = 100_000_000


class NeuronStakingHeuristic(BaseHeuristic):
    """Clusters ICP principals based on NNS neuron staking and
    governance patterns.

    This heuristic analyses neuron management transactions to identify
    common ownership signals:

    - Shared hotkeys (very strong link)
    - Identical non-standard dissolve delays
    - Synchronized staking operations
    - Matching followee/voting patterns
    - Correlated neuron lifecycle events
    """

    # Time window for synchronized staking detection
    SYNC_STAKING_WINDOW_SECONDS = 3600  # 1 hour

    # Dissolve delay tolerance (seconds) for "identical" matching.
    # Allows for minor variations due to rounding or timing.
    DISSOLVE_DELAY_TOLERANCE = 86400  # 1 day

    # Amount similarity tolerance for synchronized staking
    AMOUNT_TOLERANCE = 0.05  # 5%

    # ------------------------------------------------------------------ #
    # BaseHeuristic interface
    # ------------------------------------------------------------------ #

    @property
    def name(self) -> str:
        return "icp_neuron_staking"

    @property
    def chain(self) -> str:
        return "icp"

    @property
    def description(self) -> str:
        return (
            "Clusters ICP principals based on NNS neuron staking "
            "patterns, hotkey sharing, dissolve delay matching, and "
            "correlated governance operations."
        )

    # ------------------------------------------------------------------ #
    # Single-transaction analysis
    # ------------------------------------------------------------------ #

    def analyze_transaction(self, tx: dict) -> List[MergeProposal]:
        """Analyse a single transaction for hotkey management signals.

        ADD_HOTKEY and REMOVE_HOTKEY operations directly link the
        neuron controller to the hotkey principal.

        Other staking signals require batch context (multiple
        transactions from different principals) and are handled in
        :meth:`analyze_transactions`.
        """
        op_type = tx.get("operation_type", "")

        if op_type == "ADD_HOTKEY":
            return self._analyze_hotkey_addition(tx)

        if op_type == "REMOVE_HOTKEY":
            return self._analyze_hotkey_removal(tx)

        return []

    # ------------------------------------------------------------------ #
    # Batch analysis
    # ------------------------------------------------------------------ #

    def analyze_transactions(self, txs: list) -> List[MergeProposal]:
        """Full batch analysis across many transactions.

        Combines per-transaction hotkey detection with:
        - Dissolve delay matching
        - Synchronized staking detection
        - Correlated neuron lifecycle events
        - Voting pattern analysis
        """
        proposals: List[MergeProposal] = []

        # Phase 1: Per-transaction hotkey signals
        for tx in txs:
            proposals.extend(self.analyze_transaction(tx))

        # Phase 2: Cross-principal staking pattern analysis
        staking_txs = [
            tx for tx in txs
            if tx.get("operation_type", "") in STAKING_OPERATIONS
        ]

        proposals.extend(self._detect_dissolve_delay_matches(staking_txs))
        proposals.extend(self._detect_synchronized_staking(staking_txs))
        proposals.extend(self._detect_correlated_lifecycle(staking_txs))

        # Phase 3: Voting pattern analysis
        voting_txs = [
            tx for tx in txs
            if tx.get("operation_type", "") in VOTING_OPERATIONS
        ]
        proposals.extend(self._detect_voting_alignment(voting_txs))

        return proposals

    # ------------------------------------------------------------------ #
    # Hotkey analysis
    # ------------------------------------------------------------------ #

    def _analyze_hotkey_addition(self, tx: dict) -> List[MergeProposal]:
        """Produce a merge proposal when a hotkey is added to a neuron.

        When principal A adds principal B as a hotkey to their neuron,
        it is a very strong signal of shared control.  Legitimate
        delegation to third-party voting services exists but is
        relatively rare compared to self-management.

        Confidence: 0.75 (strong signal).
        """
        controller = self._get_controller(tx)
        hotkey = self._extract_hotkey_principal(tx)
        neuron_id = self._get_neuron_id(tx)

        if not controller or not hotkey or controller == hotkey:
            return []

        pair = tuple(sorted((controller, hotkey)))

        return [
            MergeProposal(
                address_a=pair[0],
                address_b=pair[1],
                confidence=0.75,
                heuristic=self.name,
                tx_id=tx.get("txid", ""),
                chain=self.chain,
                reasoning=(
                    f"Hotkey added: {controller[:16]}.. added "
                    f"{hotkey[:16]}.. as hotkey to neuron "
                    f"{neuron_id} -- very likely same entity."
                ),
                metadata={
                    "pattern": "hotkey_addition",
                    "controller": controller,
                    "hotkey": hotkey,
                    "neuron_id": neuron_id,
                },
            )
        ]

    def _analyze_hotkey_removal(self, tx: dict) -> List[MergeProposal]:
        """Produce a merge proposal when a hotkey is removed.

        Slightly lower confidence than addition because removal could
        indicate a revocation of third-party access, but still a
        notable signal.

        Confidence: 0.65.
        """
        controller = self._get_controller(tx)
        hotkey = self._extract_hotkey_principal(tx)
        neuron_id = self._get_neuron_id(tx)

        if not controller or not hotkey or controller == hotkey:
            return []

        pair = tuple(sorted((controller, hotkey)))

        return [
            MergeProposal(
                address_a=pair[0],
                address_b=pair[1],
                confidence=0.65,
                heuristic=self.name,
                tx_id=tx.get("txid", ""),
                chain=self.chain,
                reasoning=(
                    f"Hotkey removed: {controller[:16]}.. removed "
                    f"{hotkey[:16]}.. from neuron {neuron_id} -- "
                    f"indicates prior shared control."
                ),
                metadata={
                    "pattern": "hotkey_removal",
                    "controller": controller,
                    "hotkey": hotkey,
                    "neuron_id": neuron_id,
                },
            )
        ]

    # ------------------------------------------------------------------ #
    # Dissolve delay matching
    # ------------------------------------------------------------------ #

    def _detect_dissolve_delay_matches(
        self, staking_txs: list
    ) -> List[MergeProposal]:
        """Detect principals with neurons having matching dissolve delays.

        Non-standard dissolve delays (i.e., not 6mo/1yr/2yr/4yr/8yr)
        are unusual and provide a stronger signal.

        Confidence: 0.45 for standard delays, 0.60 for non-standard.
        """
        # principal -> set of dissolve delays observed
        principal_delays: Dict[str, Set[int]] = defaultdict(set)

        for tx in staking_txs:
            op_type = tx.get("operation_type", "")
            if op_type not in ("SET_DISSOLVE_TIMESTAMP", "STAKE"):
                continue

            principal = self._get_controller(tx)
            delay = self._extract_dissolve_delay(tx)

            if not principal or delay is None or delay <= 0:
                continue

            principal_delays[principal].add(delay)

        proposals: List[MergeProposal] = []
        principals = sorted(principal_delays.keys())
        seen_pairs: Set[Tuple[str, str]] = set()

        for i in range(len(principals)):
            for j in range(i + 1, len(principals)):
                addr_a = principals[i]
                addr_b = principals[j]
                pair = (addr_a, addr_b)
                if pair in seen_pairs:
                    continue

                # Find matching delays (within tolerance)
                matching_delays = self._find_matching_delays(
                    principal_delays[addr_a],
                    principal_delays[addr_b],
                )

                if not matching_delays:
                    continue

                seen_pairs.add(pair)

                # Determine if any match is non-standard
                has_nonstandard = any(
                    not self._is_standard_delay(d)
                    for d in matching_delays
                )

                if has_nonstandard:
                    confidence = 0.60
                else:
                    confidence = 0.45

                proposals.append(
                    MergeProposal(
                        address_a=addr_a,
                        address_b=addr_b,
                        confidence=confidence,
                        heuristic=self.name,
                        tx_id="",
                        chain=self.chain,
                        reasoning=(
                            f"Matching dissolve delays: both "
                            f"{addr_a[:16]}.. and {addr_b[:16]}.. "
                            f"have neurons with delays "
                            f"{sorted(matching_delays)}"
                            + (
                                " (non-standard)"
                                if has_nonstandard
                                else " (standard)"
                            )
                            + "."
                        ),
                        metadata={
                            "pattern": "dissolve_delay_match",
                            "matching_delays": sorted(matching_delays),
                            "has_nonstandard": has_nonstandard,
                        },
                    )
                )

        return proposals

    # ------------------------------------------------------------------ #
    # Synchronized staking detection
    # ------------------------------------------------------------------ #

    def _detect_synchronized_staking(
        self, staking_txs: list
    ) -> List[MergeProposal]:
        """Detect principals that stake similar amounts within a short
        time window.

        If two different principals stake comparable ICP amounts to
        neurons within the defined time window, it suggests coordinated
        action by the same entity.

        Confidence: 0.50 base, up to 0.65 with amount matching.
        """
        # Filter to STAKE operations only
        stake_ops = [
            tx for tx in staking_txs
            if tx.get("operation_type", "") == "STAKE"
        ]

        if len(stake_ops) < 2:
            return []

        # Sort by timestamp
        stake_ops.sort(key=lambda tx: self._get_timestamp(tx))

        proposals: List[MergeProposal] = []
        seen_pairs: Set[Tuple[str, str]] = set()

        for i in range(len(stake_ops)):
            principal_a = self._get_controller(stake_ops[i])
            ts_a = self._get_timestamp(stake_ops[i])
            amount_a = self._get_stake_amount(stake_ops[i])
            hash_a = stake_ops[i].get("txid", "")

            if not principal_a:
                continue

            for j in range(i + 1, len(stake_ops)):
                principal_b = self._get_controller(stake_ops[j])
                ts_b = self._get_timestamp(stake_ops[j])

                if not principal_b or principal_a == principal_b:
                    continue

                time_diff = abs(ts_b - ts_a)
                # Normalise to seconds
                time_diff_sec = self._normalize_timestamp_diff(time_diff)

                if time_diff_sec > self.SYNC_STAKING_WINDOW_SECONDS:
                    break  # Sorted, remaining will exceed

                pair = tuple(sorted((principal_a, principal_b)))
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)

                amount_b = self._get_stake_amount(stake_ops[j])
                amounts_match = self._amounts_similar(amount_a, amount_b)

                # Base confidence with optional amount match boost
                confidence = 0.50
                if amounts_match:
                    confidence += 0.10

                # Proximity boost
                if time_diff_sec < 300:  # 5 minutes
                    confidence += 0.05

                confidence = round(min(confidence, 0.65), 4)

                proposals.append(
                    MergeProposal(
                        address_a=pair[0],
                        address_b=pair[1],
                        confidence=confidence,
                        heuristic=self.name,
                        tx_id=hash_a,
                        chain=self.chain,
                        reasoning=(
                            f"Synchronized staking: {principal_a[:16]}.. "
                            f"and {principal_b[:16]}.. both staked "
                            f"within {time_diff_sec:.0f}s"
                            + (
                                f" with similar amounts "
                                f"({amount_a} vs {amount_b} e8s)"
                                if amounts_match
                                else ""
                            )
                            + "."
                        ),
                        metadata={
                            "pattern": "synchronized_staking",
                            "time_delta_seconds": round(time_diff_sec, 2),
                            "amount_a_e8s": amount_a,
                            "amount_b_e8s": amount_b,
                            "amounts_match": amounts_match,
                        },
                    )
                )

        return proposals

    # ------------------------------------------------------------------ #
    # Correlated neuron lifecycle events
    # ------------------------------------------------------------------ #

    def _detect_correlated_lifecycle(
        self, staking_txs: list
    ) -> List[MergeProposal]:
        """Detect principals performing correlated neuron lifecycle
        operations (START_DISSOLVING, STOP_DISSOLVING, DISBURSE).

        If principal A starts dissolving and principal B starts
        dissolving within a short window, they may be the same entity
        managing multiple neurons.

        Confidence: 0.50 - 0.60.
        """
        lifecycle_ops = {
            "START_DISSOLVING", "STOP_DISSOLVING", "DISBURSE",
        }

        # Group by operation type
        ops_by_type: Dict[str, List[dict]] = defaultdict(list)
        for tx in staking_txs:
            op_type = tx.get("operation_type", "")
            if op_type in lifecycle_ops:
                ops_by_type[op_type].append(tx)

        proposals: List[MergeProposal] = []
        seen_pairs: Set[Tuple[str, str]] = set()

        for op_type, ops in ops_by_type.items():
            ops.sort(key=lambda tx: self._get_timestamp(tx))

            for i in range(len(ops)):
                principal_a = self._get_controller(ops[i])
                ts_a = self._get_timestamp(ops[i])
                hash_a = ops[i].get("txid", "")

                if not principal_a:
                    continue

                for j in range(i + 1, len(ops)):
                    principal_b = self._get_controller(ops[j])
                    ts_b = self._get_timestamp(ops[j])

                    if not principal_b or principal_a == principal_b:
                        continue

                    time_diff_sec = self._normalize_timestamp_diff(
                        abs(ts_b - ts_a)
                    )

                    if time_diff_sec > self.SYNC_STAKING_WINDOW_SECONDS:
                        break

                    pair = tuple(sorted((principal_a, principal_b)))
                    if pair in seen_pairs:
                        continue
                    seen_pairs.add(pair)

                    # DISBURSE is a stronger signal (final withdrawal)
                    if op_type == "DISBURSE":
                        confidence = 0.60
                    else:
                        confidence = 0.50

                    # Proximity boost for very close operations
                    if time_diff_sec < 60:
                        confidence += 0.05

                    confidence = round(min(confidence, 0.65), 4)

                    proposals.append(
                        MergeProposal(
                            address_a=pair[0],
                            address_b=pair[1],
                            confidence=confidence,
                            heuristic=self.name,
                            tx_id=hash_a,
                            chain=self.chain,
                            reasoning=(
                                f"Correlated lifecycle: both "
                                f"{principal_a[:16]}.. and "
                                f"{principal_b[:16]}.. performed "
                                f"{op_type} within "
                                f"{time_diff_sec:.0f}s."
                            ),
                            metadata={
                                "pattern": "correlated_lifecycle",
                                "operation": op_type,
                                "time_delta_seconds": round(
                                    time_diff_sec, 2
                                ),
                            },
                        )
                    )

        return proposals

    # ------------------------------------------------------------------ #
    # Voting alignment analysis
    # ------------------------------------------------------------------ #

    def _detect_voting_alignment(
        self, voting_txs: list
    ) -> List[MergeProposal]:
        """Detect principals whose neurons vote identically on the same
        proposals.

        If two neurons controlled by different principals consistently
        vote the same way on the same proposals (and these votes are not
        simply following the default followee), it is a moderate signal
        of common ownership.

        Confidence: 0.40 base, up to 0.55 with high alignment.
        """
        if len(voting_txs) < 2:
            return []

        # principal -> {proposal_id: vote}
        principal_votes: Dict[str, Dict[str, str]] = defaultdict(dict)

        for tx in voting_txs:
            principal = self._get_controller(tx)
            proposal_id = self._extract_proposal_id(tx)
            vote = self._extract_vote(tx)

            if not principal or not proposal_id:
                continue

            principal_votes[principal][proposal_id] = vote

        proposals: List[MergeProposal] = []
        principals = sorted(principal_votes.keys())
        seen_pairs: Set[Tuple[str, str]] = set()

        for i in range(len(principals)):
            for j in range(i + 1, len(principals)):
                addr_a = principals[i]
                addr_b = principals[j]
                pair = (addr_a, addr_b)
                if pair in seen_pairs:
                    continue

                votes_a = principal_votes[addr_a]
                votes_b = principal_votes[addr_b]

                # Find proposals both voted on
                shared_proposals = set(votes_a.keys()) & set(
                    votes_b.keys()
                )
                if len(shared_proposals) < 3:
                    continue

                # Calculate alignment
                aligned = sum(
                    1
                    for p in shared_proposals
                    if votes_a[p] == votes_b[p]
                )
                alignment = aligned / len(shared_proposals)

                if alignment < 0.8:
                    continue

                seen_pairs.add(pair)

                # Higher alignment = higher confidence
                confidence = round(
                    min(0.40 + 0.15 * alignment, 0.55), 4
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
                            f"Voting alignment: {addr_a[:16]}.. and "
                            f"{addr_b[:16]}.. voted identically on "
                            f"{aligned}/{len(shared_proposals)} shared "
                            f"proposals ({alignment:.0%} alignment)."
                        ),
                        metadata={
                            "pattern": "voting_alignment",
                            "shared_proposals": len(shared_proposals),
                            "aligned_votes": aligned,
                            "alignment_ratio": round(alignment, 4),
                        },
                    )
                )

        return proposals

    # ------------------------------------------------------------------ #
    # Utility helpers
    # ------------------------------------------------------------------ #

    @staticmethod
    def _get_controller(tx: dict) -> str:
        """Extract the neuron controller (staker) principal from a tx.

        The controller is the first input address (the one authorising
        the neuron management operation).
        """
        inputs = tx.get("inputs", [])
        if inputs:
            return inputs[0].get("address", "")
        return ""

    @staticmethod
    def _get_neuron_id(tx: dict) -> Optional[str]:
        """Extract the neuron ID from transaction metadata."""
        neuron_id = tx.get("neuron_id")
        if neuron_id is not None:
            return str(neuron_id)

        metadata = tx.get("metadata", {})
        neuron_id = metadata.get("neuron_index")
        if neuron_id is None:
            neuron_id = metadata.get("neuron_id")

        # Check operation-level metadata
        if neuron_id is None:
            for op in tx.get("operations", []):
                nid = op.get("metadata", {}).get("neuron_index")
                if nid is not None:
                    return str(nid)

        return str(neuron_id) if neuron_id is not None else None

    @staticmethod
    def _extract_hotkey_principal(tx: dict) -> str:
        """Extract the hotkey principal from an ADD_HOTKEY or REMOVE_HOTKEY
        transaction.

        The hotkey principal is typically in the transaction metadata
        or in the operations' metadata.
        """
        metadata = tx.get("metadata", {})

        # Direct metadata field
        hotkey = metadata.get("hotkey")
        if hotkey:
            return hotkey

        # Check operations for hotkey info
        for op in tx.get("operations", []):
            op_meta = op.get("metadata", {})
            hotkey = op_meta.get("hotkey")
            if hotkey:
                return hotkey

        # Fallback: the second address in outputs may be the hotkey
        outputs = tx.get("outputs", [])
        if len(outputs) >= 2:
            return outputs[1].get("address", "")

        # If there is one output and it differs from the controller
        inputs = tx.get("inputs", [])
        controller = inputs[0].get("address", "") if inputs else ""
        if outputs:
            candidate = outputs[0].get("address", "")
            if candidate and candidate != controller:
                return candidate

        return ""

    @staticmethod
    def _extract_dissolve_delay(tx: dict) -> Optional[int]:
        """Extract the dissolve delay (seconds) from a staking tx."""
        metadata = tx.get("metadata", {})

        delay = metadata.get("dissolve_delay_seconds")
        if delay is not None:
            return int(delay)

        delay = metadata.get("dissolve_timestamp_seconds")
        if delay is not None:
            return int(delay)

        # Check operation-level metadata
        for op in tx.get("operations", []):
            op_meta = op.get("metadata", {})
            delay = op_meta.get("dissolve_delay_seconds")
            if delay is not None:
                return int(delay)
            delay = op_meta.get("dissolve_timestamp_seconds")
            if delay is not None:
                return int(delay)

        return None

    @staticmethod
    def _extract_proposal_id(tx: dict) -> Optional[str]:
        """Extract the proposal ID from a REGISTER_VOTE transaction."""
        metadata = tx.get("metadata", {})

        proposal_id = metadata.get("proposal_id")
        if proposal_id is not None:
            return str(proposal_id)

        # Check operations
        for op in tx.get("operations", []):
            op_meta = op.get("metadata", {})
            pid = op_meta.get("proposal_id")
            if pid is not None:
                return str(pid)

        return None

    @staticmethod
    def _extract_vote(tx: dict) -> str:
        """Extract the vote value (YES/NO/ABSTAIN) from a REGISTER_VOTE tx."""
        metadata = tx.get("metadata", {})

        vote = metadata.get("vote")
        if vote is not None:
            return str(vote)

        for op in tx.get("operations", []):
            op_meta = op.get("metadata", {})
            v = op_meta.get("vote")
            if v is not None:
                return str(v)

        return "UNKNOWN"

    @staticmethod
    def _get_timestamp(tx: dict) -> int:
        """Extract the timestamp from a transaction."""
        ts = tx.get("block_time", 0)
        if not ts:
            ts = tx.get("block_timestamp", 0)
        if not ts:
            ts = tx.get("metadata", {}).get("timestamp", 0)
        return int(ts)

    @staticmethod
    def _get_stake_amount(tx: dict) -> int:
        """Extract the staked amount (e8s) from a STAKE transaction."""
        inputs = tx.get("inputs", [])
        if inputs:
            return int(inputs[0].get("value", 0))
        return 0

    def _find_matching_delays(
        self, delays_a: Set[int], delays_b: Set[int]
    ) -> Set[int]:
        """Find dissolve delays that match within tolerance.

        Returns the set of delays from *delays_a* that have a matching
        counterpart in *delays_b*.
        """
        matching: Set[int] = set()
        for da in delays_a:
            for db in delays_b:
                if abs(da - db) <= self.DISSOLVE_DELAY_TOLERANCE:
                    matching.add(da)
                    break
        return matching

    @staticmethod
    def _is_standard_delay(delay: int) -> bool:
        """Return True if the delay is one of the common standard values."""
        for standard in STANDARD_DISSOLVE_DELAYS:
            # Allow 1-day tolerance for rounding
            if abs(delay - standard) <= 86400:
                return True
        return False

    @staticmethod
    def _normalize_timestamp_diff(diff: int) -> float:
        """Normalise a timestamp difference to seconds.

        ICP timestamps may be in nanoseconds, milliseconds, or seconds.
        """
        if diff > 1_000_000_000_000:
            # Nanoseconds
            return diff / 1_000_000_000
        elif diff > 1_000_000_000:
            # Milliseconds
            return diff / 1_000
        return float(diff)

    @staticmethod
    def _amounts_similar(
        amount_a: int, amount_b: int, tolerance: float = 0.05
    ) -> bool:
        """Return True if two amounts are within *tolerance* of each other."""
        if amount_a == 0 and amount_b == 0:
            return True
        if amount_a == 0 or amount_b == 0:
            return False
        ratio = min(amount_a, amount_b) / max(amount_a, amount_b)
        return ratio >= (1.0 - tolerance)
