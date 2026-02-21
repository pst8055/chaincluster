"""Heuristic that clusters principals by shared canister interaction patterns.

On the Internet Computer, canisters (smart contracts) are the primary
building blocks of applications.  Each canister has a unique principal
ID (ending in ``-cai``).  Users interact with canisters by calling
their methods.

This heuristic adapts the contract-interaction clustering approach for
ICP's unique architecture:

* **NNS governance canister** -- manages neuron staking, proposals, and
  voting.  Many users interact with it, so co-usage is a weak signal
  unless the timing and method align closely.
* **ICP Swap / Sonic DEX** -- DeFi canisters for token swaps.  Co-usage
  within tight time windows is moderately suspicious.
* **ckBTC / ckETH minters** -- chain-key token canisters.  Interaction
  patterns with minting/burning are distinctive.
* **Custom / rare canisters** -- interaction with obscure or low-usage
  canisters provides a **stronger** clustering signal because the
  coincidence of two principals using the same niche canister is less
  likely to be random.

Confidence range: 0.35 - 0.60

Method-level tracking
---------------------
Where transaction metadata includes the called method name (extracted
from the Rosetta ``metadata`` field or inferred from the operation
type), the heuristic tracks (canister, method) pairs rather than
canister alone, improving specificity.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple

from chaincluster.heuristics.base import BaseHeuristic, MergeProposal

# ---------------------------------------------------------------------------
# Well-known canisters on the Internet Computer mainnet
# ---------------------------------------------------------------------------

KNOWN_CANISTERS: Dict[str, str] = {
    # NNS core canisters
    "ryjl3-tyaaa-aaaaa-aaaba-cai": "ICP Ledger",
    "rkp4c-7iaaa-aaaaa-aaaca-cai": "NNS Governance",
    "rrkah-fqaaa-aaaaa-aaaaq-cai": "NNS Root",
    "r7inp-6aaaa-aaaaa-aaabq-cai": "NNS Registry",
    "rwlgt-iiaaa-aaaaa-aaaaa-cai": "NNS Management",
    "qoctq-giaaa-aaaaa-aaaea-cai": "NNS Cycles Minting",
    "renrk-eyaaa-aaaaa-aaada-cai": "NNS Lifeline",
    # chain-key tokens
    "mxzaz-hqaaa-aaaar-qaada-cai": "ckBTC Minter",
    "nbsys-saaaa-aaaar-qaaga-cai": "ckBTC Ledger",
    "ss2fx-dyaaa-aaaar-qacoq-cai": "ckETH Minter",
    "sv3dd-oaaaa-aaaar-qacoa-cai": "ckETH Ledger",
    # DEX / DeFi
    "3xwpq-ziaaa-aaaah-qcn4a-cai": "ICPSwap Router",
    "2ipq2-uqaaa-aaaar-qailq-cai": "Sonic DEX",
    "utozz-siaaa-aaaam-qaaxq-cai": "ICDex",
    # SNS (Service Nervous System) -- decentralised governance framework
    "qaa6y-5yaaa-aaaaa-aaafa-cai": "SNS Wasm",
    "zfcdd-tqaaa-aaaaq-aaaga-cai": "SNS Root (OpenChat)",
    # Internet Identity
    "rdmx6-jaaaa-aaaaa-aaadq-cai": "Internet Identity",
}

# Canisters with very high traffic -- co-usage is weaker signal
HIGH_TRAFFIC_CANISTERS: Set[str] = {
    "ryjl3-tyaaa-aaaaa-aaaba-cai",   # ICP Ledger
    "rdmx6-jaaaa-aaaaa-aaadq-cai",   # Internet Identity
    "rkp4c-7iaaa-aaaaa-aaaca-cai",   # NNS Governance
}

# DeFi canisters -- co-usage is moderately interesting
DEFI_CANISTERS: Set[str] = {
    "3xwpq-ziaaa-aaaah-qcn4a-cai",   # ICPSwap
    "2ipq2-uqaaa-aaaar-qailq-cai",   # Sonic
    "utozz-siaaa-aaaam-qaaxq-cai",   # ICDex
    "mxzaz-hqaaa-aaaar-qaada-cai",   # ckBTC Minter
    "ss2fx-dyaaa-aaaar-qacoq-cai",   # ckETH Minter
}

# Common canister method names (mapped from operation types)
OPERATION_TO_METHOD: Dict[str, str] = {
    "TRANSACTION": "icrc1_transfer",
    "APPROVE": "icrc2_approve",
    "BURN": "burn",
    "MINT": "mint",
    "STAKE": "manage_neuron (stake)",
    "DISBURSE": "manage_neuron (disburse)",
    "START_DISSOLVING": "manage_neuron (start_dissolving)",
    "STOP_DISSOLVING": "manage_neuron (stop_dissolving)",
    "REGISTER_VOTE": "manage_neuron (register_vote)",
    "ADD_HOTKEY": "manage_neuron (add_hotkey)",
    "REMOVE_HOTKEY": "manage_neuron (remove_hotkey)",
    "SET_DISSOLVE_TIMESTAMP": "manage_neuron (set_dissolve_timestamp)",
    "SPAWN": "manage_neuron (spawn)",
}


class CanisterInteractionHeuristic(BaseHeuristic):
    """Groups principals that interact with the same ICP canisters in
    similar patterns.

    When multiple principals call the same canister (optionally the same
    method) within a short time window, it is a weak-to-moderate signal
    they share a common owner or operator.

    Rare canister interactions provide substantially higher confidence
    than interactions with popular canisters like the ICP Ledger or
    Internet Identity.

    Additional confidence boosts:
    - DeFi canister interactions (ICPSwap, Sonic, etc.)
    - Multiple shared canisters across two principals
    - Matching method-level patterns
    """

    # Default time window for co-usage detection (seconds)
    TIME_WINDOW_SECONDS = 3600  # 1 hour

    # Confidence adjustments
    BASE_CONFIDENCE = 0.35
    RARE_CANISTER_BOOST = 0.10
    DEFI_CANISTER_BOOST = 0.05
    METHOD_MATCH_BOOST = 0.03
    HIGH_TRAFFIC_PENALTY = -0.05
    MAX_SINGLE_CANISTER_CONFIDENCE = 0.55

    # Multi-canister overlap settings
    MULTI_CANISTER_MIN = 2
    MULTI_CANISTER_BASE = 0.40
    MULTI_CANISTER_PER_EXTRA = 0.05
    MULTI_CANISTER_MAX = 0.60

    # Minimum interactions to consider a canister "rare"
    RARE_CANISTER_THRESHOLD = 5

    # ------------------------------------------------------------------ #
    # BaseHeuristic interface
    # ------------------------------------------------------------------ #

    @property
    def name(self) -> str:
        return "icp_canister_interaction"

    @property
    def chain(self) -> str:
        return "icp"

    @property
    def description(self) -> str:
        return (
            "Clusters ICP principals that interact with the same "
            "canisters (smart contracts) within short time windows, "
            "with emphasis on rare canisters and DeFi protocols."
        )

    # ------------------------------------------------------------------ #
    # Single-transaction analysis
    # ------------------------------------------------------------------ #

    def analyze_transaction(self, tx: dict) -> List[MergeProposal]:
        """Single transactions cannot produce canister co-usage signals.

        Merge proposals require observing at least two different
        principals calling the same canister.  Meaningful analysis is
        deferred to :meth:`analyze_transactions`.
        """
        return []

    # ------------------------------------------------------------------ #
    # Batch analysis
    # ------------------------------------------------------------------ #

    def analyze_transactions(self, txs: list) -> List[MergeProposal]:
        """Batch analysis across many transactions.

        Phase 1: Groups transactions by (canister, method) pairs and
        looks for different callers inside each time window.

        Phase 2: Detects principals that co-interact with multiple
        canisters (multi-canister overlap), which is a stronger signal
        than any single canister co-usage.
        """
        # canister_id -> method -> [(caller, timestamp, tx_hash)]
        interaction_map: Dict[
            str, Dict[str, List[Tuple[str, int, str]]]
        ] = defaultdict(lambda: defaultdict(list))

        # Track total callers per canister for rarity scoring
        canister_caller_counts: Dict[str, Set[str]] = defaultdict(set)

        for tx in txs:
            caller = self._get_caller(tx)
            canister = self._get_canister(tx)
            method = self._get_method(tx)
            timestamp = self._get_timestamp(tx)
            tx_hash = tx.get("txid", "")

            if not caller or not canister:
                continue

            # Skip self-interactions (caller == canister)
            if caller == canister:
                continue

            interaction_map[canister][method].append(
                (caller, timestamp, tx_hash)
            )
            canister_caller_counts[canister].add(caller)

        proposals: List[MergeProposal] = []

        # Phase 1: Time-windowed co-usage per (canister, method)
        for canister, methods in interaction_map.items():
            is_rare = (
                len(canister_caller_counts.get(canister, set()))
                < self.RARE_CANISTER_THRESHOLD
                and canister not in HIGH_TRAFFIC_CANISTERS
                and canister not in KNOWN_CANISTERS
            )

            for method, calls in methods.items():
                calls.sort(key=lambda c: c[1])
                proposals.extend(
                    self._propose_from_window(
                        canister, method, calls, is_rare
                    )
                )

        # Phase 2: Multi-canister overlap
        proposals.extend(
            self._detect_multi_canister_overlap(interaction_map)
        )

        return proposals

    # ------------------------------------------------------------------ #
    # Windowed merge proposals
    # ------------------------------------------------------------------ #

    def _propose_from_window(
        self,
        canister: str,
        method: str,
        calls: List[Tuple[str, int, str]],
        is_rare: bool,
    ) -> List[MergeProposal]:
        """Slide a time window over *calls* and propose merges for
        distinct callers found within the same window.

        Parameters
        ----------
        canister:
            The canister principal being called.
        method:
            The method name or operation type.
        calls:
            Sorted list of (caller, timestamp, tx_hash) tuples.
        is_rare:
            Whether this canister qualifies as "rare" (low usage).
        """
        proposals: List[MergeProposal] = []
        seen_pairs: Set[Tuple[str, str]] = set()
        n = len(calls)

        is_high_traffic = canister in HIGH_TRAFFIC_CANISTERS
        is_defi = canister in DEFI_CANISTERS
        canister_label = KNOWN_CANISTERS.get(canister, canister[:20])

        for i in range(n):
            caller_a, ts_a, hash_a = calls[i]
            for j in range(i + 1, n):
                caller_b, ts_b, hash_b = calls[j]

                time_diff = abs(ts_b - ts_a)

                # Handle nanosecond timestamps (ICP uses ns internally)
                if time_diff > self.TIME_WINDOW_SECONDS * 1_000_000_000:
                    time_diff_seconds = time_diff / 1_000_000_000
                elif time_diff > self.TIME_WINDOW_SECONDS * 1_000:
                    # Millisecond timestamps
                    time_diff_seconds = time_diff / 1_000
                else:
                    time_diff_seconds = time_diff

                if time_diff_seconds > self.TIME_WINDOW_SECONDS:
                    break  # Sorted, so remaining will also exceed

                if caller_a == caller_b:
                    continue

                pair = tuple(sorted((caller_a, caller_b)))
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)

                # Compute confidence based on context
                proximity = 1.0 - (
                    time_diff_seconds / self.TIME_WINDOW_SECONDS
                )
                confidence = self.BASE_CONFIDENCE + 0.10 * proximity

                if is_rare:
                    confidence += self.RARE_CANISTER_BOOST
                if is_defi:
                    confidence += self.DEFI_CANISTER_BOOST
                if is_high_traffic:
                    confidence += self.HIGH_TRAFFIC_PENALTY
                if method and method != "unknown":
                    confidence += self.METHOD_MATCH_BOOST

                confidence = round(
                    min(
                        max(confidence, self.BASE_CONFIDENCE),
                        self.MAX_SINGLE_CANISTER_CONFIDENCE,
                    ),
                    4,
                )

                proposals.append(
                    MergeProposal(
                        address_a=pair[0],
                        address_b=pair[1],
                        confidence=confidence,
                        heuristic=self.name,
                        tx_id=hash_a,
                        chain=self.chain,
                        reasoning=(
                            f"Both principals called canister "
                            f"{canister_label} method "
                            f"{method!r} within "
                            f"{time_diff_seconds:.0f}s of each other"
                            + (" (rare canister)" if is_rare else "")
                            + "."
                        ),
                        metadata={
                            "canister": canister,
                            "canister_name": KNOWN_CANISTERS.get(
                                canister, ""
                            ),
                            "method": method,
                            "time_delta_seconds": round(
                                time_diff_seconds, 2
                            ),
                            "is_rare_canister": is_rare,
                            "is_defi_canister": is_defi,
                            "is_high_traffic": is_high_traffic,
                            "tx_a": hash_a,
                            "tx_b": hash_b,
                        },
                    )
                )

        return proposals

    # ------------------------------------------------------------------ #
    # Multi-canister overlap detection
    # ------------------------------------------------------------------ #

    def _detect_multi_canister_overlap(
        self,
        interaction_map: Dict[
            str, Dict[str, List[Tuple[str, int, str]]]
        ],
    ) -> List[MergeProposal]:
        """Detect principal pairs that co-interact with multiple canisters.

        If two principals both call N different canisters (N >= 2), the
        confidence is boosted because the co-usage pattern across
        multiple contracts is less likely to be coincidental.

        Confidence: 0.40 + 0.05 * (shared_canisters - 1), capped at 0.60.
        """
        # Flatten: principal -> set of canisters interacted with
        principal_canisters: Dict[str, Set[str]] = defaultdict(set)

        for canister, methods in interaction_map.items():
            for method, calls in methods.items():
                for caller, _, _ in calls:
                    principal_canisters[caller].add(canister)

        proposals: List[MergeProposal] = []
        principals = sorted(principal_canisters.keys())
        seen_pairs: Set[Tuple[str, str]] = set()

        for i in range(len(principals)):
            for j in range(i + 1, len(principals)):
                addr_a = principals[i]
                addr_b = principals[j]
                pair = (addr_a, addr_b)
                if pair in seen_pairs:
                    continue

                shared = (
                    principal_canisters[addr_a]
                    & principal_canisters[addr_b]
                )
                if len(shared) < self.MULTI_CANISTER_MIN:
                    continue

                seen_pairs.add(pair)

                # More shared canisters = higher confidence
                confidence = round(
                    min(
                        self.MULTI_CANISTER_BASE
                        + self.MULTI_CANISTER_PER_EXTRA
                        * (len(shared) - 1),
                        self.MULTI_CANISTER_MAX,
                    ),
                    4,
                )

                # Identify known protocols
                canister_names = [
                    KNOWN_CANISTERS[c]
                    for c in shared
                    if c in KNOWN_CANISTERS
                ]
                defi_shared = [c for c in shared if c in DEFI_CANISTERS]

                # Boost if multiple DeFi canisters are shared
                if len(defi_shared) >= 2:
                    confidence = round(
                        min(confidence + 0.05, self.MULTI_CANISTER_MAX),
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
                            f"Both principals interacted with "
                            f"{len(shared)} shared canisters"
                            + (
                                f" including {', '.join(canister_names)}"
                                if canister_names
                                else ""
                            )
                            + "."
                        ),
                        metadata={
                            "pattern": "multi_canister_overlap",
                            "shared_canisters": sorted(shared),
                            "shared_count": len(shared),
                            "canister_names": canister_names,
                            "defi_overlap_count": len(defi_shared),
                        },
                    )
                )

        return proposals

    # ------------------------------------------------------------------ #
    # Utility helpers
    # ------------------------------------------------------------------ #

    @staticmethod
    def _get_caller(tx: dict) -> str:
        """Extract the calling principal/account from a transaction.

        In the ChainCluster normalised format, the caller is the first
        input address (the debited account).
        """
        inputs = tx.get("inputs", [])
        if inputs:
            return inputs[0].get("address", "")
        return ""

    @staticmethod
    def _get_canister(tx: dict) -> str:
        """Extract the target canister address from a transaction.

        For ICP transactions, the canister is typically:
        - The first output address for smart contract calls
        - Derivable from the metadata ``canister_id`` field
        """
        # Check metadata first
        metadata = tx.get("metadata", {})
        canister_id = metadata.get("canister_id", "")
        if canister_id:
            return canister_id

        # For governance operations, the target is the governance canister
        op_type = tx.get("operation_type", "")
        governance_ops = {
            "STAKE", "START_DISSOLVING", "STOP_DISSOLVING", "DISBURSE",
            "SET_DISSOLVE_TIMESTAMP", "REGISTER_VOTE", "ADD_HOTKEY",
            "REMOVE_HOTKEY", "SPAWN", "MERGE_MATURITY",
            "CHANGE_AUTO_STAKE_MATURITY",
        }
        if op_type in governance_ops:
            return "rkp4c-7iaaa-aaaaa-aaaca-cai"  # NNS Governance

        # For APPROVE / token operations, target is the ledger
        if op_type in ("APPROVE", "MINT", "BURN"):
            return "ryjl3-tyaaa-aaaaa-aaaba-cai"  # ICP Ledger

        # Fall back to first output address
        outputs = tx.get("outputs", [])
        if outputs:
            addr = outputs[0].get("address", "")
            # Only return if it looks like a canister ID
            if addr.endswith("-cai"):
                return addr
            return addr

        return ""

    @staticmethod
    def _get_method(tx: dict) -> str:
        """Extract the method name from a transaction.

        Checks metadata for explicit method names, then falls back
        to mapping the operation type to a known method name.
        """
        metadata = tx.get("metadata", {})

        # Explicit method name in metadata
        method = metadata.get("method_name", "")
        if method:
            return method

        # Map operation type to method
        op_type = tx.get("operation_type", "")
        if op_type in OPERATION_TO_METHOD:
            return OPERATION_TO_METHOD[op_type]

        # Fall back to operation type itself
        if op_type:
            return op_type.lower()

        return "unknown"

    @staticmethod
    def _get_timestamp(tx: dict) -> int:
        """Extract the timestamp from a transaction.

        ICP timestamps may be in nanoseconds, milliseconds, or seconds.
        Returns the raw value for comparison (callers handle unit
        normalisation).
        """
        ts = tx.get("block_time", 0)
        if not ts:
            ts = tx.get("block_timestamp", 0)
        if not ts:
            metadata = tx.get("metadata", {})
            ts = metadata.get("timestamp", 0)
        return int(ts)
