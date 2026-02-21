"""Heuristic that links addresses by Move module interaction patterns on Sui.

Sui smart contracts are written in the Move language and deployed as
**packages**.  Each package contains one or more **modules**, and each
module exports **functions** that can be called in transactions via
``MoveCall`` commands.

If two addresses call the same Move packages, modules, and functions in
the same sequence -- particularly uncommon or specialised ones (not the
standard framework packages) -- there is a moderate signal that they may
be operated by the same entity.

This heuristic is especially useful for DeFi interactions:

- **DEX swaps** (Cetus, Turbos, DeepBook, Kriya): If two addresses
  execute the same swap function on the same pool, they might be the
  same entity performing arbitrage or portfolio rebalancing.
- **Lending protocols** (Scallop, NAVI, Bucket): Same borrowing/lending
  patterns can suggest common ownership.
- **Custom dApps**: Interaction with niche or newly deployed packages
  that have few users produces the strongest signal.

Confidence ranges from 0.30 (common packages, single shared function) to
0.55 (rare packages, matching function call sequences within a tight
time window).
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, FrozenSet, List, Set, Tuple

from chaincluster.heuristics.base import BaseHeuristic, MergeProposal

# Well-known high-traffic Sui framework and infrastructure packages.
# These are invoked by nearly every transaction and provide no clustering
# signal on their own.
_COMMON_PACKAGES: FrozenSet[str] = frozenset({
    # Sui framework
    "0x0000000000000000000000000000000000000000000000000000000000000001",
    "0x0000000000000000000000000000000000000000000000000000000000000002",
    "0x0000000000000000000000000000000000000000000000000000000000000003",
    # Sui System
    "0x0000000000000000000000000000000000000000000000000000000000000005",
    # Sui Clock
    "0x0000000000000000000000000000000000000000000000000000000000000006",
    # Deepbook (very high volume)
    "0xdee9bc5f66c43a62c4b0a6e11d0b0a06e6f4c9a6cef7d8c7a5f3e1b0c2d4e6f",
})

# Well-known DeFi protocols on Sui (moderate traffic -- still useful for
# clustering but with reduced boost).
_DEFI_PACKAGES: Dict[str, str] = {
    # Cetus (DEX / concentrated liquidity)
    "0x1eabed72c53feb73c5e3e7c90f7c1d4abfc89fdac2288c5f1b2a97e3bdbfc8c": "cetus",
    # Turbos Finance (DEX)
    "0x91bfbc386a41afcfd9b2533058d7e915a1d3829089cc268ff4333d54d6339ca1": "turbos",
    # Scallop (lending)
    "0xefe8b36d5b2e43728cc323298626b83177803521d195cfb11e15b910e892fddf": "scallop",
    # NAVI (lending)
    "0xd899cf7d2b5db716bd2cf55599fb0d5ee38a3061e7b013b9ca1bc81c1f1c4c0b": "navi",
    # Bucket Protocol (stablecoin/lending)
    "0xce7ff77a83ea0cb6fd39bd8748e2ec89a3f41e8efdc3f4eb123e0ca37b184db2": "bucket",
    # Kriya DEX
    "0xa0eba10b173538c8fecca1dff298e488402cc9ff374f8a12ca7758eebe5b0521": "kriya",
}

# Default time window: 2 hours
_DEFAULT_TIME_WINDOW_SECONDS = 7200


class MoveInteractionHeuristic(BaseHeuristic):
    """Clusters addresses that interact with the same Move packages and
    modules using the same function call patterns within a configurable
    time window.

    Confidence ranges from 0.30 (common packages) to 0.55 (rare packages
    with matching call sequences).

    This heuristic is designed for batch analysis via
    :meth:`analyze_transactions`.  Single-transaction analysis returns
    empty proposals since cross-address signals require multiple
    transactions.
    """

    # Default time window for proximity calculation
    TIME_WINDOW_SECONDS: int = _DEFAULT_TIME_WINDOW_SECONDS

    # Confidence bounds
    _CONFIDENCE_MIN: float = 0.30
    _CONFIDENCE_MAX: float = 0.55

    # Boost for rare (non-common, non-DeFi) packages
    _RARE_PACKAGE_BOOST: float = 0.10

    # Boost for known DeFi packages (moderate signal)
    _DEFI_PACKAGE_BOOST: float = 0.05

    # Boost when the full call sequence matches (same functions in same order)
    _SEQUENCE_MATCH_BOOST: float = 0.08

    # Temporal proximity boost (max)
    _PROXIMITY_BOOST_MAX: float = 0.07

    # ------------------------------------------------------------------ #
    # BaseHeuristic interface
    # ------------------------------------------------------------------ #

    @property
    def name(self) -> str:
        return "sui_move_interaction"

    @property
    def chain(self) -> str:
        return "sui"

    @property
    def description(self) -> str:
        return (
            "Links addresses that call the same Move packages/modules/functions "
            "in the same patterns within a short time window."
        )

    # ------------------------------------------------------------------ #
    # Single-transaction analysis
    # ------------------------------------------------------------------ #

    def analyze_transaction(self, tx: dict) -> List[MergeProposal]:
        """Single transactions carry no cross-address signal for this
        heuristic.  Returns an empty list.

        Use :meth:`analyze_transactions` for meaningful results.
        """
        return []

    # ------------------------------------------------------------------ #
    # Batch analysis (override)
    # ------------------------------------------------------------------ #

    def analyze_transactions(self, txs: list) -> List[MergeProposal]:
        """Batch analysis across many transactions.

        Groups transactions by the Move packages and functions called,
        then proposes merges for distinct callers that interact with the
        same packages using the same function patterns.

        Two levels of matching are performed:

        1. **Package + function level**: Two addresses calling the same
           function on the same package are compared.
        2. **Call sequence level**: Two addresses whose transactions
           contain the same ordered sequence of Move calls receive a
           higher confidence boost.

        Parameters
        ----------
        txs:
            List of normalised Sui transaction dicts.

        Returns
        -------
        list[MergeProposal]
            Merge proposals sorted by confidence (highest first).
        """
        # package -> function -> [(caller, timestamp, txid, full_sequence)]
        interaction_map: Dict[str, Dict[str, List[Tuple[str, int, str, str]]]] = (
            defaultdict(lambda: defaultdict(list))
        )

        # Also track per-caller call sequences for sequence matching
        # caller -> [(timestamp, sequence_key, txid)]
        caller_sequences: Dict[str, List[Tuple[int, str, str]]] = defaultdict(list)

        for tx in txs:
            self._index_transaction(tx, interaction_map, caller_sequences)

        proposals: List[MergeProposal] = []

        # Level 1: Package + function matching
        for package, func_map in interaction_map.items():
            package_category = self._categorize_package(package)

            for func_name, callers in func_map.items():
                if len(callers) < 2:
                    continue

                callers.sort(key=lambda c: c[1])
                proposals.extend(
                    self._propose_from_function_callers(
                        package, func_name, callers, package_category
                    )
                )

        # Level 2: Call sequence matching
        proposals.extend(
            self._propose_from_sequences(caller_sequences)
        )

        # Deduplicate by pair, keeping highest confidence
        proposals = self._deduplicate(proposals)

        proposals.sort(key=lambda p: p.confidence, reverse=True)
        return proposals

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #

    def _index_transaction(
        self,
        tx: dict,
        interaction_map: Dict[str, Dict[str, List[Tuple[str, int, str, str]]]],
        caller_sequences: Dict[str, List[Tuple[int, str, str]]],
    ) -> None:
        """Extract Move call information from a transaction and populate
        the interaction and sequence maps.

        Parameters
        ----------
        tx:
            Normalised Sui transaction dict.
        interaction_map:
            Package -> function -> caller records.
        caller_sequences:
            Caller -> sequence records.
        """
        sender = tx.get("sender", "")
        txid = tx.get("txid", tx.get("digest", ""))
        block_time = int(tx.get("block_time", 0))

        if not sender or not txid:
            return

        move_calls = tx.get("move_calls", [])
        if not move_calls:
            return

        # Build the sequence key from ordered Move calls
        sequence_parts: List[str] = []

        for mc in move_calls:
            package = mc.get("package", "")
            module = mc.get("module", "")
            function = mc.get("function", "")

            if not package or not function:
                continue

            # Full function identifier
            func_id = f"{module}::{function}"

            # Index in the interaction map
            interaction_map[package][func_id].append(
                (sender, block_time, txid, "")
            )

            # Also index by just the function name for broader matching
            interaction_map[package][function].append(
                (sender, block_time, txid, "")
            )

            # Build sequence part
            # Use short package ID + module::function for the sequence
            pkg_short = package[-8:] if len(package) > 8 else package
            sequence_parts.append(f"{pkg_short}/{module}::{function}")

        # Record the call sequence for this caller
        if sequence_parts:
            sequence_key = " -> ".join(sequence_parts)
            caller_sequences[sender].append(
                (block_time, sequence_key, txid)
            )

    def _propose_from_function_callers(
        self,
        package: str,
        func_name: str,
        callers: List[Tuple[str, int, str, str]],
        package_category: str,
    ) -> List[MergeProposal]:
        """Generate merge proposals for callers of the same function on
        the same package within the time window.

        Parameters
        ----------
        package:
            The Move package address.
        func_name:
            The function identifier (module::function or just function).
        callers:
            Sorted list of (caller, timestamp, txid, sequence) tuples.
        package_category:
            One of ``"common"``, ``"defi"``, or ``"rare"``.

        Returns
        -------
        list[MergeProposal]
            Merge proposals for qualifying pairs.
        """
        proposals: List[MergeProposal] = []
        seen_pairs: Set[Tuple[str, str]] = set()
        n = len(callers)

        for i in range(n):
            caller_a, ts_a, txid_a, _ = callers[i]
            for j in range(i + 1, n):
                caller_b, ts_b, txid_b, _ = callers[j]

                time_diff = ts_b - ts_a
                if time_diff > self.TIME_WINDOW_SECONDS:
                    break

                if caller_a == caller_b:
                    continue

                pair = tuple(sorted((caller_a, caller_b)))
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)

                # Calculate confidence
                confidence = self._CONFIDENCE_MIN

                if package_category == "rare":
                    confidence += self._RARE_PACKAGE_BOOST
                elif package_category == "defi":
                    confidence += self._DEFI_PACKAGE_BOOST
                # Common packages get no boost

                # Temporal proximity boost
                if self.TIME_WINDOW_SECONDS > 0:
                    proximity = 1.0 - (time_diff / self.TIME_WINDOW_SECONDS)
                    confidence += self._PROXIMITY_BOOST_MAX * proximity

                confidence = min(round(confidence, 4), self._CONFIDENCE_MAX)

                # Build labels
                pkg_label = (
                    f"{package[:10]}...{package[-6:]}"
                    if len(package) > 20
                    else package
                )

                defi_name = _DEFI_PACKAGES.get(package, "")
                if defi_name:
                    pkg_label = f"{defi_name} ({pkg_label})"

                proposals.append(
                    MergeProposal(
                        address_a=pair[0],
                        address_b=pair[1],
                        confidence=confidence,
                        heuristic=self.name,
                        tx_id=txid_a,
                        chain=self.chain,
                        reasoning=(
                            f"Both addresses called {func_name} on package "
                            f"{pkg_label} within {time_diff}s. "
                            f"Package category: {package_category}."
                        ),
                        metadata={
                            "package": package,
                            "function": func_name,
                            "package_category": package_category,
                            "time_delta_seconds": time_diff,
                            "tx_a": txid_a,
                            "tx_b": txid_b,
                        },
                    )
                )

        return proposals

    def _propose_from_sequences(
        self,
        caller_sequences: Dict[str, List[Tuple[int, str, str]]],
    ) -> List[MergeProposal]:
        """Generate merge proposals from matching call sequences across
        different callers.

        Two callers whose transactions contain the same ordered sequence
        of Move calls (same packages, modules, and functions in the same
        order) receive a boosted confidence score.

        Parameters
        ----------
        caller_sequences:
            Caller address -> list of (timestamp, sequence_key, txid).

        Returns
        -------
        list[MergeProposal]
            Additional proposals based on sequence matching.
        """
        # Group by sequence key
        # sequence_key -> [(caller, timestamp, txid)]
        seq_groups: Dict[str, List[Tuple[str, int, str]]] = defaultdict(list)

        for caller, sequences in caller_sequences.items():
            for ts, seq_key, txid in sequences:
                # Only consider non-trivial sequences (2+ calls)
                if " -> " in seq_key:
                    seq_groups[seq_key].append((caller, ts, txid))

        proposals: List[MergeProposal] = []
        seen_pairs: Set[Tuple[str, str]] = set()

        for seq_key, callers in seq_groups.items():
            if len(callers) < 2:
                continue

            # Sort by timestamp
            callers.sort(key=lambda c: c[1])
            n = len(callers)

            for i in range(n):
                caller_a, ts_a, txid_a = callers[i]
                for j in range(i + 1, n):
                    caller_b, ts_b, txid_b = callers[j]

                    time_diff = ts_b - ts_a
                    if time_diff > self.TIME_WINDOW_SECONDS:
                        break

                    if caller_a == caller_b:
                        continue

                    pair = tuple(sorted((caller_a, caller_b)))
                    if pair in seen_pairs:
                        continue
                    seen_pairs.add(pair)

                    # Sequence matches get the full boost
                    confidence = (
                        self._CONFIDENCE_MIN
                        + self._SEQUENCE_MATCH_BOOST
                    )

                    # Check if any package in the sequence is rare
                    has_rare = self._sequence_contains_rare(seq_key)
                    if has_rare:
                        confidence += self._RARE_PACKAGE_BOOST

                    # Temporal proximity
                    if self.TIME_WINDOW_SECONDS > 0:
                        proximity = 1.0 - (time_diff / self.TIME_WINDOW_SECONDS)
                        confidence += self._PROXIMITY_BOOST_MAX * proximity

                    confidence = min(round(confidence, 4), self._CONFIDENCE_MAX)

                    # Truncate sequence for display
                    seq_display = seq_key
                    if len(seq_display) > 80:
                        seq_display = seq_display[:77] + "..."

                    proposals.append(
                        MergeProposal(
                            address_a=pair[0],
                            address_b=pair[1],
                            confidence=confidence,
                            heuristic=self.name,
                            tx_id=txid_a,
                            chain=self.chain,
                            reasoning=(
                                f"Matching Move call sequence: [{seq_display}] "
                                f"executed within {time_diff}s. "
                                f"{'Contains rare package calls.' if has_rare else ''}"
                            ),
                            metadata={
                                "match_type": "call_sequence",
                                "sequence": seq_key,
                                "time_delta_seconds": time_diff,
                                "has_rare_package": has_rare,
                                "tx_a": txid_a,
                                "tx_b": txid_b,
                            },
                        )
                    )

        return proposals

    @staticmethod
    def _categorize_package(package: str) -> str:
        """Categorize a Move package as common, defi, or rare.

        Parameters
        ----------
        package:
            The package address (0x-prefixed hex).

        Returns
        -------
        str
            One of ``"common"``, ``"defi"``, or ``"rare"``.
        """
        if package in _COMMON_PACKAGES:
            return "common"
        if package in _DEFI_PACKAGES:
            return "defi"
        return "rare"

    @staticmethod
    def _sequence_contains_rare(seq_key: str) -> bool:
        """Check if a call sequence contains calls to rare packages.

        Looks at the package short IDs in the sequence and checks if
        any are not in the common or DeFi sets.
        """
        # Extract package short IDs from the sequence
        parts = seq_key.split(" -> ")
        for part in parts:
            pkg_short = part.split("/")[0] if "/" in part else ""
            if not pkg_short:
                continue
            # If the short ID does not match the tail of any common/DeFi package,
            # it is likely rare.
            is_known = False
            for known_pkg in _COMMON_PACKAGES | set(_DEFI_PACKAGES.keys()):
                if known_pkg.endswith(pkg_short):
                    is_known = True
                    break
            if not is_known:
                return True
        return False

    @staticmethod
    def _deduplicate(
        proposals: List[MergeProposal],
    ) -> List[MergeProposal]:
        """Deduplicate proposals by address pair, keeping the highest
        confidence for each pair.
        """
        best: Dict[Tuple[str, str], MergeProposal] = {}
        for proposal in proposals:
            pair = tuple(sorted((proposal.address_a, proposal.address_b)))
            existing = best.get(pair)
            if existing is None or proposal.confidence > existing.confidence:
                best[pair] = proposal
        return list(best.values())
