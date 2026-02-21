"""Heuristic that groups addresses interacting with the same smart contracts."""

from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple

from chaincluster.heuristics.base import BaseHeuristic, MergeProposal


class ContractClusterHeuristic(BaseHeuristic):
    """Groups addresses that interact with the same smart contracts in
    similar patterns.

    When multiple externally-owned accounts call the same contract using
    the same method selector within a short time window, it is a weak-to-
    moderate signal that they share a common owner or operator.
    """

    TIME_WINDOW_SECONDS = 3600  # 1 hour default

    # ------------------------------------------------------------------ #
    # BaseHeuristic interface
    # ------------------------------------------------------------------ #

    @property
    def name(self) -> str:
        return "contract_interaction_clustering"

    @property
    def chain(self) -> str:
        return "ethereum"

    @property
    def description(self) -> str:
        return (
            "Clusters addresses that call the same contract methods "
            "within short time windows."
        )

    # ------------------------------------------------------------------ #
    # Single-transaction analysis
    # ------------------------------------------------------------------ #

    def analyze_transaction(self, tx: dict) -> List[MergeProposal]:
        """Analyse a single transaction.

        For an individual tx we can only record the interaction pattern;
        merge proposals require at least two callers so they are deferred
        to :meth:`analyze_transactions`.
        """
        return []

    # ------------------------------------------------------------------ #
    # Batch analysis (override)
    # ------------------------------------------------------------------ #

    def analyze_transactions(self, txs: list) -> List[MergeProposal]:
        """Batch analysis across many transactions.

        Groups transactions by (contract, method_id) then looks for
        different callers inside each time window and proposes merges.
        """
        # contract_addr -> method_id -> [(caller, timestamp, tx_hash)]
        interaction_map: Dict[str, Dict[str, List[Tuple[str, int, str]]]] = (
            defaultdict(lambda: defaultdict(list))
        )

        for tx in txs:
            if not self._is_contract_interaction(tx):
                continue

            caller = tx.get("from_addr", tx.get("from", "")).lower()
            contract = tx.get("to_addr", tx.get("to", "")).lower()
            input_data = tx.get("input_data", tx.get("input", ""))
            method_id = self._extract_method_id(input_data)
            timestamp = int(tx.get("timestamp", tx.get("block_timestamp", 0)))
            tx_hash = tx.get("hash", tx.get("tx_hash", ""))

            if caller and contract and method_id:
                interaction_map[contract][method_id].append(
                    (caller, timestamp, tx_hash)
                )

        proposals: List[MergeProposal] = []

        for contract, methods in interaction_map.items():
            for method_id, calls in methods.items():
                # Sort by timestamp to enable windowed comparison
                calls.sort(key=lambda c: c[1])
                proposals.extend(
                    self._propose_from_window(contract, method_id, calls)
                )

        return proposals

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #

    def _propose_from_window(
        self,
        contract: str,
        method_id: str,
        calls: List[Tuple[str, int, str]],
    ) -> List[MergeProposal]:
        """Slide a time window over *calls* and propose merges for
        distinct callers found within the same window."""
        proposals: List[MergeProposal] = []
        seen_pairs: Set[Tuple[str, str]] = set()
        n = len(calls)

        for i in range(n):
            caller_a, ts_a, hash_a = calls[i]
            for j in range(i + 1, n):
                caller_b, ts_b, hash_b = calls[j]

                if ts_b - ts_a > self.TIME_WINDOW_SECONDS:
                    break  # outside window

                if caller_a == caller_b:
                    continue

                pair = tuple(sorted((caller_a, caller_b)))
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)

                # Confidence scales with proximity: closer => higher
                time_diff = max(ts_b - ts_a, 1)
                proximity_factor = 1.0 - (time_diff / self.TIME_WINDOW_SECONDS)
                confidence = 0.3 + 0.2 * proximity_factor  # 0.3 - 0.5

                proposals.append(
                    MergeProposal(
                        address_a=pair[0],
                        address_b=pair[1],
                        confidence=round(confidence, 4),
                        heuristic=self.name,
                        tx_id=hash_a,
                        chain=self.chain,
                        reasoning=(
                            f"Both addresses called contract {contract} "
                            f"method {method_id} within "
                            f"{time_diff}s of each other."
                        ),
                        metadata={
                            "contract": contract,
                            "method_id": method_id,
                            "time_delta_seconds": time_diff,
                            "tx_a": hash_a,
                            "tx_b": hash_b,
                        },
                    )
                )

        return proposals

    # ------------------------------------------------------------------ #
    # Utility helpers
    # ------------------------------------------------------------------ #

    @staticmethod
    def _extract_method_id(input_data: str) -> Optional[str]:
        """Return the first 4 bytes (8 hex chars) of *input_data* as the
        method selector, or None if the data is too short."""
        if not input_data:
            return None
        data = input_data.lower()
        if data.startswith("0x"):
            data = data[2:]
        if len(data) < 8:
            return None
        return "0x" + data[:8]

    @staticmethod
    def _is_contract_interaction(tx: dict) -> bool:
        """Return True if the transaction contains meaningful call
        data (i.e. is not a plain ETH transfer)."""
        input_data = tx.get("input_data", tx.get("input", ""))
        if not input_data:
            return False
        stripped = input_data.lower()
        if stripped.startswith("0x"):
            stripped = stripped[2:]
        return len(stripped) > 0
