"""Application Interaction clustering heuristic for Algorand.

Algorand smart contracts (applications / apps) are invoked via
``application-call`` (appl) transactions.  Each app has a unique
numeric ID, and calls include an ``on-completion`` field and optional
``application-args`` that specify the method being called.

Forensic insight
----------------
1. **Shared rare app interaction** -- If two addresses both interact
   with the same uncommon application (e.g. a small DeFi protocol, a
   niche NFT marketplace, or a custom business contract), there is a
   weak-to-moderate signal they belong to the same entity or user group.

2. **Same method calls** -- When two addresses call the same app with
   the same method arguments (application-args[0] is typically the
   ABI method selector), this strengthens the correlation.

3. **Atomic group co-participation** -- Algorand supports atomic
   transaction groups.  If two addresses appear as senders in the same
   atomic group, they are very likely controlled by the same entity
   (or at least coordinating closely).

Confidence levels
-----------------
- Shared rare app interaction:     0.30 - 0.45
- Same method call pattern:        0.35 - 0.50
- Atomic group co-participation:   0.45 - 0.55
"""

from collections import defaultdict
from typing import Dict, List, Set, Tuple

from chaincluster.heuristics.base import BaseHeuristic, MergeProposal

# Confidence constants
SHARED_APP_BASE = 0.30
SHARED_APP_MAX = 0.45
SAME_METHOD_BASE = 0.35
SAME_METHOD_MAX = 0.50
ATOMIC_GROUP_BASE = 0.45
ATOMIC_GROUP_MAX = 0.55

# Well-known widely-used app IDs to exclude (major DEXs, etc.)
COMMON_APP_IDS: Set[int] = {
    552635992,   # Tinyman v1
    607880690,   # Tinyman v2
    350338509,   # Algofi Lending
    465818260,   # Algofi DEX
    818179690,   # Algofi NanoSwap
    620995314,   # Folks Finance
    686498781,   # Pact AMM
    1002541853,  # Humble DeFi
    971368268,   # Vestige
}


class AppInteractionHeuristic(BaseHeuristic):
    """Cluster Algorand addresses by application (smart contract) interaction.

    Examines application-call transactions to identify shared rare app
    usage, method-level correlation, and atomic group co-participation.

    Parameters
    ----------
    common_app_ids : set, optional
        Override the default set of widely-used app IDs to exclude.
    """

    def __init__(
        self,
        common_app_ids: Set[int] | None = None,
    ) -> None:
        self._common_apps = common_app_ids or COMMON_APP_IDS

    @property
    def name(self) -> str:
        return "algorand_app_interaction"

    @property
    def chain(self) -> str:
        return "algorand"

    @property
    def description(self) -> str:
        return (
            "Clusters Algorand addresses by shared application "
            "interaction patterns, method-level analysis, and "
            "atomic group co-participation."
        )

    def analyze_transaction(self, tx: dict) -> List[MergeProposal]:
        """Single-transaction analysis captures atomic group signals
        only if inner transactions reveal multiple signers."""
        return []

    def analyze_transactions(self, txs: list) -> List[MergeProposal]:
        """Analyze a batch of Algorand transactions for app interaction patterns.

        Returns merge proposals from:
        1. Shared rare app interaction
        2. Same method call patterns
        3. Atomic group co-participation
        """
        proposals: List[MergeProposal] = []
        proposals.extend(self._detect_shared_app_usage(txs))
        proposals.extend(self._detect_same_method_calls(txs))
        proposals.extend(self._detect_atomic_groups(txs))
        return proposals

    def _detect_shared_app_usage(self, txs: list) -> List[MergeProposal]:
        """Find addresses that interact with the same rare applications."""
        # app_id -> set of interacting addresses
        app_users: Dict[int, Set[str]] = defaultdict(set)
        app_tx_refs: Dict[int, str] = {}

        for tx in txs:
            if tx.get("tx_type") != "application_call":
                continue
            appl = tx.get("application_call")
            if not appl:
                continue

            app_id = appl.get("app_id", 0)
            sender = tx.get("sender", "")
            if not app_id or not sender:
                continue
            if app_id in self._common_apps:
                continue

            app_users[app_id].add(sender)
            if app_id not in app_tx_refs:
                app_tx_refs[app_id] = tx.get("txid", "")

        proposals: List[MergeProposal] = []
        seen_pairs: Set[Tuple[str, str]] = set()

        for app_id, users in app_users.items():
            if len(users) < 2:
                continue

            sorted_users = sorted(users)
            confidence = min(
                SHARED_APP_MAX,
                SHARED_APP_BASE + 0.03 * (len(users) - 2),
            )

            for i in range(len(sorted_users)):
                for j in range(i + 1, len(sorted_users)):
                    pair = (sorted_users[i], sorted_users[j])
                    if pair in seen_pairs:
                        continue
                    seen_pairs.add(pair)

                    proposals.append(
                        MergeProposal(
                            address_a=pair[0],
                            address_b=pair[1],
                            confidence=round(confidence, 3),
                            heuristic=self.name,
                            tx_id=app_tx_refs.get(app_id, ""),
                            chain=self.chain,
                            reasoning=(
                                f"Both addresses interact with app {app_id} "
                                f"({len(users)} users in batch) -- possible "
                                f"shared usage pattern."
                            ),
                            metadata={
                                "pattern": "shared_app_interaction",
                                "app_id": app_id,
                                "user_count": len(users),
                            },
                        )
                    )

        return proposals

    def _detect_same_method_calls(self, txs: list) -> List[MergeProposal]:
        """Find addresses calling the same app with the same method selector."""
        # (app_id, method_selector) -> set of callers
        method_callers: Dict[Tuple[int, str], Set[str]] = defaultdict(set)
        method_tx_refs: Dict[Tuple[int, str], str] = {}

        for tx in txs:
            if tx.get("tx_type") != "application_call":
                continue
            appl = tx.get("application_call")
            if not appl:
                continue

            app_id = appl.get("app_id", 0)
            sender = tx.get("sender", "")
            app_args = appl.get("app_args", [])

            if not app_id or not sender or not app_args:
                continue
            if app_id in self._common_apps:
                continue

            # First arg is typically the ABI method selector
            method_selector = str(app_args[0]) if app_args else ""
            if not method_selector:
                continue

            key = (app_id, method_selector)
            method_callers[key].add(sender)
            if key not in method_tx_refs:
                method_tx_refs[key] = tx.get("txid", "")

        proposals: List[MergeProposal] = []
        seen_pairs: Set[Tuple[str, str]] = set()

        for (app_id, method_sel), callers in method_callers.items():
            if len(callers) < 2:
                continue

            sorted_callers = sorted(callers)
            confidence = min(
                SAME_METHOD_MAX,
                SAME_METHOD_BASE + 0.03 * (len(callers) - 2),
            )

            for i in range(len(sorted_callers)):
                for j in range(i + 1, len(sorted_callers)):
                    pair = (sorted_callers[i], sorted_callers[j])
                    if pair in seen_pairs:
                        continue
                    seen_pairs.add(pair)

                    proposals.append(
                        MergeProposal(
                            address_a=pair[0],
                            address_b=pair[1],
                            confidence=round(confidence, 3),
                            heuristic=self.name,
                            tx_id=method_tx_refs.get((app_id, method_sel), ""),
                            chain=self.chain,
                            reasoning=(
                                f"Both addresses call app {app_id} with "
                                f"method selector {method_sel[:16]}... -- "
                                f"possible same user or bot."
                            ),
                            metadata={
                                "pattern": "same_method_call",
                                "app_id": app_id,
                                "method_selector": method_sel,
                                "caller_count": len(callers),
                            },
                        )
                    )

        return proposals

    def _detect_atomic_groups(self, txs: list) -> List[MergeProposal]:
        """Detect addresses that co-participate in atomic transaction groups.

        Algorand atomic groups are transactions that either all succeed
        or all fail together.  Multiple senders in the same group is a
        strong coordination signal.
        """
        # group_id -> set of senders
        group_senders: Dict[str, Set[str]] = defaultdict(set)
        group_tx_refs: Dict[str, str] = {}

        for tx in txs:
            group_id = tx.get("group_id", "")
            sender = tx.get("sender", "")
            if not group_id or not sender:
                continue

            group_senders[group_id].add(sender)
            if group_id not in group_tx_refs:
                group_tx_refs[group_id] = tx.get("txid", "")

        proposals: List[MergeProposal] = []
        seen_pairs: Set[Tuple[str, str]] = set()

        for group_id, senders in group_senders.items():
            if len(senders) < 2:
                continue

            sorted_senders = sorted(senders)
            confidence = min(
                ATOMIC_GROUP_MAX,
                ATOMIC_GROUP_BASE + 0.02 * (len(senders) - 2),
            )

            for i in range(len(sorted_senders)):
                for j in range(i + 1, len(sorted_senders)):
                    pair = (sorted_senders[i], sorted_senders[j])
                    if pair in seen_pairs:
                        continue
                    seen_pairs.add(pair)

                    proposals.append(
                        MergeProposal(
                            address_a=pair[0],
                            address_b=pair[1],
                            confidence=round(confidence, 3),
                            heuristic=self.name,
                            tx_id=group_tx_refs.get(group_id, ""),
                            chain=self.chain,
                            reasoning=(
                                f"Both addresses participate in atomic group "
                                f"{group_id[:16]}... with {len(senders)} "
                                f"senders -- strong coordination signal."
                            ),
                            metadata={
                                "pattern": "atomic_group_co_participation",
                                "group_id": group_id,
                                "sender_count": len(senders),
                                "all_senders": sorted_senders,
                            },
                        )
                    )

        return proposals
