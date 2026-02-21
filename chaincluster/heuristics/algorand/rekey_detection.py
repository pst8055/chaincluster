"""Rekey Detection clustering heuristic for Algorand.

Algorand has a unique feature called **rekeying**: any account can
delegate its signing authority to another account by issuing a
transaction with a ``rekey-to`` field.  After rekeying, the original
account s transactions must be signed by the new authority (the
``auth-addr``), not the original private key.

Forensic insight
----------------
Rekeying is the **strongest single signal** available on Algorand for
wallet clustering:

1. **Direct rekey** -- If account A rekeys to account B, then B now
   has full signing authority over A.  This is almost certainly the
   same entity controlling both accounts (confidence 0.90).

2. **Shared auth-addr** -- If multiple accounts all rekey to the same
   auth-addr C, then C controls all of them.  Every pair of rekeyed
   accounts should be clustered together (confidence 0.85-0.90).

3. **Rekey chain** -- A rekeys to B, and B rekeys to C.  The
   transitive control relationship A -> B -> C implies same-entity
   control across the chain (confidence 0.80-0.85).

Confidence levels
-----------------
- Direct rekey (A rekeys to B):             0.90
- Shared auth-addr (both rekey to C):       0.85 - 0.90
- Rekey chain (transitive delegation):      0.80 - 0.85
"""

from collections import defaultdict
from typing import Dict, List, Set, Tuple

from chaincluster.heuristics.base import BaseHeuristic, MergeProposal

# Confidence constants
DIRECT_REKEY_CONFIDENCE = 0.90
SHARED_AUTH_BASE = 0.85
SHARED_AUTH_MAX = 0.90
REKEY_CHAIN_BASE = 0.80
REKEY_CHAIN_MAX = 0.85


class RekeyDetectionHeuristic(BaseHeuristic):
    """Cluster Algorand addresses via the rekey (auth-addr delegation) feature.

    Examines transactions with ``rekey-to`` fields and account ``auth-addr``
    data to detect same-entity control relationships.

    This heuristic produces **high-confidence** merge proposals because
    rekeying explicitly delegates signing authority, which almost always
    indicates same-entity ownership.
    """

    @property
    def name(self) -> str:
        return "algorand_rekey_detection"

    @property
    def chain(self) -> str:
        return "algorand"

    @property
    def description(self) -> str:
        return (
            "Clusters Algorand addresses connected by rekeying "
            "(auth-addr delegation), a very strong same-entity signal "
            "where one account delegates signing authority to another."
        )

    # ------------------------------------------------------------------ #
    # Single-transaction analysis
    # ------------------------------------------------------------------ #

    def analyze_transaction(self, tx: dict) -> List[MergeProposal]:
        """Analyze a single transaction for rekey signals.

        A transaction with a ``rekey_to`` field directly links the
        sender to the new auth-addr.
        """
        proposals: List[MergeProposal] = []

        rekey_to = tx.get("rekey_to", "")
        sender = tx.get("sender", "")

        if not rekey_to or not sender:
            return proposals

        # Rekeying to self is a rekey-reset (removing delegation)
        if rekey_to == sender:
            return proposals

        proposals.append(
            MergeProposal(
                address_a=sender,
                address_b=rekey_to,
                confidence=DIRECT_REKEY_CONFIDENCE,
                heuristic=self.name,
                tx_id=tx.get("txid", ""),
                chain=self.chain,
                reasoning=(
                    f"Account {sender[:16]}... rekeyed to "
                    f"{rekey_to[:16]}..., delegating full signing "
                    f"authority -- very strong same-entity signal."
                ),
                metadata={
                    "pattern": "direct_rekey",
                    "rekeying_account": sender,
                    "new_auth_addr": rekey_to,
                    "tx_type": tx.get("tx_type", ""),
                    "block_time": tx.get("block_time"),
                },
            )
        )

        return proposals

    # ------------------------------------------------------------------ #
    # Batch analysis
    # ------------------------------------------------------------------ #

    def analyze_transactions(self, txs: list) -> List[MergeProposal]:
        """Analyze a batch of Algorand transactions for rekey patterns.

        Returns merge proposals from:
        1. Direct rekey transactions (per-tx)
        2. Shared auth-addr detection (multiple accounts rekeyed to same target)
        3. Rekey chain detection (transitive delegation paths)
        """
        proposals: List[MergeProposal] = []

        # Per-transaction rekey detection
        rekey_map: Dict[str, str] = {}  # account -> auth_addr
        rekey_tx_refs: Dict[str, str] = {}  # account -> txid

        for tx in txs:
            per_tx = self.analyze_transaction(tx)
            proposals.extend(per_tx)

            rekey_to = tx.get("rekey_to", "")
            sender = tx.get("sender", "")
            if rekey_to and sender and rekey_to != sender:
                rekey_map[sender] = rekey_to
                rekey_tx_refs[sender] = tx.get("txid", "")

        # Shared auth-addr detection
        proposals.extend(self._detect_shared_auth(rekey_map, rekey_tx_refs))

        # Rekey chain detection
        proposals.extend(self._detect_rekey_chains(rekey_map, rekey_tx_refs))

        return proposals

    # ------------------------------------------------------------------ #
    # Shared auth-addr detection
    # ------------------------------------------------------------------ #

    def _detect_shared_auth(
        self,
        rekey_map: Dict[str, str],
        rekey_tx_refs: Dict[str, str],
    ) -> List[MergeProposal]:
        """Detect multiple accounts that all rekey to the same auth-addr.

        If accounts A, B, and C all rekey to D, then A/B, A/C, and B/C
        should all be clustered together.
        """
        # Invert: auth_addr -> set of accounts that rekeyed to it
        auth_groups: Dict[str, Set[str]] = defaultdict(set)
        for account, auth_addr in rekey_map.items():
            auth_groups[auth_addr].add(account)

        proposals: List[MergeProposal] = []
        seen_pairs: Set[Tuple[str, str]] = set()

        for auth_addr, accounts in auth_groups.items():
            if len(accounts) < 2:
                continue

            sorted_accounts = sorted(accounts)
            confidence = min(
                SHARED_AUTH_MAX,
                SHARED_AUTH_BASE + 0.01 * (len(accounts) - 2),
            )

            for i in range(len(sorted_accounts)):
                for j in range(i + 1, len(sorted_accounts)):
                    pair = (sorted_accounts[i], sorted_accounts[j])
                    if pair in seen_pairs:
                        continue
                    seen_pairs.add(pair)

                    ref_txid = rekey_tx_refs.get(
                        sorted_accounts[i],
                        rekey_tx_refs.get(sorted_accounts[j], ""),
                    )

                    proposals.append(
                        MergeProposal(
                            address_a=pair[0],
                            address_b=pair[1],
                            confidence=round(confidence, 3),
                            heuristic=self.name,
                            tx_id=ref_txid,
                            chain=self.chain,
                            reasoning=(
                                f"Both accounts rekeyed to the same auth-addr "
                                f"{auth_addr[:16]}... -- shared signing "
                                f"authority implies same entity."
                            ),
                            metadata={
                                "pattern": "shared_auth_addr",
                                "auth_addr": auth_addr,
                                "rekeyed_account_count": len(accounts),
                                "all_rekeyed_accounts": sorted_accounts,
                            },
                        )
                    )

        return proposals

    # ------------------------------------------------------------------ #
    # Rekey chain detection
    # ------------------------------------------------------------------ #

    def _detect_rekey_chains(
        self,
        rekey_map: Dict[str, str],
        rekey_tx_refs: Dict[str, str],
    ) -> List[MergeProposal]:
        """Detect transitive rekey chains: A -> B -> C.

        If A rekeys to B and B rekeys to C, then A and C are linked
        through transitive delegation.
        """
        proposals: List[MergeProposal] = []
        seen_pairs: Set[Tuple[str, str]] = set()

        for start_account, mid_account in rekey_map.items():
            # Check if mid_account also rekeyed somewhere
            if mid_account not in rekey_map:
                continue

            end_account = rekey_map[mid_account]

            # Avoid self-loops
            if start_account == end_account:
                continue

            pair = tuple(sorted((start_account, end_account)))
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)

            ref_txid = rekey_tx_refs.get(
                start_account, rekey_tx_refs.get(mid_account, "")
            )

            confidence = min(
                REKEY_CHAIN_MAX,
                REKEY_CHAIN_BASE + 0.02,
            )

            proposals.append(
                MergeProposal(
                    address_a=pair[0],
                    address_b=pair[1],
                    confidence=round(confidence, 3),
                    heuristic=self.name,
                    tx_id=ref_txid,
                    chain=self.chain,
                    reasoning=(
                        f"Transitive rekey chain: {start_account[:16]}... -> "
                        f"{mid_account[:16]}... -> {end_account[:16]}... -- "
                        f"chained delegation implies same entity control."
                    ),
                    metadata={
                        "pattern": "rekey_chain",
                        "chain_path": [start_account, mid_account, end_account],
                        "chain_length": 2,
                    },
                )
            )

        return proposals
