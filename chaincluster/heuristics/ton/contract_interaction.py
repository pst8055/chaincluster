"""Heuristic that links addresses interacting with the same TON smart contracts.

If two addresses invoke the same smart contracts -- particularly uncommon
contracts such as niche DEXs, NFT marketplaces, or custom dApps -- using
the same message patterns or method sequences within a configurable time
window, there is a moderate signal that they may be operated by the same
entity.

Well-known high-traffic contracts like STON.fi, DeDust, and the standard
TON Jetton/NFT infrastructure produce weaker signals because they have
millions of users.  Interaction with rare contracts (low total user count)
produces stronger signals, especially when the message sequences match.

Confidence ranges from 0.35 (common contracts, distant in time) to 0.60
(rare contracts, close in time, matching method sequences).
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, FrozenSet, List, Set, Tuple

from chaincluster.heuristics.base import BaseHeuristic, MergeProposal

# Well-known high-traffic TON contracts that are too common to serve as
# strong clustering signals on their own.
_COMMON_CONTRACTS: FrozenSet[str] = frozenset({
    # STON.fi DEX router
    "0:779dcc815138d9500e449c5291e7f12738c23d575b5286e1e4f0d50e8e1e9320",
    # DeDust vault / factory
    "0:c1f6e0a528b1b43b8a507a65107f7c158914a3a00b912d62f2cfed48c1f5ca04",
    # TON DNS root
    "0:b774d95eb20543f186c06b371ab88ad704f7e256130caf96189368a7d0cb6ccf",
    # Getgems (NFT marketplace)
    "0:6a6a74cb34d25e40d5a96db9e9c3ab5aa94eb68c8cffa9cfa31f0e6d8e4cef1c",
    # Fragment (username/phone NFTs)
    "0:80d78a35f955a14b679faa887ff4cd5bfc0f43b4a4eea2a7e6927f3701b273c2",
    # TON Foundation multisig
    "0:907264eb97427ff5d3b1e03f5d8f16dc1de1e1c5f60d3e0aabd88932f97f8e3e",
})

# Default time window: 6 hours
_DEFAULT_TIME_WINDOW_SECONDS = 21600

# Op codes for well-known contract interaction patterns
_KNOWN_OPS: Dict[str, str] = {
    "0f8a7ea5": "jetton_internal_transfer",
    "7362d09c": "jetton_transfer_notification",
    "595f07bc": "jetton_burn",
    "d53276db": "excesses",
    "5fcc3d14": "nft_transfer",
    "05138d91": "nft_ownership_assigned",
    "6d6f7265": "ston_fi_swap",
    "01fb345a": "dedust_swap",
}


class TONContractHeuristic(BaseHeuristic):
    """Clusters addresses that interact with the same TON smart contracts
    using the same message patterns within a configurable time window.

    Confidence ranges from 0.35 (common contracts) to 0.60 (rare contracts
    with matching method sequences).

    This heuristic is most effective when applied to batches of transactions
    via :meth:`analyze_transactions`.  Single-transaction analysis returns
    empty proposals since cross-address signals require at least two
    transactions.
    """

    # Default time window for proximity boost
    TIME_WINDOW_SECONDS: int = _DEFAULT_TIME_WINDOW_SECONDS

    # Confidence bounds
    _CONFIDENCE_MIN: float = 0.35
    _CONFIDENCE_MAX: float = 0.60

    # Boost for rare (non-common) contracts
    _RARE_CONTRACT_BOOST: float = 0.10

    # Boost when the same op-code sequence is used
    _SEQUENCE_MATCH_BOOST: float = 0.08

    # Boost for temporal proximity
    _PROXIMITY_BOOST_MAX: float = 0.07

    # ------------------------------------------------------------------ #
    # BaseHeuristic interface
    # ------------------------------------------------------------------ #

    @property
    def name(self) -> str:
        return "ton_contract_interaction"

    @property
    def chain(self) -> str:
        return "ton"

    @property
    def description(self) -> str:
        return (
            "Links addresses that interact with the same TON smart contracts "
            "using the same message patterns within a short time window."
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

        Groups transactions by the contracts they interact with and the
        message op codes used.  Proposes merges for distinct addresses
        that interact with the same contracts in the same way within the
        configured time window.

        Parameters
        ----------
        txs:
            List of normalised TON transaction dicts.

        Returns
        -------
        list[MergeProposal]
            Merge proposals sorted by confidence (highest first).
        """
        # contract_addr -> op_sequence_key -> [(caller, timestamp, txid)]
        interaction_map: Dict[str, Dict[str, List[Tuple[str, int, str]]]] = (
            defaultdict(lambda: defaultdict(list))
        )

        for tx in txs:
            self._index_transaction(tx, interaction_map)

        # Generate merge proposals
        proposals: List[MergeProposal] = []

        for contract_addr, seq_map in interaction_map.items():
            is_rare = contract_addr not in _COMMON_CONTRACTS

            for seq_key, callers in seq_map.items():
                if len(callers) < 2:
                    continue

                callers.sort(key=lambda c: c[1])  # Sort by timestamp
                proposals.extend(
                    self._propose_from_callers(
                        contract_addr, seq_key, callers, is_rare
                    )
                )

        proposals.sort(key=lambda p: p.confidence, reverse=True)
        return proposals

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #

    def _index_transaction(
        self,
        tx: dict,
        interaction_map: Dict[str, Dict[str, List[Tuple[str, int, str]]]],
    ) -> None:
        """Extract contract interaction records from a transaction and
        add them to the interaction map.

        For each transaction, we identify:
        - Which contracts received messages (from out_messages destinations).
        - What op codes were used in those messages.
        - The caller (transaction account / initiator).

        Parameters
        ----------
        tx:
            Normalised TON transaction dict.
        interaction_map:
            Aggregation structure to populate.
        """
        account = tx.get("account", "")
        txid = tx.get("txid", "")
        block_time = int(tx.get("block_time", 0))

        if not account or not txid:
            return

        # Collect contract interactions from outgoing messages
        contract_ops: Dict[str, List[str]] = defaultdict(list)

        for msg in tx.get("out_messages", []):
            destination = msg.get("destination", "")
            if not destination or destination == account:
                continue

            op_code = msg.get("op_code", "").lower().replace("0x", "")
            if not op_code:
                # Try to infer from message data type
                msg_type = msg.get("msg_data_type", "")
                if msg_type == "msg.dataRaw":
                    op_code = "raw_call"
                else:
                    op_code = "simple_transfer"

            contract_ops[destination].append(op_code)

        # Also check incoming messages for contracts that called this account
        for msg in tx.get("in_messages", []):
            source = msg.get("source", "")
            if not source or source == account:
                continue

            op_code = msg.get("op_code", "").lower().replace("0x", "")
            if op_code:
                contract_ops[source].append(f"recv_{op_code}")

        # Index by contract and op sequence
        for contract_addr, ops in contract_ops.items():
            # Create a sequence key from the sorted op codes
            # This captures the pattern of interaction regardless of order
            seq_key = "|".join(sorted(ops))
            interaction_map[contract_addr][seq_key].append(
                (account, block_time, txid)
            )

            # Also index by individual ops for broader matching
            for op in ops:
                interaction_map[contract_addr][op].append(
                    (account, block_time, txid)
                )

    def _propose_from_callers(
        self,
        contract_addr: str,
        seq_key: str,
        callers: List[Tuple[str, int, str]],
        is_rare_contract: bool,
    ) -> List[MergeProposal]:
        """Generate merge proposals for callers of the same contract with
        the same interaction pattern.

        Slides a time window over the sorted caller list and proposes
        merges for distinct callers within each window.

        Parameters
        ----------
        contract_addr:
            The contract address being interacted with.
        seq_key:
            The interaction pattern key (sorted op codes).
        callers:
            List of ``(caller_addr, timestamp, txid)`` sorted by timestamp.
        is_rare_contract:
            Whether this is a rare (non-common) contract.

        Returns
        -------
        list[MergeProposal]
            Merge proposals for qualifying caller pairs.
        """
        proposals: List[MergeProposal] = []
        seen_pairs: Set[Tuple[str, str]] = set()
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

                # Calculate confidence
                confidence = self._CONFIDENCE_MIN

                # Rare contract boost
                if is_rare_contract:
                    confidence += self._RARE_CONTRACT_BOOST

                # Sequence match boost (more than one op in the key)
                if "|" in seq_key:
                    confidence += self._SEQUENCE_MATCH_BOOST

                # Temporal proximity boost
                if self.TIME_WINDOW_SECONDS > 0:
                    proximity = 1.0 - (time_diff / self.TIME_WINDOW_SECONDS)
                    confidence += self._PROXIMITY_BOOST_MAX * proximity

                confidence = min(round(confidence, 4), self._CONFIDENCE_MAX)

                # Build readable labels
                contract_label = (
                    f"{contract_addr[:12]}...{contract_addr[-6:]}"
                    if len(contract_addr) > 20
                    else contract_addr
                )

                # Resolve known op names
                op_names = []
                for op in seq_key.split("|"):
                    resolved = _KNOWN_OPS.get(op, op)
                    op_names.append(resolved)
                ops_label = ", ".join(op_names[:3])
                if len(op_names) > 3:
                    ops_label += f" (+{len(op_names) - 3} more)"

                proposals.append(
                    MergeProposal(
                        address_a=pair[0],
                        address_b=pair[1],
                        confidence=confidence,
                        heuristic=self.name,
                        tx_id=txid_a,
                        chain=self.chain,
                        reasoning=(
                            f"Both addresses interacted with contract "
                            f"{contract_label} using ops [{ops_label}] "
                            f"within {time_diff}s. "
                            f"{'Rare contract (boosted).' if is_rare_contract else 'Common contract.'}"
                        ),
                        metadata={
                            "contract_address": contract_addr,
                            "op_sequence": seq_key,
                            "time_delta_seconds": time_diff,
                            "is_rare_contract": is_rare_contract,
                            "tx_a": txid_a,
                            "tx_b": txid_b,
                        },
                    )
                )

        return proposals
