"""FunctionCall pattern heuristic for NEAR Protocol.

Clusters NEAR addresses by analyzing which smart contracts and methods
they interact with.  Addresses that call the same rare contracts or
invoke the same unusual method sequences are more likely to be
controlled by the same entity.

Common DeFi methods (ft_transfer, swap, deposit, withdraw) on popular
contracts (Ref Finance, Burrow, Meta Pool) are weak signals since
millions of users call them.  Rare contract interactions or unusual
method combinations are much stronger signals.

Confidence range: 0.30-0.55
"""

from __future__ import annotations

import logging
import math
from collections import defaultdict
from typing import Dict, List, Set, Tuple

from chaincluster.heuristics.base import BaseHeuristic, MergeProposal

logger = logging.getLogger(__name__)

# Common DeFi method names that most NEAR users call
_COMMON_METHODS = frozenset({
    "ft_transfer", "ft_transfer_call", "near_deposit", "near_withdraw",
    "storage_deposit", "storage_withdraw", "swap", "deposit", "withdraw",
    "ft_on_transfer", "ft_resolve_transfer", "ft_balance_of",
    "get_return_amount", "get_pool", "register_tokens",
})

# Popular contracts with millions of users (weak clustering signal)
_POPULAR_CONTRACTS = frozenset({
    "wrap.near", "v2.ref-finance.near", "token.sweat",
    "aurora", "meta-pool.near", "linear-protocol.near",
    "app.nearlend.near", "usn", "token.burrow.near",
    "v2.burrow.finance.near", "priceoracle.near",
})


class FunctionCallHeuristic(BaseHeuristic):
    """Cluster NEAR addresses by smart contract function call patterns.

    Builds a profile of (contract, method) pairs for each address and
    computes Jaccard similarity between profiles.  Rare contract
    interactions receive higher weight.

    The intuition is that two addresses calling the same obscure
    contract method (e.g. a low-volume NFT marketplace or a custom
    DAO governance function) are more likely to be the same entity
    than two addresses both calling ``ft_transfer`` on ``wrap.near``.
    """

    SIMILARITY_THRESHOLD = 0.35
    CONFIDENCE_CAP = 0.55
    MIN_INTERACTIONS = 3

    @property
    def name(self) -> str:
        return "near_function_call_patterns"

    @property
    def chain(self) -> str:
        return "near"

    @property
    def description(self) -> str:
        return (
            "Clusters NEAR addresses by analyzing shared smart contract "
            "function call patterns, weighting rare interactions higher."
        )

    def analyze_transaction(self, tx: dict) -> List[MergeProposal]:
        """Single transactions carry minimal pattern signal."""
        return []

    def build_profile(self, address: str, txs: list) -> Dict[str, Any]:
        """Build a function-call profile for *address*.

        Returns a dict with:
            - call_set: set of (contract, method) tuples
            - call_counts: dict mapping (contract, method) -> count
            - unique_contracts: set of contracts called
            - unique_methods: set of methods called
            - total_calls: total FunctionCall actions
        """
        call_counts: Dict[Tuple[str, str], int] = defaultdict(int)
        unique_contracts: Set[str] = set()
        unique_methods: Set[str] = set()
        total_calls = 0

        for tx in txs:
            signer = tx.get("signer_id", "")
            receiver = tx.get("receiver_id", "")
            if signer != address:
                continue
            for action in tx.get("actions", []):
                if action.get("type") != "FunctionCall":
                    continue
                method = action.get("method_name", "")
                contract = receiver
                if contract and method:
                    call_counts[(contract, method)] += 1
                    unique_contracts.add(contract)
                    unique_methods.add(method)
                    total_calls += 1

        return {
            "call_set": set(call_counts.keys()),
            "call_counts": dict(call_counts),
            "unique_contracts": unique_contracts,
            "unique_methods": unique_methods,
            "total_calls": total_calls,
        }

    def analyze_address_pair(
        self, addr_a: str, profile_a: dict,
        addr_b: str, profile_b: dict,
        global_frequency: Optional[Dict[Tuple[str, str], int]] = None,
    ) -> List[MergeProposal]:
        """Compare two address profiles and propose merges."""
        proposals: List[MergeProposal] = []

        set_a = profile_a.get("call_set", set())
        set_b = profile_b.get("call_set", set())

        if (profile_a.get("total_calls", 0) < self.MIN_INTERACTIONS or
                profile_b.get("total_calls", 0) < self.MIN_INTERACTIONS):
            return proposals

        if not set_a or not set_b:
            return proposals

        intersection = set_a & set_b
        union = set_a | set_b

        if not union:
            return proposals

        # Basic Jaccard similarity
        jaccard = len(intersection) / len(union)

        # Weight by rarity: rare contract-method pairs count more
        if global_frequency and intersection:
            weighted_score = 0.0
            max_freq = max(global_frequency.values()) if global_frequency else 1
            for pair in intersection:
                freq = global_frequency.get(pair, max_freq)
                # Inverse frequency weighting (rarer = higher weight)
                rarity = 1.0 - (math.log(freq + 1) / math.log(max_freq + 1))
                # Discount popular contracts
                contract = pair[0]
                method = pair[1]
                if contract in _POPULAR_CONTRACTS and method in _COMMON_METHODS:
                    rarity *= 0.2
                elif contract in _POPULAR_CONTRACTS:
                    rarity *= 0.5
                elif method in _COMMON_METHODS:
                    rarity *= 0.7
                weighted_score += rarity
            similarity = min(weighted_score / max(len(union), 1), 1.0)
        else:
            similarity = jaccard

        if similarity < self.SIMILARITY_THRESHOLD:
            return proposals

        confidence = min(similarity * self.CONFIDENCE_CAP / 0.8, self.CONFIDENCE_CAP)
        confidence = round(confidence, 4)

        # Identify the strongest shared interactions
        rare_shared = []
        for pair in intersection:
            contract, method = pair
            if contract not in _POPULAR_CONTRACTS or method not in _COMMON_METHODS:
                rare_shared.append(f"{contract}::{method}")

        proposals.append(MergeProposal(
            address_a=addr_a,
            address_b=addr_b,
            confidence=confidence,
            heuristic=self.name,
            tx_id="",
            chain=self.chain,
            reasoning=(
                f"Function call similarity {similarity:.3f} "
                f"(Jaccard={jaccard:.3f}). "
                f"Shared {len(intersection)} contract-method pairs. "
                f"Rare shared: {', '.join(rare_shared[:5]) or 'none'}."
            ),
            metadata={
                "similarity": round(similarity, 4),
                "jaccard": round(jaccard, 4),
                "shared_count": len(intersection),
                "total_union": len(union),
                "rare_shared": rare_shared[:10],
                "contracts_a": len(profile_a.get("unique_contracts", set())),
                "contracts_b": len(profile_b.get("unique_contracts", set())),
            },
        ))

        return proposals

    def analyze_transactions(self, txs: list) -> List[MergeProposal]:
        """Batch analysis: build profiles for all addresses in the tx set."""
        proposals: List[MergeProposal] = []
        address_txs: Dict[str, list] = defaultdict(list)

        for tx in txs:
            signer = tx.get("signer_id", "")
            if signer:
                address_txs[signer].append(tx)

        profiles: Dict[str, dict] = {}
        global_freq: Dict[Tuple[str, str], int] = defaultdict(int)

        for addr, atxs in address_txs.items():
            prof = self.build_profile(addr, atxs)
            if prof["total_calls"] >= self.MIN_INTERACTIONS:
                profiles[addr] = prof
                for pair, count in prof["call_counts"].items():
                    global_freq[pair] += count

        addresses = list(profiles.keys())
        seen: Set[Tuple[str, str]] = set()

        for i in range(len(addresses)):
            for j in range(i + 1, len(addresses)):
                a, b = addresses[i], addresses[j]
                pair = tuple(sorted([a, b]))
                if pair in seen:
                    continue
                seen.add(pair)
                proposals.extend(self.analyze_address_pair(
                    a, profiles[a], b, profiles[b], global_freq,
                ))

        return proposals
