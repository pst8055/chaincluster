"""Module interaction heuristic for Aptos.

Clusters Aptos addresses by analyzing which Move modules and functions
they interact with.  Addresses that call the same rare modules or
invoke unusual function combinations are more likely to be controlled
by the same entity.

Tracks interactions with common DEXs (LiquidSwap, PancakeSwap, Thala,
Econia), lending protocols (Aries Markets, Abel Finance), and other
DeFi modules.  Popular module interactions are weak signals; rare
module calls are much stronger.

Confidence range: 0.30-0.55
"""

from __future__ import annotations

import logging
import math
from collections import defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple

from chaincluster.heuristics.base import BaseHeuristic, MergeProposal

logger = logging.getLogger(__name__)

# Well-known module addresses (popular, many users)
_POPULAR_MODULES = frozenset({
    "0x1",  # Aptos framework
    "0x3",  # Token module
    "0x4",  # Aptos token objects
    "0x190d44266241744264b964a37b8f09863167a12d3e70cda39376cfb4e3561e12",  # LiquidSwap
    "0xc7efb4076dbe143cbcd98cfaaa929ecfc8f299203dfff63b95ccb6bfe19850fa",  # PancakeSwap
    "0x6f986d146e4a90b828d8c12c14b6f4e003fdff11a8eecceceb63744363eaac01",  # Thala
    "0x5ae6789dd2fec1a9ec9cccfb3acaf12e93d432f0a3a42c92fe1a9d490b7bbc06",  # Aries
})

# Common function names with many callers
_COMMON_FUNCTIONS = frozenset({
    "transfer", "transfer_coins", "register", "initialize",
    "swap", "swap_exact_input", "swap_exact_output",
    "add_liquidity", "remove_liquidity",
    "deposit", "withdraw", "borrow", "repay",
    "claim", "stake", "unstake",
})


class ModuleInteractionHeuristic(BaseHeuristic):
    """Cluster Aptos addresses by Move module interaction patterns.

    Builds a profile of (module_address, function_name) pairs for each
    address and computes weighted similarity between profiles.  Rare
    module interactions receive higher weight.
    """

    SIMILARITY_THRESHOLD = 0.30
    CONFIDENCE_CAP = 0.55
    MIN_INTERACTIONS = 3

    @property
    def name(self) -> str:
        return "aptos_module_interaction_patterns"

    @property
    def chain(self) -> str:
        return "aptos"

    @property
    def description(self) -> str:
        return (
            "Clusters Aptos addresses by shared Move module interaction "
            "patterns, weighting rare module calls higher."
        )

    def analyze_transaction(self, tx: dict) -> List[MergeProposal]:
        """Single transactions carry minimal pattern signal."""
        return []

    def build_profile(self, address: str, txs: list) -> dict:
        """Build a module interaction profile for *address*.

        Returns:
            call_set: set of (module_address, function_name) tuples
            call_counts: dict mapping the above -> count
            unique_modules: set of module addresses
            total_calls: int
        """
        call_counts: Dict[Tuple[str, str], int] = defaultdict(int)
        unique_modules: Set[str] = set()
        total_calls = 0

        for tx in txs:
            if tx.get("sender", "") != address:
                continue
            if not tx.get("success", False):
                continue

            mod_addr = tx.get("module_address", "")
            func_name = tx.get("function_name", "")

            if not mod_addr or not func_name:
                # Try parsing from function field
                function = tx.get("function", "")
                if function and "::" in function:
                    parts = function.split("::")
                    if len(parts) >= 3:
                        mod_addr = parts[0]
                        func_name = parts[-1]

            if mod_addr and func_name:
                call_counts[(mod_addr, func_name)] += 1
                unique_modules.add(mod_addr)
                total_calls += 1

        return {
            "call_set": set(call_counts.keys()),
            "call_counts": dict(call_counts),
            "unique_modules": unique_modules,
            "total_calls": total_calls,
        }

    def analyze_address_pair(
        self, addr_a: str, prof_a: dict,
        addr_b: str, prof_b: dict,
        global_freq: Optional[Dict[Tuple[str, str], int]] = None,
    ) -> List[MergeProposal]:
        """Compare two module interaction profiles."""
        proposals: List[MergeProposal] = []

        set_a = prof_a.get("call_set", set())
        set_b = prof_b.get("call_set", set())

        if (prof_a.get("total_calls", 0) < self.MIN_INTERACTIONS or
                prof_b.get("total_calls", 0) < self.MIN_INTERACTIONS):
            return proposals

        if not set_a or not set_b:
            return proposals

        intersection = set_a & set_b
        union = set_a | set_b

        if not union:
            return proposals

        jaccard = len(intersection) / len(union)

        # Weighted similarity with rarity
        if global_freq and intersection:
            weighted = 0.0
            max_freq = max(global_freq.values()) if global_freq else 1
            for pair in intersection:
                freq = global_freq.get(pair, max_freq)
                rarity = 1.0 - (math.log(freq + 1) / math.log(max_freq + 1))
                mod_addr = pair[0]
                func_name = pair[1]
                if mod_addr in _POPULAR_MODULES and func_name in _COMMON_FUNCTIONS:
                    rarity *= 0.2
                elif mod_addr in _POPULAR_MODULES:
                    rarity *= 0.5
                elif func_name in _COMMON_FUNCTIONS:
                    rarity *= 0.7
                weighted += rarity
            similarity = min(weighted / max(len(union), 1), 1.0)
        else:
            similarity = jaccard

        if similarity < self.SIMILARITY_THRESHOLD:
            return proposals

        confidence = min(
            similarity * self.CONFIDENCE_CAP / 0.7, self.CONFIDENCE_CAP
        )
        confidence = round(confidence, 4)

        rare_shared = []
        for pair in intersection:
            mod_addr, func_name = pair
            if mod_addr not in _POPULAR_MODULES:
                rare_shared.append(f"{mod_addr[:16]}::{func_name}")

        proposals.append(MergeProposal(
            address_a=addr_a, address_b=addr_b,
            confidence=confidence,
            heuristic=self.name, tx_id="", chain=self.chain,
            reasoning=(
                f"Module interaction similarity {similarity:.3f} "
                f"(Jaccard={jaccard:.3f}). "
                f"Shared {len(intersection)} module-function pairs. "
                f"Rare: {', '.join(rare_shared[:5]) or 'none'}."
            ),
            metadata={
                "similarity": round(similarity, 4),
                "jaccard": round(jaccard, 4),
                "shared_count": len(intersection),
                "total_union": len(union),
                "rare_shared": rare_shared[:10],
                "modules_a": len(prof_a.get("unique_modules", set())),
                "modules_b": len(prof_b.get("unique_modules", set())),
            },
        ))
        return proposals

    def analyze_transactions(self, txs: list) -> List[MergeProposal]:
        """Batch analysis across all addresses in the transaction set."""
        proposals: List[MergeProposal] = []
        address_txs: Dict[str, list] = defaultdict(list)

        for tx in txs:
            sender = tx.get("sender", "")
            if sender:
                address_txs[sender].append(tx)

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
