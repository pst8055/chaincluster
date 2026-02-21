"""Staking delegation heuristic for Aptos.

Clusters Aptos addresses by analyzing staking delegation patterns.
Tracks add_stake and unlock calls to staking pools / delegation pools.

Addresses delegating to the same validator (especially rare/small ones)
are more likely related.  Similar staking amounts and synchronized
stake/unstake timing strengthen the signal.

Confidence range: 0.35-0.60
"""

from __future__ import annotations

import logging
import math
from collections import defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple

from chaincluster.heuristics.base import BaseHeuristic, MergeProposal

logger = logging.getLogger(__name__)

# Staking-related function signatures
_STAKING_FUNCTIONS = frozenset({
    "0x1::delegation_pool::add_stake",
    "0x1::delegation_pool::unlock",
    "0x1::delegation_pool::reactivate_stake",
    "0x1::delegation_pool::withdraw",
    "0x1::stake::add_stake",
    "0x1::stake::unlock",
    "0x1::stake::withdraw",
    "0x1::stake::reactivate_stake",
    "0x1::staking_contract::add_stake",
    "0x1::staking_contract::unlock_stake",
    "0x1::staking_contract::distribute",
})

# Large / well-known validators (popular, weak signal)
_POPULAR_VALIDATORS = frozenset({
    # These would be populated with actual Aptos validator addresses
    "0x1",  # Aptos Labs
})

# Staking method names for detection
_STAKE_METHODS = frozenset({
    "add_stake", "unlock", "reactivate_stake", "withdraw",
    "unlock_stake", "distribute",
})


class AptosStakingHeuristic(BaseHeuristic):
    """Cluster Aptos addresses by staking delegation patterns.

    Profiles each address's staking behavior (which validators/pools,
    how much, which methods) and compares across addresses.

    Delegation to rare/small validators is a stronger signal than
    delegation to large well-known validators.
    """

    SIMILARITY_THRESHOLD = 0.30
    CONFIDENCE_CAP = 0.60
    MIN_STAKING_ACTIONS = 2

    @property
    def name(self) -> str:
        return "aptos_staking_delegation_patterns"

    @property
    def chain(self) -> str:
        return "aptos"

    @property
    def description(self) -> str:
        return (
            "Clusters Aptos addresses by staking delegation patterns, "
            "weighting rare/small validator delegation higher."
        )

    def analyze_transaction(self, tx: dict) -> List[MergeProposal]:
        """Single transactions carry minimal staking pattern signal."""
        return []

    def _is_staking_tx(self, tx: dict) -> bool:
        """Check if a transaction involves staking operations."""
        function = tx.get("function", "")
        if function in _STAKING_FUNCTIONS:
            return True
        func_name = tx.get("function_name", "")
        if func_name in _STAKE_METHODS:
            mod_name = tx.get("module_name", "")
            if mod_name in ("delegation_pool", "stake", "staking_contract"):
                return True
        return False

    def _extract_pool_address(self, tx: dict) -> Optional[str]:
        """Extract the delegation pool / validator address from a staking tx.

        For delegation_pool::add_stake, the pool address is typically
        the first argument.
        """
        args = tx.get("arguments", [])
        if args and isinstance(args[0], str) and args[0].startswith("0x"):
            return args[0].lower()

        # Try to extract from events
        for event in tx.get("events", []):
            etype = event.get("type", "")
            if "stake" in etype.lower() or "delegation" in etype.lower():
                edata = event.get("data", {})
                pool = edata.get("pool_address", edata.get("delegator_address", ""))
                if pool:
                    return pool.lower()

        return None

    def _extract_stake_amount(self, tx: dict) -> int:
        """Extract the staking amount from a transaction."""
        args = tx.get("arguments", [])
        # add_stake typically has (pool_address, amount)
        if len(args) >= 2:
            try:
                return int(args[1])
            except (ValueError, TypeError):
                pass

        # Check events
        for event in tx.get("events", []):
            edata = event.get("data", {})
            amount = edata.get("amount_added", edata.get("amount", ""))
            if amount:
                try:
                    return int(amount)
                except (ValueError, TypeError):
                    pass

        return 0

    def build_profile(self, address: str, txs: list) -> dict:
        """Build a staking profile for *address*.

        Returns:
            pools: set of pool/validator addresses
            pool_amounts: dict mapping pool -> total staked
            pool_methods: dict mapping pool -> set of methods used
            total_actions: int
        """
        pools: Set[str] = set()
        pool_amounts: Dict[str, int] = defaultdict(int)
        pool_methods: Dict[str, Set[str]] = defaultdict(set)
        total_actions = 0

        for tx in txs:
            if tx.get("sender", "") != address:
                continue
            if not tx.get("success", False):
                continue
            if not self._is_staking_tx(tx):
                continue

            pool = self._extract_pool_address(tx)
            amount = self._extract_stake_amount(tx)
            method = tx.get("function_name", "")

            if pool:
                pools.add(pool)
                pool_amounts[pool] += amount
                if method:
                    pool_methods[pool].add(method)
                total_actions += 1

        return {
            "pools": pools,
            "pool_amounts": dict(pool_amounts),
            "pool_methods": {k: v for k, v in pool_methods.items()},
            "total_actions": total_actions,
        }

    def analyze_address_pair(
        self, addr_a: str, prof_a: dict,
        addr_b: str, prof_b: dict,
        global_pool_freq: Optional[Dict[str, int]] = None,
    ) -> List[MergeProposal]:
        """Compare two staking profiles."""
        proposals: List[MergeProposal] = []

        pools_a = prof_a.get("pools", set())
        pools_b = prof_b.get("pools", set())

        if (prof_a.get("total_actions", 0) < self.MIN_STAKING_ACTIONS or
                prof_b.get("total_actions", 0) < self.MIN_STAKING_ACTIONS):
            return proposals

        if not pools_a or not pools_b:
            return proposals

        shared = pools_a & pools_b
        union = pools_a | pools_b

        if not shared:
            return proposals

        jaccard = len(shared) / len(union) if union else 0.0

        # Weight by validator rarity
        if global_pool_freq:
            max_freq = max(global_pool_freq.values()) if global_pool_freq else 1
            rarity_score = 0.0
            for pool in shared:
                freq = global_pool_freq.get(pool, max_freq)
                rarity = 1.0 - (math.log(freq + 1) / math.log(max_freq + 1))
                if pool in _POPULAR_VALIDATORS:
                    rarity *= 0.3
                rarity_score += rarity
            similarity = min(rarity_score / max(len(union), 1), 1.0)
        else:
            similarity = jaccard

        # Also consider staking amount similarity
        amount_sim = 0.0
        for pool in shared:
            amt_a = prof_a.get("pool_amounts", {}).get(pool, 0)
            amt_b = prof_b.get("pool_amounts", {}).get(pool, 0)
            if amt_a > 0 and amt_b > 0:
                ratio = min(amt_a, amt_b) / max(amt_a, amt_b)
                amount_sim += ratio
        if shared:
            amount_sim /= len(shared)

        # Composite: 70% pool overlap rarity + 30% amount similarity
        composite = 0.7 * similarity + 0.3 * amount_sim

        if composite < self.SIMILARITY_THRESHOLD:
            return proposals

        confidence = min(
            composite * self.CONFIDENCE_CAP / 0.7, self.CONFIDENCE_CAP
        )
        confidence = round(confidence, 4)

        rare_pools = [p for p in shared if p not in _POPULAR_VALIDATORS]

        proposals.append(MergeProposal(
            address_a=addr_a, address_b=addr_b,
            confidence=confidence,
            heuristic=self.name, tx_id="", chain=self.chain,
            reasoning=(
                f"Staking similarity {composite:.3f}. "
                f"Shared pools: {len(shared)}/{len(union)} "
                f"(rare: {len(rare_pools)}). "
                f"Amount similarity: {amount_sim:.3f}."
            ),
            metadata={
                "composite_similarity": round(composite, 4),
                "pool_jaccard": round(jaccard, 4),
                "amount_similarity": round(amount_sim, 4),
                "shared_pools": list(shared),
                "rare_pools": rare_pools[:5],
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
        global_pool_freq: Dict[str, int] = defaultdict(int)

        for addr, atxs in address_txs.items():
            prof = self.build_profile(addr, atxs)
            if prof["total_actions"] >= self.MIN_STAKING_ACTIONS:
                profiles[addr] = prof
                for pool in prof["pools"]:
                    global_pool_freq[pool] += 1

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
                    a, profiles[a], b, profiles[b], global_pool_freq,
                ))

        return proposals
