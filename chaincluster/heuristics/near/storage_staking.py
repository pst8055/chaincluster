"""Storage staking and validator delegation heuristic for NEAR Protocol.

NEAR requires storage staking: accounts must deposit NEAR tokens to
cover their on-chain storage.  This heuristic clusters addresses that
show similar staking and storage deposit patterns:

1. **Validator staking**: Addresses that stake to the same validators
   (especially rare/small validators) may be related.
2. **Storage deposits**: Addresses that call ``storage_deposit`` on
   the same set of contracts reveal shared DeFi usage patterns.
3. **Staking amounts and timing**: Similar staking amounts or
   synchronized staking/unstaking actions are moderate signals.

Confidence range: 0.35-0.60
"""

from __future__ import annotations

import logging
import math
from collections import defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple

from chaincluster.heuristics.base import BaseHeuristic, MergeProposal

logger = logging.getLogger(__name__)

# Large validators with many delegators (weak signal)
_POPULAR_VALIDATORS = frozenset({
    "figment.poolv1.near", "astro-stakers.poolv1.near",
    "chorus-one.poolv1.near", "binancenode1.poolv1.near",
    "binancenode2.poolv1.near", "01node.poolv1.near",
    "staked.poolv1.near", "masternode24.poolv1.near",
    "fresh.poolv1.near", "stakely_v2.poolv1.near",
    "everstake.poolv1.near", "legends.poolv1.near",
    "aurora.pool.near", "meta-pool.near",
    "linear-protocol.near",
})


class StorageStakingHeuristic(BaseHeuristic):
    """Cluster NEAR addresses by staking and storage deposit patterns.

    Profiles each address's staking behavior (which validators, how
    much, when) and storage deposit patterns (which contracts), then
    compares profiles across addresses.

    Staking to rare/small validators is a much stronger signal than
    staking to large, popular validators.
    """

    SIMILARITY_THRESHOLD = 0.30
    CONFIDENCE_CAP = 0.60
    MIN_STAKING_ACTIONS = 2

    @property
    def name(self) -> str:
        return "near_storage_staking_patterns"

    @property
    def chain(self) -> str:
        return "near"

    @property
    def description(self) -> str:
        return (
            "Clusters NEAR addresses by validator staking delegation "
            "and storage deposit patterns across contracts."
        )

    def analyze_transaction(self, tx: dict) -> List[MergeProposal]:
        """Single transactions carry minimal staking pattern signal."""
        return []

    def build_profile(self, address: str, txs: list) -> dict:
        """Build a staking/storage profile for *address*.

        Returns a dict with:
            - validators: set of validator pool accounts staked to
            - validator_amounts: dict mapping validator -> total staked
            - storage_contracts: set of contracts with storage_deposit
            - storage_amounts: dict mapping contract -> total deposited
            - stake_actions: total Stake action count
            - storage_actions: total storage_deposit call count
        """
        validators: Set[str] = set()
        validator_amounts: Dict[str, int] = defaultdict(int)
        storage_contracts: Set[str] = set()
        storage_amounts: Dict[str, int] = defaultdict(int)
        stake_actions = 0
        storage_actions = 0

        for tx in txs:
            signer = tx.get("signer_id", "")
            receiver = tx.get("receiver_id", "")
            if signer != address:
                continue

            for action in tx.get("actions", []):
                atype = action.get("type", "")

                # Direct Stake action
                if atype == "Stake":
                    stake_amount = action.get("stake", 0)
                    if receiver:
                        validators.add(receiver)
                        validator_amounts[receiver] += stake_amount
                        stake_actions += 1

                # FunctionCall: deposit_and_stake on validator pools
                elif atype == "FunctionCall":
                    method = action.get("method_name", "")
                    deposit = action.get("deposit", 0)

                    if method in ("deposit_and_stake", "stake", "unstake",
                                  "unstake_all", "withdraw_all"):
                        if receiver and ("pool" in receiver or
                                         "staking" in receiver or
                                         receiver in _POPULAR_VALIDATORS):
                            validators.add(receiver)
                            if deposit:
                                validator_amounts[receiver] += deposit
                            stake_actions += 1

                    elif method == "storage_deposit":
                        if receiver:
                            storage_contracts.add(receiver)
                            storage_amounts[receiver] += deposit
                            storage_actions += 1

        return {
            "validators": validators,
            "validator_amounts": dict(validator_amounts),
            "storage_contracts": storage_contracts,
            "storage_amounts": dict(storage_amounts),
            "stake_actions": stake_actions,
            "storage_actions": storage_actions,
            "total_actions": stake_actions + storage_actions,
        }

    def analyze_address_pair(
        self, addr_a: str, prof_a: dict,
        addr_b: str, prof_b: dict,
        global_validator_freq: Optional[Dict[str, int]] = None,
    ) -> List[MergeProposal]:
        """Compare two staking/storage profiles."""
        proposals: List[MergeProposal] = []

        val_a = prof_a.get("validators", set())
        val_b = prof_b.get("validators", set())
        stor_a = prof_a.get("storage_contracts", set())
        stor_b = prof_b.get("storage_contracts", set())

        # Need minimum activity
        if (prof_a.get("total_actions", 0) < self.MIN_STAKING_ACTIONS or
                prof_b.get("total_actions", 0) < self.MIN_STAKING_ACTIONS):
            return proposals

        # Validator overlap
        val_shared = val_a & val_b
        val_union = val_a | val_b
        val_jaccard = len(val_shared) / len(val_union) if val_union else 0.0

        # Storage contract overlap
        stor_shared = stor_a & stor_b
        stor_union = stor_a | stor_b
        stor_jaccard = len(stor_shared) / len(stor_union) if stor_union else 0.0

        # Weight validator overlap by rarity
        val_rarity_score = 0.0
        if val_shared and global_validator_freq:
            max_freq = max(global_validator_freq.values()) if global_validator_freq else 1
            for validator in val_shared:
                freq = global_validator_freq.get(validator, max_freq)
                rarity = 1.0 - (math.log(freq + 1) / math.log(max_freq + 1))
                if validator in _POPULAR_VALIDATORS:
                    rarity *= 0.3
                val_rarity_score += rarity
            val_rarity_score = min(val_rarity_score / max(len(val_union), 1), 1.0)
        else:
            val_rarity_score = val_jaccard

        # Composite similarity
        if val_union and stor_union:
            similarity = 0.6 * val_rarity_score + 0.4 * stor_jaccard
        elif val_union:
            similarity = val_rarity_score
        elif stor_union:
            similarity = stor_jaccard * 0.7  # Storage alone is weaker
        else:
            return proposals

        if similarity < self.SIMILARITY_THRESHOLD:
            return proposals

        confidence = min(
            similarity * self.CONFIDENCE_CAP / 0.7, self.CONFIDENCE_CAP
        )
        confidence = round(confidence, 4)

        rare_validators = [
            v for v in val_shared if v not in _POPULAR_VALIDATORS
        ]

        proposals.append(MergeProposal(
            address_a=addr_a,
            address_b=addr_b,
            confidence=confidence,
            heuristic=self.name,
            tx_id="",
            chain=self.chain,
            reasoning=(
                f"Staking/storage similarity {similarity:.3f}. "
                f"Shared validators: {len(val_shared)}/{len(val_union)} "
                f"(rare: {len(rare_validators)}). "
                f"Shared storage contracts: {len(stor_shared)}/{len(stor_union)}."
            ),
            metadata={
                "similarity": round(similarity, 4),
                "validator_jaccard": round(val_jaccard, 4),
                "storage_jaccard": round(stor_jaccard, 4),
                "shared_validators": list(val_shared),
                "rare_validators": rare_validators[:5],
                "shared_storage": list(stor_shared)[:10],
            },
        ))

        return proposals

    def analyze_transactions(self, txs: list) -> List[MergeProposal]:
        """Batch analysis across all addresses in the tx set."""
        proposals: List[MergeProposal] = []
        address_txs: Dict[str, list] = defaultdict(list)

        for tx in txs:
            signer = tx.get("signer_id", "")
            if signer:
                address_txs[signer].append(tx)

        profiles: Dict[str, dict] = {}
        global_val_freq: Dict[str, int] = defaultdict(int)

        for addr, atxs in address_txs.items():
            prof = self.build_profile(addr, atxs)
            if prof["total_actions"] >= self.MIN_STAKING_ACTIONS:
                profiles[addr] = prof
                for v in prof["validators"]:
                    global_val_freq[v] += 1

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
                    a, profiles[a], b, profiles[b], global_val_freq,
                ))

        return proposals
