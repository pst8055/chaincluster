"""Token Association clustering heuristic for Hedera Hashgraph.

On Hedera, accounts must explicitly **associate** with an HTS (Hedera
Token Service) token before they can receive it.  This is analogous to
Stellar trustlines or Algorand ASA opt-ins.  The association is recorded
on-ledger via a ``TOKENASSOCIATE`` transaction.

Forensic insight
----------------
1. **Shared rare token association** -- If two accounts both associate
   with the same rare/niche HTS token (low holder count), they are
   more likely to belong to the same entity.

2. **Association timing** -- Two accounts associating with the same
   token within a short time window suggests coordinated action by
   the same user.

3. **Token transfer after association** -- A direct HTS token transfer
   between two recently-associated accounts is a stronger signal.

Confidence levels
-----------------
- Shared rare token association (<100 holders):   0.45 - 0.60
- Shared uncommon token (100-1000 holders):        0.35 - 0.45
- Coordinated association timing:                  0.40 - 0.55

Common tokens excluded
----------------------
Major tokens like HBAR-wrapped assets, USDC, USDT, and widely-held
ecosystem tokens are excluded from analysis.
"""

from collections import defaultdict
from typing import Dict, List, Set, Tuple

from chaincluster.heuristics.base import BaseHeuristic, MergeProposal

# Confidence constants
RARE_TOKEN_BASE = 0.45
RARE_TOKEN_MAX = 0.60
UNCOMMON_TOKEN_BASE = 0.35
UNCOMMON_TOKEN_MAX = 0.45
COORDINATED_ASSOC_BASE = 0.40
COORDINATED_ASSOC_MAX = 0.55

# Rarity thresholds
RARE_HOLDER_THRESHOLD = 100
UNCOMMON_HOLDER_THRESHOLD = 1_000

# Time window for coordinated association (seconds)
ASSOC_TIME_WINDOW = 3600  # 1 hour

# Well-known widely-held token IDs to exclude
COMMON_TOKEN_IDS: Set[str] = {
    "0.0.456858",    # USDC
    "0.0.786931",    # USDC (bridged)
    "0.0.1456986",   # USDT
    "0.0.731861",    # HBARX
    "0.0.1062296",   # DOVU
    "0.0.834116",    # GRELF
    "0.0.1159076",   # PACK
    "0.0.968069",    # SAUCE (SaucerSwap)
    "0.0.1460200",   # KARATE
    "0.0.786931",    # WHBAR
}


class TokenAssociationHeuristic(BaseHeuristic):
    """Cluster Hedera accounts by shared HTS token association patterns.

    Examines TOKENASSOCIATE transactions and account token holdings
    to identify shared rare token associations.

    Parameters
    ----------
    common_token_ids : set, optional
        Override the default set of widely-held token IDs to exclude.
    holder_counts : dict, optional
        Mapping of token_id to estimated holder counts.
    """

    def __init__(
        self,
        common_token_ids: Set[str] | None = None,
        holder_counts: Dict[str, int] | None = None,
    ) -> None:
        self._common_tokens = common_token_ids or COMMON_TOKEN_IDS
        self._holder_counts = holder_counts or {}

    @property
    def name(self) -> str:
        return "hedera_token_association"

    @property
    def chain(self) -> str:
        return "hedera"

    @property
    def description(self) -> str:
        return (
            "Clusters Hedera accounts that share token associations "
            "for rare or unusual HTS tokens, indicating a possible "
            "common entity."
        )

    def analyze_transaction(self, tx: dict) -> List[MergeProposal]:
        """Single-transaction analysis.  Token association correlation
        requires batch analysis.  Returns ``[]``."""
        return []

    def analyze_transactions(self, txs: list) -> List[MergeProposal]:
        """Analyze a batch of Hedera transactions for token association patterns.

        Returns merge proposals from:
        1. Shared rare token associations
        2. Coordinated association timing
        3. Direct token transfer after association
        """
        proposals: List[MergeProposal] = []
        proposals.extend(self._detect_shared_associations(txs))
        proposals.extend(self._detect_coordinated_timing(txs))
        proposals.extend(self._detect_transfer_after_association(txs))
        return proposals

    def _detect_shared_associations(self, txs: list) -> List[MergeProposal]:
        """Find accounts that associate with the same rare tokens."""
        # token_id -> set of accounts that associated
        assoc_map: Dict[str, Set[str]] = defaultdict(set)
        assoc_tx_refs: Dict[str, str] = {}

        for tx in txs:
            if tx.get("tx_type") != "token_associate":
                continue
            if not tx.get("success", True):
                continue

            sender = tx.get("sender", "")
            entity_id = tx.get("metadata", {}).get("entity_id", "")

            if not sender:
                continue

            # Extract token IDs from the transaction
            # The entity_id in a TOKENASSOCIATE is the token being associated
            if entity_id and entity_id not in self._common_tokens:
                assoc_map[entity_id].add(sender)
                if entity_id not in assoc_tx_refs:
                    assoc_tx_refs[entity_id] = tx.get("txid", "")

            # Also check token_transfers for associated tokens
            for tt in tx.get("token_transfers", []):
                token_id = tt.get("token_id", "")
                account = tt.get("account", "")
                if token_id and account and token_id not in self._common_tokens:
                    assoc_map[token_id].add(account)

        proposals: List[MergeProposal] = []
        seen_pairs: Set[Tuple[str, str]] = set()

        for token_id, accounts in assoc_map.items():
            if len(accounts) < 2:
                continue

            holder_count = self._holder_counts.get(token_id, len(accounts) * 20)

            if holder_count < RARE_HOLDER_THRESHOLD:
                base_conf, max_conf = RARE_TOKEN_BASE, RARE_TOKEN_MAX
                rarity = "rare"
            elif holder_count < UNCOMMON_HOLDER_THRESHOLD:
                base_conf, max_conf = UNCOMMON_TOKEN_BASE, UNCOMMON_TOKEN_MAX
                rarity = "uncommon"
            else:
                continue

            sorted_accounts = sorted(accounts)
            confidence = min(max_conf, base_conf + 0.03 * (len(accounts) - 2))

            for i in range(len(sorted_accounts)):
                for j in range(i + 1, len(sorted_accounts)):
                    pair = (sorted_accounts[i], sorted_accounts[j])
                    if pair in seen_pairs:
                        continue
                    seen_pairs.add(pair)

                    proposals.append(
                        MergeProposal(
                            address_a=pair[0],
                            address_b=pair[1],
                            confidence=round(confidence, 3),
                            heuristic=self.name,
                            tx_id=assoc_tx_refs.get(token_id, ""),
                            chain=self.chain,
                            reasoning=(
                                f"Both accounts associated with {rarity} "
                                f"HTS token {token_id} (~{holder_count} holders)."
                            ),
                            metadata={
                                "pattern": "shared_token_association",
                                "token_id": token_id,
                                "rarity": rarity,
                                "estimated_holders": holder_count,
                                "associator_count": len(accounts),
                            },
                        )
                    )

        return proposals

    def _detect_coordinated_timing(self, txs: list) -> List[MergeProposal]:
        """Detect accounts associating with the same token within a short window."""
        # token_id -> list of (account, block_time, txid)
        assoc_times: Dict[str, List[Tuple[str, int, str]]] = defaultdict(list)

        for tx in txs:
            if tx.get("tx_type") != "token_associate":
                continue
            if not tx.get("success", True):
                continue

            sender = tx.get("sender", "")
            block_time = tx.get("block_time")
            entity_id = tx.get("metadata", {}).get("entity_id", "")

            if not sender or block_time is None:
                continue
            if entity_id and entity_id not in self._common_tokens:
                assoc_times[entity_id].append((sender, block_time, tx.get("txid", "")))

        proposals: List[MergeProposal] = []
        seen_pairs: Set[Tuple[str, str]] = set()

        for token_id, entries in assoc_times.items():
            if len(entries) < 2:
                continue

            entries.sort(key=lambda x: x[1])

            for i in range(len(entries)):
                for j in range(i + 1, len(entries)):
                    addr_a, time_a, txid_a = entries[i]
                    addr_b, time_b, txid_b = entries[j]

                    if addr_a == addr_b:
                        continue

                    time_delta = abs(time_b - time_a)
                    if time_delta > ASSOC_TIME_WINDOW:
                        break

                    pair = tuple(sorted((addr_a, addr_b)))
                    if pair in seen_pairs:
                        continue
                    seen_pairs.add(pair)

                    time_factor = 1.0 - (time_delta / ASSOC_TIME_WINDOW)
                    confidence = (
                        COORDINATED_ASSOC_BASE
                        + time_factor * (COORDINATED_ASSOC_MAX - COORDINATED_ASSOC_BASE)
                    )

                    proposals.append(
                        MergeProposal(
                            address_a=pair[0],
                            address_b=pair[1],
                            confidence=round(confidence, 3),
                            heuristic=self.name,
                            tx_id=txid_a,
                            chain=self.chain,
                            reasoning=(
                                f"Both accounts associated with token {token_id} "
                                f"within {time_delta}s -- coordinated action."
                            ),
                            metadata={
                                "pattern": "coordinated_association",
                                "token_id": token_id,
                                "time_delta_seconds": time_delta,
                            },
                        )
                    )

        return proposals

    def _detect_transfer_after_association(self, txs: list) -> List[MergeProposal]:
        """Detect direct token transfers between recently-associated accounts."""
        proposals: List[MergeProposal] = []
        seen_pairs: Set[Tuple[str, str]] = set()

        for tx in txs:
            if tx.get("tx_type") != "token_transfer":
                continue
            if not tx.get("success", True):
                continue

            for tt in tx.get("token_transfers", []):
                token_id = tt.get("token_id", "")
                account = tt.get("account", "")
                amount = tt.get("amount", 0)

                if token_id in self._common_tokens:
                    continue
                if not account or amount == 0:
                    continue

                sender = tx.get("sender", "")
                if not sender or sender == account:
                    continue

                pair = tuple(sorted((sender, account)))
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)

                proposals.append(
                    MergeProposal(
                        address_a=pair[0],
                        address_b=pair[1],
                        confidence=round(0.50, 3),
                        heuristic=self.name,
                        tx_id=tx.get("txid", ""),
                        chain=self.chain,
                        reasoning=(
                            f"Direct HTS token transfer of {token_id} "
                            f"between {sender[:12]}... and {account[:12]}..."
                        ),
                        metadata={
                            "pattern": "token_transfer_after_association",
                            "token_id": token_id,
                            "amount": amount,
                        },
                    )
                )

        return proposals
