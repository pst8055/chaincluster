"""ASA Transfer clustering heuristic for Algorand.

Algorand Standard Assets (ASAs) are first-class tokens on the Algorand
blockchain.  Unlike most chains where tokens can be pushed to any
address, Algorand requires accounts to **opt in** to an ASA before they
can receive it.  This opt-in is an explicit ``asset-transfer`` (axfer)
transaction where the sender and receiver are the same account with
amount = 0.

Forensic insight
----------------
1. **Rare ASA holdings** -- If two addresses both hold or opt into a
   rare ASA (low total supply, few holders, or an NFT), they are
   more likely to be controlled by the same entity.

2. **Direct ASA transfers** -- When address A sends an ASA directly
   to address B, this indicates a direct relationship.  The strength
   of the signal depends on the rarity of the asset and whether the
   transfer is reciprocal.

3. **Opt-in timing** -- Two addresses opting into the same rare ASA
   within a short time window suggests coordinated action.

Confidence levels
-----------------
- Shared rare ASA holding (NFT / < 100 holders):  0.55 - 0.70
- Shared uncommon ASA (100 - 1,000 holders):       0.40 - 0.55
- Direct ASA transfer between addresses:           0.50 - 0.65
- Coordinated opt-in timing (< 1 hour):            0.45 - 0.60
"""

from collections import defaultdict
from typing import Dict, List, Set, Tuple

from chaincluster.heuristics.base import BaseHeuristic, MergeProposal

# Confidence constants
RARE_ASA_BASE = 0.55
RARE_ASA_MAX = 0.70
UNCOMMON_ASA_BASE = 0.40
UNCOMMON_ASA_MAX = 0.55
DIRECT_TRANSFER_BASE = 0.50
DIRECT_TRANSFER_MAX = 0.65
COORDINATED_OPTIN_BASE = 0.45
COORDINATED_OPTIN_MAX = 0.60

# Rarity thresholds
RARE_HOLDER_THRESHOLD = 100
UNCOMMON_HOLDER_THRESHOLD = 1_000

# Time window for coordinated opt-in (seconds)
OPTIN_TIME_WINDOW = 3600  # 1 hour

# Well-known widely-held ASAs to exclude (USDC, USDT, etc.)
COMMON_ASSET_IDS: Set[int] = {
    31566704,   # USDC
    312769,     # USDT (Tether)
    386192725,  # goETH
    386195940,  # goBTC
    793124631,  # ALGO/USDC LP (Pact)
    818179690,  # AF-POOL (Algofi)
    287867876,  # OPUL
    226701642,  # YLDY (Yieldly)
    470842789,  # DEFLY
    283820866,  # XET
    27165954,   # PLANETS
    444035862,  # STBL2
}


class ASATransferHeuristic(BaseHeuristic):
    """Cluster Algorand addresses by ASA transfer and opt-in patterns.

    Examines asset-transfer (axfer) transactions to identify shared
    rare ASA holdings, direct transfers, and coordinated opt-in timing.

    Parameters
    ----------
    common_asset_ids : set, optional
        Override the default set of widely-held ASA IDs to exclude.
    holder_counts : dict, optional
        Mapping of asset_id to estimated holder counts.
    """

    def __init__(
        self,
        common_asset_ids: Set[int] | None = None,
        holder_counts: Dict[int, int] | None = None,
    ) -> None:
        self._common_assets = common_asset_ids or COMMON_ASSET_IDS
        self._holder_counts = holder_counts or {}

    @property
    def name(self) -> str:
        return "algorand_asa_transfer"

    @property
    def chain(self) -> str:
        return "algorand"

    @property
    def description(self) -> str:
        return (
            "Clusters Algorand addresses by shared rare ASA holdings, "
            "direct ASA transfers, and coordinated opt-in patterns."
        )

    def analyze_transaction(self, tx: dict) -> List[MergeProposal]:
        """Analyze a single transaction for direct ASA transfer signals."""
        proposals: List[MergeProposal] = []

        if tx.get("tx_type") != "asset_transfer":
            return proposals

        axfer = tx.get("asset_transfer")
        if not axfer:
            return proposals

        sender = tx.get("sender", "")
        receiver = axfer.get("receiver", "")
        amount = axfer.get("amount", 0)
        asset_id = axfer.get("asset_id", 0)

        # Skip opt-in transactions (sender == receiver, amount == 0)
        if sender == receiver or amount == 0:
            return proposals

        # Skip common assets
        if asset_id in self._common_assets:
            return proposals

        if not sender or not receiver:
            return proposals

        holder_count = self._holder_counts.get(asset_id, 500)
        if holder_count < RARE_HOLDER_THRESHOLD:
            base_conf = DIRECT_TRANSFER_BASE + 0.10
        elif holder_count < UNCOMMON_HOLDER_THRESHOLD:
            base_conf = DIRECT_TRANSFER_BASE + 0.05
        else:
            base_conf = DIRECT_TRANSFER_BASE

        confidence = min(DIRECT_TRANSFER_MAX, base_conf)

        proposals.append(
            MergeProposal(
                address_a=sender,
                address_b=receiver,
                confidence=round(confidence, 3),
                heuristic=self.name,
                tx_id=tx.get("txid", ""),
                chain=self.chain,
                reasoning=(
                    f"Direct ASA transfer of asset {asset_id} "
                    f"(amount: {amount}) from {sender[:16]}... to "
                    f"{receiver[:16]}... -- possible same-entity movement."
                ),
                metadata={
                    "pattern": "direct_asa_transfer",
                    "asset_id": asset_id,
                    "amount": amount,
                    "estimated_holders": holder_count,
                },
            )
        )

        return proposals

    def analyze_transactions(self, txs: list) -> List[MergeProposal]:
        """Analyze a batch of Algorand transactions for ASA patterns.

        Returns merge proposals from:
        1. Direct ASA transfers (per-transaction)
        2. Shared rare ASA opt-in detection
        3. Coordinated opt-in timing
        """
        proposals: List[MergeProposal] = []

        # Per-transaction analysis
        for tx in txs:
            proposals.extend(self.analyze_transaction(tx))

        # Batch: shared rare ASA opt-ins
        proposals.extend(self._detect_shared_optins(txs))

        # Batch: coordinated opt-in timing
        proposals.extend(self._detect_coordinated_optins(txs))

        return proposals

    def _detect_shared_optins(self, txs: list) -> List[MergeProposal]:
        """Find addresses that opt into the same rare ASAs."""
        # asset_id -> set of addresses that opted in
        optin_map: Dict[int, Set[str]] = defaultdict(set)
        optin_tx_refs: Dict[int, str] = {}

        for tx in txs:
            if tx.get("tx_type") != "asset_transfer":
                continue
            axfer = tx.get("asset_transfer")
            if not axfer:
                continue

            sender = tx.get("sender", "")
            receiver = axfer.get("receiver", "")
            amount = axfer.get("amount", 0)
            asset_id = axfer.get("asset_id", 0)

            # Opt-in: sender == receiver, amount == 0
            if sender == receiver and amount == 0 and sender:
                if asset_id in self._common_assets:
                    continue
                optin_map[asset_id].add(sender)
                if asset_id not in optin_tx_refs:
                    optin_tx_refs[asset_id] = tx.get("txid", "")

        proposals: List[MergeProposal] = []
        seen_pairs: Set[Tuple[str, str]] = set()

        for asset_id, addresses in optin_map.items():
            if len(addresses) < 2:
                continue

            holder_count = self._holder_counts.get(asset_id, len(addresses) * 20)
            if holder_count < RARE_HOLDER_THRESHOLD:
                base_conf, max_conf = RARE_ASA_BASE, RARE_ASA_MAX
                rarity = "rare"
            elif holder_count < UNCOMMON_HOLDER_THRESHOLD:
                base_conf, max_conf = UNCOMMON_ASA_BASE, UNCOMMON_ASA_MAX
                rarity = "uncommon"
            else:
                continue

            sorted_addrs = sorted(addresses)
            for i in range(len(sorted_addrs)):
                for j in range(i + 1, len(sorted_addrs)):
                    pair = (sorted_addrs[i], sorted_addrs[j])
                    if pair in seen_pairs:
                        continue
                    seen_pairs.add(pair)

                    confidence = min(max_conf, base_conf + 0.02 * (len(addresses) - 2))

                    proposals.append(
                        MergeProposal(
                            address_a=pair[0],
                            address_b=pair[1],
                            confidence=round(confidence, 3),
                            heuristic=self.name,
                            tx_id=optin_tx_refs.get(asset_id, ""),
                            chain=self.chain,
                            reasoning=(
                                f"Both addresses opted into {rarity} ASA "
                                f"{asset_id} (~{holder_count} holders) -- "
                                f"possible same entity."
                            ),
                            metadata={
                                "pattern": "shared_asa_optin",
                                "asset_id": asset_id,
                                "rarity": rarity,
                                "estimated_holders": holder_count,
                                "optin_count": len(addresses),
                            },
                        )
                    )

        return proposals

    def _detect_coordinated_optins(self, txs: list) -> List[MergeProposal]:
        """Detect addresses that opt into the same ASA within a short time window."""
        # asset_id -> list of (address, block_time, txid)
        optin_times: Dict[int, List[Tuple[str, int, str]]] = defaultdict(list)

        for tx in txs:
            if tx.get("tx_type") != "asset_transfer":
                continue
            axfer = tx.get("asset_transfer")
            if not axfer:
                continue

            sender = tx.get("sender", "")
            receiver = axfer.get("receiver", "")
            amount = axfer.get("amount", 0)
            asset_id = axfer.get("asset_id", 0)
            block_time = tx.get("block_time")

            if sender == receiver and amount == 0 and sender and block_time:
                if asset_id in self._common_assets:
                    continue
                optin_times[asset_id].append((sender, block_time, tx.get("txid", "")))

        proposals: List[MergeProposal] = []
        seen_pairs: Set[Tuple[str, str]] = set()

        for asset_id, entries in optin_times.items():
            if len(entries) < 2:
                continue

            # Sort by time
            entries.sort(key=lambda x: x[1])

            for i in range(len(entries)):
                for j in range(i + 1, len(entries)):
                    addr_a, time_a, txid_a = entries[i]
                    addr_b, time_b, txid_b = entries[j]

                    if addr_a == addr_b:
                        continue

                    time_delta = abs(time_b - time_a)
                    if time_delta > OPTIN_TIME_WINDOW:
                        break  # sorted, so all subsequent will be > window

                    pair = tuple(sorted((addr_a, addr_b)))
                    if pair in seen_pairs:
                        continue
                    seen_pairs.add(pair)

                    time_factor = 1.0 - (time_delta / OPTIN_TIME_WINDOW)
                    confidence = (
                        COORDINATED_OPTIN_BASE
                        + time_factor * (COORDINATED_OPTIN_MAX - COORDINATED_OPTIN_BASE)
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
                                f"Both addresses opted into ASA {asset_id} "
                                f"within {time_delta}s of each other -- "
                                f"possible coordinated action."
                            ),
                            metadata={
                                "pattern": "coordinated_optin",
                                "asset_id": asset_id,
                                "time_delta_seconds": time_delta,
                            },
                        )
                    )

        return proposals
