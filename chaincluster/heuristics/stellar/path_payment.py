"""Path Payment clustering heuristic for Stellar (XLM).

Stellar supports **path payments** -- a powerful feature that
atomically converts one asset to another through intermediate market
orders on the DEX.  There are two variants:

- ``path_payment_strict_receive`` -- sender specifies the exact amount
  the receiver gets; the network finds the cheapest route.
- ``path_payment_strict_send`` -- sender specifies the exact amount
  to send; the receiver gets whatever the route produces.

Forensic insight
----------------
Path payments are distinctive operations that reveal relationships:

1. **Direct path payment** -- If address A sends a path payment
   directly to address B (converting, say, USDC to XLM), there is a
   moderate probability they belong to the same entity moving value
   between personal wallets in different assets.

2. **Repeated path payment pairs** -- If A and B exchange path
   payments in both directions, the confidence increases significantly
   as this resembles internal treasury movements.

3. **Same path pattern** -- If two addresses both use the same unusual
   conversion path (e.g. ASSET_X -> ASSET_Y via the same rare
   intermediary), they may be using the same DEX strategy or bot.

Confidence levels
-----------------
- Single direct path payment between two addresses:  0.40 - 0.50
- Bidirectional path payments between two addresses:  0.55 - 0.65
- Shared unusual conversion path pattern:             0.40 - 0.50
"""

from collections import defaultdict
from typing import Dict, List, Set, Tuple

from chaincluster.heuristics.base import BaseHeuristic, MergeProposal

# Confidence constants
DIRECT_PATH_PAYMENT_BASE = 0.40
DIRECT_PATH_PAYMENT_MAX = 0.50
BIDIRECTIONAL_BASE = 0.55
BIDIRECTIONAL_MAX = 0.65
SHARED_PATH_PATTERN_BASE = 0.40
SHARED_PATH_PATTERN_MAX = 0.50

# Minimum payment amount (XLM equivalent) to consider -- filters out
# dust and airdrop-style spam
MIN_AMOUNT_THRESHOLD = 1.0


class PathPaymentHeuristic(BaseHeuristic):
    """Cluster Stellar addresses by path payment patterns.

    Examines path payment operations to identify direct payment
    relationships, bidirectional flows, and shared conversion path
    patterns.

    Parameters
    ----------
    min_amount : float, optional
        Minimum amount (in destination asset units) for a path payment
        to be considered.  Defaults to 1.0.
    """

    def __init__(self, min_amount: float = MIN_AMOUNT_THRESHOLD) -> None:
        self._min_amount = min_amount

    # ------------------------------------------------------------------ #
    # BaseHeuristic interface
    # ------------------------------------------------------------------ #

    @property
    def name(self) -> str:
        return "stellar_path_payment"

    @property
    def chain(self) -> str:
        return "stellar"

    @property
    def description(self) -> str:
        return (
            "Clusters Stellar addresses involved in path payment "
            "relationships -- direct payments, bidirectional flows, "
            "and shared conversion path patterns."
        )

    # ------------------------------------------------------------------ #
    # Single-transaction analysis
    # ------------------------------------------------------------------ #

    def analyze_transaction(self, tx: dict) -> List[MergeProposal]:
        """Analyze a single transaction for path payment signals.

        Can produce proposals for direct path payments within a single
        transaction (source -> destination).
        """
        proposals: List[MergeProposal] = []

        if not tx.get("success", True):
            return proposals

        for op in tx.get("operations", []):
            if op.get("type") != "path_payment":
                continue

            sender = op.get("from", op.get("source_account", ""))
            receiver = op.get("to", "")
            amount = op.get("amount", 0.0)

            if not sender or not receiver or sender == receiver:
                continue
            if amount < self._min_amount:
                continue

            confidence = min(
                DIRECT_PATH_PAYMENT_MAX,
                DIRECT_PATH_PAYMENT_BASE + 0.02 * min(amount / 1000.0, 5.0),
            )

            proposals.append(
                MergeProposal(
                    address_a=sender,
                    address_b=receiver,
                    confidence=round(confidence, 3),
                    heuristic=self.name,
                    tx_id=tx.get("txid", ""),
                    chain=self.chain,
                    reasoning=(
                        f"Path payment from {sender[:16]}... to "
                        f"{receiver[:16]}... converting "
                        f"{op.get('source_asset_code', 'XLM')} -> "
                        f"{op.get('asset_code', 'XLM')} "
                        f"(amount: {amount:.2f}) -- possible same entity "
                        f"moving value between wallets."
                    ),
                    metadata={
                        "pattern": "direct_path_payment",
                        "source_asset": op.get("source_asset_code", "XLM"),
                        "dest_asset": op.get("asset_code", "XLM"),
                        "amount": amount,
                        "source_amount": op.get("source_amount", 0.0),
                        "path": op.get("path", []),
                    },
                )
            )

        return proposals

    # ------------------------------------------------------------------ #
    # Batch analysis
    # ------------------------------------------------------------------ #

    def analyze_transactions(self, txs: list) -> List[MergeProposal]:
        """Analyze a batch of Stellar transactions for path payment patterns.

        Returns merge proposals from:
        1. Direct path payments (per-transaction)
        2. Bidirectional path payment detection
        3. Shared conversion path pattern detection
        """
        # Collect single-tx proposals
        proposals: List[MergeProposal] = []
        for tx in txs:
            proposals.extend(self.analyze_transaction(tx))

        # Detect bidirectional flows
        proposals.extend(self._detect_bidirectional(txs))

        # Detect shared path patterns
        proposals.extend(self._detect_shared_paths(txs))

        return proposals

    # ------------------------------------------------------------------ #
    # Bidirectional path payment detection
    # ------------------------------------------------------------------ #

    def _detect_bidirectional(self, txs: list) -> List[MergeProposal]:
        """Detect address pairs that exchange path payments in both directions.

        A -> B and B -> A path payments are a strong signal of same-entity
        control (internal treasury movements between wallets holding
        different assets).
        """
        # Track directed edges: (sender, receiver) -> list of tx info
        directed_edges: Dict[Tuple[str, str], List[dict]] = defaultdict(list)

        for tx in txs:
            if not tx.get("success", True):
                continue
            for op in tx.get("operations", []):
                if op.get("type") != "path_payment":
                    continue
                sender = op.get("from", op.get("source_account", ""))
                receiver = op.get("to", "")
                amount = op.get("amount", 0.0)
                if not sender or not receiver or sender == receiver:
                    continue
                if amount < self._min_amount:
                    continue
                directed_edges[(sender, receiver)].append({
                    "txid": tx.get("txid", ""),
                    "amount": amount,
                    "source_asset": op.get("source_asset_code", "XLM"),
                    "dest_asset": op.get("asset_code", "XLM"),
                    "block_time": tx.get("block_time"),
                })

        # Find bidirectional pairs
        proposals: List[MergeProposal] = []
        seen_pairs: Set[Tuple[str, str]] = set()

        for (a, b), a_to_b_txs in directed_edges.items():
            reverse_key = (b, a)
            if reverse_key not in directed_edges:
                continue

            pair = tuple(sorted((a, b)))
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)

            b_to_a_txs = directed_edges[reverse_key]
            total_txs = len(a_to_b_txs) + len(b_to_a_txs)

            confidence = min(
                BIDIRECTIONAL_MAX,
                BIDIRECTIONAL_BASE + 0.02 * min(total_txs - 2, 5),
            )

            ref_txid = a_to_b_txs[0]["txid"]

            proposals.append(
                MergeProposal(
                    address_a=pair[0],
                    address_b=pair[1],
                    confidence=round(confidence, 3),
                    heuristic=self.name,
                    tx_id=ref_txid,
                    chain=self.chain,
                    reasoning=(
                        f"Bidirectional path payments between "
                        f"{pair[0][:16]}... and {pair[1][:16]}... "
                        f"({len(a_to_b_txs)} + {len(b_to_a_txs)} txs) -- "
                        f"strong signal of same-entity treasury management."
                    ),
                    metadata={
                        "pattern": "bidirectional_path_payment",
                        "a_to_b_count": len(a_to_b_txs),
                        "b_to_a_count": len(b_to_a_txs),
                        "total_transactions": total_txs,
                    },
                )
            )

        return proposals

    # ------------------------------------------------------------------ #
    # Shared conversion path detection
    # ------------------------------------------------------------------ #

    def _detect_shared_paths(self, txs: list) -> List[MergeProposal]:
        """Detect addresses that use the same unusual conversion path.

        If two addresses both convert ASSET_X -> ASSET_Y via the same
        rare intermediary asset, they may be running the same strategy.
        """
        # Key: (source_asset, dest_asset, path_signature) -> set of addresses
        path_users: Dict[Tuple[str, str, str], Set[str]] = defaultdict(set)
        path_tx_refs: Dict[Tuple[str, str, str], str] = {}

        for tx in txs:
            if not tx.get("success", True):
                continue
            for op in tx.get("operations", []):
                if op.get("type") != "path_payment":
                    continue

                sender = op.get("from", op.get("source_account", ""))
                path = op.get("path", [])
                if not sender or not path:
                    continue

                source_asset = op.get("source_asset_code", "XLM")
                dest_asset = op.get("asset_code", "XLM")

                # Build a path signature from intermediate assets
                path_sig_parts = []
                for hop in path:
                    if isinstance(hop, dict):
                        code = hop.get("asset_code", "XLM")
                        issuer = hop.get("asset_issuer", "native")[:8]
                        path_sig_parts.append(f"{code}:{issuer}")
                    elif isinstance(hop, str):
                        path_sig_parts.append(hop)

                if not path_sig_parts:
                    continue

                path_sig = "->".join(path_sig_parts)
                key = (source_asset, dest_asset, path_sig)
                path_users[key].add(sender)
                if key not in path_tx_refs:
                    path_tx_refs[key] = tx.get("txid", "")

        # Generate proposals for paths used by multiple addresses
        proposals: List[MergeProposal] = []
        seen_pairs: Set[Tuple[str, str]] = set()

        for (src_asset, dst_asset, path_sig), users in path_users.items():
            if len(users) < 2:
                continue

            sorted_users = sorted(users)
            confidence = min(
                SHARED_PATH_PATTERN_MAX,
                SHARED_PATH_PATTERN_BASE + 0.02 * (len(users) - 2),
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
                            tx_id=path_tx_refs.get((src_asset, dst_asset, path_sig), ""),
                            chain=self.chain,
                            reasoning=(
                                f"Both addresses use the same path payment route: "
                                f"{src_asset} -> [{path_sig}] -> {dst_asset} -- "
                                f"possible shared strategy or bot."
                            ),
                            metadata={
                                "pattern": "shared_path_pattern",
                                "source_asset": src_asset,
                                "dest_asset": dst_asset,
                                "path_signature": path_sig,
                                "user_count": len(users),
                            },
                        )
                    )

        return proposals
