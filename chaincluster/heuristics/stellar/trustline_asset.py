"""Trustline/Asset clustering heuristic for Stellar (XLM).

On the Stellar network, accounts must explicitly **trust** an asset
issuer before they can hold tokens of that asset.  This creates a
deliberate, user-initiated action (a ``change_trust`` operation) that
leaves a permanent on-ledger record.

Forensic insight
----------------
Common assets like USDC (issued by Centre/Circle) are held by
millions of accounts and provide no clustering signal.  However,
**rare or niche assets** -- micro-cap tokens, testnet tokens, tokens
issued by small projects, or custom assets for payroll -- are held by
very few accounts.  When two addresses both trust the same rare asset
issuer, it is a weak-to-moderate signal that they may belong to the
same entity or be part of the same organisation.

Scoring
-------
The confidence is inversely proportional to how common the asset is:

- Extremely rare asset (< 100 holders):  0.45 - 0.55
- Rare asset (100 - 1,000 holders):      0.35 - 0.45
- Uncommon asset (1,000 - 10,000):        0.30 - 0.35
- Common asset (> 10,000 holders):        skipped (no signal)

Multiple shared rare trustlines compound the confidence up to a cap
of 0.55.

Common assets filter
--------------------
A built-in set of well-known, widely-held asset codes is excluded
from analysis.  This set can be overridden at construction time.
"""

from collections import defaultdict
from typing import Dict, List, Set, Tuple

from chaincluster.heuristics.base import BaseHeuristic, MergeProposal

# ---------------------------------------------------------------------------
# Common / widely-held assets to exclude (no signal)
# ---------------------------------------------------------------------------

COMMON_ASSET_CODES: Set[str] = {
    "USDC", "USDT", "SHX", "AQUA", "yXLM", "EURT", "RMT",
    "SLT", "MOBI", "XCN", "ETH", "BTC", "ARST", "GRAT",
    "LSP", "WXT", "DOGET", "BTCLN", "NUNA", "PYBC",
}

# Thresholds for asset rarity (estimated holder counts)
RARITY_THRESHOLDS = {
    "extremely_rare": 100,     # < 100 holders
    "rare": 1_000,             # < 1,000 holders
    "uncommon": 10_000,        # < 10,000 holders
}

# Confidence tiers by rarity
CONFIDENCE_TIERS = {
    "extremely_rare": (0.45, 0.55),
    "rare": (0.35, 0.45),
    "uncommon": (0.30, 0.35),
}

# Maximum confidence from trustline overlap alone
MAX_TRUSTLINE_CONFIDENCE = 0.55


class TrustlineAssetHeuristic(BaseHeuristic):
    """Cluster Stellar addresses by shared trustline patterns.

    Examines ``change_trust`` operations and account balance data to
    identify addresses that share trustlines for rare/unusual assets.

    Parameters
    ----------
    common_assets : set, optional
        Override the default set of common asset codes to exclude.
    holder_counts : dict, optional
        A mapping of ``(asset_code, asset_issuer)`` to estimated holder
        counts.  When not provided, holder count is inferred from the
        transaction batch (less accurate but works offline).
    """

    def __init__(
        self,
        common_assets: Set[str] | None = None,
        holder_counts: Dict[Tuple[str, str], int] | None = None,
    ) -> None:
        self._common_assets = common_assets or COMMON_ASSET_CODES
        self._holder_counts = holder_counts or {}

    # ------------------------------------------------------------------ #
    # BaseHeuristic interface
    # ------------------------------------------------------------------ #

    @property
    def name(self) -> str:
        return "stellar_trustline_asset"

    @property
    def chain(self) -> str:
        return "stellar"

    @property
    def description(self) -> str:
        return (
            "Clusters Stellar addresses that share trustlines for "
            "rare or unusual assets, indicating a possible common "
            "entity or organisation."
        )

    # ------------------------------------------------------------------ #
    # Single-transaction analysis
    # ------------------------------------------------------------------ #

    def analyze_transaction(self, tx: dict) -> List[MergeProposal]:
        """Trustline correlation requires batch analysis.  Returns ``[]``."""
        return []

    # ------------------------------------------------------------------ #
    # Batch analysis -- primary entry point
    # ------------------------------------------------------------------ #

    def analyze_transactions(self, txs: list) -> List[MergeProposal]:
        """Analyze a batch of Stellar transactions for trustline overlap.

        Scans for ``change_trust`` operations and groups addresses by
        the assets they trust.  Proposes merges for addresses sharing
        rare asset trustlines.
        """
        # Step 1: Build asset -> set of trustor addresses mapping
        asset_trustors: Dict[Tuple[str, str], Set[str]] = defaultdict(set)
        asset_tx_refs: Dict[Tuple[str, str], str] = {}  # first txid reference

        for tx in txs:
            if not tx.get("success", True):
                continue

            for op in tx.get("operations", []):
                if op.get("type") != "change_trust":
                    continue

                asset_code = op.get("asset_code", "")
                asset_issuer = op.get("asset_issuer", "")
                trustor = op.get("trustor", op.get("source_account", ""))
                limit_val = op.get("limit", 0.0)

                if not asset_code or not asset_issuer or not trustor:
                    continue

                # Skip common/widely-held assets
                if asset_code.upper() in self._common_assets:
                    continue

                # A limit of 0 means the trustline is being removed
                if limit_val == 0.0:
                    continue

                asset_key = (asset_code, asset_issuer)
                asset_trustors[asset_key].add(trustor)

                if asset_key not in asset_tx_refs:
                    asset_tx_refs[asset_key] = tx.get("txid", "")

        # Step 2: Generate proposals for shared rare trustlines
        proposals: List[MergeProposal] = []
        seen_pairs: Set[Tuple[str, str]] = set()

        for asset_key, trustors in asset_trustors.items():
            if len(trustors) < 2:
                continue

            asset_code, asset_issuer = asset_key
            holder_count = self._get_holder_count(asset_key, len(trustors))
            rarity = self._classify_rarity(holder_count)

            if rarity is None:
                # Too common, skip
                continue

            base_conf, max_conf = CONFIDENCE_TIERS[rarity]
            sorted_trustors = sorted(trustors)

            for i in range(len(sorted_trustors)):
                for j in range(i + 1, len(sorted_trustors)):
                    pair = (sorted_trustors[i], sorted_trustors[j])
                    if pair in seen_pairs:
                        continue
                    seen_pairs.add(pair)

                    # Scale confidence by overlap (more shared rare assets
                    # between the same pair = higher confidence)
                    confidence = min(max_conf, base_conf + 0.02)

                    proposals.append(
                        MergeProposal(
                            address_a=pair[0],
                            address_b=pair[1],
                            confidence=round(confidence, 3),
                            heuristic=self.name,
                            tx_id=asset_tx_refs.get(asset_key, ""),
                            chain=self.chain,
                            reasoning=(
                                f"Both addresses trust the {rarity.replace('_', ' ')} "
                                f"asset {asset_code} (issuer: {asset_issuer[:16]}...) "
                                f"with ~{holder_count} estimated holders."
                            ),
                            metadata={
                                "pattern": "shared_trustline",
                                "asset_code": asset_code,
                                "asset_issuer": asset_issuer,
                                "rarity": rarity,
                                "estimated_holders": holder_count,
                                "trustor_count_in_batch": len(trustors),
                            },
                        )
                    )

        # Step 3: Compound confidence for address pairs sharing multiple rare trustlines
        proposals = self._compound_multi_asset_pairs(proposals)

        return proposals

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #

    def _get_holder_count(
        self, asset_key: Tuple[str, str], batch_count: int
    ) -> int:
        """Return the estimated holder count for an asset.

        Uses the pre-loaded holder counts mapping if available;
        otherwise estimates from the batch count (assumes the batch
        is a 1-10% sample of all holders).
        """
        if asset_key in self._holder_counts:
            return self._holder_counts[asset_key]
        # Heuristic: batch count * 20 as a rough estimate
        return max(batch_count * 20, batch_count)

    def _classify_rarity(self, holder_count: int) -> str | None:
        """Classify an asset by its rarity tier.

        Returns None if the asset is too common (> 10,000 holders).
        """
        if holder_count < RARITY_THRESHOLDS["extremely_rare"]:
            return "extremely_rare"
        if holder_count < RARITY_THRESHOLDS["rare"]:
            return "rare"
        if holder_count < RARITY_THRESHOLDS["uncommon"]:
            return "uncommon"
        return None

    def _compound_multi_asset_pairs(
        self, proposals: List[MergeProposal]
    ) -> List[MergeProposal]:
        """Boost confidence for address pairs that share multiple rare trustlines.

        If the same pair appears in multiple proposals (different assets),
        keep only the highest-confidence proposal and bump it.
        """
        pair_proposals: Dict[Tuple[str, str], List[MergeProposal]] = defaultdict(list)
        for p in proposals:
            pair_key = tuple(sorted((p.address_a, p.address_b)))
            pair_proposals[pair_key].append(p)

        result: List[MergeProposal] = []
        for pair_key, pair_list in pair_proposals.items():
            if len(pair_list) == 1:
                result.append(pair_list[0])
                continue

            # Multiple shared rare assets -- compound confidence
            best = max(pair_list, key=lambda p: p.confidence)
            bonus = 0.03 * (len(pair_list) - 1)
            compounded = min(MAX_TRUSTLINE_CONFIDENCE, best.confidence + bonus)

            asset_codes = [
                p.metadata.get("asset_code", "?") for p in pair_list
            ]

            result.append(
                MergeProposal(
                    address_a=best.address_a,
                    address_b=best.address_b,
                    confidence=round(compounded, 3),
                    heuristic=self.name,
                    tx_id=best.tx_id,
                    chain=self.chain,
                    reasoning=(
                        f"Both addresses share {len(pair_list)} rare trustlines "
                        f"({', '.join(asset_codes)}), compounding confidence."
                    ),
                    metadata={
                        "pattern": "multi_trustline_compound",
                        "shared_asset_count": len(pair_list),
                        "asset_codes": asset_codes,
                        "individual_confidences": [
                            round(p.confidence, 3) for p in pair_list
                        ],
                    },
                )
            )

        return result
