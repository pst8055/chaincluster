"""Output-merging heuristic for Monero clustering.

IMPORTANT -- PROBABILISTIC ANALYSIS DISCLAIMER
-----------------------------------------------
Monero analysis is inherently probabilistic and **significantly less
reliable** than Bitcoin or Ethereum clustering.  This heuristic operates
under multiple layers of uncertainty and produces *very weak* hypotheses.

Results from this heuristic should:
- Always be accompanied by explicit confidence intervals (typically 0.15-0.35)
- Never be presented as deterministic findings
- Be treated as preliminary hypotheses requiring substantial corroboration

Theoretical basis
-----------------
In Monero, when a transaction has multiple inputs, **all real spends must
belong to the same wallet**.  This is a protocol-level constraint: the
transaction signer must possess the private keys for every input.

Each input is hidden within a ring of decoys (currently 16 members).  The
real spend is one of the ring members, but we do not know which one.
However:

1. **Intra-transaction constraint**: If we can probabilistically identify
   the real spend in each ring (using the newest-member heuristic from
   ``ring_analysis.py``), then those identified outputs are all controlled
   by the same wallet.

2. **Cross-transaction linking**: If probable real spends from *different*
   transactions point to outputs from a single earlier transaction, this
   suggests the spenders may have received funds from the same source.
   This is a very weak signal, as many wallets receive outputs from
   popular services (exchanges, mining pools, etc.).

The confidence is intentionally very low (0.15-0.35) because each layer
of probabilistic reasoning compounds the uncertainty.

References
----------
- Moser et al., "An Empirical Analysis of Traceability in the Monero
  Blockchain" (2018)
- Kumar et al., "A Traceability Analysis of Monero's Blockchain" (2017)
"""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import List, Optional

from chaincluster.heuristics.base import BaseHeuristic, MergeProposal
from chaincluster.privacy.monero_analysis import MoneroAnalyzer

logger = logging.getLogger(__name__)


class OutputMergingHeuristic(BaseHeuristic):
    """Output-merging heuristic for probabilistic Monero wallet clustering.

    This heuristic exploits the fact that all inputs in a Monero transaction
    must belong to the same wallet, combined with the probabilistic
    identification of real spends within each ring.

    **Two modes of operation:**

    1. **Intra-transaction** (``analyze_transaction``): Within a single
       multi-input transaction, identify probable real spends and link the
       source outputs as belonging to the same wallet.

    2. **Cross-transaction** (``analyze_transaction_set``): Across multiple
       transactions, if probable real spends from different transactions
       point to outputs from a common earlier transaction, weakly link the
       spending transactions.

    **Confidence range: 0.15 -- 0.35**

    This is intentionally very low because:
    - The real spend identification itself is only ~80% accurate.
    - Multiple layers of probabilistic reasoning compound uncertainty.
    - Cross-transaction linking adds further ambiguity.

    Parameters
    ----------
    analyzer :
        An instance of :class:`MoneroAnalyzer` for spend-probability
        estimation.  If not provided, a new instance is created.
    """

    # Confidence bounds -- intentionally very low due to compounded uncertainty.
    MIN_CONFIDENCE = 0.15
    MAX_CONFIDENCE = 0.35

    # Minimum probability for a ring member to be considered the real spend.
    SPEND_THRESHOLD = 0.50

    def __init__(self, analyzer: Optional[MoneroAnalyzer] = None) -> None:
        self._analyzer = analyzer or MoneroAnalyzer()

    # ------------------------------------------------------------------
    # BaseHeuristic interface
    # ------------------------------------------------------------------

    @property
    def name(self) -> str:
        return "monero_output_merging"

    @property
    def chain(self) -> str:
        return "monero"

    @property
    def description(self) -> str:
        return (
            "Probabilistic linking of Monero outputs based on the constraint "
            "that all inputs in a transaction share a wallet, combined with "
            "ring-member spend estimation. Confidence is very low (0.15-0.35) "
            "due to multiple layers of uncertainty in Monero's privacy model."
        )

    # ------------------------------------------------------------------
    # Core analysis: intra-transaction
    # ------------------------------------------------------------------

    def analyze_transaction(self, tx: dict) -> List[MergeProposal]:
        """Analyze a single Monero transaction for output-merging signals.

        For a transaction with N inputs (N >= 2), all real spends belong
        to the same wallet.  We estimate the probable real spend for each
        input, then propose that the *source outputs* (the outputs being
        spent) are controlled by the same entity.

        This is subtly different from ``RingAnalysisHeuristic``: that
        heuristic links the *input references* within a transaction.  This
        heuristic links the *source outputs* that were spent, which can
        then be traced back to the transactions that created them.

        Parameters
        ----------
        tx : dict
            A normalised Monero transaction from the MoneroAdapter.

        Returns
        -------
        list[MergeProposal]
            Zero or more weak merge proposals.
        """
        txid = tx.get("txid", "")
        ring_sets = tx.get("ring_members", [])
        key_images = tx.get("key_images", [])
        block_height = tx.get("block_height")

        if len(ring_sets) < 2:
            return []

        # Identify probable real spends for each input.
        probable_spends = self._identify_probable_spends(
            ring_sets, block_height
        )

        if len(probable_spends) < 2:
            return []

        # Extract the source-output references (the outputs being consumed).
        source_outputs: list[dict] = []
        for input_idx in sorted(probable_spends.keys()):
            spend = probable_spends[input_idx]
            source_outputs.append({
                "input_index": input_idx,
                "output_ref": self._make_output_ref(spend),
                "probability": spend["probability"],
                "key_image": (
                    key_images[input_idx]
                    if input_idx < len(key_images)
                    else "unknown"
                ),
                **spend,
            })

        # Propose merges between all pairs of source outputs.
        proposals: List[MergeProposal] = []

        for i in range(len(source_outputs)):
            for j in range(i + 1, len(source_outputs)):
                src_a = source_outputs[i]
                src_b = source_outputs[j]

                # Joint probability of both identifications being correct.
                joint_prob = src_a["probability"] * src_b["probability"]
                confidence = self._scale_confidence(joint_prob)

                proposals.append(
                    MergeProposal(
                        address_a=src_a["output_ref"],
                        address_b=src_b["output_ref"],
                        confidence=confidence,
                        heuristic=self.name,
                        tx_id=txid,
                        chain=self.chain,
                        reasoning=(
                            f"Outputs {src_a['output_ref'][:30]}... and "
                            f"{src_b['output_ref'][:30]}... are probable "
                            f"real spends in the same Monero tx "
                            f"{txid[:16]}..., therefore likely controlled "
                            f"by the same wallet. PROBABILISTIC -- multiple "
                            f"layers of uncertainty."
                        ),
                        metadata={
                            "input_index_a": src_a["input_index"],
                            "input_index_b": src_b["input_index"],
                            "key_image_a": src_a["key_image"],
                            "key_image_b": src_b["key_image"],
                            "spend_probability_a": src_a["probability"],
                            "spend_probability_b": src_b["probability"],
                            "joint_probability": round(joint_prob, 4),
                            "analysis_type": "probabilistic_output_merging",
                            "disclaimer": (
                                "This merge is based on probabilistic "
                                "identification of real spends within "
                                "Monero ring signatures. The actual real "
                                "spends may differ from the estimates."
                            ),
                        },
                    )
                )

        return proposals

    # ------------------------------------------------------------------
    # Cross-transaction analysis
    # ------------------------------------------------------------------

    def analyze_transaction_set(
        self, transactions: list[dict]
    ) -> List[MergeProposal]:
        """Analyze a set of Monero transactions for cross-transaction
        output-merging patterns.

        If probable real spends from different transactions point to
        outputs created by the same earlier transaction, this suggests a
        weak relationship between the spending wallets (they both received
        funds from the same source).

        **This is an extremely weak signal** because popular services
        (exchanges, mining pools, mixers) produce many outputs that are
        later spent by unrelated wallets.

        Parameters
        ----------
        transactions : list[dict]
            A list of normalised Monero transactions.

        Returns
        -------
        list[MergeProposal]
            Zero or more very-weak merge proposals.
        """
        if len(transactions) < 2:
            return []

        # Build a mapping: source_output_ref -> [(txid, input_index, probability)]
        output_to_spenders: dict[str, list[dict]] = defaultdict(list)

        for tx in transactions:
            txid = tx.get("txid", "")
            ring_sets = tx.get("ring_members", [])
            block_height = tx.get("block_height")

            probable_spends = self._identify_probable_spends(
                ring_sets, block_height
            )

            for input_idx, spend in probable_spends.items():
                ref = self._make_output_ref(spend)
                output_to_spenders[ref].append({
                    "txid": txid,
                    "input_index": input_idx,
                    "probability": spend["probability"],
                })

        # Find outputs referenced as probable real spends by multiple
        # transactions.
        proposals: List[MergeProposal] = []

        for ref, spenders in output_to_spenders.items():
            if len(spenders) < 2:
                continue

            # Note: if the same output is the probable real spend in two
            # different transactions, one of them must be wrong (a key
            # image can only be used once).  This actually indicates that
            # at least one identification is a false positive, which
            # further reduces confidence.
            for i in range(len(spenders)):
                for j in range(i + 1, len(spenders)):
                    sa = spenders[i]
                    sb = spenders[j]

                    if sa["txid"] == sb["txid"]:
                        continue

                    # Very low confidence: one identification must be wrong.
                    joint_prob = sa["probability"] * sb["probability"] * 0.3
                    confidence = self._scale_confidence(joint_prob)

                    proposals.append(
                        MergeProposal(
                            address_a=f"xmr:tx:{sa['txid'][:16]}:in:{sa['input_index']}",
                            address_b=f"xmr:tx:{sb['txid'][:16]}:in:{sb['input_index']}",
                            confidence=confidence,
                            heuristic=self.name,
                            tx_id=f"{sa['txid']}:{sb['txid']}",
                            chain=self.chain,
                            reasoning=(
                                f"Output {ref[:30]}... appears as probable "
                                f"real spend in both tx {sa['txid'][:16]}... "
                                f"and tx {sb['txid'][:16]}... This is likely "
                                f"a false positive (key image uniqueness "
                                f"constraint means at most one can be the "
                                f"real spend). VERY WEAK SIGNAL."
                            ),
                            metadata={
                                "shared_output_ref": ref,
                                "tx_a": sa["txid"],
                                "tx_b": sb["txid"],
                                "probability_a": sa["probability"],
                                "probability_b": sb["probability"],
                                "joint_probability": round(joint_prob, 4),
                                "analysis_type": "probabilistic_cross_tx_output_merge",
                                "key_image_collision_note": (
                                    "If the same output is identified as the "
                                    "probable real spend in two transactions, "
                                    "at most one identification can be correct "
                                    "(key images are unique). This further "
                                    "reduces the reliability of this link."
                                ),
                            },
                        )
                    )

        return proposals

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _identify_probable_spends(
        self,
        ring_sets: list[list[dict]],
        tx_block_height: Optional[int],
    ) -> dict[int, dict]:
        """For each input's ring, identify the probable real spend.

        Returns a dict mapping input index to spend info.
        """
        MONERO_BLOCK_TIME_SECONDS = 120

        probable_spends: dict[int, dict] = {}

        for input_idx, ring in enumerate(ring_sets):
            if not ring:
                continue

            # Prepare ring members for the analyzer.
            members: list[dict] = []
            for member in ring:
                output_idx = member.get(
                    "global_output_index",
                    member.get("output_index", 0),
                )
                member_height = member.get(
                    "block_height", member.get("block_no")
                )
                public_key = member.get("public_key", "")

                age_seconds = 0
                if tx_block_height is not None and member_height is not None:
                    height_diff = max(0, tx_block_height - member_height)
                    age_seconds = height_diff * MONERO_BLOCK_TIME_SECONDS
                elif member.get("age_seconds") is not None:
                    age_seconds = member["age_seconds"]

                members.append({
                    "output_index": output_idx,
                    "block_height": member_height,
                    "age_seconds": age_seconds,
                    "global_output_index": output_idx,
                    "public_key": public_key,
                })

            if not members:
                continue

            ranked = self._analyzer.estimate_real_spend_probability(
                members, decoy_selection_algo="gamma"
            )

            if not ranked:
                continue

            top = ranked[0]
            if top.get("real_spend_probability", 0) >= self.SPEND_THRESHOLD:
                probable_spends[input_idx] = {
                    "output_index": top.get(
                        "global_output_index",
                        top.get("output_index", 0),
                    ),
                    "probability": top["real_spend_probability"],
                    "block_height": top.get("block_height"),
                    "public_key": top.get("public_key", ""),
                }

        return probable_spends

    def _scale_confidence(self, joint_probability: float) -> float:
        """Scale a raw probability into [MIN_CONFIDENCE, MAX_CONFIDENCE]."""
        scaled = self.MIN_CONFIDENCE + (
            joint_probability * (self.MAX_CONFIDENCE - self.MIN_CONFIDENCE)
        )
        return round(
            max(self.MIN_CONFIDENCE, min(self.MAX_CONFIDENCE, scaled)), 3
        )

    @staticmethod
    def _make_output_ref(spend_info: dict) -> str:
        """Create a canonical output reference string from spend info."""
        pk = spend_info.get("public_key", "")
        if pk:
            return f"xmr:output:{pk}"
        idx = spend_info.get(
            "output_index",
            spend_info.get("global_output_index", 0),
        )
        height = spend_info.get("block_height", "?")
        return f"xmr:output:{height}:{idx}"
