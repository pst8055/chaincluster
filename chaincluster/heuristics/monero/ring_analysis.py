"""Ring-member age analysis heuristic for Monero clustering.

IMPORTANT -- PROBABILISTIC ANALYSIS DISCLAIMER
-----------------------------------------------
Monero analysis is inherently probabilistic and **significantly less
reliable** than Bitcoin or Ethereum clustering.  Ring signatures are
specifically designed to prevent identification of the real spend.  The
heuristics in this module exploit known statistical biases in Monero's
decoy selection algorithm, but they produce *weak hypotheses*, not
conclusions.

Results from this heuristic should:
- Always be accompanied by explicit confidence intervals (typically 0.2-0.4)
- Never be presented as deterministic findings
- Be combined with independent corroborating evidence before acting on them

Academic basis
--------------
Monero's decoy selection algorithm samples ring members from a gamma
distribution that favours recent outputs.  As a result, the *newest*
ring member is the real spend approximately 80% of the time (Moser et al.,
2018; Yu et al., 2020).  This bias allows a probabilistic guess at the
real input, which in turn enables weak transaction linking.

When two different transactions include the same output as the newest ring
member, there is a weak signal that those transactions might share a
relationship -- either the same wallet spending the same output, or
(more commonly) the decoy selection algorithm independently selecting the
same recent output.  The confidence is therefore very low.

References
----------
- Moser et al., "An Empirical Analysis of Traceability in the Monero
  Blockchain" (2018)
- Kumar et al., "A Traceability Analysis of Monero's Blockchain" (2017)
- Yu et al., "An Empirical Analysis of Monero Decoy Selection Algorithm"
  (2020)
"""

from __future__ import annotations

import logging
from typing import List, Optional

from chaincluster.heuristics.base import BaseHeuristic, MergeProposal
from chaincluster.privacy.monero_analysis import MoneroAnalyzer

logger = logging.getLogger(__name__)


class RingAnalysisHeuristic(BaseHeuristic):
    """Newest-ring-member heuristic for probabilistic Monero transaction linking.

    For each input in a Monero transaction, the ring members are ranked by
    age (using block height or age_seconds).  The newest member is
    estimated as the probable real spend with ~80% probability (per the
    gamma-distribution bias in Monero's decoy selection algorithm).

    When two inputs (within the same or across different transactions)
    share the same probable real spend (i.e., the same output appears as
    the newest ring member in both), this heuristic proposes a weak link
    between them.

    **Confidence range: 0.20 -- 0.40**

    This is intentionally very low because:

    1. The "newest = real" heuristic is only ~80% accurate per input.
    2. Two inputs sharing a newest member could be coincidence (the decoy
       selection algorithm independently chose the same recent output).
    3. Protocol improvements continually reduce this statistical leakage.

    Parameters
    ----------
    analyzer :
        An instance of :class:`MoneroAnalyzer` for spend-probability
        estimation.  If not provided, a new instance is created.
    """

    # Confidence bounds.
    MIN_CONFIDENCE = 0.20
    MAX_CONFIDENCE = 0.40

    # Minimum probability threshold for considering a ring member as the
    # "probable real spend".
    PROBABLE_SPEND_THRESHOLD = 0.50

    def __init__(self, analyzer: Optional[MoneroAnalyzer] = None) -> None:
        self._analyzer = analyzer or MoneroAnalyzer()

    # ------------------------------------------------------------------
    # BaseHeuristic interface
    # ------------------------------------------------------------------

    @property
    def name(self) -> str:
        return "monero_ring_analysis"

    @property
    def chain(self) -> str:
        return "monero"

    @property
    def description(self) -> str:
        return (
            "Probabilistic linking of Monero transactions based on the "
            "newest-ring-member heuristic (Moser et al., 2018). "
            "Confidence is very low (0.2-0.4) due to Monero's privacy design."
        )

    # ------------------------------------------------------------------
    # Core analysis
    # ------------------------------------------------------------------

    def analyze_transaction(self, tx: dict) -> List[MergeProposal]:
        """Analyze a single Monero transaction's ring members and produce
        probabilistic merge proposals.

        This method identifies the probable real spend for each input
        (the newest ring member) and proposes links between inputs within
        the same transaction.  In Monero, all inputs in a transaction
        *must* belong to the same wallet, so if we can probabilistically
        identify the real spends, those output references are weakly
        linked.

        Expected transaction schema (from MoneroAdapter)::

            {
                "txid": "abc123...",
                "ring_members": [
                    [   # ring for input 0
                        {"global_output_index": 12345, ...},
                        {"global_output_index": 12350, ...},
                        ...
                    ],
                    [   # ring for input 1
                        ...
                    ]
                ],
                "key_images": ["ki_hex_0", "ki_hex_1", ...],
                "block_height": 3000000,
                "block_time": 1700000000,
                ...
            }

        Parameters
        ----------
        tx : dict
            A normalised Monero transaction from the MoneroAdapter.

        Returns
        -------
        list[MergeProposal]
            Zero or more weak merge proposals linking probable real spends.
            Each proposal has confidence in [0.20, 0.40].
        """
        txid = tx.get("txid", "")
        ring_sets = tx.get("ring_members", [])
        key_images = tx.get("key_images", [])
        block_height = tx.get("block_height")

        if len(ring_sets) < 2:
            # Need at least 2 inputs to propose intra-transaction links.
            return []

        # Identify the probable real spend for each input.
        probable_spends = self._identify_probable_spends(
            ring_sets, block_height
        )

        if len(probable_spends) < 2:
            return []

        # All inputs in a Monero transaction belong to the same wallet.
        # We can propose links between the probable real spend references.
        proposals: List[MergeProposal] = []
        spend_keys = list(probable_spends.keys())

        for i in range(len(spend_keys)):
            for j in range(i + 1, len(spend_keys)):
                idx_a = spend_keys[i]
                idx_b = spend_keys[j]
                spend_a = probable_spends[idx_a]
                spend_b = probable_spends[idx_b]

                # Compute combined confidence: P(A is real) * P(B is real)
                # scaled to our confidence range.
                joint_prob = spend_a["probability"] * spend_b["probability"]
                confidence = self._scale_confidence(joint_prob)

                # Use the output references as pseudo-addresses for linking.
                addr_a = self._output_ref_to_pseudo_address(spend_a)
                addr_b = self._output_ref_to_pseudo_address(spend_b)

                if addr_a == addr_b:
                    # Same output -- skip (would be self-link).
                    continue

                ki_a = key_images[idx_a] if idx_a < len(key_images) else "unknown"
                ki_b = key_images[idx_b] if idx_b < len(key_images) else "unknown"

                proposals.append(
                    MergeProposal(
                        address_a=addr_a,
                        address_b=addr_b,
                        confidence=confidence,
                        heuristic=self.name,
                        tx_id=txid,
                        chain=self.chain,
                        reasoning=(
                            f"Probable real spends for inputs {idx_a} and "
                            f"{idx_b} in Monero tx {txid[:16]}... identified "
                            f"via newest-ring-member heuristic. Both inputs "
                            f"belong to the same wallet (Monero protocol "
                            f"constraint). PROBABILISTIC -- not deterministic."
                        ),
                        metadata={
                            "input_index_a": idx_a,
                            "input_index_b": idx_b,
                            "key_image_a": ki_a,
                            "key_image_b": ki_b,
                            "spend_probability_a": spend_a["probability"],
                            "spend_probability_b": spend_b["probability"],
                            "joint_probability": round(joint_prob, 4),
                            "ring_size_a": spend_a.get("ring_size", 0),
                            "ring_size_b": spend_b.get("ring_size", 0),
                            "analysis_type": "probabilistic",
                            "disclaimer": (
                                "Monero ring analysis is probabilistic. "
                                "The real spend cannot be determined with "
                                "certainty. This result is a weak hypothesis."
                            ),
                        },
                    )
                )

        return proposals

    # ------------------------------------------------------------------
    # Cross-transaction analysis
    # ------------------------------------------------------------------

    def analyze_transaction_pair(
        self, tx_a: dict, tx_b: dict
    ) -> List[MergeProposal]:
        """Analyze two Monero transactions for shared probable real spends.

        If both transactions include the same output as the newest ring
        member in one of their inputs, this suggests a potential (very
        weak) link between the two transactions.

        This could mean:
        - The same wallet spent the same output in both transactions
          (impossible -- key images would collide, so this actually means
          the decoy selection coincidentally picked the same recent output).
        - OR: one transaction spent the output, and the other uses it as a
          decoy (most likely scenario -- not a real link).

        Confidence is therefore at the very bottom of the range.

        Parameters
        ----------
        tx_a, tx_b : dict
            Normalised Monero transactions.

        Returns
        -------
        list[MergeProposal]
            Zero or more very-weak proposals.
        """
        spends_a = self._identify_probable_spends(
            tx_a.get("ring_members", []),
            tx_a.get("block_height"),
        )
        spends_b = self._identify_probable_spends(
            tx_b.get("ring_members", []),
            tx_b.get("block_height"),
        )

        if not spends_a or not spends_b:
            return []

        # Find shared probable real spends.
        refs_a = {
            self._output_ref_to_pseudo_address(s): (idx, s)
            for idx, s in spends_a.items()
        }
        refs_b = {
            self._output_ref_to_pseudo_address(s): (idx, s)
            for idx, s in spends_b.items()
        }

        shared_refs = set(refs_a.keys()) & set(refs_b.keys())

        proposals: List[MergeProposal] = []
        txid_a = tx_a.get("txid", "")
        txid_b = tx_b.get("txid", "")

        for ref in shared_refs:
            idx_a, spend_a = refs_a[ref]
            idx_b, spend_b = refs_b[ref]

            joint_prob = spend_a["probability"] * spend_b["probability"]
            # Cross-transaction shared members are very likely coincidental
            # decoy overlap, so we apply a further dampening factor.
            dampened_prob = joint_prob * 0.5
            confidence = self._scale_confidence(dampened_prob)

            proposals.append(
                MergeProposal(
                    address_a=f"xmr:tx:{txid_a[:16]}:input:{idx_a}",
                    address_b=f"xmr:tx:{txid_b[:16]}:input:{idx_b}",
                    confidence=confidence,
                    heuristic=self.name,
                    tx_id=f"{txid_a}:{txid_b}",
                    chain=self.chain,
                    reasoning=(
                        f"Shared probable real spend (output {ref}) between "
                        f"Monero tx {txid_a[:16]}... input {idx_a} and "
                        f"tx {txid_b[:16]}... input {idx_b}. Very likely "
                        f"coincidental decoy overlap. HIGHLY UNCERTAIN."
                    ),
                    metadata={
                        "shared_output_ref": ref,
                        "tx_a": txid_a,
                        "tx_b": txid_b,
                        "joint_probability": round(dampened_prob, 4),
                        "analysis_type": "probabilistic_cross_tx",
                        "disclaimer": (
                            "Cross-transaction ring overlap is extremely "
                            "common due to decoy selection mechanics. This "
                            "is a very weak signal."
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
        """For each input's ring, identify the probable real spend (the
        newest member) using the MoneroAnalyzer.

        Returns a dict mapping input index to the probable spend info.
        Only inputs where the top candidate exceeds the probability
        threshold are included.
        """
        probable_spends: dict[int, dict] = {}

        for input_idx, ring in enumerate(ring_sets):
            if not ring:
                continue

            # Prepare ring members for the analyzer.
            members_for_analysis = self._prepare_ring_members(
                ring, tx_block_height
            )
            if not members_for_analysis:
                continue

            # Use MoneroAnalyzer to estimate spend probabilities.
            ranked = self._analyzer.estimate_real_spend_probability(
                members_for_analysis, decoy_selection_algo="gamma"
            )

            if not ranked:
                continue

            # The first entry (rank 0) is the newest, with highest probability.
            top_candidate = ranked[0]
            if top_candidate.get("real_spend_probability", 0) >= self.PROBABLE_SPEND_THRESHOLD:
                probable_spends[input_idx] = {
                    "output_index": top_candidate.get(
                        "global_output_index",
                        top_candidate.get("output_index", input_idx),
                    ),
                    "probability": top_candidate["real_spend_probability"],
                    "block_height": top_candidate.get("block_height"),
                    "age_seconds": top_candidate.get("age_seconds", 0),
                    "ring_size": len(ring),
                    "public_key": top_candidate.get("public_key", ""),
                }

        return probable_spends

    def _prepare_ring_members(
        self,
        ring: list[dict],
        tx_block_height: Optional[int],
    ) -> list[dict]:
        """Convert raw ring member dicts into the format expected by
        :meth:`MoneroAnalyzer.estimate_real_spend_probability`.

        The analyzer expects: ``[{output_index, block_height, age_seconds}]``.
        We estimate ``age_seconds`` from block heights (assuming ~2 min
        block time for Monero).
        """
        MONERO_BLOCK_TIME_SECONDS = 120  # ~2 minutes per block

        members: list[dict] = []
        for member in ring:
            output_idx = member.get(
                "global_output_index",
                member.get("output_index", 0),
            )
            member_height = member.get("block_height", member.get("block_no"))
            public_key = member.get("public_key", "")

            # Estimate age in seconds from block height difference.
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

        return members

    def _scale_confidence(self, joint_probability: float) -> float:
        """Scale a raw joint probability into the [MIN_CONFIDENCE,
        MAX_CONFIDENCE] range.
        """
        scaled = self.MIN_CONFIDENCE + (
            joint_probability * (self.MAX_CONFIDENCE - self.MIN_CONFIDENCE)
        )
        return round(
            max(self.MIN_CONFIDENCE, min(self.MAX_CONFIDENCE, scaled)), 3
        )

    @staticmethod
    def _output_ref_to_pseudo_address(spend_info: dict) -> str:
        """Create a deterministic pseudo-address string from a probable
        spend's output reference.

        Since Monero outputs don't have conventional addresses (they use
        one-time stealth keys), we create a canonical reference string.
        """
        pk = spend_info.get("public_key", "")
        if pk:
            return f"xmr:output:{pk}"
        idx = spend_info.get("output_index", spend_info.get("global_output_index", 0))
        height = spend_info.get("block_height", "?")
        return f"xmr:output:{height}:{idx}"
