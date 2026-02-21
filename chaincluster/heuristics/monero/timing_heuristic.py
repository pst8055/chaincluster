"""Timing-correlation heuristic for Monero transaction analysis.

IMPORTANT -- PROBABILISTIC ANALYSIS DISCLAIMER
-----------------------------------------------
Monero analysis is inherently probabilistic and **significantly less
reliable** than Bitcoin or Ethereum clustering.  Timing correlation is
one of the weaker side-channel approaches and is highly dependent on
the quality and precision of external timing data.

Results from this heuristic should:
- Always be accompanied by explicit confidence intervals (typically 0.2-0.5)
- Never be presented as deterministic findings
- Require high-quality, independently verified external timing data
- Be used only as supplementary evidence alongside other signals

Theoretical basis
-----------------
While Monero hides the sender, receiver, and amount of every transaction,
it cannot fully hide *when* a transaction appears on the blockchain.
If an analyst knows that a specific action occurred at a specific time
(e.g., an exchange withdrawal, a payment request, a known transfer), they
can look for Monero transactions that appeared on-chain within a narrow
time window.

The strength of this correlation depends on:
- **Time precision**: Tighter time windows yield higher confidence.
- **Network volume**: During periods of low transaction volume, a timing
  match is more significant.  During high volume, many transactions will
  fall within any given window.
- **External data quality**: The accuracy of the known external event
  timestamps directly affects the analysis.

This heuristic leverages the :meth:`MoneroAnalyzer.analyze_timing_correlation`
method to perform the actual matching.

References
----------
- Moser et al., "An Empirical Analysis of Traceability in the Monero
  Blockchain" (2018)
- Vijayakumaran, "Analysis of CryptoNote Transaction Graphs using the
  Dulmage-Mendelsohn Decomposition" (2021)
"""

from __future__ import annotations

import logging
from typing import List, Optional

from chaincluster.heuristics.base import BaseHeuristic, MergeProposal
from chaincluster.privacy.monero_analysis import MoneroAnalyzer

logger = logging.getLogger(__name__)


class TimingHeuristic(BaseHeuristic):
    """Timing-correlation heuristic for linking Monero transactions to
    known external events.

    This heuristic matches Monero transaction timestamps against a list of
    known external event times (exchange withdrawals, payment requests,
    known transfers, etc.).  When a transaction's block timestamp falls
    within a configurable tolerance window of a known event, a weak link
    is proposed.

    **Confidence range: 0.20 -- 0.50**

    Confidence is scaled based on the time delta:
    - Very close (< 30 seconds): upper end of range (~0.50)
    - Moderate (30-120 seconds): mid range (~0.35)
    - Distant (120+ seconds up to tolerance): lower end (~0.20)

    Additional modifiers:
    - Low network volume at the time increases confidence slightly
    - Multiple transactions in the window decreases per-match confidence

    Parameters
    ----------
    analyzer :
        An instance of :class:`MoneroAnalyzer` for timing correlation.
        If not provided, a new instance is created.
    tolerance_seconds :
        Maximum time difference (in seconds) between a transaction
        timestamp and a known event for them to be considered a potential
        match.  Default: 120 seconds (2 minutes).
    """

    # Confidence bounds.
    MIN_CONFIDENCE = 0.20
    MAX_CONFIDENCE = 0.50

    # Default tolerance for timestamp matching.
    DEFAULT_TOLERANCE_SECONDS = 120

    def __init__(
        self,
        analyzer: Optional[MoneroAnalyzer] = None,
        tolerance_seconds: int = DEFAULT_TOLERANCE_SECONDS,
    ) -> None:
        self._analyzer = analyzer or MoneroAnalyzer()
        self._tolerance_seconds = tolerance_seconds
        self._known_events: list[dict] = []

    # ------------------------------------------------------------------
    # BaseHeuristic interface
    # ------------------------------------------------------------------

    @property
    def name(self) -> str:
        return "monero_timing_correlation"

    @property
    def chain(self) -> str:
        return "monero"

    @property
    def description(self) -> str:
        return (
            "Probabilistic linking of Monero transactions to known external "
            "events based on timestamp proximity. Requires external timing "
            "data (e.g., exchange withdrawal logs). Confidence is moderate "
            "at best (0.2-0.5) and depends heavily on data quality."
        )

    # ------------------------------------------------------------------
    # Event management
    # ------------------------------------------------------------------

    def set_known_events(self, events: list[dict]) -> None:
        """Set the list of known external events to correlate against.

        Parameters
        ----------
        events : list[dict]
            Each entry should have:
            - ``time`` (int): Unix timestamp of the external event.
            - ``label`` (str): Human-readable label (e.g., "Exchange X
              withdrawal", "Payment to vendor Y").
            - ``context`` (str, optional): Additional context about the
              event.
            - ``entity`` (str, optional): Entity identifier for clustering
              purposes.
        """
        self._known_events = events
        logger.info(
            "TimingHeuristic loaded %d known events for correlation",
            len(events),
        )

    def add_known_event(
        self,
        timestamp: int,
        label: str,
        context: str = "",
        entity: str = "",
    ) -> None:
        """Add a single known external event for correlation.

        Parameters
        ----------
        timestamp :
            Unix timestamp of the event.
        label :
            Human-readable label.
        context :
            Optional context string.
        entity :
            Optional entity identifier for clustering.
        """
        self._known_events.append({
            "time": timestamp,
            "label": label,
            "context": context,
            "entity": entity,
        })

    # ------------------------------------------------------------------
    # Core analysis
    # ------------------------------------------------------------------

    def analyze_transaction(self, tx: dict) -> List[MergeProposal]:
        """Analyze a single Monero transaction's timestamp against known
        external events.

        If the transaction's block timestamp falls within the tolerance
        window of any known event, a merge proposal is generated linking
        the transaction to the event's entity.

        Expected transaction schema (from MoneroAdapter)::

            {
                "txid": "abc123...",
                "block_time": 1700000000,
                "block_height": 3000000,
                "key_images": [...],
                ...
            }

        Parameters
        ----------
        tx : dict
            A normalised Monero transaction from the MoneroAdapter.

        Returns
        -------
        list[MergeProposal]
            Zero or more merge proposals linking the transaction to known
            events.  Confidence is in [0.20, 0.50].
        """
        if not self._known_events:
            return []

        txid = tx.get("txid", "")
        block_time = tx.get("block_time")

        if block_time is None:
            # Unconfirmed transactions don't have a reliable timestamp.
            logger.debug(
                "Skipping timing analysis for tx %s -- no block_time", txid
            )
            return []

        # Use MoneroAnalyzer for the actual timing correlation.
        matches = self._analyzer.analyze_timing_correlation(
            tx_timestamps=[block_time],
            known_times=self._known_events,
            tolerance_seconds=self._tolerance_seconds,
        )

        if not matches:
            return []

        proposals: List[MergeProposal] = []

        for match in matches:
            delta = match.get("delta_seconds", self._tolerance_seconds)
            label = match.get("label", "Unknown event")
            context = match.get("context", "")
            analyzer_confidence = match.get("confidence", 0.3)

            # Scale the analyzer's confidence to our range.
            confidence = self._compute_confidence(delta, analyzer_confidence)

            # Determine entity identifiers for the merge proposal.
            event_entity = self._find_event_entity(match)
            tx_ref = f"xmr:tx:{txid}"

            proposals.append(
                MergeProposal(
                    address_a=tx_ref,
                    address_b=event_entity,
                    confidence=confidence,
                    heuristic=self.name,
                    tx_id=txid,
                    chain=self.chain,
                    reasoning=(
                        f"Monero tx {txid[:16]}... (block_time={block_time}) "
                        f"occurred within {delta}s of known event "
                        f"'{label}'. PROBABILISTIC -- timing correlation "
                        f"does not prove causation. Many unrelated "
                        f"transactions may share similar timestamps."
                    ),
                    metadata={
                        "delta_seconds": delta,
                        "event_label": label,
                        "event_context": context,
                        "event_time": match.get("known_time"),
                        "tx_time": block_time,
                        "tolerance_seconds": self._tolerance_seconds,
                        "analyzer_confidence": analyzer_confidence,
                        "analysis_type": "probabilistic_timing_correlation",
                        "disclaimer": (
                            "Timing correlation is a weak side-channel "
                            "signal. During periods of normal network "
                            "activity, many transactions will fall within "
                            "any given time window. This should be used "
                            "only as supplementary evidence."
                        ),
                    },
                )
            )

        return proposals

    # ------------------------------------------------------------------
    # Batch analysis with volume adjustment
    # ------------------------------------------------------------------

    def analyze_transactions_with_volume(
        self, transactions: list[dict]
    ) -> List[MergeProposal]:
        """Analyze multiple Monero transactions with a volume-adjustment
        factor.

        When many transactions occur in a short time window, the
        significance of any single timing match is reduced.  This method
        counts how many transactions fall within each event's tolerance
        window and adjusts confidence downward accordingly.

        Parameters
        ----------
        transactions : list[dict]
            A list of normalised Monero transactions.

        Returns
        -------
        list[MergeProposal]
            Proposals with volume-adjusted confidence.
        """
        if not self._known_events or not transactions:
            return []

        # Extract all block timestamps.
        tx_timestamps = []
        tx_by_time: dict[int, list[dict]] = {}
        for tx in transactions:
            bt = tx.get("block_time")
            if bt is not None:
                tx_timestamps.append(bt)
                tx_by_time.setdefault(bt, []).append(tx)

        if not tx_timestamps:
            return []

        # For each known event, count how many transactions fall within
        # the tolerance window.
        event_tx_counts: dict[int, int] = {}
        for event in self._known_events:
            event_time = event.get("time", 0)
            count = sum(
                1 for t in tx_timestamps
                if abs(t - event_time) <= self._tolerance_seconds
            )
            event_tx_counts[event_time] = count

        # Run standard analysis for each transaction.
        all_proposals: List[MergeProposal] = []
        for tx in transactions:
            proposals = self.analyze_transaction(tx)

            # Adjust confidence based on volume.
            for proposal in proposals:
                event_time = proposal.metadata.get("event_time", 0)
                tx_count_in_window = event_tx_counts.get(event_time, 1)

                if tx_count_in_window > 1:
                    # Reduce confidence: more transactions in the window
                    # means each individual match is less significant.
                    volume_factor = 1.0 / tx_count_in_window
                    adjusted_confidence = max(
                        self.MIN_CONFIDENCE,
                        proposal.confidence * volume_factor,
                    )
                    proposal.confidence = round(adjusted_confidence, 3)
                    proposal.metadata["volume_adjustment"] = {
                        "transactions_in_window": tx_count_in_window,
                        "volume_factor": round(volume_factor, 3),
                        "original_confidence": proposal.metadata.get(
                            "analyzer_confidence", proposal.confidence
                        ),
                    }

            all_proposals.extend(proposals)

        return all_proposals

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _compute_confidence(
        self, delta_seconds: int, analyzer_confidence: float
    ) -> float:
        """Compute a scaled confidence value from the time delta and the
        analyzer's raw confidence.

        Closer matches get higher confidence, but always within
        [MIN_CONFIDENCE, MAX_CONFIDENCE].
        """
        # The analyzer returns confidence in roughly [0.30, 1.0].
        # We scale it into our narrower range.
        raw = analyzer_confidence

        # Apply proximity bonus: very close matches (< 30s) get a boost.
        if delta_seconds < 30:
            raw = min(1.0, raw * 1.2)
        elif delta_seconds > self._tolerance_seconds * 0.8:
            raw = raw * 0.8

        scaled = self.MIN_CONFIDENCE + (
            raw * (self.MAX_CONFIDENCE - self.MIN_CONFIDENCE)
        )
        return round(
            max(self.MIN_CONFIDENCE, min(self.MAX_CONFIDENCE, scaled)), 3
        )

    def _find_event_entity(self, match: dict) -> str:
        """Extract or construct an entity identifier from a timing match.

        If the original known event includes an ``entity`` field, use it.
        Otherwise, construct a pseudo-identifier from the label and time.
        """
        # Search the known events for the matching entry.
        known_time = match.get("known_time", 0)
        label = match.get("label", "")

        for event in self._known_events:
            if event.get("time") == known_time and event.get("label") == label:
                entity = event.get("entity", "")
                if entity:
                    return f"entity:{entity}"
                break

        # Fallback: construct from label and time.
        safe_label = label.replace(" ", "_").lower()[:32]
        return f"event:{safe_label}:{known_time}"
