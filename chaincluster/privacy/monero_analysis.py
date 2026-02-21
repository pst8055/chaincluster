"""Monero privacy analysis framework (educational / theoretical).

Monero provides strong privacy guarantees through ring signatures,
stealth addresses, and confidential transactions (RingCT).  However,
academic research has demonstrated several statistical and heuristic
techniques that can *probabilistically* reduce the effective anonymity
set.

This module implements those techniques for educational purposes.  It
makes **no** Monero RPC or API calls -- all methods operate on
pre-collected data structures.

References
----------
- Moser et al., "An Empirical Analysis of Traceability in the Monero
  Blockchain" (2018)
- Kumar et al., "A Traceability Analysis of Monero's Blockchain" (2017)
- Yu et al., "An Empirical Analysis of Monero Decoy Selection Algorithm"
  (2020)

IMPORTANT: Monero analysis is inherently probabilistic and far less
reliable than Bitcoin clustering.  Results should be treated as
hypotheses, not conclusions.
"""

import math
from collections import Counter
from typing import Dict, List, Optional


class MoneroAnalyzer:
    """Analysis framework for Monero privacy limitations.

    All methods are stateless and operate on data passed in as
    arguments.  No network calls are made.
    """

    # Default gamma distribution parameters for decoy selection
    # (as documented in Monero's decoy selection algorithm)
    GAMMA_SHAPE = 19.28
    GAMMA_SCALE = 1.0 / 1.61

    def analyze_timing_correlation(
        self,
        tx_timestamps: list,
        known_times: list,
        tolerance_seconds: int = 120,
    ) -> list:
        """Match Monero transaction timestamps with known activity times.

        If a user is known to have performed an action at a specific
        time (e.g. a withdrawal request on an exchange), transactions
        appearing within *tolerance_seconds* are potential matches.

        Parameters
        ----------
        tx_timestamps : list[int]
            Unix timestamps of Monero transactions.
        known_times : list[dict]
            Each entry: ``{time: int, label: str, context: str}``.
        tolerance_seconds : int
            Maximum time difference for a match.

        Returns
        -------
        list[dict]
            Potential matches: ``{tx_time, known_time, label, delta_seconds, confidence}``.
        """
        matches = []
        for kt in known_times:
            known_t = kt.get("time", 0)
            label = kt.get("label", "")
            context = kt.get("context", "")

            for tx_t in tx_timestamps:
                delta = abs(tx_t - known_t)
                if delta <= tolerance_seconds:
                    # Confidence decreases linearly with time delta
                    confidence = max(0.30, 1.0 - (delta / tolerance_seconds) * 0.70)
                    matches.append({
                        "tx_time": tx_t,
                        "known_time": known_t,
                        "label": label,
                        "context": context,
                        "delta_seconds": delta,
                        "confidence": round(confidence, 3),
                    })

        return sorted(matches, key=lambda m: m["delta_seconds"])

    def analyze_ring_size_patterns(self, ring_sizes: list) -> dict:
        """Statistical analysis of ring member counts.

        Non-standard ring sizes can reduce anonymity.  Monero enforced
        a minimum ring size of 11 (then 16) -- transactions using a
        different size are either old or anomalous.

        Parameters
        ----------
        ring_sizes : list[int]
            Ring sizes observed across transactions.

        Returns
        -------
        dict
            Statistics and anomaly flags.
        """
        if not ring_sizes:
            return {"error": "No ring size data provided"}

        counter = Counter(ring_sizes)
        total = len(ring_sizes)
        avg = sum(ring_sizes) / total
        current_minimum = 16  # Current Monero protocol minimum

        anomalous = [s for s in ring_sizes if s < current_minimum]

        return {
            "total_transactions": total,
            "average_ring_size": round(avg, 2),
            "distribution": dict(counter.most_common()),
            "current_protocol_minimum": current_minimum,
            "anomalous_ring_sizes": len(anomalous),
            "anomalous_percentage": round(len(anomalous) / total * 100, 2),
            "analysis": (
                "Transactions with ring sizes below the current protocol "
                "minimum may have reduced anonymity sets and could be from "
                "older protocol versions."
            ),
        }

    def detect_churning(self, tx_graph: list) -> list:
        """Detect self-send (churning) patterns.

        Churning is when a user sends Monero to themselves repeatedly
        to increase their anonymity set.  Indicators:

        - Same approximate amount sent in rapid succession.
        - Short time intervals between transactions.
        - Outputs consumed immediately in the next transaction.

        Parameters
        ----------
        tx_graph : list[dict]
            Each entry: ``{txid, amount, timestamp, inputs, outputs}``.

        Returns
        -------
        list[dict]
            Detected churning sequences.
        """
        if len(tx_graph) < 2:
            return []

        sorted_txs = sorted(tx_graph, key=lambda t: t.get("timestamp", 0))
        churning_sequences: list = []
        current_sequence: list = []

        for i in range(len(sorted_txs) - 1):
            tx_a = sorted_txs[i]
            tx_b = sorted_txs[i + 1]

            amount_a = tx_a.get("amount", 0)
            amount_b = tx_b.get("amount", 0)
            time_delta = tx_b.get("timestamp", 0) - tx_a.get("timestamp", 0)

            # Check for similar amounts (within 5% -- fees cause small diffs)
            amount_similar = False
            if amount_a > 0 and amount_b > 0:
                ratio = min(amount_a, amount_b) / max(amount_a, amount_b)
                amount_similar = ratio >= 0.95

            # Check for rapid succession (within 30 minutes)
            rapid = 0 < time_delta <= 1800

            # Check if output of tx_a is consumed as input of tx_b
            output_consumed = False
            a_outputs = set(tx_a.get("outputs", []))
            b_inputs = set(tx_b.get("inputs", []))
            if a_outputs and b_inputs:
                output_consumed = bool(a_outputs & b_inputs)

            if amount_similar and rapid and output_consumed:
                if not current_sequence:
                    current_sequence.append(tx_a)
                current_sequence.append(tx_b)
            else:
                if len(current_sequence) >= 2:
                    churning_sequences.append({
                        "sequence_length": len(current_sequence),
                        "txids": [t.get("txid", "") for t in current_sequence],
                        "duration_seconds": (
                            current_sequence[-1].get("timestamp", 0)
                            - current_sequence[0].get("timestamp", 0)
                        ),
                        "approximate_amount": current_sequence[0].get("amount", 0),
                        "confidence": min(0.80, 0.50 + 0.10 * len(current_sequence)),
                    })
                current_sequence = []

        # Flush remaining sequence
        if len(current_sequence) >= 2:
            churning_sequences.append({
                "sequence_length": len(current_sequence),
                "txids": [t.get("txid", "") for t in current_sequence],
                "duration_seconds": (
                    current_sequence[-1].get("timestamp", 0)
                    - current_sequence[0].get("timestamp", 0)
                ),
                "approximate_amount": current_sequence[0].get("amount", 0),
                "confidence": min(0.80, 0.50 + 0.10 * len(current_sequence)),
            })

        return churning_sequences

    def estimate_real_spend_probability(
        self,
        ring_members: list,
        decoy_selection_algo: str = "gamma",
    ) -> list:
        """Estimate the probability that each ring member is the real spend.

        Academic research (Yu et al., 2020) shows that the newest ring
        member is the real spend approximately 80% of the time, because
        Monero's decoy selection algorithm samples from a gamma
        distribution that favours recent outputs.

        Parameters
        ----------
        ring_members : list[dict]
            Each entry: ``{output_index, block_height, age_seconds}``.
        decoy_selection_algo : str
            The decoy selection model: ``"gamma"`` (default) or
            ``"uniform"``.

        Returns
        -------
        list[dict]
            Each member annotated with ``real_spend_probability``.
        """
        if not ring_members:
            return []

        n = len(ring_members)
        sorted_members = sorted(
            ring_members, key=lambda m: m.get("age_seconds", float("inf"))
        )

        results = []
        if decoy_selection_algo == "gamma":
            # Newest member gets highest probability (academic finding: ~80%)
            # Remaining probability distributed with exponential decay
            newest_prob = 0.80
            remaining = 1.0 - newest_prob
            for i, member in enumerate(sorted_members):
                if i == 0:
                    prob = newest_prob
                else:
                    # Exponential decay for older members
                    decay = math.exp(-0.5 * i)
                    normalisation = sum(math.exp(-0.5 * j) for j in range(1, n))
                    prob = remaining * (decay / normalisation) if normalisation > 0 else 0.0

                results.append({
                    **member,
                    "real_spend_probability": round(prob, 4),
                    "rank": i,
                })
        else:
            # Uniform assumption (naive baseline)
            uniform_prob = 1.0 / n
            for i, member in enumerate(sorted_members):
                results.append({
                    **member,
                    "real_spend_probability": round(uniform_prob, 4),
                    "rank": i,
                })

        return results

    @staticmethod
    def get_analysis_limitations() -> dict:
        """Return documented limitations of Monero analysis.

        This method exists to ensure that any analysis output is
        accompanied by appropriate caveats about Monero's privacy
        guarantees.
        """
        return {
            "ring_signatures": (
                "Ring signatures mix the real spend with decoys. Even with "
                "statistical analysis, identification of the real spend is "
                "probabilistic (not deterministic)."
            ),
            "stealth_addresses": (
                "Each transaction creates a one-time stealth address for the "
                "recipient. Without the recipient's private view key, linking "
                "outputs to a specific address is infeasible."
            ),
            "confidential_transactions": (
                "RingCT hides transaction amounts using Pedersen commitments. "
                "Amount-based clustering (common in Bitcoin analysis) does not "
                "apply to post-RingCT Monero transactions."
            ),
            "overall_reliability": (
                "Monero analysis is inherently probabilistic and significantly "
                "less reliable than Bitcoin clustering. Results should be "
                "treated as hypotheses requiring corroborating evidence, not "
                "as conclusive findings."
            ),
            "decoy_selection_bias": (
                "The gamma-distribution-based decoy selection introduces a "
                "statistical bias toward recent outputs. While exploitable "
                "for probabilistic guesses, protocol updates continually "
                "improve the distribution to reduce this leakage."
            ),
        }

    def generate_report(self, findings: dict) -> str:
        """Format analysis findings into a human-readable report.

        Parameters
        ----------
        findings : dict
            Keys may include: ``timing_matches``, ``ring_analysis``,
            ``churning_detected``, ``spend_probabilities``.

        Returns
        -------
        str
            Formatted Markdown report.
        """
        lines = [
            "# Monero Privacy Analysis Report",
            "",
            "## Disclaimer",
            "",
            "This analysis is **probabilistic** and subject to significant ",
            "uncertainty. Monero's privacy features make definitive attribution ",
            "infeasible without additional corroborating evidence.",
            "",
        ]

        # Timing correlation
        timing = findings.get("timing_matches", [])
        if timing:
            lines.append("## Timing Correlation Matches")
            lines.append("")
            for match in timing:
                label = match.get("label", "Unknown")
                delta = match.get("delta_seconds", "?")
                conf = match.get("confidence", "?")
                lines.append(f"- **{label}**: delta={delta}s, confidence={conf}")
            lines.append("")

        # Ring size analysis
        ring = findings.get("ring_analysis", {})
        if ring:
            lines.append("## Ring Size Analysis")
            lines.append("")
            lines.append(f"- Total transactions: {ring.get('total_transactions', 'N/A')}")
            lines.append(f"- Average ring size: {ring.get('average_ring_size', 'N/A')}")
            anom = ring.get("anomalous_ring_sizes", 0)
            anom_pct = ring.get("anomalous_percentage", 0)
            lines.append(f"- Anomalous sizes: {anom} ({anom_pct}%)")
            lines.append("")

        # Churning detection
        churning = findings.get("churning_detected", [])
        if churning:
            lines.append("## Churning Detection")
            lines.append("")
            for seq in churning:
                seq_len = seq.get("sequence_length", "?")
                duration = seq.get("duration_seconds", "?")
                conf = seq.get("confidence", "?")
                lines.append(
                    f"- Sequence of {seq_len} txs, "
                    f"duration={duration}s, confidence={conf}"
                )
            lines.append("")

        # Spend probability estimates
        probs = findings.get("spend_probabilities", [])
        if probs:
            lines.append("## Real Spend Probability Estimates")
            lines.append("")
            for member in probs:
                rank = member.get("rank", "?")
                age = member.get("age_seconds", "?")
                prob = member.get("real_spend_probability", "?")
                lines.append(
                    f"- Ring member (rank {rank}): age={age}s, P(real)={prob}"
                )
            lines.append("")

        # Limitations
        lines.append("## Analysis Limitations")
        lines.append("")
        limitations = MoneroAnalyzer.get_analysis_limitations()
        for key, text in limitations.items():
            title = key.replace("_", " ").title()
            lines.append(f"### {title}")
            lines.append("")
            lines.append(text)
            lines.append("")

        return "\n".join(lines)
