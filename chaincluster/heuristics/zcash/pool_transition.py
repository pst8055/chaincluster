"""Pool transition heuristic for Zcash forensics.

The most analytically interesting aspect of Zcash is the boundary
between the transparent and shielded pools.  When funds cross this
boundary, *one side* of the transaction is always visible:

- **Shielding (t -> z)**: The transparent *source* address and amount
  are publicly visible on-chain.  The shielded destination is hidden.
- **Deshielding (z -> t)**: The transparent *destination* address and
  amount are publicly visible.  The shielded source is hidden.

This heuristic attempts to weakly link shielding and deshielding events
by matching amounts and timing.  The intuition is:

    If Alice shields 1.5 ZEC from address t1A, and 20 minutes later
    1.4999 ZEC (1.5 minus a plausible fee) is deshielded to address
    t1B, then t1A and t1B *may* belong to the same entity.

The anonymity set for any given shielding amount is the set of all
shielding transactions within the time window that are within the
amount tolerance.  Larger anonymity sets reduce confidence; smaller
anonymity sets (especially unique denominations) increase it.

Additionally, if a user shields a distinctive *sequence* of amounts
(e.g., 3x 1.0 ZEC + 1x 0.1 ZEC), and the same pattern is deshielded
shortly after, the combined pattern has a much smaller anonymity set
than any single amount.

Confidence range: 0.30 - 0.60, depending on:
- Amount match precision (closer match = higher confidence)
- Time proximity (closer in time = higher confidence)
- Anonymity set size (fewer competing transactions = higher confidence)
- Denomination pattern uniqueness
"""

from typing import Dict, List, Optional

from chaincluster.heuristics.base import BaseHeuristic, MergeProposal


class PoolTransitionHeuristic(BaseHeuristic):
    """Link transparent addresses across the Zcash shielded pool.

    This heuristic collects shielding (t->z) and deshielding (z->t)
    events and proposes weak links between transparent addresses when
    amount, timing, and denomination patterns match.

    Parameters
    ----------
    amount_tolerance : float
        Maximum relative difference between shielded and deshielded
        amounts to consider a match.  Default ``0.005`` (0.5%),
        accounting for typical transaction fees.
    time_window : int
        Maximum number of seconds between a shielding and deshielding
        event for them to be considered related.  Default ``86400``
        (24 hours).
    min_confidence : float
        Floor confidence for any proposal.  Default ``0.30``.
    max_confidence : float
        Ceiling confidence for any proposal.  Default ``0.60``.
    """

    DEFAULT_AMOUNT_TOLERANCE = 0.005   # 0.5%
    DEFAULT_TIME_WINDOW = 86400        # 24 hours
    DEFAULT_MIN_CONFIDENCE = 0.30
    DEFAULT_MAX_CONFIDENCE = 0.60

    def __init__(
        self,
        amount_tolerance: float = DEFAULT_AMOUNT_TOLERANCE,
        time_window: int = DEFAULT_TIME_WINDOW,
        min_confidence: float = DEFAULT_MIN_CONFIDENCE,
        max_confidence: float = DEFAULT_MAX_CONFIDENCE,
    ) -> None:
        self._amount_tolerance = amount_tolerance
        self._time_window = time_window
        self._min_confidence = min_confidence
        self._max_confidence = max_confidence

        # Internal ledgers for cross-transaction correlation.
        # These accumulate state across calls to analyze_transaction so
        # that shielding events from earlier transactions can be matched
        # against later deshielding events.
        #
        # Each entry is a dict with keys: address, amount, block_time, txid
        self._shielding_events: List[dict] = []
        self._deshielding_events: List[dict] = []

    # ------------------------------------------------------------------
    # BaseHeuristic interface
    # ------------------------------------------------------------------

    @property
    def name(self) -> str:
        return "zcash_pool_transition"

    @property
    def chain(self) -> str:
        return "zcash"

    @property
    def description(self) -> str:
        return (
            "Weakly links transparent Zcash addresses across the shielded "
            "pool by matching shielding and deshielding amounts, timing, "
            "and denomination patterns."
        )

    # ------------------------------------------------------------------
    # Core analysis
    # ------------------------------------------------------------------

    def analyze_transaction(self, tx: dict) -> List[MergeProposal]:
        """Process a single Zcash transaction and return any pool-transition
        merge proposals.

        For shielding transactions (t->z), the transparent source
        addresses and amounts are recorded.  For deshielding transactions
        (z->t), the transparent destination addresses and amounts are
        recorded.  After recording, the deshielding event is compared
        against all stored shielding events within the configured time
        and amount windows.

        Mixed transactions contribute to both ledgers.
        """
        pool_transition = tx.get("pool_transition", "")
        block_time = tx.get("block_time")
        txid = tx.get("txid", "")
        value_balance = tx.get("value_balance", 0)

        proposals: List[MergeProposal] = []

        # ---- Record and match shielding events (t -> z) ----
        if pool_transition in ("t_to_z", "mixed") and value_balance > 0:
            self._record_shielding_events(tx)

        # ---- Record and match deshielding events (z -> t) ----
        if pool_transition in ("z_to_t", "mixed") and value_balance < 0:
            new_deshield_events = self._record_deshielding_events(tx)
            proposals.extend(
                self._match_deshielding_against_shielding(new_deshield_events)
            )

        return proposals

    # ------------------------------------------------------------------
    # Batch analysis with denomination pattern matching
    # ------------------------------------------------------------------

    def analyze_transactions(self, txs: list) -> List[MergeProposal]:
        """Override the batch method to add denomination pattern matching.

        First runs the standard per-transaction analysis (amount + time
        matching), then checks for distinctive denomination sequences
        that further reduce the anonymity set.
        """
        # Standard per-transaction analysis
        proposals: List[MergeProposal] = []
        for tx in txs:
            proposals.extend(self.analyze_transaction(tx))

        # Denomination pattern matching (cross-transaction)
        proposals.extend(self._match_denomination_patterns())

        return proposals

    # ------------------------------------------------------------------
    # Event recording
    # ------------------------------------------------------------------

    def _record_shielding_events(self, tx: dict) -> List[dict]:
        """Extract and store shielding (t->z) events from a transaction.

        In a shielding transaction, the transparent inputs are the
        source addresses whose funds are entering the shielded pool.
        The amount entering the pool equals the value_balance (positive).
        """
        txid = tx.get("txid", "")
        block_time = tx.get("block_time")
        value_balance = tx.get("value_balance", 0)
        inputs = tx.get("transparent_inputs", tx.get("inputs", []))

        events = []
        source_addresses = set()
        for inp in inputs:
            addr = inp.get("address")
            if addr:
                source_addresses.add(addr)

        # Record one event per source address with the total shielded amount.
        # In practice, the entire value_balance is the amount entering the
        # shielded pool; we attribute it to each input address because they
        # are all controlled by the same entity (CIO assumption).
        for addr in source_addresses:
            event = {
                "address": addr,
                "amount": value_balance,  # zatoshis entering the pool
                "block_time": block_time,
                "txid": txid,
            }
            self._shielding_events.append(event)
            events.append(event)

        return events

    def _record_deshielding_events(self, tx: dict) -> List[dict]:
        """Extract and store deshielding (z->t) events from a transaction.

        In a deshielding transaction, the transparent outputs are the
        destination addresses receiving funds from the shielded pool.
        The amount leaving the pool equals abs(value_balance) (negative
        value_balance means outflow).
        """
        txid = tx.get("txid", "")
        block_time = tx.get("block_time")
        value_balance = tx.get("value_balance", 0)
        outputs = tx.get("transparent_outputs", tx.get("outputs", []))

        events = []
        for out in outputs:
            addr = out.get("address")
            amount = out.get("value", 0)
            if addr and amount > 0:
                event = {
                    "address": addr,
                    "amount": amount,
                    "block_time": block_time,
                    "txid": txid,
                }
                self._deshielding_events.append(event)
                events.append(event)

        return events

    # ------------------------------------------------------------------
    # Amount + time matching
    # ------------------------------------------------------------------

    def _match_deshielding_against_shielding(
        self, deshield_events: List[dict]
    ) -> List[MergeProposal]:
        """Compare new deshielding events against all stored shielding events.

        For each deshielding event, find shielding events where:
        1. The amounts match within the configured tolerance
        2. The shielding happened *before* the deshielding
        3. The time difference is within the configured window

        The confidence is computed based on amount precision, time
        proximity, and the size of the anonymity set (how many other
        shielding events also match).
        """
        proposals: List[MergeProposal] = []

        for deshield in deshield_events:
            d_addr = deshield["address"]
            d_amount = deshield["amount"]
            d_time = deshield["block_time"]

            if d_time is None or d_amount <= 0:
                continue

            # Find all matching shielding events
            matches: List[dict] = []
            for shield in self._shielding_events:
                s_time = shield["block_time"]
                s_amount = shield["amount"]
                s_addr = shield["address"]

                # Must be a different address (otherwise no link to propose)
                if s_addr == d_addr:
                    continue

                if s_time is None or s_amount <= 0:
                    continue

                # Shielding must precede deshielding
                if s_time > d_time:
                    continue

                # Time window check
                time_diff = d_time - s_time
                if time_diff > self._time_window:
                    continue

                # Amount tolerance check
                amount_diff = abs(s_amount - d_amount)
                relative_diff = amount_diff / max(s_amount, 1)
                if relative_diff > self._amount_tolerance:
                    continue

                matches.append({
                    "shield_event": shield,
                    "time_diff": time_diff,
                    "relative_diff": relative_diff,
                })

            if not matches:
                continue

            # The anonymity set is the number of matching shielding events
            anonymity_set = len(matches)

            for match in matches:
                shield = match["shield_event"]
                time_diff = match["time_diff"]
                relative_diff = match["relative_diff"]

                confidence = self._compute_confidence(
                    relative_diff=relative_diff,
                    time_diff=time_diff,
                    anonymity_set=anonymity_set,
                )

                proposals.append(
                    MergeProposal(
                        address_a=shield["address"],
                        address_b=d_addr,
                        confidence=round(confidence, 4),
                        heuristic=self.name,
                        tx_id=f"{shield['txid']}:{deshield['txid']}",
                        chain=self.chain,
                        reasoning=(
                            f"Amount match: {shield['amount']} zatoshi shielded "
                            f"from {shield['address']} (tx {shield['txid'][:16]}...) "
                            f"and {d_amount} zatoshi deshielded to {d_addr} "
                            f"(tx {deshield['txid'][:16]}...) within "
                            f"{time_diff}s. Anonymity set: {anonymity_set}."
                        ),
                        metadata={
                            "sub_heuristic": "amount_time_match",
                            "shield_txid": shield["txid"],
                            "deshield_txid": deshield["txid"],
                            "shield_amount": shield["amount"],
                            "deshield_amount": d_amount,
                            "relative_diff": round(relative_diff, 6),
                            "time_diff_seconds": time_diff,
                            "anonymity_set": anonymity_set,
                        },
                    )
                )

        return proposals

    # ------------------------------------------------------------------
    # Denomination pattern matching
    # ------------------------------------------------------------------

    def _match_denomination_patterns(self) -> List[MergeProposal]:
        """Detect distinctive denomination sequences across shield/deshield.

        If a user shields a unique pattern of amounts (e.g., 3 x 1.0 ZEC
        + 1 x 0.1 ZEC) from the same source address, and someone
        deshields the same pattern to a single destination address, the
        combined pattern has a much smaller anonymity set.

        We group shielding events by source address and deshielding
        events by destination address, build denomination fingerprints,
        and look for matches.
        """
        proposals: List[MergeProposal] = []

        # Group shielding events by source address
        shield_by_addr: Dict[str, List[dict]] = {}
        for event in self._shielding_events:
            addr = event["address"]
            shield_by_addr.setdefault(addr, []).append(event)

        # Group deshielding events by destination address
        deshield_by_addr: Dict[str, List[dict]] = {}
        for event in self._deshielding_events:
            addr = event["address"]
            deshield_by_addr.setdefault(addr, []).append(event)

        # Build denomination fingerprints for shielding groups with 2+
        # events (single events are already handled by amount matching)
        for s_addr, s_events in shield_by_addr.items():
            if len(s_events) < 2:
                continue

            s_fingerprint = self._build_denomination_fingerprint(s_events)
            s_latest_time = max(
                (e["block_time"] for e in s_events if e["block_time"]),
                default=None,
            )

            if s_latest_time is None:
                continue

            for d_addr, d_events in deshield_by_addr.items():
                if d_addr == s_addr:
                    continue
                if len(d_events) < 2:
                    continue

                d_fingerprint = self._build_denomination_fingerprint(d_events)
                d_earliest_time = min(
                    (e["block_time"] for e in d_events if e["block_time"]),
                    default=None,
                )

                if d_earliest_time is None:
                    continue

                # Deshielding must come after shielding
                if d_earliest_time < s_latest_time:
                    continue

                time_diff = d_earliest_time - s_latest_time
                if time_diff > self._time_window:
                    continue

                # Compare fingerprints
                similarity = self._fingerprint_similarity(
                    s_fingerprint, d_fingerprint
                )
                if similarity < 0.8:
                    continue

                # High similarity in denomination pattern -- propose a link
                confidence = min(
                    self._min_confidence + (similarity - 0.8) * 1.5,
                    self._max_confidence,
                )

                shield_txids = [e["txid"] for e in s_events]
                deshield_txids = [e["txid"] for e in d_events]

                proposals.append(
                    MergeProposal(
                        address_a=s_addr,
                        address_b=d_addr,
                        confidence=round(confidence, 4),
                        heuristic=self.name,
                        tx_id=f"{shield_txids[0]}:{deshield_txids[0]}",
                        chain=self.chain,
                        reasoning=(
                            f"Denomination pattern match: {len(s_events)} "
                            f"shielding events from {s_addr} match "
                            f"{len(d_events)} deshielding events to {d_addr}. "
                            f"Pattern similarity: {similarity:.2%}. "
                            f"Time gap: {time_diff}s."
                        ),
                        metadata={
                            "sub_heuristic": "denomination_pattern",
                            "shield_txids": shield_txids,
                            "deshield_txids": deshield_txids,
                            "pattern_similarity": round(similarity, 4),
                            "shield_fingerprint": s_fingerprint,
                            "deshield_fingerprint": d_fingerprint,
                            "time_diff_seconds": time_diff,
                        },
                    )
                )

        return proposals

    # ------------------------------------------------------------------
    # Confidence computation
    # ------------------------------------------------------------------

    def _compute_confidence(
        self,
        relative_diff: float,
        time_diff: int,
        anonymity_set: int,
    ) -> float:
        """Compute confidence from amount precision, time, and anonymity set.

        Scoring components (each normalised to [0, 1]):

        - **Amount precision** (weight 0.4): inverse of relative_diff.
          Perfect match (0.0) -> 1.0.  At tolerance boundary -> 0.0.
        - **Time proximity** (weight 0.3): inverse of time_diff relative
          to the window.  Immediate -> 1.0.  At window boundary -> 0.0.
        - **Anonymity set** (weight 0.3): inverse of the set size.
          Unique match (1) -> 1.0.  Large set -> approaches 0.0.
        """
        # Amount precision score
        if self._amount_tolerance > 0:
            amount_score = max(0.0, 1.0 - (relative_diff / self._amount_tolerance))
        else:
            amount_score = 1.0 if relative_diff == 0 else 0.0

        # Time proximity score
        if self._time_window > 0:
            time_score = max(0.0, 1.0 - (time_diff / self._time_window))
        else:
            time_score = 1.0 if time_diff == 0 else 0.0

        # Anonymity set score (1/n, capped at 1.0 for n=1)
        anon_score = 1.0 / max(anonymity_set, 1)

        # Weighted combination
        raw = (0.4 * amount_score) + (0.3 * time_score) + (0.3 * anon_score)

        # Scale to [min_confidence, max_confidence]
        confidence = self._min_confidence + raw * (
            self._max_confidence - self._min_confidence
        )
        return min(max(confidence, self._min_confidence), self._max_confidence)

    # ------------------------------------------------------------------
    # Denomination fingerprinting helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_denomination_fingerprint(events: List[dict]) -> List[int]:
        """Build a sorted list of amounts from a set of events.

        This is the "denomination fingerprint" -- a sorted multiset of
        amounts that characterises the pattern of shield/deshield operations.
        """
        amounts = sorted(e["amount"] for e in events if e.get("amount", 0) > 0)
        return amounts

    @staticmethod
    def _fingerprint_similarity(fp_a: List[int], fp_b: List[int]) -> float:
        """Compute the similarity between two denomination fingerprints.

        Uses a greedy matching approach: for each amount in fp_a, find
        the closest unmatched amount in fp_b.  The similarity is the
        fraction of amounts that can be matched within 0.5% tolerance.

        Returns a float in [0.0, 1.0].
        """
        if not fp_a or not fp_b:
            return 0.0

        # Work with copies to allow removal during matching
        remaining_b = list(fp_b)
        matched = 0
        total = max(len(fp_a), len(fp_b))

        for amount_a in fp_a:
            best_idx = None
            best_diff = float("inf")

            for idx, amount_b in enumerate(remaining_b):
                diff = abs(amount_a - amount_b)
                relative = diff / max(amount_a, 1)
                if relative <= 0.005 and diff < best_diff:
                    best_diff = diff
                    best_idx = idx

            if best_idx is not None:
                remaining_b.pop(best_idx)
                matched += 1

        return matched / total if total > 0 else 0.0

    # ------------------------------------------------------------------
    # State management
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """Clear all accumulated shielding and deshielding events.

        Useful when switching to a different analysis context or to
        free memory after a large batch.
        """
        self._shielding_events.clear()
        self._deshielding_events.clear()

    @property
    def shielding_event_count(self) -> int:
        """Return the number of stored shielding events."""
        return len(self._shielding_events)

    @property
    def deshielding_event_count(self) -> int:
        """Return the number of stored deshielding events."""
        return len(self._deshielding_events)
