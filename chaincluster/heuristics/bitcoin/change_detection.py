"""Change address detection heuristic for Bitcoin clustering.

When a Bitcoin user spends a UTXO whose value exceeds the intended
payment, the surplus is sent back to a *change address* controlled by
the same wallet.  Identifying this change output lets us link it back
to the sender's input addresses.

This module combines five independent sub-heuristics, each assigning a
score to every transaction output.  The output with the highest
combined score (above a minimum threshold) is considered the most
likely change output.

Sub-heuristics and their individual weight scores:

1. **Round number**      (0.3) -- payments tend to be round amounts;
   change is whatever is left over.
2. **Address reuse**     (0.9) -- output sent back to an address that
   already appeared among inputs is almost certainly change.
3. **Script type match** (0.4) -- wallets usually generate change
   addresses of the same script type as their inputs (e.g. P2WPKH).
4. **Smallest output**   (0.2) -- in a 2-output tx the smaller output
   is slightly more likely to be change.
5. **First-time address** (0.3) -- output to an address with no prior
   on-chain history is more likely a fresh change address.
"""

from typing import Dict, List, Optional, Set

from chaincluster.heuristics.base import BaseHeuristic, MergeProposal


class ChangeDetectionHeuristic(BaseHeuristic):
    """Identifies probable change outputs and links them to input addresses.

    Parameters
    ----------
    address_history : dict, optional
        Mapping ``address -> int`` giving the number of prior on-chain
        appearances for known addresses.  Used by the *first-time
        address* sub-heuristic.  When ``None``, that signal is skipped.
    """

    # Sub-heuristic score weights
    SCORE_ROUND_NUMBER = 0.3
    SCORE_ADDRESS_REUSE = 0.9
    SCORE_SCRIPT_TYPE_MATCH = 0.4
    SCORE_SMALLEST_OUTPUT = 0.2
    SCORE_FIRST_TIME_ADDRESS = 0.3

    # Sum of all possible scores (used to normalise confidence)
    MAX_POSSIBLE_SCORE = (
        SCORE_ROUND_NUMBER
        + SCORE_ADDRESS_REUSE
        + SCORE_SCRIPT_TYPE_MATCH
        + SCORE_SMALLEST_OUTPUT
        + SCORE_FIRST_TIME_ADDRESS
    )

    # Minimum combined score before we emit a proposal
    MIN_SCORE_THRESHOLD = 0.5

    # Maximum confidence we will ever assign
    MAX_CONFIDENCE = 0.9

    def __init__(self, address_history: Optional[Dict[str, int]] = None):
        self._address_history = address_history or {}

    # ------------------------------------------------------------------
    # BaseHeuristic interface
    # ------------------------------------------------------------------

    @property
    def name(self) -> str:
        return "change_detection"

    @property
    def chain(self) -> str:
        return "bitcoin"

    @property
    def description(self) -> str:
        return (
            "Detects likely change outputs using five scoring signals "
            "and links the change address to the transaction's input "
            "addresses."
        )

    # ------------------------------------------------------------------
    # Core analysis
    # ------------------------------------------------------------------

    def analyze_transaction(self, tx: dict) -> List[MergeProposal]:
        """Score each output and propose merging the likely change address.

        Expected transaction schema (Blockstream / Mempool style)::

            {
                "txid": "abc123...",
                "vin": [
                    {
                        "prevout": {
                            "scriptpubkey_address": "bc1q...",
                            "scriptpubkey_type": "v0_p2wpkh",
                            "value": 100000,
                        },
                        "is_coinbase": false,
                    },
                    ...
                ],
                "vout": [
                    {
                        "scriptpubkey_address": "bc1q...",
                        "scriptpubkey_type": "v0_p2wpkh",
                        "value": 50000,
                    },
                    ...
                ],
            }

        Returns
        -------
        list[MergeProposal]
            Zero or one proposal linking the change address to the
            first input address.
        """
        txid = tx.get("txid", "")
        vin = tx.get("vin", [])
        vout = tx.get("vout", [])

        # Need at least 1 input and 2 outputs to detect change
        if not vin or len(vout) < 2:
            return []

        # Skip coinbase
        if self._is_coinbase(vin):
            return []

        # Gather input metadata
        input_addresses = self._get_input_addresses(vin)
        input_script_types = self._get_input_script_types(vin)

        if not input_addresses:
            return []

        # Score every output
        scores = self._score_outputs(tx, input_addresses, input_script_types)

        if not scores:
            return []

        # Pick the output index with the highest combined score
        best_idx = max(scores, key=scores.get)
        best_score = scores[best_idx]

        if best_score < self.MIN_SCORE_THRESHOLD:
            return []

        # Resolve the address of the winning output
        change_address = self._output_address(vout[best_idx])
        if not change_address:
            return []

        # Do not propose if the change address is already an input
        # (address_reuse scored it highly, but the CIO heuristic will
        # handle that link -- we still emit here for completeness if
        # the address *is* reused, because it strongly signals change).
        first_input = sorted(input_addresses)[0]

        # Avoid self-merge
        if change_address == first_input:
            # Try the second input if available
            remaining = sorted(input_addresses - {change_address})
            if not remaining:
                return []
            first_input = remaining[0]

        confidence = min(best_score / self.MAX_POSSIBLE_SCORE, self.MAX_CONFIDENCE)

        return [
            MergeProposal(
                address_a=first_input,
                address_b=change_address,
                confidence=round(confidence, 4),
                heuristic=self.name,
                tx_id=txid,
                chain=self.chain,
                reasoning=(
                    f"Output #{best_idx} (address {change_address}) identified "
                    f"as likely change in tx {txid} with combined score "
                    f"{best_score:.2f}/{self.MAX_POSSIBLE_SCORE:.2f}"
                ),
                metadata={
                    "change_output_index": best_idx,
                    "combined_score": round(best_score, 4),
                    "max_possible_score": self.MAX_POSSIBLE_SCORE,
                },
            )
        ]

    # ------------------------------------------------------------------
    # Scoring engine
    # ------------------------------------------------------------------

    def _score_outputs(
        self,
        tx: dict,
        input_addresses: Set[str],
        input_script_types: Set[str],
    ) -> Dict[int, float]:
        """Return ``{output_index: combined_score}`` for each output."""
        vout = tx.get("vout", [])
        scores: Dict[int, float] = {}

        for idx, out in enumerate(vout):
            score = 0.0
            addr = self._output_address(out)
            value = out.get("value", 0)
            script_type = out.get("scriptpubkey_type", "")

            # 1. Round number -- non-round outputs are more likely change
            if not self._is_round_amount(value):
                score += self.SCORE_ROUND_NUMBER

            # 2. Address reuse -- output to an input address
            if addr and addr in input_addresses:
                score += self.SCORE_ADDRESS_REUSE

            # 3. Script type match -- same type as inputs
            if script_type and script_type in input_script_types:
                score += self.SCORE_SCRIPT_TYPE_MATCH

            # 4. Smallest output (only meaningful for 2-output txs)
            if len(vout) == 2:
                other_value = vout[1 - idx].get("value", 0)
                if value < other_value:
                    score += self.SCORE_SMALLEST_OUTPUT

            # 5. First-time address -- no prior history
            if addr and self._is_first_time_address(addr):
                score += self.SCORE_FIRST_TIME_ADDRESS

            scores[idx] = score

        return scores

    # ------------------------------------------------------------------
    # Sub-heuristic helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _is_round_amount(value: int) -> bool:
        """Return True when *value* (in satoshis) is a round number.

        We define "round" as divisible by 10 000 sats (0.0001 BTC).
        Payments are commonly specified in round BTC amounts, while
        change is the residual and therefore rarely round.
        """
        if value <= 0:
            return False
        return value % 10_000 == 0

    def _check_address_reuse(self, tx: dict) -> Dict[int, float]:
        """Return per-output scores for the address-reuse signal."""
        input_addrs = self._get_input_addresses(tx.get("vin", []))
        result: Dict[int, float] = {}
        for idx, out in enumerate(tx.get("vout", [])):
            addr = self._output_address(out)
            result[idx] = self.SCORE_ADDRESS_REUSE if addr in input_addrs else 0.0
        return result

    def _check_script_type_match(self, tx: dict) -> Dict[int, float]:
        """Return per-output scores for the script-type-match signal."""
        input_types = self._get_input_script_types(tx.get("vin", []))
        result: Dict[int, float] = {}
        for idx, out in enumerate(tx.get("vout", [])):
            stype = out.get("scriptpubkey_type", "")
            result[idx] = self.SCORE_SCRIPT_TYPE_MATCH if stype in input_types else 0.0
        return result

    def _is_first_time_address(self, address: str) -> bool:
        """Return True if *address* has no prior on-chain history."""
        return self._address_history.get(address, 0) == 0

    # ------------------------------------------------------------------
    # Transaction field accessors
    # ------------------------------------------------------------------

    @staticmethod
    def _is_coinbase(vin: list) -> bool:
        if not vin:
            return False
        if vin[0].get("is_coinbase", False):
            return True
        if "coinbase" in vin[0]:
            return True
        return False

    @staticmethod
    def _get_input_addresses(vin: list) -> Set[str]:
        addresses: Set[str] = set()
        for inp in vin:
            prevout = inp.get("prevout", {})
            addr = prevout.get("scriptpubkey_address") or inp.get("address")
            if addr:
                addresses.add(addr)
        return addresses

    @staticmethod
    def _get_input_script_types(vin: list) -> Set[str]:
        types: Set[str] = set()
        for inp in vin:
            prevout = inp.get("prevout", {})
            stype = prevout.get("scriptpubkey_type")
            if stype:
                types.add(stype)
        return types

    @staticmethod
    def _output_address(out: dict) -> Optional[str]:
        return out.get("scriptpubkey_address") or out.get("address")
