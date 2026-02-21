"""Peel chain detection heuristic for Bitcoin transactions.

A *peel chain* is a pattern where an entity repeatedly sends small
payments to external recipients while returning the bulk of the funds
back to a new address they control.  Each "peel" transaction has two
outputs: a large one (self-payment / change) and a small one (the
actual payment).  Following the large output across successive
transactions reveals the chain.

This heuristic:
1. Proposes pairwise merges between each input address and the likely
   change (large-output) address in a single transaction.
2. Optionally follows the chain across multiple hops when a
   BitcoinAdapter is available.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

from chaincluster.heuristics.base import BaseHeuristic, MergeProposal

logger = logging.getLogger(__name__)

PEEL_RATIO_THRESHOLD: float = 0.80
"""Minimum ratio of the larger output to total output value."""


class PeelChainHeuristic(BaseHeuristic):
    """Detect peel-chain transactions and propose address merges.

    A peel transaction has exactly two outputs where one output carries
    at least 80% of the total output value.  The large output is the
    likely self-payment (change), so its address is proposed for merging
    with input addresses.
    """

    # ------------------------------------------------------------------
    # BaseHeuristic interface
    # ------------------------------------------------------------------

    @property
    def name(self) -> str:
        return "peel_chain"

    @property
    def chain(self) -> str:
        return "bitcoin"

    @property
    def description(self) -> str:
        return "Detect sequential peel-chain self-payment patterns"

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def __init__(self, adapter=None, max_chain_length: int = 20) -> None:
        """Initialise the peel-chain heuristic.

        Parameters:
            adapter: Optional BitcoinAdapter for looking up subsequent txs.
            max_chain_length: Stop following after this many hops.
        """
        self.adapter = adapter
        self.max_chain_length: int = max_chain_length

    # ------------------------------------------------------------------
    # Core analysis
    # ------------------------------------------------------------------

    def analyze_transaction(self, tx: dict) -> List[MergeProposal]:
        """Analyze a single transaction for the peel pattern.

        For qualifying 2-output transactions where one output dominates
        (>80% of total output value), pairwise MergeProposals are
        returned linking each input address with the large-output
        (change) address.
        """
        is_peel, info = self._is_peel_pattern(tx)
        if not is_peel:
            return []

        input_addresses: List[str] = []
        for inp in tx.get("inputs", []):
            addr = inp.get("address")
            if addr and addr not in input_addresses:
                input_addresses.append(addr)
        if not input_addresses:
            return []

        peel_idx: int = info["peel_output_idx"]
        peel_output = tx["outputs"][peel_idx]
        peel_addr: Optional[str] = peel_output.get("address")
        if not peel_addr:
            return []

        confidence = self._calculate_confidence(info["ratio"])
        txid = tx.get("txid", "")
        reason = (
            f"Peel pattern: output #{peel_idx} carries "
            f"{info['ratio']:.1%} of total value"
        )

        proposals: List[MergeProposal] = []
        for in_addr in input_addresses:
            if in_addr == peel_addr:
                continue
            proposals.append(MergeProposal(
                address_a=in_addr,
                address_b=peel_addr,
                confidence=confidence,
                heuristic=self.name,
                tx_id=txid,
                chain=self.chain,
                reasoning=reason,
                metadata={
                    "peel_output_idx": peel_idx,
                    "payment_output_idx": info["payment_output_idx"],
                    "ratio": info["ratio"],
                },
            ))
        return proposals

    # ------------------------------------------------------------------
    # Chain-following
    # ------------------------------------------------------------------

    def detect_peel_chain(
        self,
        starting_tx: dict,
        adapter=None,
    ) -> List[Tuple[str, str, str, int, int]]:
        """Follow a peel chain starting from *starting_tx*.

        At each hop the method identifies the likely peel output, then
        uses the adapter to fetch the next spending transaction.

        Returns:
            List of ``(tx_id, peel_address, payment_address,
            peel_amount, payment_amount)`` tuples.  Empty if the
            starting tx does not match or no adapter is available.
        """
        _adapter = adapter or self.adapter
        chain: List[Tuple[str, str, str, int, int]] = []
        current_tx = starting_tx

        for _ in range(self.max_chain_length):
            is_peel, info = self._is_peel_pattern(current_tx)
            if not is_peel:
                break

            peel_idx: int = info["peel_output_idx"]
            payment_idx: int = info["payment_output_idx"]
            peel_out = current_tx["outputs"][peel_idx]
            payment_out = current_tx["outputs"][payment_idx]

            peel_addr = peel_out.get("address") or "unknown"
            payment_addr = payment_out.get("address") or "unknown"
            peel_amount: int = peel_out.get("value", 0)
            payment_amount: int = payment_out.get("value", 0)

            chain.append((
                current_tx.get("txid", ""),
                peel_addr,
                payment_addr,
                peel_amount,
                payment_amount,
            ))

            if _adapter is None:
                logger.debug(
                    "No adapter -- stopping peel chain after %d hop(s).",
                    len(chain),
                )
                break

            next_tx = self._fetch_spending_tx(_adapter, current_tx, peel_idx)
            if next_tx is None:
                break
            current_tx = next_tx

        return chain

    # ------------------------------------------------------------------
    # Pattern detection
    # ------------------------------------------------------------------

    def _is_peel_pattern(self, tx: dict) -> Tuple[bool, Dict]:
        """Check whether *tx* matches the peel-chain pattern.

        Criteria: 1-2 inputs, exactly 2 outputs, one output >= 80% of
        total output value.

        Returns:
            ``(True, info_dict)`` or ``(False, {})``.
        """
        empty: Dict = {}
        inputs: list = tx.get("inputs", [])
        outputs: list = tx.get("outputs", [])

        if len(inputs) < 1 or len(inputs) > 2:
            return False, empty
        if len(outputs) != 2:
            return False, empty

        val_0: int = outputs[0].get("value", 0)
        val_1: int = outputs[1].get("value", 0)
        total: int = val_0 + val_1
        if total == 0:
            return False, empty

        ratio_0 = val_0 / total
        ratio_1 = val_1 / total

        if ratio_0 >= PEEL_RATIO_THRESHOLD:
            return True, {
                "peel_output_idx": 0,
                "payment_output_idx": 1,
                "ratio": ratio_0,
            }
        if ratio_1 >= PEEL_RATIO_THRESHOLD:
            return True, {
                "peel_output_idx": 1,
                "payment_output_idx": 0,
                "ratio": ratio_1,
            }
        return False, empty

    # ------------------------------------------------------------------
    # Confidence mapping
    # ------------------------------------------------------------------

    @staticmethod
    def _calculate_confidence(ratio: float) -> float:
        """Map the peel ratio to a confidence score.

        * ratio >= 0.95  ->  0.80
        * ratio >= 0.90  ->  0.70
        * ratio >= 0.80  ->  0.50
        * ratio <  0.80  ->  0.30
        """
        if ratio >= 0.95:
            return 0.80
        if ratio >= 0.90:
            return 0.70
        if ratio >= 0.80:
            return 0.50
        return 0.30

    # ------------------------------------------------------------------
    # Adapter helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _fetch_spending_tx(adapter, tx: dict, output_idx: int):
        """Use *adapter* to find the transaction spending the given output.

        Returns the spending transaction dict, or None if the output is
        unspent or the look-up fails.
        """
        txid: str = tx.get("txid", "")
        if not txid:
            return None
        try:
            return adapter.get_spending_tx(txid, output_idx)
        except AttributeError:
            logger.debug(
                "Adapter %r does not implement get_spending_tx.",
                type(adapter),
            )
            return None
        except Exception:
            logger.debug(
                "Failed to fetch spending tx for %s:%d",
                txid, output_idx, exc_info=True,
            )
            return None
