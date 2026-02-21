"""Bitcoin-style UTXO clustering adapted for Cardano Extended UTXO model.

Cardano uses an Extended UTXO (EUTXO) model that is structurally similar
to Bitcoin -- transactions consume input UTXOs and produce output UTXOs.
This means the classic Bitcoin clustering heuristics can be applied:

1. **Common Input Ownership (CIO)**: if multiple addresses appear as inputs
   to the same transaction, they are likely controlled by the same entity.
2. **Change detection**: one of the outputs is likely "change" returning
   excess funds to the sender.

However, Cardano adds complexity:

- **Multi-asset UTXOs**: outputs can carry native tokens alongside ADA.
- **Plutus scripts**: smart contract transactions may have inputs from
  unrelated parties (e.g., DEX swaps).  These MUST be filtered out.
- **Minimum UTXO value**: Cardano requires a minimum ADA value per UTXO
  (currently ~1 ADA), which affects change detection heuristics.

Confidence levels
-----------------
- Common Input Ownership (non-script tx):   0.90
- Change detection:                          0.60 - 0.75
"""

from __future__ import annotations

import logging
from typing import List, Optional, Set

from chaincluster.heuristics.base import BaseHeuristic, MergeProposal

logger = logging.getLogger(__name__)

# Confidence constants
CIO_CONFIDENCE = 0.90
CHANGE_HIGH_CONFIDENCE = 0.75
CHANGE_MEDIUM_CONFIDENCE = 0.65
CHANGE_LOW_CONFIDENCE = 0.60

# Cardano minimum UTXO in lovelace (approximately 1 ADA)
MIN_UTXO_LOVELACE = 1_000_000

# Maximum number of outputs before we suspect a batch/distribution tx
MAX_OUTPUTS_FOR_CHANGE = 10

# ADA amounts considered "round" (in lovelace)
ROUND_ADA_AMOUNTS = {
    1_000_000, 2_000_000, 5_000_000, 10_000_000,
    20_000_000, 50_000_000, 100_000_000, 500_000_000,
    1_000_000_000, 5_000_000_000, 10_000_000_000,
}


class CardanoUTXOHeuristic(BaseHeuristic):
    """Apply Bitcoin-style CIO and change detection to Cardano EUTXO.

    Examines non-script transactions and applies:
    1. Common Input Ownership (CIO) at 0.90 confidence
    2. Change output detection at 0.60-0.75 confidence

    Transactions involving Plutus scripts are skipped entirely, as their
    inputs may belong to unrelated parties.

    Parameters
    ----------
    skip_script_txs : bool
        If True (default), skip transactions with Plutus scripts.
    min_inputs_for_cio : int
        Minimum number of distinct input addresses for CIO (default: 2).
    """

    def __init__(
        self,
        skip_script_txs: bool = True,
        min_inputs_for_cio: int = 2,
    ) -> None:
        self._skip_scripts = skip_script_txs
        self._min_inputs = min_inputs_for_cio
        self._known_addresses: Set[str] = set()

    @property
    def name(self) -> str:
        return "cardano_utxo_cluster"

    @property
    def chain(self) -> str:
        return "cardano"

    @property
    def description(self) -> str:
        return (
            "Applies Bitcoin-style Common Input Ownership and change "
            "detection heuristics to Cardano Extended UTXO transactions."
        )

    # ------------------------------------------------------------------ #
    # Single-transaction analysis
    # ------------------------------------------------------------------ #

    def analyze_transaction(self, tx: dict) -> List[MergeProposal]:
        """Analyze a Cardano transaction for CIO and change patterns.

        Parameters
        ----------
        tx : dict
            Normalised Cardano transaction.

        Returns
        -------
        List[MergeProposal]
        """
        proposals: List[MergeProposal] = []
        txid = tx.get("txid", "")

        # Skip coinbase-equivalent transactions
        if tx.get("is_coinbase", False):
            return proposals

        # Skip Plutus script transactions
        if self._skip_scripts and tx.get("has_scripts", False):
            logger.debug("Skipping script tx %s for UTXO clustering", txid)
            return proposals

        # 1. Common Input Ownership
        proposals.extend(self._apply_cio(tx))

        # 2. Change detection
        proposals.extend(self._detect_change(tx))

        return proposals

    # ------------------------------------------------------------------ #
    # Common Input Ownership
    # ------------------------------------------------------------------ #

    def _apply_cio(self, tx: dict) -> List[MergeProposal]:
        """All distinct input addresses belong to the same entity."""
        txid = tx.get("txid", "")
        input_addrs = self._unique_input_addresses(tx)

        if len(input_addrs) < self._min_inputs:
            return []

        proposals: List[MergeProposal] = []

        # Chain-link: A-B, B-C, C-D, ...
        for i in range(len(input_addrs) - 1):
            proposals.append(MergeProposal(
                address_a=input_addrs[i],
                address_b=input_addrs[i + 1],
                confidence=CIO_CONFIDENCE,
                heuristic=self.name,
                tx_id=txid,
                chain=self.chain,
                reasoning=(
                    f"Common Input Ownership: {len(input_addrs)} distinct "
                    f"input addresses co-signed tx {txid[:16]}..."
                ),
                metadata={
                    "pattern": "common_input_ownership",
                    "input_count": len(input_addrs),
                },
            ))

        # Track addresses for change detection
        for addr in input_addrs:
            self._known_addresses.add(addr.lower())

        return proposals

    # ------------------------------------------------------------------ #
    # Change detection
    # ------------------------------------------------------------------ #

    def _detect_change(self, tx: dict) -> List[MergeProposal]:
        """Identify the likely change output and link it to the sender.

        Change detection signals:
        - Output address appears in inputs (address reuse)
        - Output has a non-round ADA amount
        - Output is the only one going to a "new" address
        - Output carries no native tokens (pure ADA change)

        Anti-signals (reduce confidence):
        - Too many outputs (batch transaction)
        - Output has native tokens (likely intentional transfer)
        - Output goes to a known address (not change)
        """
        txid = tx.get("txid", "")
        inputs = tx.get("inputs", [])
        outputs = tx.get("outputs", [])

        if len(outputs) > MAX_OUTPUTS_FOR_CHANGE:
            return []

        if len(outputs) < 2:
            return []  # Single output -- no change to detect

        input_addrs = set(
            inp.get("address", "").lower()
            for inp in inputs if inp.get("address")
        )

        if not input_addrs:
            return []

        # Score each output for "changeness"
        best_change_score = -1.0
        best_change_output: Optional[dict] = None

        for out in outputs:
            out_addr = out.get("address", "").lower()
            if not out_addr:
                continue

            score = 0.0

            # Signal: address reuse (output address is also an input)
            if out_addr in input_addrs:
                score += 3.0

            # Signal: non-round ADA amount
            lovelace = out.get("lovelace", out.get("value", 0))
            if lovelace not in ROUND_ADA_AMOUNTS and lovelace > MIN_UTXO_LOVELACE:
                score += 1.0

            # Signal: no native tokens (pure ADA change)
            native_tokens = out.get("native_tokens", [])
            if not native_tokens:
                score += 1.0
            else:
                score -= 1.0  # Carrying tokens is less likely change

            # Signal: first-time address (not previously known)
            if out_addr not in self._known_addresses:
                score += 0.5

            if score > best_change_score:
                best_change_score = score
                best_change_output = out

        if best_change_output is None or best_change_score < 1.0:
            return []

        change_addr = best_change_output.get("address", "")
        if not change_addr:
            return []

        # Determine confidence based on score
        if best_change_score >= 4.0:
            confidence = CHANGE_HIGH_CONFIDENCE
        elif best_change_score >= 2.5:
            confidence = CHANGE_MEDIUM_CONFIDENCE
        else:
            confidence = CHANGE_LOW_CONFIDENCE

        # Link the change address to the first input address
        first_input = inputs[0].get("address", "")
        if not first_input or first_input.lower() == change_addr.lower():
            return []

        # Track the change address
        self._known_addresses.add(change_addr.lower())

        return [MergeProposal(
            address_a=first_input,
            address_b=change_addr,
            confidence=confidence,
            heuristic=self.name,
            tx_id=txid,
            chain=self.chain,
            reasoning=(
                f"Change detection: output to {change_addr[:20]}... scored "
                f"{best_change_score:.1f} as likely change in tx {txid[:16]}..."
            ),
            metadata={
                "pattern": "change_detection",
                "change_score": best_change_score,
                "change_lovelace": best_change_output.get("lovelace",
                                   best_change_output.get("value", 0)),
                "has_native_tokens": bool(best_change_output.get("native_tokens")),
            },
        )]

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #

    def _unique_input_addresses(self, tx: dict) -> List[str]:
        """Extract unique non-empty input addresses preserving order."""
        seen: set[str] = set()
        result: list[str] = []
        for inp in tx.get("inputs", []):
            addr = inp.get("address", "")
            if addr and addr.lower() not in seen:
                seen.add(addr.lower())
                result.append(addr)
        return result

    def add_known_address(self, address: str) -> None:
        """Register an address as previously seen (for change detection)."""
        self._known_addresses.add(address.lower())
