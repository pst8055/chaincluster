"""Common Input Ownership (CIO) heuristic for Bitcoin clustering.

The fundamental insight: if multiple distinct addresses appear as inputs
in the same Bitcoin transaction, they are almost certainly controlled by
the same entity -- because spending requires the private key for each
input.  The main exception is CoinJoin transactions, which deliberately
mix inputs from multiple users.
"""

from itertools import combinations
from typing import List, Optional, Callable

from chaincluster.heuristics.base import BaseHeuristic, MergeProposal


class CommonInputHeuristic(BaseHeuristic):
    """Common Input Ownership (CIO) heuristic.

    If multiple inputs are spent in the same transaction, the addresses
    that funded those inputs are presumed to belong to the same wallet /
    entity.  This is the single most powerful Bitcoin clustering
    heuristic and forms the backbone of virtually every chain-analysis
    tool.

    Parameters
    ----------
    coinjoin_detector : callable, optional
        A function ``(tx: dict) -> bool`` that returns *True* when the
        transaction appears to be a CoinJoin.  When supplied, CIO
        proposals are suppressed for CoinJoin transactions to avoid
        false positives.
    """

    CIO_CONFIDENCE = 0.95

    def __init__(self, coinjoin_detector: Optional[Callable[[dict], bool]] = None):
        self._coinjoin_detector = coinjoin_detector

    # ------------------------------------------------------------------
    # BaseHeuristic interface
    # ------------------------------------------------------------------

    @property
    def name(self) -> str:
        return "common_input_ownership"

    @property
    def chain(self) -> str:
        return "bitcoin"

    @property
    def description(self) -> str:
        return (
            "Addresses co-spent as inputs in the same transaction are "
            "assumed to be controlled by the same entity."
        )

    # ------------------------------------------------------------------
    # Core analysis
    # ------------------------------------------------------------------

    def analyze_transaction(self, tx: dict) -> List[MergeProposal]:
        """Return merge proposals for every pair of input addresses.

        Expected transaction schema (Blockstream / Mempool style)::

            {
                "txid": "abc123...",
                "vin": [
                    {
                        "prevout": {
                            "scriptpubkey_address": "bc1q...",
                            ...
                        },
                        "is_coinbase": false,
                        ...
                    },
                    ...
                ],
                "vout": [ ... ]
            }

        Parameters
        ----------
        tx : dict
            A decoded Bitcoin transaction.

        Returns
        -------
        list[MergeProposal]
            One proposal per unique pair of input addresses.
        """
        txid = tx.get("txid", "")

        # ----- Skip coinbase transactions (no real inputs) -----
        vin = tx.get("vin", [])
        if self._is_coinbase(vin):
            return []

        # ----- Skip CoinJoin transactions when detector is available -----
        if self._coinjoin_detector is not None and self._coinjoin_detector(tx):
            return []

        # ----- Extract unique input addresses -----
        input_addresses = self._extract_input_addresses(vin)
        if len(input_addresses) < 2:
            return []

        # ----- Propose merging every pair -----
        proposals: List[MergeProposal] = []
        sorted_addrs = sorted(input_addresses)

        for addr_a, addr_b in combinations(sorted_addrs, 2):
            proposals.append(
                MergeProposal(
                    address_a=addr_a,
                    address_b=addr_b,
                    confidence=self.CIO_CONFIDENCE,
                    heuristic=self.name,
                    tx_id=txid,
                    chain=self.chain,
                    reasoning=(
                        f"Addresses co-spent as inputs in tx {txid}"
                    ),
                    metadata={
                        "total_inputs": len(vin),
                        "unique_input_addresses": len(input_addresses),
                    },
                )
            )

        return proposals

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _is_coinbase(vin: list) -> bool:
        """Return True if the transaction's inputs indicate a coinbase tx."""
        if not vin:
            return False
        # Blockstream/Mempool format
        if vin[0].get("is_coinbase", False):
            return True
        # bitcoind RPC format
        if "coinbase" in vin[0]:
            return True
        return False

    @staticmethod
    def _extract_input_addresses(vin: list) -> set:
        """Return the set of unique addresses funding the transaction inputs."""
        addresses: set = set()
        for inp in vin:
            # Blockstream / Mempool format
            prevout = inp.get("prevout", {})
            addr = prevout.get("scriptpubkey_address")
            if addr:
                addresses.add(addr)
                continue
            # bitcoind RPC enriched format
            addr = inp.get("address")
            if addr:
                addresses.add(addr)
        return addresses
