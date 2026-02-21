"""Native token transfer clustering heuristic for Cardano.

Cardano supports **native tokens** -- user-defined fungible and non-fungible
tokens that live directly in UTXOs alongside ADA, without requiring smart
contracts.  Each native token is identified by a (policy_id, asset_name)
pair.

Forensic insight
----------------
When rare or unique tokens (especially NFTs with quantity=1 or low-
circulation tokens) move between addresses in the same transaction, it
is a strong signal that those addresses belong to the same entity.
The rarer the token, the higher the confidence.

Confidence levels
-----------------
- NFT (quantity=1 globally):                       0.75 - 0.80
- Very rare token (< 100 total supply):            0.65 - 0.75
- Low-circulation token (< 10,000 supply):         0.50 - 0.65
- Common token (>= 10,000 supply):                 not scored (too common)

The heuristic does NOT cluster based on ADA-only transactions.  It
specifically targets multi-asset UTXOs that carry native tokens.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple

from chaincluster.heuristics.base import BaseHeuristic, MergeProposal

logger = logging.getLogger(__name__)

# Confidence thresholds based on token rarity
NFT_CONFIDENCE = 0.80
VERY_RARE_CONFIDENCE = 0.70
LOW_CIRC_CONFIDENCE = 0.55
RARE_SUPPLY_THRESHOLD = 100
LOW_CIRC_SUPPLY_THRESHOLD = 10_000

# Minimum number of distinct addresses involved to trigger clustering
MIN_ADDRESSES = 2


class NativeTokenHeuristic(BaseHeuristic):
    """Cluster Cardano addresses by native token transfer patterns.

    If rare/unique NFTs or low-circulation tokens move between addresses
    in the same transaction, those addresses are likely controlled by the
    same entity.

    Parameters
    ----------
    token_supply_cache : dict, optional
        Pre-populated cache mapping asset unit strings to their total
        supply (int).  When absent, the heuristic uses quantity=1 in the
        transaction as a proxy for NFT status.
    adapter : optional
        CardanoAdapter for fetching asset info on-demand.
    """

    def __init__(
        self,
        token_supply_cache: Optional[Dict[str, int]] = None,
        adapter=None,
    ) -> None:
        self._supply_cache: Dict[str, int] = token_supply_cache or {}
        self._adapter = adapter

    # ------------------------------------------------------------------ #
    # BaseHeuristic interface
    # ------------------------------------------------------------------ #

    @property
    def name(self) -> str:
        return "cardano_native_token"

    @property
    def chain(self) -> str:
        return "cardano"

    @property
    def description(self) -> str:
        return (
            "Clusters Cardano addresses that exchange rare native tokens "
            "(NFTs or low-circulation tokens) in the same transaction."
        )

    # ------------------------------------------------------------------ #
    # Single-transaction analysis
    # ------------------------------------------------------------------ #

    def analyze_transaction(self, tx: dict) -> List[MergeProposal]:
        """Analyze a single Cardano transaction for native token clustering.

        For each rare native token that appears in the transaction,
        identifies which addresses sent it (inputs) and which received
        it (outputs), and proposes merging senders with non-change
        recipients.

        Parameters
        ----------
        tx : dict
            Normalised Cardano transaction.

        Returns
        -------
        List[MergeProposal]
            Merge proposals based on rare token transfers.
        """
        proposals: List[MergeProposal] = []
        txid = tx.get("txid", "")

        # Skip scripted/smart-contract transactions -- token movements
        # in DeFi protocols are not indicative of same-entity ownership
        if tx.get("has_scripts", False):
            return proposals

        # Collect native tokens from inputs and outputs
        token_senders = self._map_tokens_to_addresses(tx.get("inputs", []))
        token_receivers = self._map_tokens_to_addresses(tx.get("outputs", []))

        # Find tokens that appear in both inputs and outputs
        shared_tokens = set(token_senders.keys()) & set(token_receivers.keys())

        if not shared_tokens:
            return proposals

        # For each shared token, assess rarity and generate proposals
        for token_unit in shared_tokens:
            supply = self._get_token_supply(token_unit)
            confidence = self._supply_to_confidence(supply)

            if confidence is None:
                continue  # Token is too common

            senders = token_senders[token_unit]
            receivers = token_receivers[token_unit]

            # Exclude change-like patterns: if a sender also appears in
            # receivers, that is likely change going back to the same address
            non_change_receivers = [
                r for r in receivers
                if r.lower() not in {s.lower() for s in senders}
            ]

            # All senders are the same entity (CIO assumption)
            all_related = list(dict.fromkeys(senders + non_change_receivers))

            if len(all_related) < MIN_ADDRESSES:
                continue

            # Emit chain-linked proposals
            for i in range(len(all_related) - 1):
                proposals.append(MergeProposal(
                    address_a=all_related[i],
                    address_b=all_related[i + 1],
                    confidence=confidence,
                    heuristic=self.name,
                    tx_id=txid,
                    chain=self.chain,
                    reasoning=(
                        f"Rare native token {token_unit[:24]}... (supply={supply}) "
                        f"transferred between addresses in tx {txid[:16]}... "
                        f"-- likely same entity."
                    ),
                    metadata={
                        "pattern": "rare_token_transfer",
                        "token_unit": token_unit,
                        "token_supply": supply,
                        "sender_count": len(senders),
                        "receiver_count": len(non_change_receivers),
                    },
                ))

        return proposals

    # ------------------------------------------------------------------ #
    # Batch analysis for NFT provenance chains
    # ------------------------------------------------------------------ #

    def analyze_nft_provenance(
        self,
        txs: List[dict],
        nft_unit: str,
    ) -> List[MergeProposal]:
        """Track an NFT across transactions and link all holding addresses.

        Given a sequence of transactions involving a specific NFT, link
        all addresses that held the NFT.  This is useful for provenance
        analysis.

        Parameters
        ----------
        txs : List[dict]
            Transactions involving the NFT, in chronological order.
        nft_unit : str
            The asset unit string (policy_id + asset_name_hex).

        Returns
        -------
        List[MergeProposal]
            Chain of merge proposals linking NFT holders.
        """
        proposals: List[MergeProposal] = []
        holders: List[str] = []

        for tx in txs:
            txid = tx.get("txid", "")

            # Find who sent the NFT
            for inp in tx.get("inputs", []):
                for token in inp.get("native_tokens", []):
                    if token.get("unit", "") == nft_unit:
                        addr = inp.get("address", "")
                        if addr and addr not in holders:
                            holders.append(addr)

            # Find who received the NFT
            for out in tx.get("outputs", []):
                for token in out.get("native_tokens", []):
                    if token.get("unit", "") == nft_unit:
                        addr = out.get("address", "")
                        if addr and addr not in holders:
                            holders.append(addr)

        # Link consecutive holders (weaker confidence -- they may be
        # different entities trading the NFT)
        # We only link sender and receiver within the SAME transaction
        # at the standard confidence; cross-tx linking is much weaker
        for tx in txs:
            senders = []
            receivers = []
            for inp in tx.get("inputs", []):
                for token in inp.get("native_tokens", []):
                    if token.get("unit", "") == nft_unit:
                        senders.append(inp.get("address", ""))
            for out in tx.get("outputs", []):
                for token in out.get("native_tokens", []):
                    if token.get("unit", "") == nft_unit:
                        receivers.append(out.get("address", ""))

            all_addrs = list(dict.fromkeys(senders + receivers))
            for i in range(len(all_addrs) - 1):
                proposals.append(MergeProposal(
                    address_a=all_addrs[i],
                    address_b=all_addrs[i + 1],
                    confidence=NFT_CONFIDENCE,
                    heuristic=self.name,
                    tx_id=tx.get("txid", ""),
                    chain=self.chain,
                    reasoning=(
                        f"NFT {nft_unit[:24]}... transferred between "
                        f"addresses in same transaction."
                    ),
                    metadata={
                        "pattern": "nft_provenance",
                        "nft_unit": nft_unit,
                    },
                ))

        return proposals

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #

    def _map_tokens_to_addresses(
        self, io_list: List[dict],
    ) -> Dict[str, List[str]]:
        """Map each native token unit to the list of addresses holding it."""
        token_map: Dict[str, List[str]] = defaultdict(list)
        for io in io_list:
            addr = io.get("address", "")
            if not addr:
                continue
            for token in io.get("native_tokens", []):
                unit = token.get("unit", "")
                if unit:
                    token_map[unit].append(addr)
        return token_map

    def _get_token_supply(self, token_unit: str) -> int:
        """Get the total supply for a token, using cache or adapter."""
        if token_unit in self._supply_cache:
            return self._supply_cache[token_unit]

        if self._adapter is not None:
            try:
                info = self._adapter.get_asset_info(token_unit)
                supply = info.get("quantity", 0)
                self._supply_cache[token_unit] = supply
                return supply
            except Exception:
                pass

        # Default: assume NFT-like rarity if we cannot determine supply
        self._supply_cache[token_unit] = 1
        return 1

    def _supply_to_confidence(self, supply: int) -> Optional[float]:
        """Convert token supply to a confidence score.

        Returns None if the token is too common to be useful.
        """
        if supply <= 1:
            return NFT_CONFIDENCE
        if supply <= RARE_SUPPLY_THRESHOLD:
            return VERY_RARE_CONFIDENCE
        if supply <= LOW_CIRC_SUPPLY_THRESHOLD:
            return LOW_CIRC_CONFIDENCE
        return None  # Too common
