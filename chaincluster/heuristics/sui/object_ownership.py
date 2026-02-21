"""Heuristic that links addresses by shared object ownership patterns on Sui.

Sui's object-based model means all on-chain state -- coins, NFTs, tokens,
and application data -- exists as **owned objects**.  Each object has a
unique ID, a type (Move struct), and an owner (address, object, or shared).

This heuristic exploits two clustering signals from object ownership:

- **Shared collection ownership**: If two addresses own objects from the
  same rare collection or type (e.g., the same NFT collection, the same
  game's in-game items), they may be controlled by the same entity.  This
  is strongest for very small collections where co-holding is unlikely
  to be coincidental.

- **Object transfers within a transaction**: If a transaction transfers
  objects from address A to address B (or creates objects for B while
  consuming objects from A), those addresses have a direct transactional
  relationship.  When combined with frequency and the rarity of the
  transferred object types, this becomes a moderate clustering signal.

NFT transfers are particularly strong signals because users rarely
transfer high-value NFTs between unrelated wallets.

Confidence ranges from 0.50 (common object types, single transfer) to
0.80 (rare collection co-holding with multiple transfers).
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, FrozenSet, List, Set, Tuple

from chaincluster.heuristics.base import BaseHeuristic, MergeProposal

# Well-known high-volume object types that are too common for strong signals.
# These include the SUI coin type and standard framework types.
_COMMON_OBJECT_TYPES: FrozenSet[str] = frozenset({
    "0x2::coin::Coin<0x2::sui::SUI>",
    "0x2::coin::CoinMetadata<0x2::sui::SUI>",
    "0x2::coin::TreasuryCap<0x2::sui::SUI>",
    "0x2::package::UpgradeCap",
    "0x2::package::Publisher",
    "0x2::display::Display",
    "0x2::kiosk::Kiosk",
    "0x2::kiosk::KioskOwnerCap",
    "0x2::dynamic_field::Field",
})

# Patterns that indicate an NFT or collectible type
_NFT_TYPE_PATTERNS = (
    "::nft::",
    "::collectible::",
    "::suifrens::",
    "::prime_machin::",
    "::genesis::",
    "::egg::",
)

# Minimum number of shared object types to propose a merge for co-holding
_MIN_SHARED_TYPES = 2

# Minimum number of direct transfers to propose a merge
_MIN_DIRECT_TRANSFERS = 1


class ObjectOwnershipHeuristic(BaseHeuristic):
    """Clusters Sui addresses that share object ownership patterns or
    transfer objects between each other.

    The heuristic operates in two modes:

    1. **Single-transaction mode** (:meth:`analyze_transaction`): Examines
       a single transaction for object ownership changes.  If objects are
       transferred from one address to another (via TransferObjects commands
       or object change records), a merge is proposed.

    2. **Batch mode** (:meth:`analyze_transactions`): Examines many
       transactions to build object ownership profiles per address, then
       proposes merges based on shared rare object types and transfer
       frequency.

    Confidence ranges:

    - **0.50**: Common object type transfer, single occurrence.
    - **0.60**: Rare object type transfer, single occurrence.
    - **0.65**: Multiple transfers of various object types.
    - **0.70**: NFT transfer between addresses.
    - **0.75**: Shared rare collection ownership across addresses.
    - **0.80**: Multiple NFT transfers + shared rare collection ownership.
    """

    # Confidence bounds
    _CONFIDENCE_MIN: float = 0.50
    _CONFIDENCE_MAX: float = 0.80

    # Boost amounts
    _RARE_TYPE_BOOST: float = 0.10
    _NFT_BOOST: float = 0.10
    _MULTI_TRANSFER_BOOST: float = 0.05
    _CO_HOLDING_BOOST: float = 0.10
    _FREQUENCY_BOOST_PER_TX: float = 0.02
    _MAX_FREQUENCY_BOOST: float = 0.08

    # ------------------------------------------------------------------ #
    # BaseHeuristic interface
    # ------------------------------------------------------------------ #

    @property
    def name(self) -> str:
        return "sui_object_ownership"

    @property
    def chain(self) -> str:
        return "sui"

    @property
    def description(self) -> str:
        return (
            "Links addresses that share ownership of rare object types "
            "or transfer objects (especially NFTs) between each other."
        )

    # ------------------------------------------------------------------ #
    # Single-transaction analysis
    # ------------------------------------------------------------------ #

    def analyze_transaction(self, tx: dict) -> List[MergeProposal]:
        """Analyze a single Sui transaction for object ownership changes.

        Examines ``object_changes`` and ``commands`` for TransferObjects
        operations and proposes merges between the sender and recipients
        of transferred objects.

        Parameters
        ----------
        tx:
            Normalised Sui transaction dict (from SuiAdapter).

        Returns
        -------
        list[MergeProposal]
            Zero or more merge proposals.
        """
        proposals: List[MergeProposal] = []
        txid = tx.get("txid", tx.get("digest", ""))
        sender = tx.get("sender", "")
        block_time = tx.get("block_time", 0)

        if not sender or not txid:
            return proposals

        # Analyze object changes for ownership transfers
        object_changes = tx.get("object_changes", {})
        if isinstance(object_changes, dict):
            created = object_changes.get("created", [])
            mutated = object_changes.get("mutated", [])
        elif isinstance(object_changes, list):
            # Sometimes object_changes is a flat list
            created = [oc for oc in object_changes if oc.get("type") == "created"]
            mutated = [oc for oc in object_changes if oc.get("type") == "mutated"]
        else:
            created = []
            mutated = []

        # Track which addresses receive objects in this transaction
        recipients: Dict[str, List[dict]] = defaultdict(list)

        for obj in created + mutated:
            owner = obj.get("owner", "")
            object_type = obj.get("object_type", "")

            if not owner or owner == sender:
                continue

            recipients[owner].append({
                "object_id": obj.get("object_id", ""),
                "object_type": object_type,
                "action": "created" if obj in created else "mutated",
            })

        # Generate proposals for each recipient
        for recipient, objects in recipients.items():
            if not recipient or recipient == sender:
                continue

            # Determine the strongest signal from transferred objects
            has_nft = any(self._is_nft_type(o["object_type"]) for o in objects)
            has_rare = any(
                o["object_type"] not in _COMMON_OBJECT_TYPES
                for o in objects
            )

            confidence = self._CONFIDENCE_MIN
            if has_rare:
                confidence += self._RARE_TYPE_BOOST
            if has_nft:
                confidence += self._NFT_BOOST
            if len(objects) > 1:
                confidence += self._MULTI_TRANSFER_BOOST

            confidence = min(round(confidence, 4), self._CONFIDENCE_MAX)

            # Summarize transferred objects
            type_summary = self._summarize_object_types(objects)

            proposals.append(
                MergeProposal(
                    address_a=sender,
                    address_b=recipient,
                    confidence=confidence,
                    heuristic=self.name,
                    tx_id=txid,
                    chain=self.chain,
                    reasoning=(
                        f"Object transfer from sender to recipient: "
                        f"{len(objects)} object(s) [{type_summary}]. "
                        f"{'NFT transfer detected (boosted). ' if has_nft else ''}"
                        f"{'Rare object type (boosted).' if has_rare else ''}"
                    ),
                    metadata={
                        "transferred_objects": [
                            {
                                "object_id": o["object_id"],
                                "object_type": o["object_type"],
                            }
                            for o in objects
                        ],
                        "has_nft": has_nft,
                        "has_rare_type": has_rare,
                        "transfer_count": len(objects),
                        "block_time": block_time,
                    },
                )
            )

        return proposals

    # ------------------------------------------------------------------ #
    # Batch analysis (override)
    # ------------------------------------------------------------------ #

    def analyze_transactions(self, txs: list) -> List[MergeProposal]:
        """Batch analysis across many transactions.

        Combines two approaches:

        1. **Transfer-based**: Aggregates object transfers between address
           pairs across all transactions.
        2. **Co-holding based**: Builds per-address object type inventories
           and identifies pairs that share rare object types.

        Parameters
        ----------
        txs:
            List of normalised Sui transaction dicts.

        Returns
        -------
        list[MergeProposal]
            Merge proposals sorted by confidence (highest first).
        """
        # Transfer aggregation: (addr_a, addr_b) sorted -> list of transfer records
        transfer_map: Dict[Tuple[str, str], List[dict]] = defaultdict(list)

        # Object type holdings: addr -> set of object types owned
        holdings_map: Dict[str, Set[str]] = defaultdict(set)

        for tx in txs:
            self._collect_transfers_and_holdings(tx, transfer_map, holdings_map)

        proposals: List[MergeProposal] = []
        seen_pairs: Set[Tuple[str, str]] = set()

        # Generate proposals from direct transfers
        for pair, transfers in transfer_map.items():
            if len(transfers) < _MIN_DIRECT_TRANSFERS:
                continue

            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)

            has_nft = any(t.get("has_nft", False) for t in transfers)
            has_rare = any(t.get("has_rare", False) for t in transfers)

            confidence = self._CONFIDENCE_MIN
            if has_rare:
                confidence += self._RARE_TYPE_BOOST
            if has_nft:
                confidence += self._NFT_BOOST

            extra_transfers = len(transfers) - 1
            frequency_boost = min(
                extra_transfers * self._FREQUENCY_BOOST_PER_TX,
                self._MAX_FREQUENCY_BOOST,
            )
            confidence += frequency_boost

            confidence = min(round(confidence, 4), self._CONFIDENCE_MAX)

            representative_tx = transfers[0].get("txid", "")

            proposals.append(
                MergeProposal(
                    address_a=pair[0],
                    address_b=pair[1],
                    confidence=confidence,
                    heuristic=self.name,
                    tx_id=representative_tx,
                    chain=self.chain,
                    reasoning=(
                        f"{len(transfers)} object transfer(s) between addresses. "
                        f"{'NFT transfers detected. ' if has_nft else ''}"
                        f"{'Rare types involved.' if has_rare else ''}"
                    ),
                    metadata={
                        "transfer_count": len(transfers),
                        "has_nft": has_nft,
                        "has_rare_type": has_rare,
                        "first_transfer_time": min(
                            t.get("block_time", 0) for t in transfers
                        ),
                        "last_transfer_time": max(
                            t.get("block_time", 0) for t in transfers
                        ),
                    },
                )
            )

        # Generate proposals from co-holding patterns
        addresses_with_holdings = [
            (addr, types) for addr, types in holdings_map.items()
            if len(types) > 0
        ]

        for i in range(len(addresses_with_holdings)):
            addr_a, types_a = addresses_with_holdings[i]
            for j in range(i + 1, len(addresses_with_holdings)):
                addr_b, types_b = addresses_with_holdings[j]

                pair = tuple(sorted((addr_a, addr_b)))
                if pair in seen_pairs:
                    continue

                # Find shared rare types
                shared_types = types_a & types_b
                rare_shared = {
                    t for t in shared_types
                    if t not in _COMMON_OBJECT_TYPES
                }

                if len(rare_shared) < _MIN_SHARED_TYPES:
                    continue

                seen_pairs.add(pair)

                has_nft = any(self._is_nft_type(t) for t in rare_shared)

                confidence = self._CONFIDENCE_MIN + self._CO_HOLDING_BOOST
                if has_nft:
                    confidence += self._NFT_BOOST

                # More shared rare types = higher confidence
                extra_types = len(rare_shared) - _MIN_SHARED_TYPES
                type_boost = min(extra_types * 0.03, 0.10)
                confidence += type_boost

                confidence = min(round(confidence, 4), self._CONFIDENCE_MAX)

                type_labels = [
                    self._short_type_label(t) for t in list(rare_shared)[:5]
                ]
                types_display = ", ".join(type_labels)
                if len(rare_shared) > 5:
                    types_display += f" (+{len(rare_shared) - 5} more)"

                proposals.append(
                    MergeProposal(
                        address_a=pair[0],
                        address_b=pair[1],
                        confidence=confidence,
                        heuristic=self.name,
                        tx_id="",  # No single representative tx
                        chain=self.chain,
                        reasoning=(
                            f"Both addresses hold objects from "
                            f"{len(rare_shared)} shared rare type(s): "
                            f"[{types_display}]. "
                            f"{'NFT collections shared (boosted). ' if has_nft else ''}"
                        ),
                        metadata={
                            "shared_rare_types": list(rare_shared),
                            "shared_type_count": len(rare_shared),
                            "total_types_a": len(types_a),
                            "total_types_b": len(types_b),
                            "has_nft": has_nft,
                        },
                    )
                )

        proposals.sort(key=lambda p: p.confidence, reverse=True)
        return proposals

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #

    def _collect_transfers_and_holdings(
        self,
        tx: dict,
        transfer_map: Dict[Tuple[str, str], List[dict]],
        holdings_map: Dict[str, Set[str]],
    ) -> None:
        """Extract object transfer records and ownership data from a
        transaction.

        Parameters
        ----------
        tx:
            Normalised Sui transaction dict.
        transfer_map:
            Aggregation of transfers between address pairs.
        holdings_map:
            Aggregation of object types held by each address.
        """
        txid = tx.get("txid", tx.get("digest", ""))
        sender = tx.get("sender", "")
        block_time = tx.get("block_time", 0)

        if not sender or not txid:
            return

        object_changes = tx.get("object_changes", {})
        if isinstance(object_changes, dict):
            all_changes = (
                object_changes.get("created", [])
                + object_changes.get("mutated", [])
            )
        elif isinstance(object_changes, list):
            all_changes = object_changes
        else:
            all_changes = []

        for obj in all_changes:
            owner = obj.get("owner", "")
            object_type = obj.get("object_type", "")

            if not owner or not object_type:
                continue

            # Record ownership
            holdings_map[owner].add(object_type)

            # Record transfers (sender -> different owner)
            if owner != sender:
                pair = tuple(sorted((sender, owner)))
                has_nft = self._is_nft_type(object_type)
                has_rare = object_type not in _COMMON_OBJECT_TYPES

                transfer_map[pair].append({
                    "txid": txid,
                    "object_type": object_type,
                    "object_id": obj.get("object_id", ""),
                    "has_nft": has_nft,
                    "has_rare": has_rare,
                    "block_time": block_time,
                })

        # Also record sender's existing holdings from input objects
        holdings_map[sender].update(
            obj.get("object_type", "")
            for obj in all_changes
            if obj.get("object_type")
        )

    @staticmethod
    def _is_nft_type(object_type: str) -> bool:
        """Check if an object type appears to be an NFT or collectible.

        Uses pattern matching on the Move type string.
        """
        lower_type = object_type.lower()
        return any(pattern in lower_type for pattern in _NFT_TYPE_PATTERNS)

    @staticmethod
    def _summarize_object_types(objects: List[dict]) -> str:
        """Create a short summary of object types for human-readable output."""
        types = set(o.get("object_type", "unknown") for o in objects)
        labels = []
        for t in list(types)[:3]:
            # Extract the short name from the full Move type
            parts = t.split("::")
            if len(parts) >= 3:
                labels.append(f"{parts[-2]}::{parts[-1]}")
            else:
                labels.append(t[:40])
        result = ", ".join(labels)
        if len(types) > 3:
            result += f" (+{len(types) - 3} more)"
        return result

    @staticmethod
    def _short_type_label(object_type: str) -> str:
        """Extract a short label from a full Move type string."""
        parts = object_type.split("::")
        if len(parts) >= 3:
            return f"{parts[-2]}::{parts[-1]}"
        return object_type[:50]
