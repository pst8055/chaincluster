"""Stake delegation clustering heuristic for Cardano.

In Cardano, **base addresses** (``addr1...``) encode two credentials:
a *payment credential* (controlling funds) and a *stake credential*
(controlling delegation and rewards).  Two different base addresses that
share the same stake credential **must** belong to the same wallet,
because deriving a valid base address requires the private stake key.

This is one of the highest-confidence heuristics available in
cryptocurrency forensics -- it provides a **cryptographic guarantee**
rather than a probabilistic inference.

Forensic insight
----------------
1. **Shared stake key** -- If addresses A and B both resolve to the same
   ``stake1...`` address via the Blockfrost ``/addresses/{addr}`` endpoint,
   they share the same HD wallet stake key.  Confidence: 0.95.

2. **Delegation certificates** -- Within a single transaction, if multiple
   input addresses appear alongside a delegation certificate, the
   delegating stake address links all those payment addresses.

3. **Stake registration** -- When a stake key is registered in a
   transaction, all input addresses in that transaction are linked to
   that stake key.

Confidence levels
-----------------
- Shared stake address (same stake1 prefix):       0.95
- Co-input with delegation certificate:            0.92
- Co-input with stake registration certificate:    0.90

Why not 1.0?
------------
Enterprise addresses (which have no stake part) can be mixed with base
addresses in a transaction.  Additionally, some multi-sig or script-based
setups may share stake credentials across organizational boundaries.
We use 0.95 rather than 1.0 to account for these edge cases.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple

from chaincluster.heuristics.base import BaseHeuristic, MergeProposal

logger = logging.getLogger(__name__)

# Confidence constants
SHARED_STAKE_CONFIDENCE = 0.95
DELEGATION_CERT_CONFIDENCE = 0.92
STAKE_REGISTRATION_CONFIDENCE = 0.90

# Minimum number of unique input addresses to generate proposals
MIN_INPUT_ADDRESSES = 2


class StakeDelegationHeuristic(BaseHeuristic):
    """Cluster Cardano addresses that share the same stake credential.

    This heuristic exploits the dual-credential structure of Cardano base
    addresses.  Every base address encodes both a payment key hash and a
    stake key hash.  The Blockfrost API exposes the associated
    ``stake_address`` for each base address, allowing deterministic
    clustering.

    The heuristic operates in two modes:

    1. **Transaction analysis** (``analyze_transaction``): examines a
       single transaction for co-input patterns and delegation
       certificates.
    2. **Address info analysis** (``analyze_address_info_batch``): takes
       pre-fetched address info dicts and clusters by shared stake
       address.  This is the primary high-confidence path.

    Parameters
    ----------
    adapter : optional
        A CardanoAdapter instance for fetching address info on-the-fly.
        When None, the heuristic relies on stake addresses already
        embedded in the transaction data.
    """

    def __init__(self, adapter=None) -> None:
        self._adapter = adapter
        # Cache: payment_address -> stake_address
        self._stake_cache: Dict[str, Optional[str]] = {}

    # ------------------------------------------------------------------ #
    # BaseHeuristic interface
    # ------------------------------------------------------------------ #

    @property
    def name(self) -> str:
        return "cardano_stake_delegation"

    @property
    def chain(self) -> str:
        return "cardano"

    @property
    def description(self) -> str:
        return (
            "Clusters Cardano addresses sharing the same stake credential "
            "(stake1... address), providing a cryptographic guarantee that "
            "they belong to the same wallet."
        )

    # ------------------------------------------------------------------ #
    # Single-transaction analysis
    # ------------------------------------------------------------------ #

    def analyze_transaction(self, tx: dict) -> List[MergeProposal]:
        """Analyze a single Cardano transaction for stake-based clustering.

        Generates merge proposals from:
        1. Multiple input addresses sharing a stake address
        2. Delegation certificates linking inputs to stake addresses
        3. Stake registration certificates linking inputs

        Parameters
        ----------
        tx : dict
            Normalised Cardano transaction (from CardanoAdapter).

        Returns
        -------
        List[MergeProposal]
            Zero or more merge proposals.
        """
        proposals: List[MergeProposal] = []
        txid = tx.get("txid", "")

        # Skip transactions with Plutus scripts -- they may have
        # unrelated addresses as inputs due to script requirements
        if tx.get("has_scripts", False):
            logger.debug("Skipping scripted tx %s for stake delegation", txid)
            return proposals

        # Collect unique input addresses
        input_addresses = self._get_unique_input_addresses(tx)
        if len(input_addresses) < MIN_INPUT_ADDRESSES:
            return proposals

        # Strategy 1: Group inputs by their stake address
        proposals.extend(self._cluster_by_stake_address(tx, input_addresses))

        # Strategy 2: Use delegation certificates in this transaction
        proposals.extend(self._cluster_by_delegation_cert(tx, input_addresses))

        # Strategy 3: Use stake registration certificates
        proposals.extend(self._cluster_by_stake_registration(tx, input_addresses))

        return proposals

    # ------------------------------------------------------------------ #
    # Batch analysis using pre-fetched address info
    # ------------------------------------------------------------------ #

    def analyze_address_info_batch(
        self,
        address_infos: List[dict],
    ) -> List[MergeProposal]:
        """Cluster addresses by shared stake address from address info data.

        This is the highest-confidence clustering path.  Given a list of
        address info dicts (each containing ``address`` and ``stake_address``
        fields), group all payment addresses that share the same stake
        address and emit pairwise merge proposals.

        Parameters
        ----------
        address_infos : List[dict]
            Each dict should have at least ``address`` and ``stake_address``.

        Returns
        -------
        List[MergeProposal]
            Merge proposals at SHARED_STAKE_CONFIDENCE (0.95).
        """
        # Group by stake address
        stake_groups: Dict[str, List[str]] = defaultdict(list)
        for info in address_infos:
            stake_addr = info.get("stake_address")
            payment_addr = info.get("address", "")
            if stake_addr and payment_addr:
                stake_addr_lower = stake_addr.lower()
                if payment_addr.lower() not in [
                    a.lower() for a in stake_groups[stake_addr_lower]
                ]:
                    stake_groups[stake_addr_lower].append(payment_addr)

        proposals: List[MergeProposal] = []
        for stake_addr, addresses in stake_groups.items():
            if len(addresses) < 2:
                continue

            # Emit pairwise proposals (chain-linked: A-B, B-C, etc.)
            for i in range(len(addresses) - 1):
                proposals.append(MergeProposal(
                    address_a=addresses[i],
                    address_b=addresses[i + 1],
                    confidence=SHARED_STAKE_CONFIDENCE,
                    heuristic=self.name,
                    tx_id="",  # No single tx -- discovered via address info
                    chain=self.chain,
                    reasoning=(
                        f"Both addresses share stake credential {stake_addr[:20]}... "
                        f"-- cryptographic proof of same wallet."
                    ),
                    metadata={
                        "pattern": "shared_stake_address",
                        "stake_address": stake_addr,
                        "group_size": len(addresses),
                        "all_addresses": addresses,
                    },
                ))

        return proposals

    # ------------------------------------------------------------------ #
    # Internal: cluster by stake address within a transaction
    # ------------------------------------------------------------------ #

    def _cluster_by_stake_address(
        self, tx: dict, input_addresses: List[str],
    ) -> List[MergeProposal]:
        """Group input addresses by their stake address."""
        txid = tx.get("txid", "")
        proposals: List[MergeProposal] = []

        # Try to resolve stake addresses for each input
        stake_groups: Dict[str, List[str]] = defaultdict(list)

        for addr in input_addresses:
            stake_addr = self._resolve_stake_address(addr, tx)
            if stake_addr:
                stake_groups[stake_addr.lower()].append(addr)

        for stake_addr, addrs in stake_groups.items():
            if len(addrs) < 2:
                continue

            for i in range(len(addrs) - 1):
                proposals.append(MergeProposal(
                    address_a=addrs[i],
                    address_b=addrs[i + 1],
                    confidence=SHARED_STAKE_CONFIDENCE,
                    heuristic=self.name,
                    tx_id=txid,
                    chain=self.chain,
                    reasoning=(
                        f"Input addresses in tx {txid[:16]}... share stake "
                        f"credential {stake_addr[:20]}... -- same wallet."
                    ),
                    metadata={
                        "pattern": "shared_stake_in_tx",
                        "stake_address": stake_addr,
                        "group_size": len(addrs),
                    },
                ))

        return proposals

    def _cluster_by_delegation_cert(
        self, tx: dict, input_addresses: List[str],
    ) -> List[MergeProposal]:
        """Link inputs to stake addresses via delegation certificates."""
        txid = tx.get("txid", "")
        proposals: List[MergeProposal] = []
        certificates = tx.get("certificates", [])

        delegation_certs = [
            c for c in certificates if c.get("type") == "delegation"
        ]
        if not delegation_certs:
            return proposals

        for cert in delegation_certs:
            stake_addr = cert.get("address", "")
            pool_id = cert.get("pool_id", "")

            if not stake_addr or not stake_addr.lower().startswith("stake1"):
                continue

            # All input addresses are linked to this delegating stake address
            for i in range(len(input_addresses) - 1):
                proposals.append(MergeProposal(
                    address_a=input_addresses[i],
                    address_b=input_addresses[i + 1],
                    confidence=DELEGATION_CERT_CONFIDENCE,
                    heuristic=self.name,
                    tx_id=txid,
                    chain=self.chain,
                    reasoning=(
                        f"Delegation certificate in tx {txid[:16]}... links "
                        f"stake address {stake_addr[:20]}... to pool "
                        f"{pool_id[:16]}... -- input addresses co-signed."
                    ),
                    metadata={
                        "pattern": "delegation_certificate",
                        "stake_address": stake_addr,
                        "pool_id": pool_id,
                        "active_epoch": cert.get("active_epoch"),
                    },
                ))

        return proposals

    def _cluster_by_stake_registration(
        self, tx: dict, input_addresses: List[str],
    ) -> List[MergeProposal]:
        """Link inputs via stake registration certificates."""
        txid = tx.get("txid", "")
        proposals: List[MergeProposal] = []
        certificates = tx.get("certificates", [])

        reg_certs = [
            c for c in certificates if c.get("type") == "stake_registration"
        ]
        if not reg_certs:
            return proposals

        for cert in reg_certs:
            stake_addr = cert.get("address", "")
            if not stake_addr or not stake_addr.lower().startswith("stake1"):
                continue

            for i in range(len(input_addresses) - 1):
                proposals.append(MergeProposal(
                    address_a=input_addresses[i],
                    address_b=input_addresses[i + 1],
                    confidence=STAKE_REGISTRATION_CONFIDENCE,
                    heuristic=self.name,
                    tx_id=txid,
                    chain=self.chain,
                    reasoning=(
                        f"Stake registration in tx {txid[:16]}... for "
                        f"{stake_addr[:20]}... -- input addresses co-signed "
                        f"the registration, implying same wallet."
                    ),
                    metadata={
                        "pattern": "stake_registration",
                        "stake_address": stake_addr,
                    },
                ))

        return proposals

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #

    def _get_unique_input_addresses(self, tx: dict) -> List[str]:
        """Extract unique, non-empty input addresses from a transaction."""
        seen: set[str] = set()
        result: list[str] = []
        for inp in tx.get("inputs", []):
            addr = inp.get("address", "")
            if addr and addr.lower() not in seen:
                seen.add(addr.lower())
                result.append(addr)
        return result

    def _resolve_stake_address(self, address: str, tx: dict) -> Optional[str]:
        """Resolve the stake address for a payment address.

        Tries (in order):
        1. Local cache
        2. Stake addresses embedded in the transaction
        3. Adapter lookup (if available)
        """
        addr_lower = address.lower()

        # Check cache
        if addr_lower in self._stake_cache:
            return self._stake_cache[addr_lower]

        # Check transaction-level stake addresses
        # (These come from certificates in the normalised tx)
        stake_addresses = tx.get("stake_addresses", [])
        if len(stake_addresses) == 1:
            # If there is exactly one stake address in the tx, and multiple
            # inputs, it is very likely all inputs belong to this stake address
            self._stake_cache[addr_lower] = stake_addresses[0]
            return stake_addresses[0]

        # Try adapter lookup
        if self._adapter is not None:
            try:
                info = self._adapter.get_address_info(address)
                stake_addr = info.get("stake_address")
                self._stake_cache[addr_lower] = stake_addr
                return stake_addr
            except Exception:
                pass

        self._stake_cache[addr_lower] = None
        return None

    def clear_cache(self) -> None:
        """Clear the stake address resolution cache."""
        self._stake_cache.clear()
