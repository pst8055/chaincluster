"""Payment Channel clustering heuristic for XRP Ledger.

XRP payment channels (PayChannels) allow two parties to conduct
rapid, off-ledger transactions with periodic on-ledger settlements.
A payment channel is opened with a ``PaymentChannelCreate`` transaction
that specifies a source (funder) and destination.

Forensic insight
----------------
Payment channel creation patterns reveal operational relationships:

1. **Shared counterparties** -- If address A opens channels to addresses
   B and C, and address D also opens channels to the same B and C,
   then A and D likely have an operational relationship.  They may be
   the same entity using different funding addresses, or closely
   coordinated wallets.

2. **Channel funding patterns** -- The amounts and timing of channel
   creation can reveal entity relationships.  An entity that operates
   multiple wallets may create channels to the same set of service
   providers or liquidity partners.

3. **Bidirectional channels** -- If A opens a channel to B and B opens
   a channel to A, those addresses have a direct operational
   relationship.

Confidence levels
-----------------
- Two shared channel counterparties:    0.50
- Three or more shared counterparties:  0.55 - 0.70
- Bidirectional channel pair:           0.40 (may be unrelated parties)
"""

from collections import defaultdict
from typing import Dict, List, Set, Tuple

from chaincluster.heuristics.base import BaseHeuristic, MergeProposal


# Confidence scaling for shared counterparties
SHARED_COUNTERPARTY_BASE_CONFIDENCE = 0.50
SHARED_COUNTERPARTY_PER_EXTRA = 0.05
SHARED_COUNTERPARTY_MAX_CONFIDENCE = 0.70

# Confidence for bidirectional channels
BIDIRECTIONAL_CONFIDENCE = 0.40

# Minimum shared counterparties required to generate a proposal
MIN_SHARED_COUNTERPARTIES = 2

# Minimum number of channel operations to consider an address active
MIN_CHANNEL_ACTIVITY = 1


class PaymentChannelHeuristic(BaseHeuristic):
    """Cluster XRP addresses based on payment channel creation patterns.

    Examines ``PaymentChannelCreate``, ``PaymentChannelFund``, and
    ``PaymentChannelClaim`` transactions to map out channel
    relationships and propose merges between addresses that share
    the same set of channel counterparties.

    Parameters
    ----------
    min_shared : int, optional
        Minimum number of shared counterparties required to generate
        a merge proposal.  Defaults to 2.
    """

    def __init__(self, min_shared: int = MIN_SHARED_COUNTERPARTIES) -> None:
        self._min_shared = min_shared

    # ------------------------------------------------------------------ #
    # BaseHeuristic interface
    # ------------------------------------------------------------------ #

    @property
    def name(self) -> str:
        return "xrp_payment_channel"

    @property
    def chain(self) -> str:
        return "xrp"

    @property
    def description(self) -> str:
        return (
            "Clusters XRP addresses that open payment channels to "
            "the same set of counterparties, indicating a shared "
            "operational relationship or same entity."
        )

    # ------------------------------------------------------------------ #
    # Single-transaction analysis
    # ------------------------------------------------------------------ #

    def analyze_transaction(self, tx: dict) -> List[MergeProposal]:
        """Minimal single-tx analysis.

        A single PaymentChannelCreate transaction cannot reveal
        cross-address correlation on its own.  Returns an empty list;
        use :meth:`analyze_transactions` for meaningful results.
        """
        return []

    # ------------------------------------------------------------------ #
    # Batch analysis -- primary entry point
    # ------------------------------------------------------------------ #

    def analyze_transactions(self, txs: list) -> List[MergeProposal]:
        """Analyze a batch of XRP transactions for payment channel patterns.

        Extracts channel creation and claim transactions to build a
        graph of channel relationships, then identifies address pairs
        with shared counterparties.

        Returns merge proposals from:
        1. Shared channel counterparty detection
        2. Bidirectional channel detection
        """
        # Build the channel graph from relevant transaction types
        channel_graph = self._build_channel_graph(txs)

        proposals: List[MergeProposal] = []
        proposals.extend(self._detect_shared_counterparties(channel_graph, txs))
        proposals.extend(self._detect_bidirectional_channels(channel_graph, txs))
        return proposals

    # ------------------------------------------------------------------ #
    # Channel graph construction
    # ------------------------------------------------------------------ #

    def _build_channel_graph(self, txs: list) -> Dict[str, Set[str]]:
        """Build a directed graph of channel relationships.

        Returns a mapping: source_address -> set of destination addresses
        where a payment channel has been created.
        """
        # source -> set of destinations
        graph: Dict[str, Set[str]] = defaultdict(set)

        for tx in txs:
            tx_type = tx.get("tx_type", "")

            if tx_type == "PaymentChannelCreate":
                if not tx.get("success", True):
                    continue

                source = tx.get("sender", "")
                destination = tx.get("destination", "")

                if source and destination and source != destination:
                    graph[source].add(destination)

            elif tx_type == "PaymentChannelFund":
                # PaymentChannelFund does not change the channel graph,
                # but we can extract the source from the transaction
                if not tx.get("success", True):
                    continue

                source = tx.get("sender", "")
                # The channel destination is not directly in the fund
                # tx, but we record the source as an active channel user
                if source:
                    graph.setdefault(source, set())

            elif tx_type == "PaymentChannelClaim":
                if not tx.get("success", True):
                    continue

                # Claims are made by the destination to collect funds
                claimer = tx.get("sender", "")
                if claimer:
                    graph.setdefault(claimer, set())

        return dict(graph)

    # ------------------------------------------------------------------ #
    # Shared counterparty detection
    # ------------------------------------------------------------------ #

    def _detect_shared_counterparties(
        self,
        channel_graph: Dict[str, Set[str]],
        txs: list,
    ) -> List[MergeProposal]:
        """Find address pairs that open channels to the same destinations.

        If A -> {B, C, D} and E -> {B, C, F}, the overlap is {B, C}
        (size 2), which meets the minimum threshold.
        """
        # Get all source addresses with sufficient activity
        active_sources = {
            addr: dests
            for addr, dests in channel_graph.items()
            if len(dests) >= MIN_CHANNEL_ACTIVITY
        }

        if len(active_sources) < 2:
            return []

        proposals: List[MergeProposal] = []
        seen_pairs: Set[Tuple[str, str]] = set()

        sorted_sources = sorted(active_sources.keys())

        for i in range(len(sorted_sources)):
            for j in range(i + 1, len(sorted_sources)):
                addr_a = sorted_sources[i]
                addr_b = sorted_sources[j]

                dests_a = active_sources[addr_a]
                dests_b = active_sources[addr_b]

                # Find shared counterparties (excluding each other)
                shared = (dests_a & dests_b) - {addr_a, addr_b}

                if len(shared) < self._min_shared:
                    continue

                pair = (addr_a, addr_b)
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)

                # Confidence scales with number of shared counterparties
                num_shared = len(shared)
                confidence = min(
                    SHARED_COUNTERPARTY_MAX_CONFIDENCE,
                    SHARED_COUNTERPARTY_BASE_CONFIDENCE
                    + SHARED_COUNTERPARTY_PER_EXTRA * (num_shared - self._min_shared),
                )

                # Find a reference transaction
                ref_txid = self._find_reference_txid(addr_a, shared, txs)

                shared_list = sorted(shared)
                shared_display = shared_list[:5]
                if len(shared_list) > 5:
                    shared_display.append(f"... +{len(shared_list) - 5} more")

                proposals.append(
                    MergeProposal(
                        address_a=addr_a,
                        address_b=addr_b,
                        confidence=round(confidence, 3),
                        heuristic=self.name,
                        tx_id=ref_txid,
                        chain=self.chain,
                        reasoning=(
                            f"Both addresses opened payment channels to "
                            f"{num_shared} shared counterpart(ies): "
                            f"{', '.join(str(s)[:12] + '...' for s in shared_display)}. "
                            f"Shared channel partners suggest same entity."
                        ),
                        metadata={
                            "pattern": "shared_channel_counterparties",
                            "shared_counterparty_count": num_shared,
                            "shared_counterparties": shared_list,
                            "addr_a_total_channels": len(dests_a),
                            "addr_b_total_channels": len(dests_b),
                        },
                    )
                )

        return proposals

    # ------------------------------------------------------------------ #
    # Bidirectional channel detection
    # ------------------------------------------------------------------ #

    def _detect_bidirectional_channels(
        self,
        channel_graph: Dict[str, Set[str]],
        txs: list,
    ) -> List[MergeProposal]:
        """Find address pairs with bidirectional payment channels.

        If A has a channel to B and B has a channel to A, they have
        a direct operational relationship.  This is a weaker signal
        than shared counterparties because unrelated parties may
        establish mutual channels for legitimate commerce.
        """
        proposals: List[MergeProposal] = []
        seen_pairs: Set[Tuple[str, str]] = set()

        for source, destinations in channel_graph.items():
            for dest in destinations:
                # Check if the reverse channel exists
                if dest in channel_graph and source in channel_graph[dest]:
                    pair = tuple(sorted((source, dest)))
                    if pair in seen_pairs:
                        continue
                    seen_pairs.add(pair)

                    ref_txid = self._find_reference_txid(source, {dest}, txs)

                    proposals.append(
                        MergeProposal(
                            address_a=pair[0],
                            address_b=pair[1],
                            confidence=BIDIRECTIONAL_CONFIDENCE,
                            heuristic=self.name,
                            tx_id=ref_txid,
                            chain=self.chain,
                            reasoning=(
                                f"Bidirectional payment channels exist between "
                                f"{pair[0][:12]}... and {pair[1][:12]}... -- "
                                f"direct operational relationship."
                            ),
                            metadata={
                                "pattern": "bidirectional_channel",
                            },
                        )
                    )

        return proposals

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #

    @staticmethod
    def _find_reference_txid(
        source: str,
        targets: Set[str],
        txs: list,
    ) -> str:
        """Find the txid of a PaymentChannelCreate from *source* to any
        address in *targets*.  Returns the first match, or an empty string.
        """
        for tx in txs:
            if tx.get("tx_type") != "PaymentChannelCreate":
                continue
            if tx.get("sender") == source and tx.get("destination") in targets:
                return tx.get("txid", "")
        return ""
