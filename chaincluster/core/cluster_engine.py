"""Cluster engine — orchestrates adapters, heuristics, and union-find."""

import logging
from typing import List, Dict, Set, Optional
from collections import defaultdict

from chaincluster.core.union_find import UnionFind
from chaincluster.core.evidence import EvidenceChain, MergeEvidence
from chaincluster.heuristics.base import BaseHeuristic, MergeProposal
from chaincluster.config import ChainClusterConfig, load_config


class ClusterEngine:
    """Main orchestrator that wires adapters + heuristics + union-find.

    Usage:
        engine = ClusterEngine()
        engine.register_adapter(BitcoinAdapter())
        engine.register_heuristic(CommonInputHeuristic())
        result = engine.cluster_address("1ABC...", "bitcoin", depth=2)
    """

    def __init__(self, config: ChainClusterConfig = None):
        self.config = config or load_config()
        self.union_find = UnionFind()
        self.evidence_chain = EvidenceChain()
        self.adapters: Dict[str, object] = {}
        self.heuristics: List[BaseHeuristic] = []
        self.processed_txs: Set[str] = set()
        self.address_txs: Dict[str, Set[str]] = defaultdict(set)
        self._heuristic_merge_counts: Dict[str, int] = defaultdict(int)
        self.logger = logging.getLogger("chaincluster.engine")

    def register_adapter(self, adapter):
        """Register a chain adapter (e.g. BitcoinAdapter, EthereumAdapter)."""
        self.adapters[adapter.chain_name] = adapter
        self.logger.info("Registered adapter: %s", adapter.chain_name)

    def register_heuristic(self, heuristic: BaseHeuristic):
        """Register a clustering heuristic."""
        enabled = self.config.cluster.enabled_heuristics
        if enabled and heuristic.name not in enabled:
            self.logger.debug("Skipping disabled heuristic: %s", heuristic.name)
            return
        self.heuristics.append(heuristic)
        self.logger.info("Registered heuristic: %s", heuristic.name)

    def get_adapter(self, chain: str):
        """Get the adapter for a specific chain."""
        if chain not in self.adapters:
            raise ValueError(f"No adapter registered for chain: {chain}")
        return self.adapters[chain]

    def cluster_address(
        self, address: str, chain: str, depth: int = None
    ) -> dict:
        """Cluster addresses starting from a seed address.

        Fetches transactions, runs heuristics, applies merge proposals,
        then recursively expands to the configured depth.

        Returns:
            dict with cluster_id, addresses, evidence_count, tx_count
        """
        max_depth = depth if depth is not None else self.config.cluster.max_depth
        self.logger.info(
            "Clustering %s on %s (depth=%d, threshold=%.2f)",
            address, chain, max_depth, self.config.cluster.confidence_threshold,
        )

        # Initialize seed
        self.union_find.find(address)
        seed_addresses = {address}

        # Expand iteratively
        self._expand_cluster(seed_addresses, chain, 0, max_depth)

        # Gather results
        cluster = self.union_find.get_cluster(address)
        representative = self.union_find.find(address)
        evidence_for_cluster = []
        for addr in cluster:
            evidence_for_cluster.extend(
                self.evidence_chain.get_evidence_for_address(addr)
            )
        # Deduplicate evidence
        seen_ids = set()
        unique_evidence = []
        for e in evidence_for_cluster:
            eid = (e.address_a, e.address_b, e.tx_id, e.heuristic_name)
            if eid not in seen_ids:
                seen_ids.add(eid)
                unique_evidence.append(e)

        return {
            "cluster_id": representative,
            "addresses": cluster,
            "evidence_count": len(unique_evidence),
            "tx_count": len(self.processed_txs),
        }

    def _expand_cluster(
        self,
        addresses: Set[str],
        chain: str,
        current_depth: int,
        max_depth: int,
    ):
        """Recursively expand cluster from a set of addresses."""
        if current_depth >= max_depth:
            return

        cluster_size = sum(
            len(self.union_find.get_cluster(a)) for a in addresses
        )
        if cluster_size > self.config.cluster.max_cluster_size:
            self.logger.warning(
                "Cluster size %d exceeds max %d, stopping expansion",
                cluster_size, self.config.cluster.max_cluster_size,
            )
            return

        adapter = self.get_adapter(chain)
        new_addresses: Set[str] = set()

        for address in addresses:
            try:
                txs = adapter.get_address_transactions(address, limit=50)
            except Exception as e:
                self.logger.warning("Failed to fetch txs for %s: %s", address, e)
                continue

            for tx in txs:
                txid = tx.get("txid", "")
                if txid in self.processed_txs:
                    continue

                proposals = self._process_transaction(tx, chain)
                applied = self._apply_proposals(proposals)

                self.processed_txs.add(txid)
                self.address_txs[address].add(txid)

                # Collect newly discovered addresses
                for p in applied:
                    new_addresses.add(p.address_a)
                    new_addresses.add(p.address_b)

        # Remove already-processed addresses
        unexplored = new_addresses - addresses
        if unexplored:
            self.logger.info(
                "Depth %d: found %d new addresses to explore",
                current_depth + 1, len(unexplored),
            )
            self._expand_cluster(unexplored, chain, current_depth + 1, max_depth)

    def _process_transaction(
        self, tx: dict, chain: str
    ) -> List[MergeProposal]:
        """Run all registered heuristics on a transaction."""
        proposals = []
        relevant_heuristics = [
            h for h in self.heuristics
            if h.chain == chain or h.chain == "crosschain"
        ]
        for heuristic in relevant_heuristics:
            try:
                result = heuristic.analyze_transaction(tx)
                proposals.extend(result)
            except Exception as e:
                self.logger.warning(
                    "Heuristic %s failed on tx %s: %s",
                    heuristic.name, tx.get("txid", "?"), e,
                )
        return proposals

    def _apply_proposals(
        self, proposals: List[MergeProposal]
    ) -> List[MergeProposal]:
        """Apply merge proposals that meet the confidence threshold."""
        threshold = self.config.cluster.confidence_threshold
        applied = []

        for proposal in proposals:
            if proposal.confidence < threshold:
                self.logger.debug(
                    "Skipping low-confidence proposal: %s (%.2f < %.2f)",
                    proposal.heuristic, proposal.confidence, threshold,
                )
                continue

            if proposal.address_a == proposal.address_b:
                continue

            evidence = proposal.to_evidence()
            self.union_find.union(proposal.address_a, proposal.address_b, evidence)
            self.evidence_chain.add_evidence(evidence)
            self._heuristic_merge_counts[proposal.heuristic] += 1
            applied.append(proposal)

            self.logger.debug(
                "Merged %s <-> %s via %s (conf=%.2f)",
                proposal.address_a[:12], proposal.address_b[:12],
                proposal.heuristic, proposal.confidence,
            )

        return applied

    def get_cluster(self, address: str) -> dict:
        """Get cluster info for an address."""
        representative = self.union_find.find(address)
        members = self.union_find.get_cluster(address)
        evidence = self.union_find.get_merge_evidence(address)
        return {
            "representative": representative,
            "members": members,
            "size": len(members),
            "evidence": evidence,
        }

    def get_all_clusters(self) -> dict:
        """Get all clusters as {representative: set of members}."""
        return self.union_find.get_all_clusters()

    def get_statistics(self) -> dict:
        """Engine-wide statistics."""
        clusters = self.union_find.get_all_clusters()
        return {
            "total_addresses": sum(len(c) for c in clusters.values()),
            "total_clusters": len(clusters),
            "total_merges": len(self.evidence_chain),
            "total_txs_processed": len(self.processed_txs),
            "heuristic_counts": dict(self._heuristic_merge_counts),
            "largest_cluster": max((len(c) for c in clusters.values()), default=0),
            "avg_confidence": (
                self.evidence_chain.get_statistics().get("avg_confidence", 0.0)
            ),
        }

    def export_results(self, format: str = "json") -> str:
        """Export clusters and evidence."""
        import json

        clusters = self.get_all_clusters()
        data = {
            "clusters": {
                rep: list(members) for rep, members in clusters.items()
            },
            "evidence": self.evidence_chain.to_dict(),
            "statistics": self.get_statistics(),
        }

        if format == "json":
            return json.dumps(data, indent=2, default=str)
        elif format == "csv":
            lines = ["cluster_id,address"]
            for rep, members in clusters.items():
                for addr in members:
                    lines.append(f"{rep},{addr}")
            return "\n".join(lines)
        else:
            raise ValueError(f"Unsupported export format: {format}")
