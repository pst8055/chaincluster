"""NetworkX graph builder with centrality and flow analysis."""

import logging
from collections import defaultdict
from typing import Dict, List, Set, Optional

import networkx as nx

from chaincluster.core.union_find import UnionFind
from chaincluster.core.evidence import EvidenceChain


class ClusterGraph:
    """Builds and analyzes directed transaction graphs and undirected cluster graphs."""

    def __init__(self):
        self.graph = nx.DiGraph()
        self.cluster_graph = nx.Graph()
        self.logger = logging.getLogger("chaincluster.graph")

    def build_transaction_graph(self, transactions: list) -> nx.DiGraph:
        """Build a directed graph of fund flows from transactions.

        Nodes are addresses; edges represent value transfers.
        """
        self.graph = nx.DiGraph()

        for tx in transactions:
            txid = tx.get("txid", "unknown")
            block_time = tx.get("block_time", 0)
            block_height = tx.get("block_height", 0)

            input_addrs = []
            for inp in tx.get("inputs", []):
                addr = inp.get("address") or inp.get("from_addr")
                if addr:
                    input_addrs.append((addr, inp.get("value", 0)))

            output_addrs = []
            for out in tx.get("outputs", []):
                addr = out.get("address") or out.get("to_addr")
                if addr:
                    output_addrs.append((addr, out.get("value", 0)))

            # Add edges from every input to every output
            for in_addr, in_val in input_addrs:
                if not self.graph.has_node(in_addr):
                    self.graph.add_node(
                        in_addr, total_sent=0, total_received=0, tx_count=0
                    )
                self.graph.nodes[in_addr]["total_sent"] += in_val
                self.graph.nodes[in_addr]["tx_count"] += 1

                for out_addr, out_val in output_addrs:
                    if in_addr == out_addr:
                        continue
                    if not self.graph.has_node(out_addr):
                        self.graph.add_node(
                            out_addr, total_sent=0, total_received=0, tx_count=0
                        )
                    self.graph.nodes[out_addr]["total_received"] += out_val
                    self.graph.nodes[out_addr]["tx_count"] += 1

                    if self.graph.has_edge(in_addr, out_addr):
                        ed = self.graph[in_addr][out_addr]
                        ed["value"] += out_val
                        ed["tx_count"] += 1
                        ed["txids"].append(txid)
                    else:
                        self.graph.add_edge(
                            in_addr,
                            out_addr,
                            value=out_val,
                            tx_count=1,
                            txids=[txid],
                            first_seen=block_time,
                            last_seen=block_time,
                            block_height=block_height,
                        )

        self.logger.info(
            "Built transaction graph: %d nodes, %d edges",
            self.graph.number_of_nodes(),
            self.graph.number_of_edges(),
        )
        return self.graph

    def build_cluster_graph(
        self, union_find: UnionFind, evidence_chain: EvidenceChain
    ) -> nx.Graph:
        """Build undirected graph where nodes are cluster representatives."""
        self.cluster_graph = nx.Graph()
        clusters = union_find.get_all_clusters()

        for rep, members in clusters.items():
            self.cluster_graph.add_node(
                rep, size=len(members), members=list(members)
            )

        for evidence in evidence_chain.get_all():
            rep_a = union_find.find(evidence.address_a)
            rep_b = union_find.find(evidence.address_b)
            if rep_a == rep_b:
                continue

            if self.cluster_graph.has_edge(rep_a, rep_b):
                ed = self.cluster_graph[rep_a][rep_b]
                ed["evidence_count"] += 1
                ed["total_confidence"] += evidence.confidence
                ed["heuristics"].add(evidence.heuristic_name)
            else:
                self.cluster_graph.add_edge(
                    rep_a,
                    rep_b,
                    evidence_count=1,
                    total_confidence=evidence.confidence,
                    heuristics={evidence.heuristic_name},
                )

        # Compute average confidence
        for u, v, data in self.cluster_graph.edges(data=True):
            count = data.get("evidence_count", 1)
            data["avg_confidence"] = data.get("total_confidence", 0) / count
            data["heuristics_used"] = list(data.get("heuristics", set()))

        return self.cluster_graph

    def analyze_centrality(self, top_n: int = 20) -> dict:
        """Compute centrality metrics for the transaction graph."""
        if self.graph.number_of_nodes() == 0:
            return {}

        result = {}
        degree = nx.degree_centrality(self.graph)
        try:
            between = nx.betweenness_centrality(
                self.graph, k=min(100, self.graph.number_of_nodes())
            )
        except Exception:
            between = {n: 0.0 for n in self.graph.nodes()}

        try:
            pr = nx.pagerank(self.graph, max_iter=100)
        except Exception:
            pr = {n: 0.0 for n in self.graph.nodes()}

        for node in self.graph.nodes():
            result[node] = {
                "degree": degree.get(node, 0),
                "betweenness": between.get(node, 0),
                "pagerank": pr.get(node, 0),
            }

        # Sort by pagerank and return top N
        sorted_nodes = sorted(
            result.items(), key=lambda x: x[1]["pagerank"], reverse=True
        )
        return dict(sorted_nodes[:top_n])

    def find_flow_paths(
        self, source: str, target: str, max_paths: int = 5
    ) -> list:
        """Find shortest paths between two addresses."""
        if source not in self.graph or target not in self.graph:
            return []

        paths = []
        try:
            for path in nx.shortest_simple_paths(self.graph, source, target):
                if len(paths) >= max_paths:
                    break
                total_value = 0
                edges = []
                for i in range(len(path) - 1):
                    edge_data = self.graph.get_edge_data(path[i], path[i + 1], {})
                    val = edge_data.get("value", 0)
                    total_value += val
                    edges.append({
                        "from": path[i],
                        "to": path[i + 1],
                        "value": val,
                    })
                paths.append({
                    "path": path,
                    "hops": len(path) - 1,
                    "total_value": total_value,
                    "edges": edges,
                })
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            pass

        return paths

    def get_fund_flows(self, address: str, direction: str = "both") -> dict:
        """Get incoming and outgoing flows for an address."""
        result = {"incoming": [], "outgoing": []}

        if address not in self.graph:
            return result

        if direction in ("both", "incoming"):
            for pred in self.graph.predecessors(address):
                edge = self.graph[pred][address]
                result["incoming"].append({
                    "from_addr": pred,
                    "value": edge.get("value", 0),
                    "tx_count": edge.get("tx_count", 0),
                    "txids": edge.get("txids", []),
                    "first_seen": edge.get("first_seen", 0),
                })

        if direction in ("both", "outgoing"):
            for succ in self.graph.successors(address):
                edge = self.graph[address][succ]
                result["outgoing"].append({
                    "to_addr": succ,
                    "value": edge.get("value", 0),
                    "tx_count": edge.get("tx_count", 0),
                    "txids": edge.get("txids", []),
                    "first_seen": edge.get("first_seen", 0),
                })

        return result

    def get_neighbors(self, address: str, depth: int = 1) -> nx.DiGraph:
        """Return subgraph of neighbors up to depth hops."""
        if address not in self.graph:
            return nx.DiGraph()
        return nx.ego_graph(self.graph, address, radius=depth)

    def get_graph_stats(self) -> dict:
        """Summary statistics for the transaction graph."""
        g = self.graph
        n = g.number_of_nodes()
        return {
            "nodes": n,
            "edges": g.number_of_edges(),
            "density": nx.density(g) if n > 1 else 0,
            "weakly_connected_components": (
                nx.number_weakly_connected_components(g) if n > 0 else 0
            ),
            "avg_degree": sum(d for _, d in g.degree()) / n if n > 0 else 0,
        }

    def to_adjacency_dict(self) -> dict:
        """Export graph as adjacency dict for serialization."""
        return nx.to_dict_of_dicts(self.graph)
