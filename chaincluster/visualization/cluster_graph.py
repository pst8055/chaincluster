"""Interactive Plotly cluster graph visualization."""

import logging
from collections import defaultdict
from typing import Set, List, Dict

import networkx as nx
import plotly.graph_objects as go


class ClusterVisualizer:
    """Generate interactive network graph visualizations of address clusters."""

    def __init__(self, graph: nx.Graph = None):
        self.graph = graph
        self.logger = logging.getLogger("chaincluster.viz.cluster")

    def visualize_cluster(
        self,
        cluster_addresses: Set[str],
        transactions: list,
        title: str = "Cluster Graph",
    ) -> go.Figure:
        """Build an interactive Plotly network graph for a cluster."""
        G = nx.DiGraph()

        # Build graph from transactions
        addr_sent = defaultdict(int)
        addr_received = defaultdict(int)
        addr_tx_count = defaultdict(int)

        for tx in transactions:
            in_addrs = [
                i.get("address") or i.get("from_addr")
                for i in tx.get("inputs", [])
                if i.get("address") or i.get("from_addr")
            ]
            out_addrs = [
                o.get("address") or o.get("to_addr")
                for o in tx.get("outputs", [])
                if o.get("address") or o.get("to_addr")
            ]
            for a in in_addrs:
                val = sum(i.get("value", 0) for i in tx.get("inputs", []) if (i.get("address") or i.get("from_addr")) == a)
                addr_sent[a] += val
                addr_tx_count[a] += 1
            for a in out_addrs:
                val = sum(o.get("value", 0) for o in tx.get("outputs", []) if (o.get("address") or o.get("to_addr")) == a)
                addr_received[a] += val
                addr_tx_count[a] += 1

            for ia in in_addrs:
                for oa in out_addrs:
                    if ia != oa:
                        if G.has_edge(ia, oa):
                            G[ia][oa]["weight"] += 1
                        else:
                            G.add_edge(ia, oa, weight=1)

        if G.number_of_nodes() == 0:
            # Fallback: add cluster addresses as isolated nodes
            for addr in list(cluster_addresses)[:50]:
                G.add_node(addr)

        # Layout
        pos = nx.spring_layout(G, seed=42, k=2.0 / max(1, G.number_of_nodes() ** 0.5))

        # Edge traces
        edge_x, edge_y = [], []
        for u, v in G.edges():
            x0, y0 = pos.get(u, (0, 0))
            x1, y1 = pos.get(v, (0, 0))
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])

        edge_trace = go.Scatter(
            x=edge_x, y=edge_y,
            line=dict(width=0.5, color="#888"),
            hoverinfo="none",
            mode="lines",
        )

        # Node traces
        node_x, node_y, node_text, node_color, node_size = [], [], [], [], []
        for node in G.nodes():
            x, y = pos.get(node, (0, 0))
            node_x.append(x)
            node_y.append(y)

            trunc = self._truncate_address(node)
            sent = addr_sent.get(node, 0)
            recv = addr_received.get(node, 0)
            txc = addr_tx_count.get(node, 0)
            node_text.append(f"{trunc}<br>Sent: {sent:,}<br>Received: {recv:,}<br>Txs: {txc}")

            # Color by role
            if node in cluster_addresses:
                node_color.append("#e74c3c")  # red for cluster members
            elif sent > 0 and recv > 0:
                node_color.append("#f39c12")  # orange for both
            elif sent > 0:
                node_color.append("#3498db")  # blue for senders
            else:
                node_color.append("#2ecc71")  # green for receivers

            # Size by transaction volume
            total = sent + recv
            node_size.append(max(8, min(40, 8 + (total / max(1, max(addr_sent.values()) + max(addr_received.values(), default=1))) * 32)))

        node_trace = go.Scatter(
            x=node_x, y=node_y,
            mode="markers+text",
            hoverinfo="text",
            text=[self._truncate_address(n, 6) for n in G.nodes()],
            textposition="top center",
            textfont=dict(size=8, color="#ccc"),
            hovertext=node_text,
            marker=dict(
                size=node_size,
                color=node_color,
                line=dict(width=1, color="#fff"),
            ),
        )

        fig = go.Figure(
            data=[edge_trace, node_trace],
            layout=self._get_layout(title),
        )
        return fig

    def visualize_clusters_overview(
        self, clusters: dict, max_clusters: int = 20
    ) -> go.Figure:
        """Bar chart of cluster sizes."""
        sorted_clusters = sorted(clusters.items(), key=lambda x: len(x[1]), reverse=True)[:max_clusters]
        labels = [self._truncate_address(rep) for rep, _ in sorted_clusters]
        sizes = [len(members) for _, members in sorted_clusters]

        fig = go.Figure(
            data=[go.Bar(x=labels, y=sizes, marker_color="#3498db")],
            layout=go.Layout(
                title="Cluster Sizes (Top %d)" % max_clusters,
                xaxis_title="Cluster Representative",
                yaxis_title="Number of Addresses",
                template="plotly_dark",
                paper_bgcolor="#1a1a2e",
                plot_bgcolor="#16213e",
            ),
        )
        return fig

    def visualize_address_activity(
        self, address: str, txs: list
    ) -> go.Figure:
        """Scatter plot of transaction values over time."""
        times_in, vals_in = [], []
        times_out, vals_out = [], []

        for tx in txs:
            ts = tx.get("block_time", 0)
            is_sender = any(
                (i.get("address") or i.get("from_addr", "")) == address
                for i in tx.get("inputs", [])
            )
            val = sum(
                o.get("value", 0) for o in tx.get("outputs", [])
            )
            if is_sender:
                times_out.append(ts)
                vals_out.append(val)
            else:
                times_in.append(ts)
                vals_in.append(val)

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=times_in, y=vals_in,
            mode="markers", name="Incoming",
            marker=dict(color="#2ecc71", size=10),
        ))
        fig.add_trace(go.Scatter(
            x=times_out, y=vals_out,
            mode="markers", name="Outgoing",
            marker=dict(color="#e74c3c", size=10),
        ))
        fig.update_layout(
            title=f"Activity: {self._truncate_address(address)}",
            xaxis_title="Block Time",
            yaxis_title="Value",
            template="plotly_dark",
            paper_bgcolor="#1a1a2e",
            plot_bgcolor="#16213e",
        )
        return fig

    def _truncate_address(self, address: str, length: int = 8) -> str:
        if len(address) <= length * 2 + 3:
            return address
        return f"{address[:length]}...{address[-length:]}"

    def _get_layout(self, title: str) -> go.Layout:
        return go.Layout(
            title=dict(text=title, font=dict(size=20, color="#ecf0f1")),
            showlegend=False,
            hovermode="closest",
            template="plotly_dark",
            paper_bgcolor="#1a1a2e",
            plot_bgcolor="#16213e",
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            margin=dict(l=20, r=20, t=60, b=20),
        )
