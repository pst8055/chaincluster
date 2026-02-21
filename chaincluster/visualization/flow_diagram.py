"""Sankey fund flow diagrams."""

import logging
from collections import defaultdict
from typing import Set, List, Dict, Optional

import plotly.graph_objects as go


class FlowVisualizer:
    """Generate Sankey diagrams showing fund flows between addresses."""

    def __init__(self):
        self.logger = logging.getLogger("chaincluster.viz.flow")

    def create_sankey(
        self,
        transactions: list,
        addresses: Set[str] = None,
        title: str = "Fund Flow",
    ) -> go.Figure:
        """Build a Sankey diagram from transactions."""
        flows = self._aggregate_flows(transactions)
        if not flows:
            return go.Figure(layout=go.Layout(title=title))

        sankey_data = self._build_sankey_data(flows, addresses)

        fig = go.Figure(data=[go.Sankey(
            node=dict(
                pad=15,
                thickness=20,
                line=dict(color="#333", width=0.5),
                label=sankey_data["node_labels"],
                color=sankey_data["node_colors"],
            ),
            link=dict(
                source=sankey_data["link_source"],
                target=sankey_data["link_target"],
                value=sankey_data["link_value"],
                label=sankey_data["link_label"],
                color=sankey_data["link_color"],
            ),
        )])

        fig.update_layout(
            title=dict(text=title, font=dict(size=20, color="#ecf0f1")),
            paper_bgcolor="#1a1a2e",
            font=dict(color="#ecf0f1", size=12),
        )
        return fig

    def create_flow_summary(
        self,
        address: str,
        incoming: list,
        outgoing: list,
    ) -> go.Figure:
        """Simplified Sankey: sources -> address -> destinations."""
        node_labels = []
        node_colors = []
        sources_idx = {}
        target_addr_idx = None
        dest_indices = {}

        # Sources
        for flow in incoming:
            src = flow.get("from_addr", "unknown")
            short = self._truncate(src)
            if short not in sources_idx:
                sources_idx[short] = len(node_labels)
                node_labels.append(short)
                node_colors.append("#3498db")

        # Center address
        target_addr_idx = len(node_labels)
        node_labels.append(self._truncate(address))
        node_colors.append("#e74c3c")

        # Destinations
        for flow in outgoing:
            dst = flow.get("to_addr", "unknown")
            short = self._truncate(dst)
            if short not in dest_indices:
                dest_indices[short] = len(node_labels)
                node_labels.append(short)
                node_colors.append("#2ecc71")

        link_source, link_target, link_value, link_label, link_color = [], [], [], [], []

        for flow in incoming:
            src = self._truncate(flow.get("from_addr", "unknown"))
            val = max(flow.get("value", 1), 1)
            link_source.append(sources_idx[src])
            link_target.append(target_addr_idx)
            link_value.append(val)
            link_label.append(f"{val:,}")
            link_color.append("rgba(52, 152, 219, 0.4)")

        for flow in outgoing:
            dst = self._truncate(flow.get("to_addr", "unknown"))
            val = max(flow.get("value", 1), 1)
            link_source.append(target_addr_idx)
            link_target.append(dest_indices[dst])
            link_value.append(val)
            link_label.append(f"{val:,}")
            link_color.append("rgba(231, 76, 60, 0.4)")

        fig = go.Figure(data=[go.Sankey(
            node=dict(pad=15, thickness=20, label=node_labels, color=node_colors),
            link=dict(source=link_source, target=link_target, value=link_value, label=link_label, color=link_color),
        )])

        fig.update_layout(
            title=f"Fund Flow: {self._truncate(address)}",
            paper_bgcolor="#1a1a2e",
            font=dict(color="#ecf0f1"),
        )
        return fig

    def _aggregate_flows(self, transactions: list) -> dict:
        """Group transactions by (from, to) pair and sum values."""
        flows = defaultdict(lambda: {"total_value": 0, "tx_count": 0, "first_seen": float("inf"), "last_seen": 0})

        for tx in transactions:
            ts = tx.get("block_time", 0)
            in_addrs = [
                i.get("address") or i.get("from_addr")
                for i in tx.get("inputs", [])
                if i.get("address") or i.get("from_addr")
            ]
            out_entries = [
                (o.get("address") or o.get("to_addr"), o.get("value", 0))
                for o in tx.get("outputs", [])
                if o.get("address") or o.get("to_addr")
            ]

            for src in in_addrs:
                for dst, val in out_entries:
                    if src and dst and src != dst:
                        key = (src, dst)
                        flows[key]["total_value"] += val
                        flows[key]["tx_count"] += 1
                        flows[key]["first_seen"] = min(flows[key]["first_seen"], ts)
                        flows[key]["last_seen"] = max(flows[key]["last_seen"], ts)

        return dict(flows)

    def _build_sankey_data(self, flows: dict, highlight_addresses: Set[str] = None) -> dict:
        """Convert aggregated flows to Sankey format."""
        highlight = highlight_addresses or set()
        node_map = {}
        node_labels = []
        node_colors = []

        def get_node_idx(addr):
            short = self._truncate(addr)
            if short not in node_map:
                node_map[short] = len(node_labels)
                node_labels.append(short)
                if addr in highlight:
                    node_colors.append("#e74c3c")
                else:
                    node_colors.append("#3498db")
            return node_map[short]

        link_source, link_target, link_value, link_label, link_color = [], [], [], [], []

        for (src, dst), data in flows.items():
            s_idx = get_node_idx(src)
            t_idx = get_node_idx(dst)
            val = max(data["total_value"], 1)
            link_source.append(s_idx)
            link_target.append(t_idx)
            link_value.append(val)
            link_label.append(f"{val:,} ({data['tx_count']} txs)")
            link_color.append("rgba(52, 152, 219, 0.3)")

        return {
            "node_labels": node_labels,
            "node_colors": node_colors,
            "link_source": link_source,
            "link_target": link_target,
            "link_value": link_value,
            "link_label": link_label,
            "link_color": link_color,
        }

    def _truncate(self, address: str, length: int = 8) -> str:
        if not address or len(address) <= length * 2 + 3:
            return address or "unknown"
        return f"{address[:length]}...{address[-length:]}"

