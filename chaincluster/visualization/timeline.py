"""Temporal activity charts and timeline visualizations."""

import logging
from datetime import datetime, timedelta, timezone
from collections import defaultdict
from typing import Set, List

import plotly.graph_objects as go


class TimelineVisualizer:
    """Generate timeline-based visualizations of blockchain activity."""

    def __init__(self):
        self.logger = logging.getLogger("chaincluster.viz.timeline")

    def create_activity_timeline(
        self,
        transactions: list,
        addresses: Set[str] = None,
        title: str = "Activity Timeline",
    ) -> go.Figure:
        """Timeline showing when addresses were active."""
        fig = go.Figure()
        addr_txs = defaultdict(list)

        for tx in transactions:
            ts = tx.get("block_time", 0)
            if ts == 0:
                continue
            dt = self._parse_timestamp(ts)

            for inp in tx.get("inputs", []):
                addr = inp.get("address") or inp.get("from_addr")
                if addr and (not addresses or addr in addresses):
                    addr_txs[addr].append({"time": dt, "value": inp.get("value", 0), "direction": "out"})

            for out in tx.get("outputs", []):
                addr = out.get("address") or out.get("to_addr")
                if addr and (not addresses or addr in addresses):
                    addr_txs[addr].append({"time": dt, "value": out.get("value", 0), "direction": "in"})

        # Plot each address as a row
        for i, (addr, entries) in enumerate(sorted(addr_txs.items())[:30]):
            short = addr[:8] + "..." + addr[-6:] if len(addr) > 20 else addr
            for entry in entries:
                color = "#2ecc71" if entry["direction"] == "in" else "#e74c3c"
                size = max(5, min(20, 5 + entry["value"] / max(1, max(e["value"] for e in entries)) * 15))
                fig.add_trace(go.Scatter(
                    x=[entry["time"]],
                    y=[short],
                    mode="markers",
                    marker=dict(size=size, color=color, opacity=0.7),
                    hovertext=f"{short}<br>Value: {entry['value']:,}<br>Direction: {entry['direction']}",
                    hoverinfo="text",
                    showlegend=False,
                ))

        fig.update_layout(
            title=title,
            xaxis_title="Time",
            yaxis_title="Address",
            template="plotly_dark",
            paper_bgcolor="#1a1a2e",
            plot_bgcolor="#16213e",
            height=max(400, len(addr_txs) * 30 + 100),
        )
        return fig

    def create_volume_chart(
        self,
        transactions: list,
        interval: str = "day",
    ) -> go.Figure:
        """Bar chart of transaction volume over time."""
        incoming = defaultdict(int)
        outgoing = defaultdict(int)

        for tx in transactions:
            ts = tx.get("block_time", 0)
            if ts == 0:
                continue
            dt = self._parse_timestamp(ts)
            key = self._get_interval_key(dt, interval)

            total_in = sum(o.get("value", 0) for o in tx.get("outputs", []))
            total_out = sum(i.get("value", 0) for i in tx.get("inputs", []))

            incoming[key] += total_in
            outgoing[key] += total_out

        all_keys = sorted(set(incoming.keys()) | set(outgoing.keys()))

        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=all_keys,
            y=[incoming.get(k, 0) for k in all_keys],
            name="Incoming",
            marker_color="#2ecc71",
        ))
        fig.add_trace(go.Bar(
            x=all_keys,
            y=[outgoing.get(k, 0) for k in all_keys],
            name="Outgoing",
            marker_color="#e74c3c",
        ))

        fig.update_layout(
            title=f"Transaction Volume ({interval})",
            xaxis_title="Time Period",
            yaxis_title="Value",
            barmode="group",
            template="plotly_dark",
            paper_bgcolor="#1a1a2e",
            plot_bgcolor="#16213e",
        )
        return fig

    def create_cluster_growth(self, merge_events: list) -> go.Figure:
        """Line chart showing cluster size growth over merge events."""
        sizes = []
        current_size = 1
        for i, event in enumerate(merge_events):
            current_size = event.get("cluster_size", current_size + 1)
            sizes.append(current_size)

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=list(range(len(sizes))),
            y=sizes,
            mode="lines+markers",
            name="Cluster Size",
            line=dict(color="#3498db", width=2),
            marker=dict(size=6),
        ))

        fig.update_layout(
            title="Cluster Growth Over Time",
            xaxis_title="Merge Event",
            yaxis_title="Cluster Size (addresses)",
            template="plotly_dark",
            paper_bgcolor="#1a1a2e",
            plot_bgcolor="#16213e",
        )
        return fig

    def _get_interval_key(self, dt: datetime, interval: str) -> str:
        if interval == "hour":
            return dt.strftime("%Y-%m-%d %H:00")
        elif interval == "day":
            return dt.strftime("%Y-%m-%d")
        elif interval == "week":
            start = dt - timedelta(days=dt.weekday())
            return start.strftime("%Y-%m-%d")
        elif interval == "month":
            return dt.strftime("%Y-%m")
        return dt.strftime("%Y-%m-%d")

    def _parse_timestamp(self, ts) -> datetime:
        if isinstance(ts, (int, float)):
            if ts > 1e12:
                ts = ts / 1000
            return datetime.fromtimestamp(ts, tz=timezone.utc)
        if isinstance(ts, str):
            try:
                return datetime.fromisoformat(ts)
            except ValueError:
                return datetime.fromtimestamp(int(ts), tz=timezone.utc)
        return datetime.now(timezone.utc)
