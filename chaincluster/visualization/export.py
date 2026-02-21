"""Export visualizations to HTML, PNG, SVG, GraphML, and CSV."""

import csv
import json
import logging
from pathlib import Path
from typing import Dict, Optional

import networkx as nx
import plotly.graph_objects as go


class Exporter:
    """Export visualizations and data to various file formats."""

    def __init__(self, output_dir: str = "output"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.logger = logging.getLogger("chaincluster.viz.export")

    def export_html(self, fig: go.Figure, filename: str) -> str:
        path = self.output_dir / f"{filename}.html"
        fig.write_html(str(path), include_plotlyjs=True)
        self.logger.info("Exported HTML: %s", path)
        return str(path)

    def export_png(self, fig: go.Figure, filename: str, width: int = 1200, height: int = 800) -> str:
        path = self.output_dir / f"{filename}.png"
        try:
            fig.write_image(str(path), width=width, height=height, engine="kaleido")
            self.logger.info("Exported PNG: %s", path)
        except Exception as e:
            self.logger.warning("PNG export failed (kaleido required): %s", e)
            # Fallback to HTML
            return self.export_html(fig, filename)
        return str(path)

    def export_svg(self, fig: go.Figure, filename: str) -> str:
        path = self.output_dir / f"{filename}.svg"
        try:
            fig.write_image(str(path), format="svg", engine="kaleido")
            self.logger.info("Exported SVG: %s", path)
        except Exception as e:
            self.logger.warning("SVG export failed (kaleido required): %s", e)
            return self.export_html(fig, filename)
        return str(path)

    def export_graphml(self, graph: nx.Graph, filename: str) -> str:
        path = self.output_dir / f"{filename}.graphml"
        # Clean non-serializable attributes
        G = graph.copy()
        for _, _, data in G.edges(data=True):
            for k, v in list(data.items()):
                if isinstance(v, (set, list)):
                    data[k] = str(v)
        nx.write_graphml(G, str(path))
        self.logger.info("Exported GraphML: %s", path)
        return str(path)

    def export_json_graph(self, graph: nx.Graph, filename: str) -> str:
        path = self.output_dir / f"{filename}.json"
        data = nx.node_link_data(graph)
        # Convert sets to lists for JSON serialization
        def clean(obj):
            if isinstance(obj, set):
                return list(obj)
            if isinstance(obj, dict):
                return {k: clean(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [clean(v) for v in obj]
            return obj
        Path(path).write_text(json.dumps(clean(data), indent=2))
        self.logger.info("Exported JSON graph: %s", path)
        return str(path)

    def export_csv_clusters(self, clusters: dict, filename: str) -> str:
        path = self.output_dir / f"{filename}.csv"
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["cluster_id", "address", "is_representative"])
            for rep, members in clusters.items():
                for addr in members:
                    writer.writerow([rep, addr, addr == rep])
        self.logger.info("Exported CSV clusters: %s", path)
        return str(path)

    def export_all(
        self,
        fig: go.Figure,
        graph: nx.Graph,
        clusters: dict,
        base_name: str,
    ) -> Dict[str, str]:
        """Export all supported formats."""
        results = {}
        results["html"] = self.export_html(fig, base_name)
        results["graphml"] = self.export_graphml(graph, base_name)
        results["json"] = self.export_json_graph(graph, base_name)
        results["csv"] = self.export_csv_clusters(clusters, base_name)
        try:
            results["png"] = self.export_png(fig, base_name)
        except Exception:
            pass
        return results
