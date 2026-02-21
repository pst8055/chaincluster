"""Cluster Analysis page — the main feature page."""

import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from chaincluster.config import SUPPORTED_CHAINS, get_chain_id, load_config
from chaincluster.dashboard.components.metrics import metric_row
from chaincluster.dashboard.styles import (
    BG_PRIMARY, BG_CARD, BLUE, RED, GREEN, ORANGE,
    confidence_color,
)


def _get_engine():
    """Return a ClusterEngine from session state, creating it if needed."""
    chain_id = st.session_state.get("selected_chain", "btc")
    use_sample = st.session_state.get("use_sample", True)
    depth = st.session_state.get("depth", 3)
    threshold = st.session_state.get("threshold", 0.6)

    cache_key = f"engine_{chain_id}_{use_sample}"
    if cache_key not in st.session_state:
        from chaincluster.cli import _setup_engine

        cfg = load_config()
        cfg.use_sample_data = use_sample
        cfg.cluster.max_depth = depth
        cfg.cluster.confidence_threshold = threshold
        engine = _setup_engine(cfg, chain_id)
        st.session_state[cache_key] = engine

    engine = st.session_state[cache_key]
    # Always refresh these from sidebar
    engine.config.cluster.max_depth = depth
    engine.config.cluster.confidence_threshold = threshold
    return engine


def render():
    """Render the Cluster Analysis page."""
    st.header("Cluster Analysis")

    chain_id = st.session_state.get("selected_chain", "btc")
    chain_info = SUPPORTED_CHAINS[chain_id]

    # Address input
    prefill = st.session_state.get("prefill_address", "")
    col_addr, col_btn = st.columns([4, 1])
    with col_addr:
        address = st.text_input(
            f"Address ({chain_info['display']})",
            value=prefill,
            key="cluster_address",
            placeholder=f"Enter a {chain_info['display']} address...",
        )
    with col_btn:
        st.markdown("<div style='height:1.65rem'></div>", unsafe_allow_html=True)
        analyze = st.button("Analyze", key="cluster_go", use_container_width=True)

    if not address:
        st.info("Enter a wallet address above and press **Analyze** to begin clustering.")
        return

    if not analyze and "cluster_result" not in st.session_state:
        st.info("Press **Analyze** to run the clustering engine.")
        return

    # Run analysis
    if analyze:
        try:
            with st.spinner("Running heuristic analysis..."):
                engine = _get_engine()
                chain_name = chain_info["name"]
                depth = st.session_state.get("depth", 3)
                result = engine.cluster_address(address, chain_name, depth)

                # Collect evidence
                evidence_list = []
                for addr in result["addresses"]:
                    for e in engine.evidence_chain.get_evidence_for_address(addr):
                        evidence_list.append(e)

                # Deduplicate
                seen = set()
                unique_evidence = []
                for e in evidence_list:
                    eid = (e.address_a, e.address_b, e.tx_id, e.heuristic_name)
                    if eid not in seen:
                        seen.add(eid)
                        unique_evidence.append(e)

                st.session_state["cluster_result"] = result
                st.session_state["cluster_evidence"] = unique_evidence
                st.session_state["cluster_engine"] = engine
                st.session_state["cluster_address_used"] = address
                st.session_state["cluster_chain_name"] = chain_name
        except Exception as exc:
            st.error(f"Clustering failed: {exc}")
            return

    result = st.session_state.get("cluster_result")
    evidence = st.session_state.get("cluster_evidence", [])
    engine = st.session_state.get("cluster_engine")

    if not result:
        return

    # ---- Metrics row ----
    avg_conf = (
        sum(e.confidence for e in evidence) / len(evidence)
        if evidence else 0
    )
    metric_row([
        {"label": "Cluster Size", "value": len(result["addresses"]), "subtitle": "Unique addresses", "color": "red"},
        {"label": "Evidence Records", "value": result["evidence_count"], "subtitle": "Merge decisions", "color": "purple"},
        {"label": "TX Processed", "value": result["tx_count"], "subtitle": "Transactions scanned", "color": ""},
        {"label": "Avg Confidence", "value": f"{avg_conf:.2f}", "subtitle": "Mean heuristic score", "color": "green"},
    ])

    st.markdown("")

    # ---- Tabs ----
    tab_graph, tab_evidence, tab_heuristics, tab_raw = st.tabs([
        "Cluster Graph", "Evidence Table", "Heuristic Breakdown", "Raw Data",
    ])

    # -- Cluster Graph --
    with tab_graph:
        try:
            from chaincluster.visualization.cluster_graph import ClusterVisualizer

            chain_name = st.session_state.get("cluster_chain_name", "bitcoin")
            adapter = engine.get_adapter(chain_name)
            addr_used = st.session_state.get("cluster_address_used", address)
            txs = adapter.get_address_transactions(addr_used, limit=50)

            viz = ClusterVisualizer()
            fig = viz.visualize_cluster(
                result["addresses"],
                txs,
                title=f"Cluster: {addr_used[:16]}...",
            )
            st.plotly_chart(fig, use_container_width=True)
        except Exception as exc:
            st.warning(f"Could not render cluster graph: {exc}")

    # -- Evidence Table --
    with tab_evidence:
        if evidence:
            df = pd.DataFrame([
                {
                    "Heuristic": e.heuristic_name,
                    "Confidence": round(e.confidence, 3),
                    "Address A": e.address_a,
                    "Address B": e.address_b,
                    "TX ID": e.tx_id[:24] + "..." if len(e.tx_id) > 24 else e.tx_id,
                    "Reasoning": e.reasoning,
                }
                for e in evidence
            ])
            st.dataframe(df, use_container_width=True, hide_index=True)
        else:
            st.info("No evidence records — the cluster may consist of only the seed address.")

    # -- Heuristic Breakdown --
    with tab_heuristics:
        if engine and engine._heuristic_merge_counts:
            counts = dict(engine._heuristic_merge_counts)
            fig = go.Figure(
                data=[go.Bar(
                    x=list(counts.keys()),
                    y=list(counts.values()),
                    marker_color=BLUE,
                )],
                layout=go.Layout(
                    title="Merges per Heuristic",
                    xaxis_title="Heuristic",
                    yaxis_title="Merge Count",
                    template="plotly_dark",
                    paper_bgcolor=BG_PRIMARY,
                    plot_bgcolor=BG_CARD,
                ),
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No heuristic merge counts available yet.")

    # -- Raw Data --
    with tab_raw:
        raw = {
            "cluster_id": result["cluster_id"],
            "addresses": sorted(result["addresses"]),
            "evidence_count": result["evidence_count"],
            "tx_count": result["tx_count"],
            "evidence": [e.to_dict() for e in evidence],
        }
        with st.expander("Full JSON", expanded=False):
            st.json(raw)

    # ---- Exports ----
    st.markdown("")
    st.subheader("Export")
    col_j, col_c, col_r = st.columns(3)
    with col_j:
        raw_json = json.dumps(
            {
                "cluster_id": result["cluster_id"],
                "addresses": sorted(result["addresses"]),
                "evidence": [e.to_dict() for e in evidence],
            },
            indent=2,
            default=str,
        )
        st.download_button("Download JSON", raw_json, file_name="cluster.json", mime="application/json")
    with col_c:
        if evidence:
            csv_lines = ["heuristic,confidence,address_a,address_b,tx_id,reasoning"]
            for e in evidence:
                csv_lines.append(
                    f"{e.heuristic_name},{e.confidence},{e.address_a},{e.address_b},{e.tx_id},\"{e.reasoning}\""
                )
            st.download_button("Download CSV", "\n".join(csv_lines), file_name="evidence.csv", mime="text/csv")
    with col_r:
        if engine:
            report = engine.evidence_chain.export_report()
            st.download_button("Evidence Report", report, file_name="evidence_report.txt", mime="text/plain")
