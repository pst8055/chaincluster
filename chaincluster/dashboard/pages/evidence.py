"""Evidence Viewer page — browse, filter, and export the full evidence chain."""

import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from chaincluster.dashboard.components.metrics import metric_row
from chaincluster.dashboard.styles import (
    BG_PRIMARY, BG_CARD, BLUE, confidence_color,
)


def render():
    """Render the Evidence Viewer page."""
    st.header("Evidence Chain Viewer")

    engine = st.session_state.get("cluster_engine")
    if engine is None:
        st.info(
            "No analysis data loaded yet. Run a **Cluster Analysis** first, "
            "then return here to browse the evidence chain."
        )
        return

    ec = engine.evidence_chain
    all_evidence = ec.get_all()

    if not all_evidence:
        st.info("The evidence chain is empty — no merges were recorded.")
        return

    stats = ec.get_statistics()

    # ---- Metrics ----
    metric_row([
        {"label": "Total Merges", "value": stats.get("total", 0), "color": ""},
        {"label": "Avg Confidence", "value": f"{stats.get('avg_confidence', 0):.2f}", "color": "green"},
        {"label": "Unique Pairs", "value": stats.get("unique_pairs", 0), "color": "purple"},
        {"label": "Heuristics Used", "value": len(stats.get("heuristics", {})), "color": "orange"},
    ])

    st.markdown("")

    # ---- Filters ----
    st.subheader("Filters")
    fc1, fc2, fc3 = st.columns(3)
    with fc1:
        heuristic_names = sorted({e.heuristic_name for e in all_evidence})
        sel_heuristic = st.multiselect("Heuristic", heuristic_names, key="ev_h_filter")
    with fc2:
        chains = sorted({e.chain for e in all_evidence})
        sel_chain = st.multiselect("Chain", chains, key="ev_c_filter")
    with fc3:
        conf_range = st.slider(
            "Confidence range", 0.0, 1.0, (0.0, 1.0), step=0.05, key="ev_conf_filter",
        )

    addr_filter = st.text_input("Filter by address (substring)", key="ev_addr_filter")

    # Apply filters
    filtered = all_evidence
    if sel_heuristic:
        filtered = [e for e in filtered if e.heuristic_name in sel_heuristic]
    if sel_chain:
        filtered = [e for e in filtered if e.chain in sel_chain]
    filtered = [e for e in filtered if conf_range[0] <= e.confidence <= conf_range[1]]
    if addr_filter:
        lower = addr_filter.lower()
        filtered = [
            e for e in filtered
            if lower in e.address_a.lower() or lower in e.address_b.lower()
        ]

    st.caption(f"Showing {len(filtered)} of {len(all_evidence)} records")

    # ---- Evidence cards ----
    for e in filtered[:100]:
        color = confidence_color(e.confidence)
        st.markdown(
            f'<div class="evidence-card">'
            f'<span class="heuristic">{e.heuristic_name}</span> '
            f'<span class="conf-badge" style="background:{color}">{e.confidence:.2f}</span>'
            f'<div class="addrs">{e.address_a} &harr; {e.address_b}</div>'
            f'<div class="reasoning">{e.reasoning}</div>'
            f'<div class="reasoning">TX: {e.tx_id[:32]}{"..." if len(e.tx_id) > 32 else ""} '
            f'| Chain: {e.chain} | {e.timestamp}</div>'
            f"</div>",
            unsafe_allow_html=True,
        )

    if len(filtered) > 100:
        st.caption(f"Showing first 100 of {len(filtered)} records. Use filters to narrow results.")

    st.markdown("")

    # ---- Statistics panel ----
    st.subheader("Statistics")
    col_pie, col_report = st.columns([1, 1])

    with col_pie:
        heuristic_counts = stats.get("heuristics", {})
        if heuristic_counts:
            fig = go.Figure(
                data=[go.Pie(
                    labels=list(heuristic_counts.keys()),
                    values=list(heuristic_counts.values()),
                    hole=0.4,
                    marker=dict(colors=[BLUE, "#e74c3c", "#2ecc71", "#f39c12", "#9b59b6", "#1abc9c"][:len(heuristic_counts)]),
                )],
                layout=go.Layout(
                    title="Merges by Heuristic",
                    template="plotly_dark",
                    paper_bgcolor=BG_PRIMARY,
                    plot_bgcolor=BG_CARD,
                ),
            )
            st.plotly_chart(fig, use_container_width=True)

    with col_report:
        report_text = ec.export_report()
        st.text_area("Evidence Report", report_text, height=350)

    # ---- Export ----
    st.subheader("Export")
    c1, c2 = st.columns(2)
    with c1:
        ev_json = json.dumps(ec.to_dict(), indent=2, default=str)
        st.download_button("Download JSON", ev_json, file_name="evidence.json", mime="application/json")
    with c2:
        st.download_button("Download Report", ec.export_report(), file_name="evidence_report.txt", mime="text/plain")
