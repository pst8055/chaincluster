"""Fund Flow page — Sankey diagrams and counterparty analysis."""

import pandas as pd
import streamlit as st

from chaincluster.config import SUPPORTED_CHAINS, load_config
from chaincluster.dashboard.components.metrics import metric_row
from chaincluster.dashboard.styles import BG_PRIMARY, BG_CARD


def _get_adapter(chain_id: str):
    """Return the chain adapter, using the engine's cached copy if available."""
    use_sample = st.session_state.get("use_sample", True)
    cache_key = f"engine_{chain_id}_{use_sample}"
    if cache_key in st.session_state:
        engine = st.session_state[cache_key]
        chain_name = SUPPORTED_CHAINS[chain_id]["name"]
        return engine.get_adapter(chain_name)

    # Bootstrap adapter via CLI helper
    from chaincluster.cli import _setup_engine

    cfg = load_config()
    cfg.use_sample_data = use_sample
    engine = _setup_engine(cfg, chain_id)
    st.session_state[cache_key] = engine
    return engine.get_adapter(SUPPORTED_CHAINS[chain_id]["name"])


def render():
    """Render the Fund Flow page."""
    st.header("Fund Flow Analysis")

    chain_id = st.session_state.get("selected_chain", "btc")
    chain_info = SUPPORTED_CHAINS[chain_id]

    col_addr, col_btn = st.columns([4, 1])
    with col_addr:
        address = st.text_input(
            f"Address ({chain_info['display']})",
            key="flow_address",
            placeholder=f"Enter a {chain_info['display']} address...",
        )
    with col_btn:
        st.markdown("<div style='height:1.65rem'></div>", unsafe_allow_html=True)
        trace = st.button("Trace", key="flow_go", use_container_width=True)

    if not address:
        st.info("Enter a wallet address to trace fund flows.")
        return

    if not trace and "flow_data" not in st.session_state:
        st.info("Press **Trace** to build the Sankey flow diagram.")
        return

    if trace:
        try:
            with st.spinner("Fetching transactions and building flow graph..."):
                adapter = _get_adapter(chain_id)
                txs = adapter.get_address_transactions(address, limit=50)

                from chaincluster.core.graph import ClusterGraph

                graph = ClusterGraph()
                graph.build_transaction_graph(txs)
                flows = graph.get_fund_flows(address)

                st.session_state["flow_data"] = {
                    "txs": txs,
                    "flows": flows,
                    "address": address,
                }
        except Exception as exc:
            st.error(f"Flow tracing failed: {exc}")
            return

    data = st.session_state.get("flow_data")
    if not data:
        return

    txs = data["txs"]
    flows = data["flows"]
    addr = data["address"]
    incoming = flows.get("incoming", [])
    outgoing = flows.get("outgoing", [])

    total_in = sum(f.get("value", 0) for f in incoming)
    total_out = sum(f.get("value", 0) for f in outgoing)
    unique_counterparties = len({f.get("from_addr") for f in incoming} | {f.get("to_addr") for f in outgoing})

    metric_row([
        {"label": "Transactions", "value": len(txs), "color": ""},
        {"label": "Total Inflow", "value": f"{total_in:,}", "color": "green"},
        {"label": "Total Outflow", "value": f"{total_out:,}", "color": "red"},
        {"label": "Counterparties", "value": unique_counterparties, "color": "orange"},
    ])

    st.markdown("")

    # Sankey diagram
    tab_sankey, tab_summary, tab_table = st.tabs(["Sankey Diagram", "Flow Summary", "Counterparty Table"])

    with tab_sankey:
        try:
            from chaincluster.visualization.flow_diagram import FlowVisualizer

            fv = FlowVisualizer()
            fig = fv.create_sankey(txs, title=f"Fund Flow: {addr[:16]}...")
            st.plotly_chart(fig, use_container_width=True)
        except Exception as exc:
            st.warning(f"Could not render Sankey: {exc}")

    with tab_summary:
        try:
            from chaincluster.visualization.flow_diagram import FlowVisualizer

            fv = FlowVisualizer()
            fig = fv.create_flow_summary(addr, incoming, outgoing)
            st.plotly_chart(fig, use_container_width=True)
        except Exception as exc:
            st.warning(f"Could not render flow summary: {exc}")

    with tab_table:
        rows = []
        for f in incoming:
            rows.append({
                "Direction": "Incoming",
                "Address": f.get("from_addr", ""),
                "Value": f.get("value", 0),
                "TX Count": f.get("tx_count", 0),
            })
        for f in outgoing:
            rows.append({
                "Direction": "Outgoing",
                "Address": f.get("to_addr", ""),
                "Value": f.get("value", 0),
                "TX Count": f.get("tx_count", 0),
            })
        if rows:
            df = pd.DataFrame(rows)
            st.dataframe(df, use_container_width=True, hide_index=True)
        else:
            st.info("No counterparty flows found.")
