"""Transaction Explorer page — address activity timeline and TX details."""

import pandas as pd
import streamlit as st

from chaincluster.config import SUPPORTED_CHAINS, load_config
from chaincluster.dashboard.components.metrics import metric_row


def _get_adapter(chain_id: str):
    """Return the chain adapter."""
    use_sample = st.session_state.get("use_sample", True)
    cache_key = f"engine_{chain_id}_{use_sample}"
    if cache_key in st.session_state:
        engine = st.session_state[cache_key]
        return engine.get_adapter(SUPPORTED_CHAINS[chain_id]["name"])

    from chaincluster.cli import _setup_engine

    cfg = load_config()
    cfg.use_sample_data = use_sample
    engine = _setup_engine(cfg, chain_id)
    st.session_state[cache_key] = engine
    return engine.get_adapter(SUPPORTED_CHAINS[chain_id]["name"])


def render():
    """Render the Transaction Explorer page."""
    st.header("Transaction Explorer")

    chain_id = st.session_state.get("selected_chain", "btc")
    chain_info = SUPPORTED_CHAINS[chain_id]

    col_addr, col_btn = st.columns([4, 1])
    with col_addr:
        address = st.text_input(
            f"Address ({chain_info['display']})",
            key="explorer_address",
            placeholder=f"Enter a {chain_info['display']} address...",
        )
    with col_btn:
        st.markdown("<div style='height:1.65rem'></div>", unsafe_allow_html=True)
        explore = st.button("Explore", key="explorer_go", use_container_width=True)

    if not address:
        st.info("Enter a wallet address to explore its transaction history.")
        return

    if not explore and "explorer_data" not in st.session_state:
        st.info("Press **Explore** to fetch transactions.")
        return

    if explore:
        try:
            with st.spinner("Fetching transaction history..."):
                adapter = _get_adapter(chain_id)
                txs = adapter.get_address_transactions(address, limit=50)
                st.session_state["explorer_data"] = {
                    "txs": txs,
                    "address": address,
                }
        except Exception as exc:
            st.error(f"Failed to fetch transactions: {exc}")
            return

    data = st.session_state.get("explorer_data")
    if not data:
        return

    txs = data["txs"]
    addr = data["address"]

    if not txs:
        st.warning("No transactions found for this address.")
        return

    # Metrics
    total_in = 0
    total_out = 0
    for tx in txs:
        for inp in tx.get("inputs", []):
            if (inp.get("address") or inp.get("from_addr")) == addr:
                total_out += inp.get("value", 0)
        for out in tx.get("outputs", []):
            if (out.get("address") or out.get("to_addr")) == addr:
                total_in += out.get("value", 0)

    metric_row([
        {"label": "Transactions", "value": len(txs), "color": ""},
        {"label": "Total Received", "value": f"{total_in:,}", "color": "green"},
        {"label": "Total Sent", "value": f"{total_out:,}", "color": "red"},
        {"label": "Net Flow", "value": f"{total_in - total_out:,}", "color": "orange"},
    ])

    st.markdown("")

    # Timeline
    tab_timeline, tab_table = st.tabs(["Activity Timeline", "Transaction Table"])

    with tab_timeline:
        try:
            from chaincluster.visualization.timeline import TimelineVisualizer

            tv = TimelineVisualizer()
            fig = tv.create_activity_timeline(
                txs, addresses={addr}, title=f"Timeline: {addr[:16]}...",
            )
            st.plotly_chart(fig, use_container_width=True)
        except Exception as exc:
            st.warning(f"Could not render timeline: {exc}")

    with tab_table:
        rows = []
        for tx in txs:
            rows.append({
                "TX ID": tx.get("txid", "")[:24] + ("..." if len(tx.get("txid", "")) > 24 else ""),
                "Block Time": tx.get("block_time", ""),
                "Block Height": tx.get("block_height", ""),
                "Inputs": len(tx.get("inputs", [])),
                "Outputs": len(tx.get("outputs", [])),
                "Total Value": sum(o.get("value", 0) for o in tx.get("outputs", [])),
            })
        if rows:
            df = pd.DataFrame(rows)
            st.dataframe(df, use_container_width=True, hide_index=True)

        # Expandable details
        st.subheader("Transaction Details")
        for i, tx in enumerate(txs[:20]):
            txid = tx.get("txid", f"tx_{i}")
            with st.expander(f"{txid[:32]}..."):
                st.json(tx)
