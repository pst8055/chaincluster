"""Sidebar: navigation, chain selector, and analysis configuration."""

import streamlit as st

from chaincluster.config import SUPPORTED_CHAINS

PAGES = [
    "Home",
    "Cluster Analysis",
    "Fund Flow",
    "Evidence Viewer",
    "Explorer",
]


def render_sidebar() -> str:
    """Draw the full sidebar and return the selected page name."""
    with st.sidebar:
        st.markdown(
            "<h2 style='text-align:center;margin-bottom:0.2rem;'>"
            "ChainCluster</h2>"
            "<p style='text-align:center;color:#95a5a6;font-size:0.8rem;margin-top:0;'>"
            "Multi-Chain Forensics Engine</p>",
            unsafe_allow_html=True,
        )
        st.divider()

        page = st.radio("Navigation", PAGES, key="nav_page", label_visibility="collapsed")

        st.divider()
        st.subheader("Analysis Config")

        # Chain selector
        chain_options = list(SUPPORTED_CHAINS.keys())
        chain_labels = [SUPPORTED_CHAINS[c]["display"] for c in chain_options]
        selected_label = st.selectbox("Chain", chain_labels, key="sidebar_chain")
        st.session_state["selected_chain"] = chain_options[chain_labels.index(selected_label)]

        # Depth
        st.session_state["depth"] = st.slider(
            "Crawl depth", min_value=1, max_value=5, value=3, key="sidebar_depth",
        )

        # Confidence threshold
        st.session_state["threshold"] = st.slider(
            "Confidence threshold",
            min_value=0.0,
            max_value=1.0,
            value=0.6,
            step=0.05,
            key="sidebar_threshold",
        )

        # Sample data toggle
        st.session_state["use_sample"] = st.checkbox(
            "Use sample data", value=True, key="sidebar_sample",
        )

        st.divider()

        # API status
        with st.expander("API Status"):
            from chaincluster.config import load_config
            cfg = load_config()
            keys = {
                "Etherscan": bool(cfg.api.etherscan_key),
                "BSCScan": bool(cfg.api.bscscan_key),
                "PolygonScan": bool(cfg.api.polygonscan_key),
                "Blockfrost": bool(cfg.api.blockfrost_key),
                "TONCenter": bool(cfg.api.toncenter_key),
                "Subscan": bool(cfg.api.subscan_key),
            }
            for name, configured in keys.items():
                icon = "+" if configured else "-"
                st.markdown(f"`[{icon}]` {name}")

        with st.expander("About"):
            st.markdown(
                "**ChainCluster v1.0.0**\n\n"
                "28-chain cryptocurrency wallet clustering toolkit.\n\n"
                "Evidence-backed forensic analysis using deterministic heuristics. "
                "No AI — every merge decision includes traceable reasoning.\n\n"
                "*For authorized security research and forensic analysis only.*"
            )

    return page
