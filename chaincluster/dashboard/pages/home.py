"""Landing page — hero banner, metrics overview, chain grid, quick-start."""

import streamlit as st

from chaincluster.config import SUPPORTED_CHAINS
from chaincluster.dashboard.components.metrics import metric_row
from chaincluster.dashboard.styles import BG_CARD, BG_ACCENT, TEXT, TEXT_MUTED, BLUE

# Emoji icons per chain model
_MODEL_ICONS = {
    "utxo": "C",
    "evm": "E",
    "solana": "S",
    "tron": "T",
    "xrp": "X",
    "monero": "M",
    "zcash": "Z",
    "cardano": "A",
    "kaspa": "K",
    "ton": "N",
    "substrate": "D",
    "stellar": "L",
    "cosmos": "O",
    "near": "N",
    "sui": "U",
    "aptos": "P",
    "hedera": "H",
    "algorand": "G",
    "icp": "I",
}

# Count unique models and heuristic files
_UNIQUE_MODELS = len({v["model"] for v in SUPPORTED_CHAINS.values()})


def _count_heuristics() -> int:
    """Count heuristic modules across all chain-specific directories."""
    from pathlib import Path
    heuristics_dir = Path(__file__).resolve().parent.parent.parent / "heuristics"
    count = 0
    if heuristics_dir.is_dir():
        for sub in heuristics_dir.iterdir():
            if sub.is_dir() and sub.name != "__pycache__":
                count += sum(
                    1 for f in sub.glob("*.py")
                    if f.name != "__init__.py"
                )
    return count or 63  # fallback


def render():
    """Render the Home page."""

    # Hero
    st.markdown(
        '<div class="hero">'
        "<h1>ChainCluster</h1>"
        "<p>Multi-Chain Cryptocurrency Forensics Engine</p>"
        "</div>",
        unsafe_allow_html=True,
    )

    # Metric row
    metric_row([
        {"label": "Supported Chains", "value": len(SUPPORTED_CHAINS), "subtitle": "Blockchains analyzed", "color": ""},
        {"label": "Heuristics", "value": _count_heuristics(), "subtitle": "Clustering algorithms", "color": "purple"},
        {"label": "Chain Models", "value": _UNIQUE_MODELS, "subtitle": "Architecture types", "color": "orange"},
        {"label": "Evidence-Backed", "value": "100%", "subtitle": "Every merge is traceable", "color": "green"},
    ])

    st.markdown("")

    # How it works
    st.markdown(
        '<div class="step-flow">'
        '<div class="step"><div class="num">1</div>'
        '<div class="label">Seed Address</div>'
        '<div class="desc">Provide a wallet address on any supported chain</div></div>'
        '<div class="step"><div class="num">2</div>'
        '<div class="label">Heuristic Analysis</div>'
        f'<div class="desc">{_count_heuristics()} deterministic heuristics analyze transaction patterns</div></div>'
        '<div class="step"><div class="num">3</div>'
        '<div class="label">Evidence Clusters</div>'
        '<div class="desc">Addresses merged into entity clusters with full audit trail</div></div>'
        "</div>",
        unsafe_allow_html=True,
    )

    st.markdown("")

    # Quick-start
    st.subheader("Quick Start")
    col_addr, col_btn = st.columns([4, 1])
    with col_addr:
        quick_addr = st.text_input(
            "Enter an address to analyze",
            key="home_quick_addr",
            placeholder="Paste a wallet address and press Analyze...",
            label_visibility="collapsed",
        )
    with col_btn:
        if st.button("Analyze", key="home_go", use_container_width=True):
            if quick_addr:
                st.session_state["nav_page"] = "Cluster Analysis"
                st.session_state["prefill_address"] = quick_addr
                st.rerun()
            else:
                st.warning("Paste an address first.")

    st.markdown("")

    # Supported chains grid
    st.subheader("Supported Chains")

    chains = list(SUPPORTED_CHAINS.items())
    cols_per_row = 7
    for row_start in range(0, len(chains), cols_per_row):
        row_chains = chains[row_start : row_start + cols_per_row]
        cols = st.columns(cols_per_row)
        for col, (ticker, info) in zip(cols, row_chains):
            with col:
                st.markdown(
                    f'<div class="chain-card">'
                    f'<div class="ticker">{ticker.upper()}</div>'
                    f'<div class="name">{info["display"]}</div>'
                    f'<div class="model">{info["model"]}</div>'
                    f"</div>",
                    unsafe_allow_html=True,
                )
