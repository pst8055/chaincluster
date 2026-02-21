"""ChainCluster Streamlit Dashboard — main entry point.

Launch with:
    streamlit run chaincluster/dashboard/app.py
"""

import streamlit as st

# ---------- Page config (must be the first Streamlit call) ----------
st.set_page_config(
    page_title="ChainCluster — Multi-Chain Forensics",
    page_icon="C",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Theme CSS ----------
from chaincluster.dashboard.styles import inject_css
inject_css()

# ---------- Sidebar (returns selected page name) ----------
from chaincluster.dashboard.components.sidebar import render_sidebar
page = render_sidebar()

# ---------- Page routing ----------
from chaincluster.dashboard.pages import home, cluster, flow, evidence, explorer

_PAGE_MAP = {
    "Home": home.render,
    "Cluster Analysis": cluster.render,
    "Fund Flow": flow.render,
    "Evidence Viewer": evidence.render,
    "Explorer": explorer.render,
}

render_fn = _PAGE_MAP.get(page, home.render)
render_fn()
