"""Dark theme CSS and color constants for the ChainCluster dashboard."""

# Color palette (matches existing Plotly visualizations)
BG_PRIMARY = "#1a1a2e"
BG_CARD = "#16213e"
BG_ACCENT = "#0f3460"
HIGHLIGHT = "#e94560"
TEXT = "#ecf0f1"
TEXT_MUTED = "#95a5a6"

# Chart / node colors reused from ClusterVisualizer
RED = "#e74c3c"
BLUE = "#3498db"
GREEN = "#2ecc71"
ORANGE = "#f39c12"
PURPLE = "#9b59b6"

# Confidence badge colors
CONF_HIGH = "#2ecc71"      # > 0.8
CONF_MEDIUM = "#f1c40f"    # 0.5 – 0.8
CONF_LOW = "#e67e22"       # 0.3 – 0.5
CONF_VERY_LOW = "#e74c3c"  # < 0.3


def confidence_color(value: float) -> str:
    """Return a hex color for a confidence score."""
    if value >= 0.8:
        return CONF_HIGH
    if value >= 0.5:
        return CONF_MEDIUM
    if value >= 0.3:
        return CONF_LOW
    return CONF_VERY_LOW


CUSTOM_CSS = f"""
<style>
    /* Global dark theme overrides */
    .stApp {{
        background-color: {BG_PRIMARY};
    }}
    section[data-testid="stSidebar"] {{
        background-color: {BG_CARD};
    }}

    /* Metric card styling */
    .metric-card {{
        background: {BG_CARD};
        border-radius: 12px;
        padding: 1.2rem 1.4rem;
        border-left: 4px solid {BLUE};
        margin-bottom: 0.5rem;
    }}
    .metric-card h3 {{
        color: {TEXT_MUTED};
        font-size: 0.85rem;
        font-weight: 500;
        margin: 0 0 0.3rem 0;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }}
    .metric-card .value {{
        color: {TEXT};
        font-size: 2rem;
        font-weight: 700;
        margin: 0;
        line-height: 1.1;
    }}
    .metric-card .sub {{
        color: {TEXT_MUTED};
        font-size: 0.78rem;
        margin-top: 0.2rem;
    }}
    .metric-card.red   {{ border-left-color: {RED}; }}
    .metric-card.green {{ border-left-color: {GREEN}; }}
    .metric-card.orange {{ border-left-color: {ORANGE}; }}
    .metric-card.purple {{ border-left-color: {PURPLE}; }}

    /* Chain grid cards */
    .chain-card {{
        background: {BG_CARD};
        border: 1px solid {BG_ACCENT};
        border-radius: 10px;
        padding: 0.9rem;
        text-align: center;
        transition: border-color 0.2s;
    }}
    .chain-card:hover {{
        border-color: {HIGHLIGHT};
    }}
    .chain-card .ticker {{
        font-size: 1.1rem;
        font-weight: 700;
        color: {TEXT};
    }}
    .chain-card .name {{
        font-size: 0.75rem;
        color: {TEXT_MUTED};
        margin-top: 0.15rem;
    }}
    .chain-card .model {{
        font-size: 0.65rem;
        color: {BLUE};
        margin-top: 0.25rem;
        text-transform: uppercase;
    }}

    /* Confidence badge */
    .conf-badge {{
        display: inline-block;
        padding: 0.15rem 0.55rem;
        border-radius: 6px;
        font-size: 0.78rem;
        font-weight: 600;
        color: #fff;
    }}

    /* Evidence card */
    .evidence-card {{
        background: {BG_CARD};
        border: 1px solid {BG_ACCENT};
        border-radius: 10px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.75rem;
    }}
    .evidence-card .heuristic {{
        font-weight: 600;
        color: {BLUE};
    }}
    .evidence-card .reasoning {{
        color: {TEXT_MUTED};
        font-size: 0.85rem;
        margin-top: 0.35rem;
    }}
    .evidence-card .addrs {{
        font-family: 'Courier New', monospace;
        font-size: 0.8rem;
        color: {TEXT};
        margin-top: 0.25rem;
    }}

    /* Hero banner */
    .hero {{
        text-align: center;
        padding: 2.5rem 1rem 1.5rem;
    }}
    .hero h1 {{
        font-size: 2.6rem;
        font-weight: 800;
        background: linear-gradient(135deg, {BLUE}, {HIGHLIGHT});
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.4rem;
    }}
    .hero p {{
        color: {TEXT_MUTED};
        font-size: 1.1rem;
    }}

    /* Step flow */
    .step-flow {{
        display: flex;
        justify-content: center;
        gap: 1.2rem;
        flex-wrap: wrap;
        margin: 1.5rem 0;
    }}
    .step {{
        background: {BG_CARD};
        border: 1px solid {BG_ACCENT};
        border-radius: 12px;
        padding: 1.2rem;
        width: 220px;
        text-align: center;
    }}
    .step .num {{
        font-size: 1.6rem;
        font-weight: 800;
        color: {HIGHLIGHT};
    }}
    .step .label {{
        font-size: 0.95rem;
        font-weight: 600;
        color: {TEXT};
        margin-top: 0.3rem;
    }}
    .step .desc {{
        font-size: 0.8rem;
        color: {TEXT_MUTED};
        margin-top: 0.25rem;
    }}

    /* Hide Streamlit default footer & hamburger */
    #MainMenu {{visibility: hidden;}}
    footer {{visibility: hidden;}}
</style>
"""


def inject_css():
    """Inject the custom CSS into the Streamlit page."""
    import streamlit as st
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
