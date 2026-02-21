"""Reusable metric card components."""

import streamlit as st


def metric_card(
    label: str,
    value,
    subtitle: str = "",
    color: str = "",
):
    """Render a styled metric card.

    Args:
        label: Metric title (e.g. "Cluster Size").
        value: Primary display value.
        subtitle: Optional smaller text below the value.
        color: CSS class modifier — "red", "green", "orange", "purple", or "".
    """
    cls = f"metric-card {color}".strip()
    sub_html = f'<div class="sub">{subtitle}</div>' if subtitle else ""
    st.markdown(
        f"""
        <div class="{cls}">
            <h3>{label}</h3>
            <p class="value">{value}</p>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def metric_row(metrics: list[dict]):
    """Render a row of metric cards (up to 4 columns).

    Each dict should have keys: label, value, and optionally subtitle, color.
    """
    cols = st.columns(len(metrics))
    for col, m in zip(cols, metrics):
        with col:
            metric_card(
                label=m["label"],
                value=m["value"],
                subtitle=m.get("subtitle", ""),
                color=m.get("color", ""),
            )
