"""
app/cards.py — owned by C
Reads facts/*.json and renders comparison bar charts via Plotly.
"""

from __future__ import annotations
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import config

try:
    import plotly.graph_objects as go
    import streamlit as st
    HAS_STREAMLIT = True
except ImportError:
    HAS_STREAMLIT = False

try:
    from ingest import check_facts
    HAS_INGEST = True
except ImportError:
    HAS_INGEST = False


METRIC_LABELS = {
    "revenue":   "Revenue from Operations",
    "headcount": "Total Headcount",
    "attrition": "Attrition Rate (%)",
}

COMPANY_COLORS = {
    "TCS":      "#003366",
    "Infosys":  "#007CC3",
    "HCLTech":  "#E03F3F",
}


def _load_facts_for_metric(metric: str) -> dict[str, dict]:
    """Return {company: fact_entry_dict} for the given metric from all facts/*.json files.
    Supports both old flat schema and A's new array schema."""
    result = {}
    for company in config.COMPANIES:
        fname = config.FACTS_DIR / f"{company.lower()}.json"
        if fname.exists():
            try:
                data = json.loads(fname.read_text())
                # A's schema: {"company": ..., "facts": [...]}
                if "facts" in data and isinstance(data["facts"], list):
                    for entry in data["facts"]:
                        if entry.get("metric") == metric:
                            result[company] = entry
                            break
                # Legacy flat schema: {"metric": ..., "value": ...}
                elif data.get("metric") == metric:
                    result[company] = data
            except Exception:
                pass
    return result


def _unit_basis_period(facts: dict[str, dict]) -> tuple[str, list[str]]:
    """Extract unit/basis/period strings and flag differences."""
    keys = ["unit", "basis", "period"]
    values = {k: set() for k in keys}
    for fd in facts.values():
        for k in keys:
            v = fd.get(k)
            if v:
                values[k].add(v)

    label_parts = []
    warnings = []
    for k in keys:
        vals = values[k]
        if len(vals) == 1:
            label_parts.append(list(vals)[0])
        elif len(vals) > 1:
            label_parts.append("/".join(sorted(vals)))
            warnings.append(f"⚠ {k} differs across companies: {', '.join(sorted(vals))}")

    return " · ".join(label_parts), warnings


def render_card(metric: str) -> None:
    """Render a comparison bar chart for the given metric in Streamlit."""
    if not HAS_STREAMLIT:
        raise RuntimeError("Streamlit is not installed.")

    facts = _load_facts_for_metric(metric)

    subtitle, diff_warnings = _unit_basis_period(facts)
    st.subheader(METRIC_LABELS.get(metric, metric))
    if subtitle:
        st.caption(subtitle)
    for w in diff_warnings:
        st.warning(w)

    bars_x = []
    bars_y = []
    bar_colors = []
    hover_texts = []
    custom_labels = []

    for company in config.COMPANIES:
        fd = facts.get(company)
        if fd is None:
            st.caption(f"{company}: no facts file found")
            continue

        verified = fd.get("verified", False)
        ingest_ok = True
        if HAS_INGEST and verified:
            try:
                ingest_ok = check_facts(company, metric)
            except Exception:
                ingest_ok = False

        value = fd.get("value")
        printed_page = fd.get("printed_page")
        pdf_page = fd.get("pdf_page")

        if not verified or not ingest_ok or value is None:
            label = f"{company}: {'not verified' if not verified else 'pending verification'}"
            st.caption(label)
            continue

        bars_x.append(company)
        bars_y.append(value)
        bar_colors.append(COMPANY_COLORS.get(company, "#888888"))
        hover_texts.append(
            f"{company}<br>Value: {value:,.0f}<br>Page: p.{printed_page} (PDF p.{pdf_page})"
        )
        custom_labels.append(
            f"{company} · p.{printed_page} (PDF p.{pdf_page})"
        )

    if not bars_x:
        st.info("No verified data yet for this metric. Facts need human verification.")
        return

    fig = go.Figure()
    for i, (company, val, color, hover, clabel) in enumerate(
        zip(bars_x, bars_y, bar_colors, hover_texts, custom_labels)
    ):
        fig.add_trace(go.Bar(
            name=company,
            x=[company],
            y=[val],
            marker_color=color,
            hovertext=hover,
            hoverinfo="text",
            text=[f"{val:,.0f}"],
            textposition="outside",
        ))

    fig.update_layout(
        showlegend=False,
        yaxis_title=facts[bars_x[0]].get("unit", ""),
        margin=dict(t=40, b=100),
        height=380,
        plot_bgcolor="white",
        paper_bgcolor="white",
    )
    st.plotly_chart(fig, use_container_width=True)

    # Print page labels under each bar as captions
    for company, label in zip(bars_x, custom_labels):
        st.caption(label)
