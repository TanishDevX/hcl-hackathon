"""
app/app.py — owned by C
Main Streamlit application.
"""

from __future__ import annotations
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
import config
from app.cards import render_card
from app.viewer import render_page


# ─────────────────────────── Page config ─────────────────────────────────────
st.set_page_config(
    page_title=config.APP_TITLE,
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─────────────────────────── Cache heavy resources ───────────────────────────
@st.cache_resource
def _get_answer_fn():
    """Import and return the answer function. Loads any heavy model once."""
    from rag.answer import answer
    return answer


# ─────────────────────────── Header ──────────────────────────────────────────
st.title(config.APP_TITLE)
st.markdown(f"_{config.APP_SUBTITLE}_")
st.divider()

# ─────────────────────────── R1 — Comparison Cards ───────────────────────────
st.header("R1 — Metric Comparison Cards")

# Revenue card (always shown)
render_card("revenue")

# Headcount / Attrition placeholders
col1, col2 = st.columns(2)
with col1:
    st.subheader("Total Headcount")
    st.caption("INR N/A · consolidated · FY2025-26")
    st.info("Pending verification by A and C (Iteration 2).")
with col2:
    st.subheader("Attrition Rate (%)")
    st.caption("FY2025-26")
    st.info("Pending verification (optional, Iteration 3).")

st.divider()

# ─────────────────────────── R2 — Q&A Box ────────────────────────────────────
st.header("R2 — Ask a Question (reports only)")

with st.form("qa_form", clear_on_submit=False):
    question = st.text_input(
        "Question",
        placeholder="e.g. What is HCLTech's revenue from operations for FY2025-26?",
    )
    company_sel = st.selectbox(
        "Filter by company (optional)",
        options=["All"] + config.COMPANIES,
    )
    use_llm = st.checkbox(
        "Use LLM",
        value=config.DEFAULT_USE_LLM,
        help="Requires LLM_API_KEY in .env",
    )
    submitted = st.form_submit_button("Ask")

if submitted and question.strip():
    answer_fn = _get_answer_fn()
    company_filter = None if company_sel == "All" else company_sel

    with st.spinner("Searching reports…"):
        import time
        result = answer_fn(question.strip(), company_filter=company_filter, use_llm=use_llm)
    st.session_state["last_result"] = result
    st.session_state["last_question"] = question.strip()

# ─── Answer panel ────────────────────────────────────────────────────────────
result = st.session_state.get("last_result")
if result:
    st.subheader("Answer")

    if result["not_found"]:
        st.error("**Not found in the reports.**")
        with st.expander("Why was this refused?"):
            st.write(result.get("gate_reason") or "No gate reason provided.")
    else:
        mode_badge = {
            "llm": "🤖 LLM",
            "extractive": "📄 Extractive",
            "stub": "🔧 Stub (replace when B ships)",
        }.get(result["mode"], result["mode"])

        st.markdown(result["answer_text"])
        st.caption(
            f"Mode: {mode_badge} &nbsp;|&nbsp; "
            f"Latency: {result.get('latency_s', 0):.2f}s"
        )

        citations = result.get("citations", [])
        if citations:
            st.markdown("**Citations:**")
            for idx, cit in enumerate(citations, 1):
                company    = cit.get("company", "?")
                pdf_file   = cit.get("pdf_file", "")
                printed_pg = cit.get("printed_page", "?")
                pdf_pg     = cit.get("pdf_page", 1)
                quote      = cit.get("quote", "")

                report_label = pdf_file.replace("_26.pdf", "").replace("_", " ")
                label = f"{idx}. {company} · {report_label} · p. {printed_pg} (PDF p. {pdf_pg})"

                with st.expander(label):
                    if quote:
                        st.markdown(f"> {quote}")
                    if st.button(f"Show page — {company} p.{printed_pg}", key=f"show_{idx}"):
                        st.session_state[f"viewer_target_{idx}"] = {
                            "pdf_file": pdf_file,
                            "pdf_page": pdf_pg,
                            "highlight": quote[:80] if quote else None,
                        }

                # Render page if button was clicked
                vkey = f"viewer_target_{idx}"
                if vkey in st.session_state:
                    vt = st.session_state[vkey]
                    try:
                        png_bytes, found = render_page(
                            pdf_file=vt["pdf_file"],
                            pdf_page=vt["pdf_page"],
                            highlight=vt.get("highlight"),
                            dpi=config.VIEWER_DPI,
                        )
                        st.image(png_bytes, caption=f"{company} — p.{vt['pdf_page']}")
                        if not found:
                            st.caption("ℹ Exact text not located on page — showing full page.")
                    except Exception as e:
                        st.warning(f"Could not render page: {e}")

# ─────────────────────────── Evaluation expander ─────────────────────────────
eval_summary = config.EVAL_DIR / "summary.md"
if eval_summary.exists():
    with st.expander("📊 Evaluation Results"):
        st.markdown(eval_summary.read_text())
