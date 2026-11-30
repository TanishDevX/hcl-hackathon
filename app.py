"""Streamlit app: Chart tab (R1) and Ask tab (R2)."""
from __future__ import annotations

import html
import re
import textwrap
import threading

import plotly.graph_objects as go
import pymupdf
import streamlit as st

from report_comparator import config, llm
from report_comparator.pipeline import extract_metrics
from report_comparator.pipeline.answer import answer
from report_comparator.retrieval import index
from report_comparator.verification import normalise

TITLES = {"revenue": "Revenue from operations (consolidated), INR crore",
          "profit": "Profit for the year (consolidated), INR crore",
          "eps": "Basic earnings per share (consolidated), INR",
          "headcount": "Employees (headcount)", "attrition": "Attrition rate, %"}
LABELS = {"revenue": "Revenue", "profit": "Net profit", "eps": "Earnings per share",
          "headcount": "Employees", "attrition": "Attrition"}
COLOURS = {"TCS": "#4C72B0", "HCLTech": "#55A868", "Infosys": "#C44E52"}
EXAMPLES = [
    "Which three companies are we analysing?",
    "What was TCS's consolidated revenue from operations in FY2025-26?",
    "How many employees did the Infosys Group have as of March 31, 2026?",
    "Compare the AI strategies of TCS, HCLTech and Infosys.",
    "What is the weather today?",
    "Predict TCS's share price for 2027.",
    "What was Wipro's revenue in FY2025-26?",
]


def md(text: str) -> str:
    return re.sub(r"([\\`*_{}\[\]<>#|$~])", r"\\\1", text)


@st.cache_resource(show_spinner="Reading and indexing the reports (the first run can take 30 minutes or more on an 8 GB laptop)...")
def build_index() -> bool:
    index.build()
    return True


@st.cache_resource(show_spinner=False)
def metrics_job() -> threading.Thread | None:
    """Extracts missing chart figures once at startup, in the background so questions stay usable."""
    if not llm.configured() or extract_metrics.complete_already():
        return None
    job = threading.Thread(target=extract_metrics.run, daemon=True)
    job.start()
    return job


@st.cache_data(show_spinner=False)
def page_image(file: str, page_number: int, quote: str) -> bytes:
    with pymupdf.open(config.REPORTS_DIR / file) as doc:
        page = doc[page_number - 1]
        # Highlight the quote; if its layout differs on the page, highlight its figures instead.
        boxes = page.search_for(quote)
        if not boxes:
            for figure in re.findall(r"\d[\d,.]{2,}\d", quote):
                boxes += page.search_for(figure)
        for box in boxes:
            page.add_highlight_annot(box)
        return page.get_pixmap(dpi=100).tobytes("png")


def chart(df, metric: str) -> go.Figure:
    rows = df[df["metric"] == metric].set_index("company")
    values, labels, hovers = [], [], []
    for company in config.COMPANIES:
        row = rows.loc[company] if company in rows.index else None
        status = row["status"] if row is not None else "pending"
        if status == "verified":
            number = f"{row['value']:,.2f}".rstrip("0").rstrip(".")
            values.append(float(row["value"]))
            labels.append(f"{number}<br>PDF p.{row['page']}")
            quote = "<br>".join(textwrap.wrap(html.escape(str(row["quote"])), 60))
            hovers.append(f"<b>{company}</b>: {number} {row['unit']}<br>{html.escape(str(row['report']))}, "
                          f"PDF page {row['page']}<br>{html.escape(str(row['definition']))}<br><i>{quote}</i>")
        else:
            values.append(0)
            labels.append("not disclosed" if status == "not_disclosed" else "not extracted yet")
            note = "" if row is None else html.escape(str(row["note"] or ""))
            hovers.append(f"<b>{company}</b>: {labels[-1]}<br>" + "<br>".join(textwrap.wrap(note, 60)))
    fig = go.Figure(go.Bar(x=config.COMPANIES, y=values, text=labels, textposition="outside", cliponaxis=False,
                           marker_color=[COLOURS[c] for c in config.COMPANIES],
                           hovertext=hovers, hoverinfo="text"))
    fig.update_layout(title=f"{TITLES[metric]} — {config.FISCAL_YEAR} (year ended 31 March 2026)",
                      height=480, margin=dict(t=70, b=30), showlegend=False)
    fig.update_yaxes(range=[0, (max(values) or 1) * 1.22])
    return fig


def chart_tab() -> None:
    job = metrics_job()
    records = list(extract_metrics.load_raw().values())
    df = normalise.to_frame(records)
    pending = len(config.COMPANIES) * len(extract_metrics.METRICS) - int(df["status"].isin(
        ["verified", "not_disclosed"]).sum())
    if pending:
        if not llm.configured():
            st.info("Chart figures are extracted by the LLM. Add GROQ_API_KEY to .env and restart the app.")
        elif job is not None and job.is_alive():
            st.info(f"{pending} figure(s) are being extracted in the background (rate limits make this slow).")
            st.button("Refresh chart")
        else:
            reason = next((r["note"] for r in records if r["status"] == "pending"), "")
            st.warning(f"{pending} figure(s) not extracted yet. {reason}")
            if st.button("Retry extraction"):
                metrics_job.clear()
                st.rerun()

    # Only compare metrics that were found in all three reports.
    found = df[df["status"] == "verified"].groupby("metric")["company"].nunique()
    shared = [m for m in TITLES if found.get(m, 0) == len(config.COMPANIES)]
    hidden = [LABELS[m] for m in TITLES if m not in shared]
    if shared and hidden:
        st.caption("Not charted because it is not verified for all three reports: " + ", ".join(hidden))
    metric = st.radio("Metric", shared or list(TITLES), format_func=LABELS.get, horizontal=True)
    st.plotly_chart(chart(df, metric), width="stretch")
    for note in normalise.mismatches(df[df["metric"] == metric]):
        st.warning(md(note))

    rows = df[df["metric"] == metric]
    if rows.empty:
        return
    st.dataframe(rows[["company", "status", "value", "unit", "period", "basis", "definition", "page", "quote", "note"]],
                 hide_index=True, width="stretch")
    verified = rows[rows["status"] == "verified"]
    if not verified.empty:
        company = st.selectbox("Show the source page for", list(verified["company"]))
        row = verified[verified["company"] == company].iloc[0]
        st.caption(md(f"{row['report']} — PDF page {row['page']}"))
        file = config.REPORTS[company]["file"]
        st.image(page_image(file, int(row["page"]), row["quote"]), width="stretch")
    st.download_button("Download metrics.csv", df.to_csv(index=False), "metrics.csv", "text/csv")


def show_result(question: str, result: dict) -> None:
    st.markdown(f"**{md(question)}**")
    if result["status"] == "answered" and not result["citations"]:
        st.info(md(result["answer"]))
        st.caption("About this tool, so it is not quoted from a report page.")
    elif result["status"] == "answered":
        st.success(md(result["answer"]))
        for n, c in enumerate(result["citations"], start=1):
            st.markdown(f"**[{n}] {md(c['company'])}** · {md(c['report'])} · PDF page {c['page']}")
            st.markdown(f"> {md(' '.join(c['quote'].split()))}")
            with st.expander(f"View page {c['page']} ({c['company']}, citation {n})"):
                st.image(page_image(c["file"], c["page"], c["quote"]), width="stretch")
    elif result["status"] == "not_found":
        st.error(result["answer"])
        st.caption(md(f"Reason: {result['reason']}"))
    else:
        st.warning(md(f"Could not get an answer: {result['reason']}"))
    if result["retrieved"]:
        with st.expander("Pages searched"):
            st.caption(f"Best retrieval score {result['score']:.2f} (threshold {config.MIN_SCORE})")
            st.write(", ".join(f"{h['company']} p.{h['page']}" for h in result["retrieved"]))


def ask_tab() -> None:
    if not llm.configured():
        st.info("The question box needs the LLM. Add GROQ_API_KEY to .env and restart the app.")
    st.caption("Ask about anything in the three annual reports. Other questions are turned away before searching.")
    with st.form("ask"):
        typed = st.text_input("Your question")
        example = st.selectbox("Or pick an example", [""] + EXAMPLES)
        submitted = st.form_submit_button("Ask", type="primary")
    history = st.session_state.setdefault("history", [])
    if submitted:
        question = typed.strip() or example
        if not question:
            st.warning("Type a question or pick an example.")
        else:
            with st.status("Working...", expanded=False) as status:
                try:
                    result = answer(question, progress=lambda message: status.update(label=message))
                except Exception as err:      # show the problem instead of a stack trace
                    result = {"status": "unavailable", "answer": "", "reason": f"{type(err).__name__}: {err}",
                              "citations": [], "retrieved": [], "score": 0.0}
                status.update(label="Done", state="complete")
            history.insert(0, (question, result))
    if not history:
        return
    show_result(*history[0])
    if len(history) > 1:
        st.divider()
        st.subheader("Earlier questions")
        for question, result in history[1:6]:
            with st.container(border=True):
                show_result(question, result)


def main() -> None:
    st.set_page_config(page_title="Report Comparator", layout="wide")
    st.title("Report Comparator — TCS · HCLTech · Infosys")
    st.caption(f"{config.FISCAL_YEAR} annual reports only. Every figure and answer cites the page it was read from.")
    build_index()
    chart_view, ask_view = st.tabs(["Chart (R1)", "Ask (R2)"])
    with ask_view:
        ask_tab()
    with chart_view:
        chart_tab()


if __name__ == "__main__":      # streamlit runs the script as __main__
    main()
