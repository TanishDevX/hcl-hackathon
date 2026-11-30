"""Chart path: pull revenue, headcount and attrition per company with the same search and checks as questions.

Writes data/metrics_raw.json, then normalise.py turns it into data/metrics.csv.
Statuses: verified | not_disclosed (checked and failed) | pending (LLM unavailable; retried next run).
"""
from __future__ import annotations

import fcntl
import json
import sys

from report_comparator import config, llm
from report_comparator.retrieval.search import build_context, search
from report_comparator.verification import normalise, verify

METRICS = {
    "revenue": {
        "queries": ["Consolidated Statement of Profit and Loss revenue from operations year ended March 31, 2026"],
        "ask": "consolidated revenue from operations for the year ended 31 March 2026, in Indian rupees "
               "(not US dollars, not standalone, not total income)",
    },
    "profit": {
        "queries": ["Consolidated Statement of Profit and Loss profit for the year ended March 31, 2026"],
        "ask": "consolidated profit for the year ended 31 March 2026 (net profit, the total before it is split "
               "between owners and non-controlling interests), in Indian rupees",
    },
    "eps": {
        "queries": ["Consolidated Statement of Profit and Loss earnings per equity share basic and diluted"],
        "ask": "consolidated basic earnings per equity share for the year ended 31 March 2026, in rupees "
               "(basic, not diluted, not standalone)",
    },
    "headcount": {
        "queries": ["total number of employees as of March 31, 2026",
                    "BRSR details of employees and workers permanent other than permanent total employees"],
        "ask": "number of employees of the company or group as of 31 March 2026. Exclude contract and 'other than "
               "permanent' staff: where a table separates them, give the permanent employees total. Say in the "
               "definition exactly who is counted",
    },
    "attrition": {
        "queries": ["voluntary attrition rate last twelve months IT services",
                    "turnover rate for permanent employees and workers fiscal 2026"],
        "ask": "employee attrition (turnover) rate in percent for FY2025-26. Prefer voluntary last-twelve-months "
               "IT services attrition; otherwise the total turnover rate for permanent employees (the 'Total' "
               "column for FY2025-26). In a table with columns Male, Female, (Others), Total, the Total is the third "
               "or fourth figure of the row, never the first; quote the row from its label up to that Total",
    },
}

SYSTEM = """You extract one figure from an annual report. Use ONLY the numbered sources. Reply with one JSON object:
{"found": true|false, "value": "...", "unit": "...", "period": "...", "basis": "...", "definition": "...",
 "source": 1, "quote": "..."}

- value: the number exactly as printed (keep commas; no unit words, no % sign).
- unit: one of "crore", "lakh", "million", "billion" for money; "count" for people; "percent" for rates;
  "rupees" for amounts per share.
  Take the money unit from the table or sentence heading.
- period: the fiscal year or date the value belongs to, e.g. "FY2025-26" or "31 March 2026".
- basis: "consolidated", "standalone" or "unspecified".
- definition: under 15 words saying exactly what is measured, as the report describes it.
- quote: copied character for character from that one source: a short contiguous span (under 300 characters)
  containing the value and, when possible, its row label. Never leave out text in the middle: if other
  columns sit between the label and your value, include them too.
- When a financial statement and a summary table both give the figure, use the financial statement.
- A statement may have a "Note" column (such as 2.18 or 2.23) between the label and the amounts: that is a note
  number, never the value.
- FY2025-26 is the year ended 31 March 2026; in tables its column normally comes first.
- Every source comes from the FY2025-26 annual report: a highlight figure printed without a year is for
  FY2025-26 (give period "FY2025-26").
- found=false if the sources do not state the figure for FY2025-26. Never calculate or guess."""


def candidate_pages(company: str, metric: str, per_batch: int = 4) -> list[list]:
    """Two batches of pages: the best ones first, then the next best."""
    ranked: dict = {}
    for query in METRICS[metric]["queries"]:
        for position, hit in enumerate(search(query, company, k=per_batch * 2)):
            if hit.id not in ranked or position < ranked[hit.id][0]:
                ranked[hit.id] = (position, hit)
    hits = [h for _, h in sorted(ranked.values(), key=lambda x: (x[0], -x[1].rrf))]
    return [b for b in (hits[:per_batch], hits[per_batch:per_batch * 2]) if b]


def extract_one(company: str, metric: str, complete=None) -> dict:
    complete = complete or llm.metric_json
    spec = METRICS[metric]
    record = {"company": company, "metric": metric, "status": "not_disclosed", "note": ""}
    queue = list(candidate_pages(company, metric))
    while queue:
        hits = queue.pop(0)
        passed, score = verify.retrieval_gate(hits)
        if not passed:
            record["note"] = record["note"] or f"retrieval score {score:.2f} below threshold"
            continue
        context = build_context(hits, " ".join(spec["queries"]), config.CONTEXT_CHARS_METRIC)
        user = f"Company: {company}\nFigure wanted: {spec['ask']}.\n\n{context}"
        try:
            reply = complete(SYSTEM, user)
        except llm.LLMUnavailable as err:
            return {**record, "status": "pending", "note": str(err)}
        if not reply.found:
            record["note"] = "not stated in the retrieved pages"
            continue
        citations = verify.check_citations([{"source": reply.source, "quote": reply.quote}], hits)
        if not citations:
            record["note"] = "quote not found on the cited page"
            # Try the same pages again without the one that could not be quoted properly.
            if 1 <= reply.source <= len(hits) and len(hits) > 1:
                queue.insert(0, hits[:reply.source - 1] + hits[reply.source:])
            continue
        cite = citations[0]
        printed = verify.numbers(reply.value)
        if len(printed) != 1 or not printed <= verify.numbers(cite["quote"]):
            record["note"] = "value is not inside the verified quote"
            continue
        page_text = next(h.text for h in hits if h.page == cite["page"])
        problem = normalise.problem(metric, next(iter(printed)), reply.unit, reply.period, reply.basis, page_text)
        if not problem and metric == "attrition" and normalise.first_gender_column(
                next(iter(printed)), cite["quote"], page_text):
            problem = "value is the male column of the table, not the total"
        if not problem and metric == "profit" and not normalise.is_net_profit_row(cite["quote"]):
            problem = "quoted row is not the profit for the year"
        if not problem and metric == "eps" and (normalise.is_note_number(reply.value, page_text)
                                                 or not normalise.is_basic_eps(cite["quote"])):
            problem = "value is a note number or the quote is not the basic earnings per share row"
        if not problem and metric in ("revenue", "profit", "eps") and normalise.standalone_column(
                next(iter(printed)), cite["quote"], page_text):
            problem = "value is the standalone column of the table, not the consolidated one"
        if problem:
            record["note"] = problem
            if 1 <= reply.source <= len(hits) and len(hits) > 1:
                queue.insert(0, hits[:reply.source - 1] + hits[reply.source:])
            continue
        return {**record, "status": "verified", "note": "", "value_as_printed": reply.value,
                "raw_value": next(iter(printed)), "raw_unit": reply.unit, "period": reply.period,
                "basis": reply.basis, "definition": reply.definition, **cite}
    return record


def load_raw() -> dict:
    if config.METRICS_RAW_PATH.exists():
        return {(r["company"], r["metric"]): r for r in json.loads(config.METRICS_RAW_PATH.read_text("utf-8"))}
    return {}


def save_raw(records: list[dict]) -> None:
    """Replace the file in one step, so the app never reads a half-written one."""
    temporary = config.METRICS_RAW_PATH.with_suffix(".tmp")
    temporary.write_text(json.dumps(records, indent=2, ensure_ascii=False), "utf-8")
    temporary.replace(config.METRICS_RAW_PATH)


def complete_already() -> bool:
    raw = load_raw()
    return all(raw.get((c, m), {}).get("status") in ("verified", "not_disclosed")
               for c in config.COMPANIES for m in METRICS)


def run(force: bool = False, complete=None, log=print) -> list[dict]:
    """Extract whatever is missing or pending. Saves after every figure, so a rerun resumes."""
    config.DATA_DIR.mkdir(exist_ok=True)
    with open(config.DATA_DIR / "metrics.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)          # the app and the command line must not extract at once
        return _run(force, complete, log)


def _run(force: bool, complete, log) -> list[dict]:
    done = {} if force else load_raw()
    unavailable = ""
    for company in config.COMPANIES:
        for metric in METRICS:
            old = done.get((company, metric))
            if old and old["status"] != "pending":
                continue
            if unavailable:
                done[(company, metric)] = {"company": company, "metric": metric, "status": "pending",
                                           "note": unavailable}
                continue
            record = extract_one(company, metric, complete)
            done[(company, metric)] = record
            log(f"  {company:8} {metric:10} {record['status']:14} "
                f"{record.get('value_as_printed', '')} {'p.' + str(record['page']) if 'page' in record else ''} "
                f"{record['note']}")
            if record["status"] == "pending":
                unavailable = record["note"]
            save_raw(list(done.values()))
    records = list(done.values())
    save_raw(records)
    normalise.write_csv(records)
    return records


if __name__ == "__main__":
    run(force="--force" in sys.argv)
    print(f"Wrote {config.METRICS_CSV_PATH}")
