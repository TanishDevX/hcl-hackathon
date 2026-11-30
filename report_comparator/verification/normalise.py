"""Unit and fiscal-year checks; converts verified figures to data/metrics.csv (money in INR crore)."""
from __future__ import annotations

import re

import pandas as pd

from report_comparator import config
from report_comparator.verification import verify

# multiplier into INR crore, and the words that must appear on the cited page for that unit
MONEY_UNITS = {
    "crore": (1.0, r"crore|\bcr\b"),
    "lakh": (0.01, r"lakh|\blacs?\b"),
    "million": (0.1, r"million|\bmn\b"),
    "billion": (100.0, r"billion|\bbn\b"),
}
MONEY_METRICS = {"revenue": (10_000, 1_000_000), "profit": (1_000, 300_000)}     # plausible range, INR crore
SHOWN_UNIT = {"revenue": "INR crore", "profit": "INR crore", "eps": "INR per share",
              "headcount": "employees", "attrition": "%"}
COLUMNS = ["company", "metric", "status", "value", "unit", "value_as_printed", "period", "basis",
           "definition", "report", "page", "quote", "note"]

_CURRENT_YEAR = re.compile(
    r"2025\s?[-–/]\s?(20)?26|\b(FY|fiscal(\s+year)?)\s?'?(20)?26\b|\b31(st)?\s+march,?\s+2026\b"
    r"|\bmarch\s+31(st)?,?\s+2026\b|\b31[./-]0?3[./-](20)?26\b|^\s*2026\s*$",
    re.I,
)


def unit_key(unit: str) -> str:
    u = unit.lower()
    for key, pattern in (("crore", r"crore|\bcr\b"), ("lakh", r"lakh|lac"), ("million", r"million|\bmn\b"),
                         ("billion", r"billion|\bbn\b")):
        if re.search(pattern, u):
            return key
    return u.strip()


def problem(metric: str, value: float, unit: str, period: str, basis: str, page_text: str) -> str:
    """Empty string if the figure can be charted, otherwise the reason it cannot."""
    if not _CURRENT_YEAR.search(period):
        return f"period '{period}' is not {config.FISCAL_YEAR}"
    if metric in MONEY_METRICS:
        if re.search(r"usd|\$|dollar", unit, re.I):
            return "reported in US dollars, not rupees"
        key = unit_key(unit)
        if key not in MONEY_UNITS:
            return f"unknown money unit '{unit}'"
        if not re.search(MONEY_UNITS[key][1], page_text, re.I):
            return f"unit '{key}' does not appear on the cited page"
        if basis.lower().startswith("standalone"):
            return "standalone figure, consolidated required"
        low, high = MONEY_METRICS[metric]
        if not low <= value * MONEY_UNITS[key][0] <= high:
            return f"{metric} is outside the plausible range"
    elif metric == "eps":
        if re.search(r"usd|\$|dollar", unit, re.I):
            return "reported in US dollars, not rupees"
        if basis.lower().startswith("standalone"):
            return "standalone figure, consolidated required"
        if not 0 < value < 2_000:
            return "earnings per share is outside the plausible range"
    elif metric == "headcount":
        if value != int(value) or not 1_000 <= value <= 2_000_000:
            return "headcount is not a plausible whole number"
    elif metric == "attrition" and not 0 < value < 60:
        return "attrition is not a plausible percentage"
    return ""


def first_gender_column(value: float, quote: str, page_text: str) -> bool:
    """True if, in a Male / Female / Total table, the value is the row's first (male) figure."""
    if not (re.search(r"\bmale\b", page_text, re.I) and re.search(r"\bfemale\b", page_text, re.I)):
        return False
    return _is_first_of_row(value, quote, page_text)


def standalone_column(value: float, quote: str, page_text: str) -> bool:
    """True if, in a table with Standalone then Consolidated columns, the value is the first (standalone) one."""
    return bool(re.search(r"standalone\s+consolidated", verify.canon(page_text))) and _is_first_of_row(
        value, quote, page_text)


def is_note_number(value_as_printed: str, page_text: str) -> bool:
    """Statement 'Note' columns (2.23, 3.19) repeat beside several rows; they are not amounts."""
    v = value_as_printed.strip()
    return bool(re.fullmatch(r"\d\.\d{1,2}", v)) and len(
        re.findall(rf"(?<![\d,.]){re.escape(v)}(?![,.]?\d)", page_text)) >= 2


def is_basic_eps(quote: str) -> bool:
    return "basic" in verify.canon(quote)


def _is_first_of_row(value: float, quote: str, page_text: str) -> bool:
    page, q = verify.canon(page_text), verify.canon(quote)
    start = page.find(q)
    if start < 0:
        return False
    segment = re.sub(r"\(\d\)", " ", page[start:start + len(q) + 40])      # drop footnote markers
    row = re.findall(r"\d+(?:\.\d+)?", segment.replace(",", ""))
    return len(row) >= 3 and float(row[0]) == value


def is_net_profit_row(quote: str) -> bool:
    """The quoted row must be the net profit line, not profit before tax, a share of it, or total income."""
    q = verify.canon(quote)
    return bool(re.search(r"profit for the (year|period)|net profit|net income", q)) and not re.search(
        r"before|attributable|comprehensive|operating|gross", q)


def convert(metric: str, value: float, unit: str) -> float:
    return round(value * MONEY_UNITS[unit_key(unit)][0], 2) if metric in MONEY_METRICS else value


def to_frame(records: list[dict]) -> pd.DataFrame:
    rows = []
    for r in records:
        row = {k: r.get(k) for k in COLUMNS}
        row["unit"] = SHOWN_UNIT[r["metric"]]
        if r["status"] == "verified":
            row["value"] = convert(r["metric"], r["raw_value"], r["raw_unit"])
        rows.append(row)
    df = pd.DataFrame(rows, columns=COLUMNS)
    df["value"] = pd.to_numeric(df["value"])
    df["page"] = pd.to_numeric(df["page"]).astype("Int64")
    return df


def write_csv(records: list[dict]) -> pd.DataFrame:
    df = to_frame(records)
    df.to_csv(config.METRICS_CSV_PATH, index=False)
    return df


def mismatches(df: pd.DataFrame) -> list[str]:
    """Plain statements of anything that makes the bars of one metric not strictly like-for-like."""
    notes = []
    ok = df[df["status"] == "verified"]
    if len(ok) < 2:
        return notes
    definitions = ok["definition"].fillna("").str.lower().str.strip()
    if definitions.nunique() > 1:
        notes.append("Definitions as stated by each report — " + "; ".join(
            f"{r.company}: {r.definition}" for r in ok.itertuples()))
    bases = ok["basis"].fillna("unspecified").str.lower()
    if bases.nunique() > 1:
        notes.append("Reporting basis differs — " + "; ".join(f"{r.company}: {r.basis}" for r in ok.itertuples()))
    return notes
