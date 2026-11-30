"""Tests: metrics (fake LLM, no key or model needed)."""
import pytest

from helpers import hit
from report_comparator import llm
from report_comparator.pipeline import extract_metrics
from report_comparator.verification import normalise


def metric_reply(**over):
    data = dict(found=True, value="2,67,021", unit="crore", period="FY2025-26", basis="consolidated",
                definition="revenue from operations", source=1, quote="Revenue from operations 12 2,67,021")
    return lambda *_: llm.Metric(**{**data, **over})


@pytest.fixture
def fake_pages(monkeypatch):
    monkeypatch.setattr(extract_metrics, "candidate_pages", lambda c, m: [[hit()]])


def test_verified_metric(fake_pages):
    r = extract_metrics.extract_one("TCS", "revenue", metric_reply())
    assert (r["status"], r["raw_value"], r["page"]) == ("verified", 267021.0, 167)


@pytest.mark.parametrize("over", [
    {"found": False},
    {"value": "2,99,999"},
    {"quote": "Revenue from operations 12 2,99,999", "value": "2,99,999"},
    {"unit": "million"},
    {"unit": "USD million"},
    {"period": "FY2024-25"},
    {"basis": "standalone"},
])
def test_unverifiable_metric_is_not_disclosed(fake_pages, over):
    assert extract_metrics.extract_one("TCS", "revenue", metric_reply(**over))["status"] == "not_disclosed"


def test_unavailable_llm_leaves_metric_pending(fake_pages):
    def down(*_):
        raise llm.LLMUnavailable("rate limit")

    assert extract_metrics.extract_one("TCS", "revenue", down)["status"] == "pending"


@pytest.mark.parametrize("unit,value,crore", [("crore", 100, 100), ("million", 1000, 100), ("billion", 2, 200),
                                              ("lakh", 500, 5)])
def test_money_to_crore(unit, value, crore):
    assert normalise.convert("revenue", value, unit) == crore


def test_frame_and_mismatch_note():
    base = dict(metric="headcount", status="verified", raw_unit="count", period="31 March 2026",
                basis="consolidated", page=1, report="r", quote="q")
    df = normalise.to_frame([
        {**base, "company": "TCS", "raw_value": 5.0, "definition": "all employees"},
        {**base, "company": "HCLTech", "raw_value": 4.0, "definition": "permanent employees"},
        {"company": "Infosys", "metric": "headcount", "status": "not_disclosed", "note": "n"},
    ])
    assert df["value"].isna().tolist() == [False, False, True]
    assert normalise.mismatches(df)


def test_male_column_is_not_the_total():
    table = "Male Female Others Total\nPermanent Employees\n12.61%\n12.28%\n8.17%\n12.51%"
    assert normalise.first_gender_column(12.61, "Permanent Employees\n12.61%", table)
    assert not normalise.first_gender_column(12.51, "Permanent Employees\n12.61%\n12.28%\n8.17%\n12.51%", table)


def test_only_the_net_profit_row_counts():
    assert normalise.is_net_profit_row("VII\nProfit for the year\n16,652\n17,399")
    assert not normalise.is_net_profit_row("Profit before tax\n38,757\n35,441")
    assert not normalise.is_net_profit_row("Profit attributable to owners of the Company\n29,440")


def test_note_numbers_and_standalone_columns_are_rejected():
    statement = "Basic (₹)\n2.23\n71.58\n64.50\nDiluted (₹)\n2.23\n71.46\n64.34"
    assert normalise.is_note_number("2.23", statement)
    assert not normalise.is_note_number("71.58", statement)
    summary = "Standalone\nConsolidated\nBasic(2)\n70.87\n61.58\n15.1\n71.58"
    assert normalise.standalone_column(70.87, "Basic(2)\n70.87", summary)
    assert not normalise.standalone_column(71.58, "Basic(2)\n70.87\n61.58\n15.1\n71.58", summary)
