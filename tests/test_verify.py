"""Tests: verify (fake LLM, no key or model needed)."""
import pytest

from helpers import PAGE, hit
from report_comparator.verification import verify


@pytest.mark.parametrize("quote", [
    "Revenue from operations 12 2,67,021 2,55,324",
    "revenue from operations\n12\n2,67,021",
    "Consolidated Statement of Profit & Loss (₹ crores)".replace("&", "and"),
])
def test_real_quotes_pass(quote):
    assert verify.quote_on_page(quote, PAGE)


@pytest.mark.parametrize("quote", [
    "Revenue from operations 12 2,67,012",          # transposed digits
    "Revenue from operations 12 2,67,02",           # cut inside a number
    "Revenue from operations 12 9,99,999 2,55,324",
    "Revenue from licences 12 2,67,021 2,55,324",   # changed word
    "Total income was higher than ever before",
    "2,67,021",                                     # too short to prove anything
])
def test_false_quotes_fail(quote):
    assert not verify.quote_on_page(quote, PAGE)


def test_numbers_ignore_grouping_and_dates():
    assert verify.numbers("2,67,021 and 267,021 and 13.7%") == {267021.0, 13.7}
    assert verify.stated_numbers("In FY2025-26, as of March 31, 2026, it was 13.7%") == {13.7}


def test_citation_must_point_at_the_page_holding_the_quote():
    hits = [hit(), hit("Nothing relevant on this page at all.", page=5)]
    quote = "Revenue from operations 12 2,67,021"
    assert verify.check_citations([{"source": 1, "quote": quote}], hits)[0]["page"] == 167
    assert verify.check_citations([{"source": 2, "quote": quote}], hits) == []
    assert verify.check_citations([{"source": 9, "quote": quote}], hits) == []


def test_skipped_table_columns_are_restored_from_the_page():
    page = "Revenue from operations\n1,48,819\n1,36,592\n9.0\n1,78,650\n1,62,990\nOther income\n4,322"
    span = verify.locate("Revenue from operations\n1,78,650", page)
    assert span == "Revenue from operations\n1,48,819\n1,36,592\n9.0\n1,78,650"
    # a figure from another labelled row can never be joined to this label
    assert not verify.locate("Revenue from operations 4,322", page)
    assert not verify.locate("Revenue from operations 1,78,65", page)
