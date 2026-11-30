"""Unit tests for ingestion normalisation and numeric parsing."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ingest.normalise import SYNONYMS, normalise, parse_number


def test_indian_and_western_number_grouping():
    assert "328594" in normalise("Revenue was 3,28,594 crore")
    assert normalise("3,28,594") == normalise("328,594")
    assert normalise("1,78,650.25") == "178650.25"


def test_currency_and_backtick_glyph():
    assert normalise("₹130,144 crores") == "inr 130144 crore"
    assert normalise("`1,78,650 cr") == "inr 178650 crore"
    assert normalise("(H crores)") == "(in inr crore)"
    assert normalise("H84,329 crore") == "inr 84329 crore"
    assert normalise("Rs. 2,55,324 Cr.") == "inr 255324 crore"
    assert normalise("INR 43,075 crore") == "inr 43075 crore"


def test_lakh_and_crore_forms():
    assert normalise("50 lakhs and 1 lac") == "50 lakh and 1 lakh"
    assert normalise("12 crs") == "12 crore"


def test_fiscal_year_forms():
    for variant in [
        "FY26",
        "FY 2026",
        "FY2025-26",
        "2025-26",
        "2025–26",
        "fiscal 2026",
        "year ended March 31, 2026",
    ]:
        assert "fy2025_26" in normalise(variant), f"Failed for {variant}"

    for variant in ["FY25", "FY2024-25", "2024-25", "year ended March 31, 2025"]:
        assert "fy2024_25" in normalise(variant), f"Failed for {variant}"


def test_parse_number():
    assert parse_number("₹ 2,67,021 crore") == 267021.0
    assert parse_number("`1,78,650 cr") == 178650.0
    assert parse_number("130,144") == 130144.0
    assert parse_number("25.0%") == 25.0
    assert parse_number("(1,234.5)") == -1234.5
    assert parse_number("not a number") is None


def test_synonyms_exported():
    assert "headcount" in SYNONYMS
    assert "employees" in SYNONYMS["headcount"]
    assert "revenue" in SYNONYMS
