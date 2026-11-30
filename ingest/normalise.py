"""Text normalisation and numeric parsing for Indian IT annual reports."""

from __future__ import annotations

import re
from typing import Optional

SYNONYMS: dict[str, list[str]] = {
    "headcount": ["employees", "workforce", "people", "employee strength"],
    "revenue": ["revenue from operations", "turnover", "total income"],
    "attrition": ["attrition rate", "voluntary attrition", "employee turnover"],
    "operating_margin": ["operating margin", "ebit margin", "operating profit margin"],
}

# Match Indian (e.g. 1,78,650 or 3,28,594.25) and Western (e.g. 267,021 or 1,234,567.89) grouped numbers
_GROUPED_NUM_RE = re.compile(r"\b\d{1,3}(?:,\d{2,3})+(?:\.\d+)?\b")

# Fiscal year patterns -> canonical token
_FY26_RE = re.compile(
    r"(?:"
    r"\bfy\s*[-/]?\s*(?:2025\s*[-–—/]\s*(?:20)?26|2026|26)\b"
    r"|\bfiscal(?:\s+year)?\s*(?:2025\s*[-–—/]\s*(?:20)?26|2026)\b"
    r"|\b2025\s*[-–—]\s*(?:20)?26\b"
    r"|\b(?:year\s+ended\s+)?(?:march\s+31,?\s+2026|31(?:st)?\s+march,?\s+2026)\b"
    r")",
    re.IGNORECASE,
)

_FY25_RE = re.compile(
    r"(?:"
    r"\bfy\s*[-/]?\s*(?:2024\s*[-–—/]\s*(?:20)?25|2025|25)\b"
    r"|\bfiscal(?:\s+year)?\s*(?:2024\s*[-–—/]\s*(?:20)?25|2025)\b"
    r"|\b2024\s*[-–—]\s*(?:20)?25\b"
    r"|\b(?:year\s+ended\s+)?(?:march\s+31,?\s+2025|31(?:st)?\s+march,?\s+2025)\b"
    r")",
    re.IGNORECASE,
)

_FY27_RE = re.compile(
    r"(?:"
    r"\bfy\s*[-/]?\s*(?:2026\s*[-–—/]\s*(?:20)?27|2027|27)\b"
    r"|\b2026\s*[-–—]\s*(?:20)?27\b"
    r")",
    re.IGNORECASE,
)


def normalise(text: str) -> str:
    """Normalise report text or query strings into canonical tokens for matching and BM25."""
    if not text:
        return ""

    s = text.replace("\u00a0", " ").replace("\u2019", "'").replace("\u2018", "'")

    # Normalise rupee symbols and legacy glyphs (`1,78,650 in Infosys; H84,329 / (H crores) in TCS)
    s = s.replace("₹", " inr ")
    s = re.sub(r"`\s*(?=\d)", " inr ", s)
    s = re.sub(r"\bH(?=\d[\d,]*)", " inr ", s)
    s = re.sub(r"\(\s*[`H]\s*(crores?|lakhs?|cr\.?)\s*\)", r"(in inr \1)", s, flags=re.IGNORECASE)
    s = re.sub(r"\(\s*in\s+`\s*([^)]*)\)", r"(in inr \1)", s, flags=re.IGNORECASE)
    s = re.sub(r"\bin\s+`\s+terms\b", "in inr terms", s, flags=re.IGNORECASE)
    s = re.sub(r"\b(?:rs\.?|inr)\s*(?=\d|\b)", " inr ", s, flags=re.IGNORECASE)

    # Normalise fiscal years before stripping punctuation
    s = _FY26_RE.sub(" fy2025_26 ", s)
    s = _FY25_RE.sub(" fy2024_25 ", s)
    s = _FY27_RE.sub(" fy2026_27 ", s)

    # Normalise Indian and Western comma-grouped numbers (e.g. 1,78,650 -> 178650)
    s = _GROUPED_NUM_RE.sub(lambda m: m.group(0).replace(",", ""), s)

    # Normalise Indian scale words
    s = re.sub(r"\b(?:crores?|crs?)(?:\.|\b)", " crore ", s, flags=re.IGNORECASE)
    s = re.sub(r"\b(?:lakhs?|lacs?)(?:\.|\b)", " lakh ", s, flags=re.IGNORECASE)

    # Lowercase and collapse whitespace
    s = s.lower()
    s = re.sub(r"\(\s+", "(", s)
    s = re.sub(r"\s+\)", ")", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def parse_number(s: str) -> Optional[float]:
    """Extract a numeric float from a printed value string (supports Indian/Western commas)."""
    if not s or not isinstance(s, str):
        return None

    cleaned = s.strip().replace("\u00a0", " ")
    # Remove common currency/unit prefixes/suffixes without altering digits
    cleaned = re.sub(r"[₹`$,%]", "", cleaned)
    cleaned = re.sub(r"\b(?:inr|rs\.?|usd|crores?|cr\.?|lakhs?|lacs?)\b", "", cleaned, flags=re.IGNORECASE)
    cleaned = cleaned.strip()

    # Handle accounting parentheses e.g. (1,234.5) -> -1234.5
    negative = False
    if cleaned.startswith("(") and cleaned.endswith(")"):
        negative = True
        cleaned = cleaned[1:-1].strip()

    m = re.search(r"-?\d[\d,]*(?:\.\d+)?", cleaned)
    if not m:
        return None
    num_str = m.group(0).replace(",", "")
    try:
        val = float(num_str)
        return -val if negative and val > 0 else val
    except ValueError:
        return None
