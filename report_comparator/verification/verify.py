"""One checker for both paths: chart metrics and typed questions.

Gates, in order (any failure ends in a refusal):
  1. best retrieval score >= threshold
  2. the LLM says it found the answer
  3. each citation's quote is on the cited page (failing citations are dropped)
  4. at least one citation survives, and every number stated is inside a surviving quote
"""
from __future__ import annotations

import re
import unicodedata

from rapidfuzz import fuzz

from report_comparator import config

NOT_FOUND = "Not found in the reports."

_NUMBER = re.compile(r"\d+(?:,\d+)*(?:\.\d+)?")
# Dates, fiscal-year labels and list markers are not factual figures.
_DATES = re.compile(
    r"\bFY\s?'?\d{2,4}(?:\s?[-–/]\s?\d{2,4})?"
    r"|\b(?:19|20)\d{2}\s?[-–/]\s?\d{2,4}\b"
    r"|\b(?:\d{1,2}(?:st|nd|rd|th)?\s+)?(?:January|February|March|April|May|June|July|August|September|"
    r"October|November|December)(?:\s+\d{1,2}(?:st|nd|rd|th)?\b(?![.,]\d))?,?(?:\s+(?:19|20)\d{2})?"
    r"|\b(?:19|20)\d{2}\b(?![,.]\d)"
    r"|\bQ[1-4]\b|^\s*\d{1,2}[.)]\s",
    re.I | re.M,
)


def _plain(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    return text.translate(str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-"}))


def canon(text: str) -> str:
    """Make quote and page comparable: unicode forms, quotes, dashes, case and whitespace."""
    return re.sub(r"\s+", " ", _plain(text)).strip().lower()


def numbers(text: str) -> set[float]:
    """Every number in the text, ignoring digit grouping (Indian or Western)."""
    return {float(n.replace(",", "")) for n in _NUMBER.findall(text)}


def stated_numbers(text: str) -> set[float]:
    return numbers(_DATES.sub(" ", text))


def quote_on_page(quote: str, page_text: str) -> bool:
    q, page = canon(quote), canon(page_text)
    if len(q) < config.MIN_QUOTE_CHARS:
        return False
    # A quote may not start or end in the middle of a number.
    left = r"(?<![\d,.])" if q[0].isdigit() else ""
    right = r"(?![,.]?\d)" if q[-1].isdigit() else ""
    if re.search(left + re.escape(q) + right, page):
        return True
    # Spacing and punctuation may differ slightly; digits and words may not.
    if len(q) > len(page):
        return False
    match = fuzz.partial_ratio_alignment(q, page)
    if match is None or match.score < config.FUZZY_MIN:
        return False
    start, end = match.dest_start, match.dest_end
    while start > 0 and (page[start - 1].isalnum() or page[start - 1] in ",."):
        start -= 1
    while end < len(page) and (page[end].isalnum() or page[end] in ",."):
        end += 1
    window = page[start:end]
    return numbers(q) <= numbers(window) and set(re.findall(r"[a-z]+", q)) <= set(re.findall(r"[a-z]+", window))


# One table cell: a figure, a dash or NA.
_CELL = r"[(₹\-]?(?:\d[\d,.]*|NA|-)[%)*]*"


def row_span(quote: str, page_text: str) -> str:
    """The page's own text for a quote that skipped other columns of a table row.

    Only table cells may lie between two words of the quote, never other words, so a label cannot be joined
    to a figure from another labelled row.
    """
    words = _plain(quote).split()
    if len(words) < 2 or not re.search(r"[A-Za-z]{3}", quote):
        return ""
    pattern = re.escape(words[0]) + "".join(rf"\s+(?:{_CELL}\s+)*?{re.escape(w)}" for w in words[1:])
    if words[0][0].isdigit():
        pattern = r"(?<![\d,.])" + pattern
    if words[-1][-1].isdigit():
        pattern += r"(?![,.]?\d)"
    match = re.search(pattern, _plain(page_text), re.I)
    if not match or not config.MIN_QUOTE_CHARS <= len(match.group(0)) <= config.MAX_QUOTE_CHARS:
        return ""
    return match.group(0)


def locate(quote: str, page_text: str) -> str:
    """The verified quote as it can be shown, or an empty string if the page does not support it."""
    return quote if quote_on_page(quote, page_text) else row_span(quote, page_text)


def retrieval_gate(hits: list) -> tuple[bool, float]:
    best = max((h.cos for h in hits), default=0.0)
    return best >= config.MIN_SCORE, best


def check_citations(citations: list[dict], hits: list) -> list[dict]:
    """citations: [{"source": 1-based index into hits, "quote": str}] -> verified ones with page metadata."""
    kept, seen = [], set()
    for c in citations:
        source, quote = c.get("source"), c.get("quote", "")
        if not isinstance(source, int) or not 1 <= source <= len(hits):
            continue
        hit = hits[source - 1]
        quote = locate(quote, hit.text)
        if not quote or (hit.id, quote) in seen:
            continue
        seen.add((hit.id, quote))
        kept.append({"company": hit.company, "report": hit.report, "file": hit.file,
                     "page": hit.page, "quote": quote})
    return kept


def unsupported_numbers(statement: str, citations: list[dict], question: str = "") -> set[float]:
    """Numbers in the statement that appear in no verified quote (and were not in the question)."""
    supported = numbers(question)
    for c in citations:
        supported |= numbers(c["quote"])
    return stated_numbers(statement) - supported
