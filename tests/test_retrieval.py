"""Tests: retrieval (fake LLM, no key or model needed)."""

from report_comparator.retrieval import ingest
from report_comparator.retrieval.search import excerpt, rrf, tokens


def test_rupee_glyphs():
    assert ingest.clean("(H crores) H1 FY26 H84,329", "TCS") == "(₹ crores) H1 FY26 ₹84,329"
    assert ingest.clean("` 1,78,650", "Infosys") == "₹ 1,78,650"


def test_search_helpers():
    assert tokens("What was the 2,67,021?") == ["267021"]
    scores = rrf([["a", "b"], ["b", "c"]])
    assert max(scores, key=scores.get) == "b"
    page = "\n".join(["filler line"] * 200 + ["Attrition rate 13.7%"] + ["filler line"] * 200)
    part = excerpt(page, "attrition rate", 300)
    assert "13.7%" in part and part in page and len(part) <= 300
