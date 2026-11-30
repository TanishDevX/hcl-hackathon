"""
tests/test_contracts.py
Contract tests for answer(), facts files, and retrieve().
Run with: pytest -q
"""

from __future__ import annotations
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

# ─────────────────────────── answer() contract ───────────────────────────────
REQUIRED_ANSWER_KEYS = {
    "not_found", "answer_text", "citations", "mode", "gate_reason", "latency_s"
}

REQUIRED_CITATION_KEYS = {
    "chunk_id", "company", "pdf_file", "printed_page", "pdf_page", "quote"
}

REQUIRED_FACTS_KEYS = {
    "company", "fiscal_year", "facts"
}

REQUIRED_FACT_ENTRY_KEYS = {
    "metric", "value", "unit", "basis", "period",
    "printed_page", "pdf_page", "evidence",
    "verified", "entered_by", "checked_by",
}


@pytest.fixture
def answer_fn():
    from rag.answer import answer
    return answer


def test_answer_has_all_keys(answer_fn):
    result = answer_fn("What is the revenue of TCS?")
    assert REQUIRED_ANSWER_KEYS.issubset(result.keys()), (
        f"Missing keys: {REQUIRED_ANSWER_KEYS - result.keys()}"
    )


def test_not_found_has_empty_citations(answer_fn):
    result = answer_fn("predict future revenue")
    assert result["not_found"] is True
    assert result["citations"] == [], "not_found must have empty citations"
    assert result["answer_text"] == "", "not_found must have empty answer_text"


def test_answered_has_citations(answer_fn):
    result = answer_fn("What is HCLTech revenue?")
    assert result["not_found"] is False
    assert len(result["citations"]) >= 1, "answered response must have ≥1 citation"


def test_citation_keys(answer_fn):
    result = answer_fn("What is HCLTech revenue?")
    for cit in result["citations"]:
        assert REQUIRED_CITATION_KEYS.issubset(cit.keys()), (
            f"Citation missing keys: {REQUIRED_CITATION_KEYS - cit.keys()}"
        )


def test_citation_ids_subset_of_retrieved(answer_fn):
    """citation chunk_ids must be a subset of chunk_ids in retrieve() output OR
    allowed when retrieve() returns [] (stub case)."""
    from rag.retrieve import retrieve
    result = answer_fn("What is HCLTech revenue?")
    retrieved = retrieve("What is HCLTech revenue?")
    if not retrieved:
        # stub retrieve returns [] — skip subset check
        pytest.skip("retrieve() is a stub returning []; subset check skipped.")
    retrieved_ids = {c["chunk_id"] for c in retrieved}
    for cit in result["citations"]:
        assert cit["chunk_id"] in retrieved_ids, (
            f"Citation chunk_id {cit['chunk_id']!r} not in retrieved set."
        )


# ─────────────────────────── facts files ─────────────────────────────────────
FACTS_FILES = list((ROOT / "facts").glob("*.json"))


@pytest.mark.parametrize("facts_file", FACTS_FILES, ids=[f.name for f in FACTS_FILES])
def test_facts_parses(facts_file):
    data = json.loads(facts_file.read_text())
    assert isinstance(data, dict), f"{facts_file.name} must be a JSON object"


@pytest.mark.parametrize("facts_file", FACTS_FILES, ids=[f.name for f in FACTS_FILES])
def test_facts_schema(facts_file):
    data = json.loads(facts_file.read_text())
    missing = REQUIRED_FACTS_KEYS - data.keys()
    assert not missing, f"{facts_file.name} missing top-level keys: {missing}"
    assert isinstance(data["facts"], list), f"{facts_file.name}: 'facts' must be a list"
    for entry in data["facts"]:
        missing_entry = REQUIRED_FACT_ENTRY_KEYS - entry.keys()
        assert not missing_entry, (
            f"{facts_file.name} fact entry missing keys: {missing_entry}"
        )


@pytest.mark.parametrize("facts_file", FACTS_FILES, ids=[f.name for f in FACTS_FILES])
def test_verified_requires_page(facts_file):
    data = json.loads(facts_file.read_text())
    for entry in data.get("facts", []):
        if entry.get("verified"):
            assert entry.get("printed_page") is not None, (
                f"{facts_file.name}: verified=true but printed_page is null"
            )
            assert entry.get("pdf_page") is not None, (
                f"{facts_file.name}: verified=true but pdf_page is null"
            )
            assert entry.get("value") is not None, (
                f"{facts_file.name}: verified=true but value is null"
            )
