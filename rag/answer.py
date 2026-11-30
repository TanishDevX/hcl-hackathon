"""Public RAG entrypoint `answer()` and warm-up helper `warm()` (PLAN.md §4.5 + fix_B.md contract)."""

from __future__ import annotations

import logging
import time
from typing import Optional

from ingest.normalise import normalise
from rag.embed import get_model
from rag.graph import get_graph
from rag.retrieve import retrieve
from rag.store import get_chunk, get_store

logger = logging.getLogger(__name__)


def _check_invariants(result: dict, raise_on_error: bool = True) -> None:
    status = result["status"]
    citations = result["citations"]
    retrieved_ids = {h["chunk_id"] for h in result.get("retrieved", [])}

    try:
        if status == "not_found":
            assert result["not_found"] is True
            assert citations == [], "not_found status requires empty citations"
            assert result["answer"] == "Not found in the reports.", "not_found must return exact refusal string"
            assert result["answer_text"] == "", "not_found must have empty answer_text"
        else:
            assert result["not_found"] is False
            assert len(citations) > 0, "answered status requires at least one citation"

        for cit in citations:
            cid = cit["chunk_id"]
            assert cid in retrieved_ids, f"Citation chunk_id {cid} not in retrieved hits"
            ch = get_chunk(cid)
            assert ch is not None, f"Citation chunk_id {cid} not found in store"
            assert cit["quote"] in ch["text"], f"Quote not verbatim in chunk {cid}"
            assert normalise(cit["quote"]) in ch["text_norm"], f"Quote not in normalised chunk {cid}"
    except AssertionError as exc:
        if raise_on_error:
            raise
        logger.error("Answer invariant failed: %s", exc)


def answer(
    question: str,
    company: Optional[str] = None,
    use_llm: bool = True,
    *,
    company_filter: Optional[str] = None,
    raise_on_invariant: bool = True,
) -> dict:
    """Answer a question strictly from FY2025-26 annual reports with citations or exact refusal.

    Compatible with both C's UI/test_contracts (`company_filter`, `not_found`, `answer_text`,
    `gate_reason`, `latency_s`) and fix_B (`company`, `status`, `answer`, `gate`, `retrieved`, `latency_ms`).
    """
    t0 = time.perf_counter()
    effective_company = company_filter if company_filter is not None else company

    graph = get_graph()
    final_state = graph.invoke(
        {
            "question": question,
            "company": effective_company,
            "use_llm": use_llm,
        }
    )
    elapsed_s = time.perf_counter() - t0
    latency_ms = round(elapsed_s * 1000.0, 2)
    latency_s = round(elapsed_s, 3)

    g = final_state["gate"]
    is_not_found = final_state["status"] == "not_found"
    draft_text = final_state["draft"]

    result = {
        # fix_B / IDE_B keys
        "status": final_state["status"],
        "answer": draft_text,
        "citations": final_state["citations"],
        "mode": final_state["mode"],
        "gate": {
            "passed": g["passed"],
            "rule": g["rule"],
            "reason": g["reason"],
            "signals": g["signals"],
        },
        "retrieved": final_state.get("hits", []),
        "latency_ms": latency_ms,
        # PLAN.md §4.5 / app.py / test_contracts keys
        "not_found": is_not_found,
        "answer_text": "" if is_not_found else draft_text,
        "gate_reason": g["reason"] if is_not_found else "",
        "latency_s": latency_s,
    }
    _check_invariants(result, raise_on_error=raise_on_invariant)
    return result


def warm() -> dict:
    """Warm up store, embedding model (if vectors exist), LangGraph agent, and run one probe query."""
    store = get_store()
    if store.has_vectors:
        get_model()
    get_graph()
    hits = retrieve("TCS revenue FY2025-26", company="TCS", k=2)
    return {
        "chunks": len(store.chunks),
        "has_vectors": store.has_vectors,
        "probe_hits": len(hits),
    }
