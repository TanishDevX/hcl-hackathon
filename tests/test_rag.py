"""Tests for RAG retrieval, evidence gate G1-G6, LangGraph agent, Qwen3 verifier, and invariants."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ingest.normalise import normalise
from rag import answer, gate, retrieve, warm
from rag.embed import compute_manifest, load_embeddings
from rag.llm import strip_thinking
from rag.store import get_chunk


def _assert_invariants(res: dict) -> None:
    assert "latency_ms" in res and isinstance(res["latency_ms"], float)
    assert res["mode"] in ("llm", "extractive")
    if res["status"] == "not_found":
        assert res["citations"] == []
        assert res["answer"] == "Not found in the reports."
    else:
        assert len(res["citations"]) > 0
        retrieved_ids = {h["chunk_id"] for h in res["retrieved"]}
        for cit in res["citations"]:
            assert cit["chunk_id"] in retrieved_ids
            assert "fiscal_year" in cit
            ch = get_chunk(cit["chunk_id"])
            assert ch is not None
            assert cit["quote"] in ch["text"]
            assert normalise(cit["quote"]) in ch["text_norm"]


def test_refusal_g2_prediction():
    res = answer("Predict TCS's share price for 2027", use_llm=False)
    _assert_invariants(res)
    assert res["status"] == "not_found"
    assert res["gate"]["rule"] == "G2"
    assert res["answer"] == "Not found in the reports."


def test_refusal_g1_out_of_scope_company():
    res = answer("What was Wipro's revenue in FY2025-26?", use_llm=False)
    _assert_invariants(res)
    assert res["status"] == "not_found"
    assert res["gate"]["rule"] == "G1"
    assert res["answer"] == "Not found in the reports."


def test_refusal_g3_missing_year():
    res = answer("What was TCS's revenue in 2018?", use_llm=False)
    _assert_invariants(res)
    assert res["status"] == "not_found"
    assert res["gate"]["rule"] == "G3"


def test_g2_does_not_block_outlook_or_guidance():
    hits = retrieve("What is Infosys's revenue guidance or outlook for FY2025-26?")
    g = gate("What is Infosys's revenue guidance or outlook for FY2025-26?", hits)
    assert g["rule"] != "G2"


def test_tcs_revenue_extractive_answer():
    res = answer("What was TCS's consolidated revenue from operations in FY2025-26?", use_llm=False)
    _assert_invariants(res)
    assert res["status"] == "answered"
    assert res["mode"] == "extractive"
    assert any(c["company"] == "TCS" for c in res["citations"])
    assert "TCS (" in res["answer"]


def test_multi_company_g5_partial_refusal():
    res = answer("Compare TCS and Wipro revenue from operations in FY2025-26", use_llm=False)
    _assert_invariants(res)
    assert res["status"] == "answered"
    assert any(c["company"] == "TCS" for c in res["citations"])
    assert "Not found in the reports for Wipro." in res["answer"]


def test_strip_thinking_and_verify_plain_text_citations(monkeypatch):
    assert strip_thinking("<think>internal reasoning</think>\nFinal answer [1].") == "Final answer [1]."

    def fake_complete_text(system: str, user: str, timeout_s: int = 25):
        return "<think>checking</think>TCS consolidated revenue was 267,021 crore [1]."

    monkeypatch.setattr("rag.graph.llm_configured", lambda: True)
    monkeypatch.setattr("rag.graph.complete_text", fake_complete_text)

    res = answer("What was TCS's consolidated revenue from operations in FY2025-26?", use_llm=True)
    _assert_invariants(res)
    assert res["status"] == "answered"
    assert res["mode"] == "llm"
    assert "<think>" not in res["answer"]
    assert "[1]" in res["answer"]


def test_llm_verifier_rejects_ungrounded_number(monkeypatch):
    def fake_complete_text(system: str, user: str, timeout_s: int = 25):
        return "TCS consolidated revenue was 99999999 crore [1]."

    monkeypatch.setattr("rag.graph.llm_configured", lambda: True)
    monkeypatch.setattr("rag.graph.complete_text", fake_complete_text)

    res = answer("What was TCS's consolidated revenue from operations in FY2025-26?", use_llm=True)
    _assert_invariants(res)
    assert res["status"] == "answered"
    assert res["mode"] == "extractive"
    assert "llm_rejected" in res["gate"]["signals"]


def test_llm_verifier_rejects_missing_citation_marker(monkeypatch):
    def fake_complete_text(system: str, user: str, timeout_s: int = 25):
        return "TCS consolidated revenue was 267,021 crore."

    monkeypatch.setattr("rag.graph.llm_configured", lambda: True)
    monkeypatch.setattr("rag.graph.complete_text", fake_complete_text)

    res = answer("What was TCS's consolidated revenue from operations in FY2025-26?", use_llm=True)
    _assert_invariants(res)
    assert res["status"] == "answered"
    assert res["mode"] == "extractive"
    assert res["gate"]["signals"]["llm_rejected"] == "missing_source_citation_marker"


def test_manifest_mismatch_raises(tmp_path):
    chunks_p = tmp_path / "chunks.jsonl"
    emb_p = tmp_path / "embeddings.npy"
    man_p = tmp_path / "manifest.json"

    rows = [{"chunk_id": "a-1", "text": "hello"}, {"chunk_id": "a-2", "text": "world"}]
    chunks_p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    np.save(emb_p, np.zeros((2, 1024), dtype=np.float32))
    mf = compute_manifest(rows)
    mf["chunk_ids_sha1"] = "deadbeef"
    man_p.write_text(json.dumps(mf), encoding="utf-8")

    with pytest.raises(ValueError, match="Manifest mismatch"):
        load_embeddings(chunks_p, emb_p, man_p)


def test_warm_probe():
    info = warm()
    assert info["chunks"] == 2919
    assert info["probe_hits"] == 2
