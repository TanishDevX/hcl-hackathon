"""
rag/answer.py — owned by B.
Stub created by C during bootstrap. B will replace body with real LLM/extractive logic.

Contract (§4.5):
  answer(question, company_filter, use_llm) -> dict with keys:
    not_found: bool
    answer_text: str           # "" when not_found
    citations: list[dict]      # [] when not_found
      each citation: {chunk_id, company, pdf_file, printed_page, pdf_page, quote}
    mode: str                  # "llm" | "extractive" | "stub" | "not_found"
    gate_reason: str           # human-readable reason for refusal, "" otherwise
    latency_s: float
"""

from __future__ import annotations
import time
import json
from pathlib import Path
from typing import Optional

_SAMPLE_PATH = Path(__file__).parent.parent / "data" / "chunks.sample.jsonl"


def _load_sample_chunk() -> dict:
    try:
        with open(_SAMPLE_PATH) as f:
            return json.loads(f.readline())
    except Exception:
        return {
            "chunk_id": "sample-0",
            "company": "HCLTech",
            "pdf_file": "HCLTech_26.pdf",
            "printed_page": "1",
            "pdf_page": 1,
            "text": "Sample chunk text.",
        }


def answer(
    question: str,
    company_filter: Optional[str] = None,
    use_llm: bool = True,
) -> dict:
    """
    Stub implementation.
    - Returns not_found if question contains 'predict'.
    - Otherwise returns a fixed answered dict with one citation from chunks.sample.jsonl.
    B: replace body only; keep signature and all dict keys.
    """
    t0 = time.time()

    # Refusal path
    if "predict" in question.lower():
        return {
            "not_found": True,
            "answer_text": "",
            "citations": [],
            "mode": "not_found",
            "gate_reason": "Question asks for prediction/forecast; not in reports.",
            "latency_s": round(time.time() - t0, 3),
        }

    # Answered path (stub)
    chunk = _load_sample_chunk()
    citation = {
        "chunk_id": chunk.get("chunk_id", "sample-0"),
        "company":  chunk.get("company", "HCLTech"),
        "pdf_file": chunk.get("pdf_file", "HCLTech_26.pdf"),
        "printed_page": chunk.get("printed_page", "1"),
        "pdf_page": chunk.get("pdf_page", 1),
        "quote": chunk.get("text", "")[:200],
    }
    return {
        "not_found": False,
        "answer_text": (
            "[STUB] This is a placeholder answer. "
            "B will replace this with real retrieval-augmented generation."
        ),
        "citations": [citation],
        "mode": "stub",
        "gate_reason": "",
        "latency_s": round(time.time() - t0, 3),
    }
