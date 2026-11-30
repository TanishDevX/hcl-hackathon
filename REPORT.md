# REPORT — Annual Report Comparison Hackathon

**NIT Kurukshetra · 30 Nov 2026 · Team: A, B, C**

---

## 1. Problem Statement

Compare key financial and operational metrics across TCS, HCLTech, and Infosys FY2025-26 annual reports, with cited, verifiable answers — no fabricated numbers.

## 2. System Architecture

Three-module pipeline: (A) PDF ingestion → PyMuPDF chunking → Qwen3 embedding → Weaviate hybrid index; (B) Hybrid retrieval (BM25 + dense) → gate filter → LLM/extractive answer; (C) Streamlit UI with Plotly comparison cards, PDF page viewer with highlight, and Q&A panel.

## 3. Data Sources

Three PDFs: TCS_26.pdf, INFOSYS_26.pdf, HCLTech_26.pdf — all FY2025-26 annual reports. No external data used.

## 4. Retrieval Design

Weaviate hybrid search (alpha=0.5) over chunked PDF text, top-k=8. Gate filters by coverage (≥0.5) and cosine similarity (≥0.45). Extractive fallback if LLM unavailable.

## 5. Facts Verification

Each metric value is hand-entered from the PDF, cross-checked by a second team member. `verified=false` until confirmed. `entered_by` and `checked_by` fields track provenance.

## 6. Evaluation

Eval harness (A) runs QA pairs against the index. Precision/recall on citations and answer coverage reported in `eval/results/summary.md`.

## 7. Limitations

Gate thresholds are placeholder values calibrated by B in Iteration 2. Only consolidated statements used. No share price, news, or external data.

## 8. Contributions

A: ingestion, eval. B: retrieval, LLM pipeline, gate calibration. C: UI, PDF viewer, facts (HCLTech), repo bootstrap, README/REPORT.
