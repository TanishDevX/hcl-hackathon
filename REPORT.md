# REPORT — IT Annual Report Analyser

**Team:** TanishDevX | **Event:** NIT Kurukshetra Hackathon | **Date:** 30 Nov 2026

---

## 1. Summary of Approach

Ingested FY 2025-26 Integrated Annual Reports of TCS, Infosys and HCLTech as page-locked chunks
using PyMuPDF (`sort=False`). R1 compares Consolidated Ind AS KPIs from hand-verified facts files
with exact PDF page citations. R2 uses Hybrid BM25 + Qwen3-Embedding-0.6B retrieval with
a 6-rule evidence gate and a Quote-First LLM verifier (extractive fallback if LLM unavailable).

## 2. Tools, Models, and Key Libraries

PyMuPDF (`pymupdf==2.2`), `rank_bm25==0.2.2`, `Qwen/Qwen3-Embedding-0.6B` via
`sentence-transformers`, Weaviate v4 Python client (hybrid BM25 + vector; fallback: numpy cosine),
`gpt-oss-120b` via OpenAI-compatible endpoint, Streamlit, Plotly.

## 3. Constraints

6.5 hours end-to-end. No Docker on team laptops; Weaviate Embedded tested for macOS (unverified
at start). System Python 3.9 incompatible with current `transformers` — resolved via `uv venv
--python 3.11`. LLM relies on external API; extractive mode is always-on fallback.

## 4. Assumptions

PDFs are machine-readable (selectable text; no OCR). All three reports cover identical fiscal year
(FY 2025-26, year ended 31 March 2026) under Consolidated Ind AS in ₹ Crore. Attrition definitions
differ (noted per company in chart footnotes). Out-of-scope: share-price prediction, investment advice.

## 5. Top 5 Design Decisions

1. **Page-locked chunks (never crossing PDF page boundary):** guarantees 100% deterministic `pdf_page` citations.
2. **`sort=False` over `sort=True` in PyMuPDF:** `sort=True` interleaved 2-column text; `sort=False` preserves block/column order.
3. **Verified facts track:** R1 values come only from `verified=true` facts with `check_facts` assertions — never from raw LLM output.
4. **Quote-First LLM + programmatic verifier:** LLM must return verbatim quotes before the answer; Python checks quote ⊂ chunk text before display.
5. **Rule-based gate calibrated by eval:** Gates G1–G6 use BM25/cosine signals + explicit regexes; thresholds frozen in `config.py` after I2 eval.

## 6. AI-Assistant Support Used and Verification

Antigravity agent (Gemini 4 Hydrogen) used to generate `ingest/normalise.py`, `ingest/build_chunks.py`,
`ingest/check_facts.py`, and `tests/test_ingest.py`. All generated code verified by: `pytest -q`
(6 assertions), two consecutive deterministic `build_chunks` runs (identical SHA1), per-company
BM25 retrieval quality probe on 11 queries, and manual PDF spot-checks in `data/ingestion_report.md`.
Gold labels in `eval/gold.jsonl` are human-verified (PDF opened for every `gold_pages` entry).

## 7. Prior Work Referred To

BM25Okapi implementation: `rank_bm25` library. Qwen3-Embedding-0.6B model card (prompt_name="query"
for queries; no prompt for documents). Reciprocal Rank Fusion: Cormack et al. (2009).
Weaviate hybrid search documentation (v4 Python client).

## 8. Failed Attempts

1. `pymupdf sort=True` → 6,054 fragments, 1,329 `low_trust` (interleaved 2-column text). Fixed with `sort=False`.
2. `normalise.py` `\b` word boundary after `.` left trailing period (`"inr 255324 crore ."`). Fixed with `(?:\.|\b)`.
3. REPORT.md 16:00 checkpoint missed (code work started at 16:12). Committed skeleton anyway; noted here per plan.
