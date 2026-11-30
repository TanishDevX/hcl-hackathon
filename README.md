# HCL Hackathon — IT Annual Report Analyser
**NIT Kurukshetra Hackathon | 30 Nov 2026 | Team: TanishDevX**

Compare the **FY 2025–26 Integrated Annual Reports** of **TCS**, **Infosys**, and **HCLTech**.
- **R1:** Traceable comparison chart (Consolidated Ind AS, ₹ Crore) with exact PDF page citations on every bar.
- **R2:** Grounded Q&A — answers only from the reports with citations, or `"Not found in the reports."` for unanswerable questions.

---

## Source Register

| Company | Report Title | FY | Source URL | Downloaded |
|---|---|---|---|---|
| **TCS** | Integrated Annual Report 2025-26 | FY 2025-26 | https://www.ar.tcs.com/files/TCS_Annual_Report_2025-26.pdf | 2026-11-30 |
| **Infosys** | Integrated Annual Report 2025-26 | FY 2025-26 | https://www.infosys.com/investors/reports-filings/annual-report/annual/documents/infosys-ar-26.pdf | 2026-11-30 |
| **HCLTech** | Integrated Annual Report 2025-26 | FY 2025-26 | https://www.hcltech.com/sites/default/files/document/open/annual-report/2026-09/annual-report-2025-26.pdf | 2026-11-30 |

---

## Run Steps

```bash
# 1. Create venv (Python 3.11 required)
uv venv --python 3.11 .venv && source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Place PDFs in reports/
#    TCS_26.pdf, INFOSYS_26.pdf, HCLTech_26.pdf

# 4. Build page-locked chunks
python -m ingest.build_chunks
# → data/chunks.jsonl  (2,919 chunks, deterministic SHA1)
# → data/ingestion_report.md  (spot-checks per file)

# 5. Verify facts
python -m ingest.check_facts
# → data/facts_check.md

# 6. Run tests
pytest -q

# 7. Launch app (once B's rag/ and C's app/ are complete)
# streamlit run app/app.py
```

---

## Tech Stack

| Layer | Choice | Why |
|---|---|---|
| PDF Parsing | PyMuPDF (`pymupdf`) + `sort=False` | Preserves 2–3 column reading order; avoids interleaving |
| Normalisation | Custom `ingest/normalise.py` | Handles `₹`, `` ` ``, `H` glyphs; Indian/Western grouping; FY forms |
| Retrieval | `rank_bm25` + Qwen3-Embedding-0.6B + Weaviate/numpy fallback | Hybrid BM25 + vector via RRF |
| LLM | gpt-oss-120b (OpenAI-compatible) + extractive fallback | Quote-first JSON; Gate 1–6 refusal |
| Charts | Plotly | Interactive bars with page-citation labels |
| UI | Streamlit | Fast demo, `@st.cache_resource` |

---

## Work Split

| Person | Role | Files |
|---|---|---|
| **A** | Ingestion, TCS & Infosys facts, Evaluation | `ingest/`, `facts/tcs.json`, `facts/infosys.json`, `eval/`, `tests/test_ingest.py` |
| **B** | Embeddings, Weaviate, Retrieval, Gate, Answer | `rag/`, `data/embeddings.npy`, `data/manifest.json`, `tests/test_rag.py` |
| **C** | Repo bootstrap, Streamlit UI, HCLTech facts, Docs | `app/`, `facts/hcltech.json`, `README.md`, `REPORT.md` |

---

## Evaluation

*(To be completed in Iteration 2 — `eval/results/summary.md` committed after eval run.)*

---

## Failed Attempts

See `logs/A.md`, `logs/B.md`, `logs/C.md`.

---

## Contributions

*(3 sentences per member — to be completed by C at 18:10.)*
