# Report Comparator — 300-word description

## 1. Approach
One command indexes the FY2025-26 annual reports of TCS, HCLTech and Infosys. Hybrid search feeds two paths, chart-figure extraction and question answering, both checked by one verifier before display. A model scope check turns away off-topic questions before searching; the chart compares five metrics. On 20 answerable questions, hybrid search retrieved a gold page for 16 (BM25 13, vector 14).

## 2. Tools, models and libraries
PyMuPDF, Qwen3-Embedding-0.6B (sentence-transformers), ChromaDB, rank-bm25, gpt-oss-120b and gpt-oss-20b on Groq, pydantic, rapidfuzz, pandas, Plotly, Streamlit, python-dotenv, pytest.

## 3. Constraints
One-day hackathon, an 8 GB Apple M1 laptop, and hosted-LLM rate limits, so only the best-matching page excerpts are sent to the model.

## 4. Assumptions
Reports are machine-readable and cover the year ended 31 March 2026. Revenue is consolidated, in rupees. Headcount and attrition definitions differ between companies, so the app prints each definition. PDF page numbers are cited.

## 5. Top five design decisions
1. One chunk per page, so every citation maps to one page.
2. BM25 and vector rankings fused (RRF), filtered by company.
3. Citations built from page metadata; the model only picks a source and quotes it.
4. Quotes and numbers must match the cited page, otherwise refusal or "not disclosed".
5. LLM failure is reported as unavailable, never as "not found".

## 6. AI-assistant support
Claude Code wrote the pipeline, tests and documentation. Verification used unit tests with a fake LLM, a gold question set, and runs on the real reports.

## 7. Prior work
Standard techniques (retrieval-augmented generation, BM25, reciprocal rank fusion) and an earlier same-day prototype by the team, whose gold questions are reused.

## 8. Failed attempts
Sorted PDF text mixed multi-column layouts. Early FAISS/LangGraph prototype was replaced with this simpler flow. Embedding on 8 GB memory was very slow. A score threshold could not separate unanswerable questions. Early runs produced stitched quotes and wrong-column figures, so deterministic checks were added.
