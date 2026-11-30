# Annual Report Comparison — FY2025-26

## Project

Compare TCS, HCLTech, and Infosys FY2025-26 annual reports across key metrics.  
Stack: PyMuPDF · Qwen3-Embedding-0.6B · Weaviate hybrid search · gpt-oss-120b · Streamlit + Plotly

---

## Run Steps

```bash
# 1. Clone
git clone <REPO_URL> && cd <repo>

# 2. Create venv
uv venv --python 3.11 .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

# 3. Install
pip install -r requirements.txt

# 4. Configure secrets
cp .env.example .env
# Edit .env — set LLM_BASE_URL, LLM_API_KEY, etc.

# 5. Ingest PDFs (A's module)
python -m ingest.ingest

# 6. Run app
streamlit run app/app.py

# 7. Run tests
pytest -q
```

---

## Source Register

| Document | Fiscal Year | URL | Download Date |
|----------|-------------|-----|---------------|
| TCS Annual Report 2025-26 | FY2025-26 | _ask human_ | _ask human_ |
| Infosys Annual Report 2025-26 | FY2025-26 | _ask human_ | _ask human_ |
| HCLTech Annual Report 2025-26 | FY2025-26 | _ask human_ | _ask human_ |

---

## Evaluation

Eval results will be in `eval/results/summary.md` after A runs the eval harness.  
Gate values: `GATE_COVERAGE=0.5`, `GATE_COS=0.45` (B calibrates in Iteration 2).

---

## Failed Attempts

See `logs/C.md`.

---

## Contributions

- **A**: PDF ingestion, chunking, embedding, Weaviate indexing, eval harness, TCS/Infosys facts
- **B**: Hybrid retrieval, LLM/extractive answer pipeline, gate calibration
- **C**: Repo bootstrap, Streamlit UI (R1 cards + R2 Q&A), PDF viewer, HCLTech facts, README/REPORT

---

## AI-Assistant Use

See `logs/C.md`.
