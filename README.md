# Report Comparator — TCS · HCLTech · Infosys

Turns the three FY2025-26 annual reports into a page-cited comparison chart and a question box.
Figures and answers are shown only after their quote has been found on the cited page; otherwise the app says
"not disclosed" or "Not found in the reports."

- [flow.md](flow.md): how a page becomes a chart bar or a cited answer
- [decision.md](decision.md): why it is built this way
- [architecture.md](architecture.md): components, data and services

## Run

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt
cp .env.example .env            # paste your key from https://console.groq.com/keys
.venv/bin/python run.py         # reads, indexes, extracts figures, opens the app
```

The first run downloads Qwen3-Embedding-0.6B (about 1.2 GB) and embeds every page; later runs reuse
`data/chroma/`. Without a key the app still starts and the chart shows the figures saved in
`data/metrics_raw.json`; questions report that the model is unavailable.

| Command | What it does |
|---|---|
| `.venv/bin/python run.py --rebuild` | re-read the PDFs, re-embed and re-extract |
| `.venv/bin/python -m report_comparator.pipeline.answer "question"` | ask from the terminal |
| `.venv/bin/python -m report_comparator.pipeline.extract_metrics [--force]` | refresh `data/metrics.csv` |
| `.venv/bin/python -m report_comparator.evaluation [--llm [ids]]` | write `eval/results/summary.md`; a full `--llm` run uses much of a free-tier daily quota |
| `.venv/bin/python -m pytest -q` | tests (no key or model needed) |

## Source register

Official annual-report PDFs, stored in `reports/`.

| Company | File | Report title | FY | URL | Downloaded |
|---|---|---|---|---|---|
| TCS | TCS_26.pdf | TCS Integrated Annual Report 2025-26 | FY2025-26 | https://www.ar.tcs.com/files/TCS_Annual_Report_2025-26.pdf | 2026-11-30 |
| HCLTech | HCLTech_26.pdf | HCLTech Integrated Annual Report 2025-26 | FY2025-26 | https://www.hcltech.com/sites/default/files/document/open/annual-report/2026-09/annual-report-2025-26.pdf | 2026-11-30 |
| Infosys | INFOSYS_26.pdf | Infosys Integrated Annual Report 2025-26 | FY2025-26 | https://www.infosys.com/investors/reports-filings/annual-report/annual/documents/infosys-ar-26.pdf | 2026-11-30 |

## Project structure

```
flow.md, decision.md        how it works, and why
architecture.md             components, data and services
app.py                      Streamlit app: Chart tab and Ask tab
run.py                      one command: index, extract, open the app
report_comparator/
  config.py                 all settings
  llm.py                    gpt-oss on Groq; the only part that needs a key
  retrieval/
    ingest.py               PDF text, one chunk per page; repairs the rupee glyph
    index.py                Qwen3 embeddings into ChromaDB
    search.py               BM25 + vector search fused with RRF
  verification/
    verify.py               quote and number gates shared by both paths
    normalise.py            unit, year and column checks; metrics.csv
  pipeline/
    answer.py               question path: scope check, search, answer, one retry
    extract_metrics.py      chart path: revenue, net profit, earnings per share, headcount, attrition
  evaluation.py             retrieval and answer metrics
tests/                      unit tests with a fake LLM
eval/                       gold questions and results
data/                       verified chart figures
reports/                    the three annual-report PDFs
```

## Limits

- Groq's free tier allows 8,000 tokens a minute per model: leave about a minute between questions. When the
  main model is limited, `gpt-oss-20b` answers; its quotes pass the same checks.
- Citations use the PDF page number (what a PDF viewer shows), not the number printed on the page.
- Only the best-matching excerpt of each retrieved page is sent to the model, to stay within rate limits.
- The quote check proves a figure is printed on the cited page. It cannot prove the model chose the right row
  or year column, so check chart figures against the highlighted page.
- Tables spread over layout columns, and figures shown only in graphics, may not be found.
- Headcount and attrition are defined differently by each company; the chart prints each definition.

## Evaluation

`eval/gold.jsonl` holds 30 questions with gold pages (drafted with an AI assistant). Latest numbers are in
[eval/results/summary.md](eval/results/summary.md).

| Retrieval over 20 answerable questions | gold page retrieved | MRR |
|---|---|---|
| BM25 only | 13/20 | 0.562 |
| Vector only | 14/20 | 0.368 |
| Hybrid (used) | 16/20 | 0.633 |

The retrieval-score gate (0.35) blocks none of the 30 questions: unanswerable ones score up to 0.709 and
answerable ones as low as 0.596, so no threshold separates them. Refusals therefore rest on the model and the
quote checks. Full LLM answer evaluation has not been run.

## Failed attempts

- `get_text(sort=True)` interleaved multi-column pages; native block order is used instead.
- An earlier prototype (LangChain chunking, FAISS, LangGraph, hand-entered facts files) was replaced by this
  simpler automated flow.
- Embedding whole pages with Qwen3 was far slower than expected on an 8 GB M1 (memory swapping, longest pages
  worst); indexing was made resumable. Build `data/chroma/` before a demo.
- Importing `app.py` in a check script started a second, clashing index build; the app now only starts when run
  by Streamlit, and a lock allows one build at a time.
- The model first joined a table row label to a value in another column; the verifier rejected these quotes.
  The prompts now require unbroken quotes and a failed chart quote is retried without that page.
- A first headcount prompt mixed permanent and total staff across companies.
- Early chart runs returned a male-column attrition rate, profit before tax as net profit, and a note number as
  earnings per share. Each now has a deterministic check and a test.
- The first live question was wrongly refused because of a stitched table quote.

## AI-assistant use

Claude Code generated the code, tests and documents in this repository. Checks: unit tests with a fake LLM,
retrieval evaluation against the gold set, and runs on the three real reports.

## Team contributions

The work follows the three stages of the [process](flow.md).

**Ravindra Prajapat [123103087]: ingest and retrieval.** Responsible for ingestion, where PyMuPDF reads the three annual reports page by page and keeps one chunk per page, so every citation maps to a single page. Responsible for indexing, where each page is embedded with Qwen3 into ChromaDB and also indexed for BM25 keyword search. Responsible for search, which fuses both rankings (RRF) one company at a time and passes the best pages to the chart and question paths.

**Tanish [123108004]: model extraction and verification.** Responsible for metric extraction, where gpt-oss on Groq reads the retrieved pages and returns each company's figures with a supporting quote. Responsible for question answering, which turns away off-topic questions and otherwise answers from the retrieved pages with quotes. Responsible for the shared verifier, which checks that each quote is on its cited page and each number is in a quote, so anything unproven becomes "not disclosed" or "Not found in the reports."

**Mohit Meena [123108035]: metrics, chart and app.** Responsible for normalisation, which checks units and fiscal year and writes the figures to `metrics.csv`, with money in INR crore. Responsible for the Chart tab, which compares the three companies and shows the source page on each bar and on hover. Responsible for the Ask tab in the Streamlit app, which shows each answer with company, report, page and quote, or the refusal.
