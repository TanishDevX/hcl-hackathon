# Architecture

The parts of the system and how they connect. For the step-by-step process see [flow.md](flow.md); for the
reasons see [decision.md](decision.md).

## System view

```mermaid
flowchart LR
    subgraph A["Ingest and retrieval"]
        PDF["3 annual-report PDFs"] --> ING["ingest.py<br/>one chunk per page"]
        ING --> IDX[("ChromaDB<br/>Qwen3 embeddings")]
        ING --> BM["BM25 index<br/>in memory"]
        IDX --> SEARCH["search.py<br/>hybrid, RRF"]
        BM --> SEARCH
    end

    subgraph B["Model and verification"]
        EXT["extract_metrics.py<br/>fills missing figures"]
        ANS["answer.py<br/>runs per question"]
        VER["verify.py + normalise.py<br/>shared checks"]
        LLM["llm.py"]
    end

    subgraph C["Metrics and app"]
        RAW[("metrics_raw.json<br/>metrics.csv")]
        CHART["Chart tab"]
        ASK["Ask tab"]
    end

    SEARCH -->|metric queries| EXT
    SEARCH -->|top pages| ANS
    ASK -->|question| ANS
    EXT --> VER
    ANS --> VER
    EXT <--> LLM
    ANS <--> LLM
    VER -->|verified figures| RAW
    RAW --> CHART
    RAW -->|company comparisons| ANS
    VER -->|answer or not found| ASK
    LLM <-->|HTTPS| GROQ(["Groq: gpt-oss-120b, gpt-oss-20b"])
```

`answer.py` first asks the model whether a question concerns the reports. Off-topic questions stop there,
before any search.

## Layers

```
app.py    run.py    report_comparator/evaluation.py        entry points
                      |
              pipeline/                                    answer.py, extract_metrics.py
            /     |      \
   retrieval/  verification/  llm.py                       independent of the pipeline
            \     |      /
              config.py                                    settings shared by everything
```

| Component | Responsibility | Uses |
|---|---|---|
| `retrieval/ingest.py` | PDF text to page chunks | PyMuPDF |
| `retrieval/index.py` | Page embeddings, index freshness | sentence-transformers, ChromaDB |
| `retrieval/search.py` | Hybrid ranking and page excerpts | `index.py`, rank-bm25 |
| `verification/verify.py` | Quote, citation and number gates | rapidfuzz |
| `verification/normalise.py` | Unit, year and column checks; CSV | `verify.py`, pandas |
| `llm.py` | Model calls, reply validation, rate-limit fallback | groq, pydantic |
| `pipeline/answer.py` | Question path | search, verification, `llm.py`, saved metrics |
| `pipeline/extract_metrics.py` | Chart path | search, verification, `llm.py` |
| `app.py` | Chart and Ask tabs, page images | Streamlit, Plotly, PyMuPDF |

All module paths are inside `report_comparator/`, except `app.py`.

## Data

| Store | Written by | Read by | In Git |
|---|---|---|---|
| `reports/*.pdf` | downloaded by the team | ingest, app (page images) | yes |
| `data/chunks.jsonl` | ingest | index, search | no (rebuilt) |
| `data/chroma/` | index | search | no (rebuilt) |
| `data/metrics_raw.json` | extraction | app, question path | yes |
| `data/metrics.csv` | normalise | people, download | yes |
| `eval/gold.jsonl` | drafted with an AI assistant | evaluation | yes |

## Records passed between components

| Record | Fields |
|---|---|
| Page chunk | `id`, `company`, `report`, `file`, `page`, `text` |
| Search hit | the chunk fields plus `cos` (similarity) and `rrf` (fused rank score) |
| Citation | `company`, `report`, `file`, `page`, `quote` |
| Answer result | `status` (`answered`, `not_found`, `unavailable`), `answer`, `reason`, `citations`, `searched`, `score`, `retrieved` |
| Metric record | `company`, `metric`, `status` (`verified`, `not_disclosed`, `pending`), `note`; when verified also `value_as_printed`, `raw_value`, `raw_unit`, `period`, `basis`, `definition` and the citation fields |

## Runtime

- One local Streamlit process serves both tabs and listens on `localhost` only.
- Missing chart figures are extracted on a background thread, so questions stay usable.
- A lock lets one thread embed at a time. File locks allow one index build and one extraction run at a time.
- `metrics_raw.json` is replaced in one step, so the app never reads a half-written file.

## External services

| Service | Used for | What is sent |
|---|---|---|
| Groq | scope check, extraction, answers | the question and page excerpts |
| Hugging Face | one-time download of the embedding model | a download request |

Embeddings and search run locally. ChromaDB telemetry and Streamlit usage statistics are switched off. The API
key is read from `.env`, which Git ignores.

## Failure handling

| Failure | Behaviour |
|---|---|
| No key, network error or unusable reply | question shows "could not get an answer"; figure stays `pending` |
| Main model rate limited | the smaller model answers; chart extraction waits instead |
| Quote or number check fails | one retry without the failing pages, then refusal or `not_disclosed` |
| Index build interrupted | the next run resumes it |

## Tests

`tests/` holds unit tests by area (verification, answering, metrics, retrieval helpers, model fallback). They
use a fake model and need no key or embedding model.
