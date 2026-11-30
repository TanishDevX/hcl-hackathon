# Flow

How a report page becomes a bar on the chart or an answer with a citation. The reasons behind each step are in
[decision.md](decision.md).

## Overview

```
reports/*.pdf
  -> retrieval/ingest.py        one chunk per PDF page            data/chunks.jsonl
  -> retrieval/index.py         Qwen3 embeddings                  data/chroma/
  -> retrieval/search.py        BM25 + vector, fused with RRF, one company at a time
       |
       |-- pipeline/extract_metrics.py --> verification/ --> data/metrics_raw.json --> Chart tab
       |
       '-- pipeline/answer.py ----------> verification/ --> cited answer or refusal --> Ask tab
```

All code paths above are inside `report_comparator/`.

## 1. Preparation (first run only)

| Step | What happens |
|---|---|
| Ingest | PyMuPDF reads each page; pages with under 40 characters are skipped. The rupee sign is repaired in the TCS and Infosys text. |
| Index | `Qwen3-Embedding-0.6B` embeds each page locally (first 1,024 tokens) and stores it in ChromaDB. |
| Reuse | A fingerprint of the pages and settings decides whether the index is current. An interrupted build resumes. |

BM25 keyword indexes are built in memory, one per company, when the app first searches.

## 2. Search

1. Take the top 30 pages by vector similarity and the top 30 by BM25, within one company.
2. Fuse the two rankings with Reciprocal Rank Fusion (k = 60).
3. Keep 5 pages for a question naming one company, otherwise 3 per company.

## 3. Question path (Ask tab)

```
question
  |
  v
scope check (model, before any search)
  |-- about this tool ------------------------> fixed description of companies, reports, year
  |-- off topic, prediction, advice ----------> "Not found in the reports." (nothing searched)
  v
comparing companies on a charted metric? -----> answer built from the chart's verified figures
  | no
  v
search (verified chart page placed first if the question names a metric)
  v
best similarity >= 0.35? ----------------no---> refuse
  v
model answers from page excerpts, quoting its sources
  v
model says found? -----------------------no---> refuse
  v
each quote on its cited page?  (failing citations are dropped)
  v
at least one citation, and every number in the answer inside a quote?
  |-- no --> ask once more without the cited pages --> still failing --> refuse
  v
answer + company, report, PDF page, quote
```

Details:

- **Scope check.** The rules are the `SCOPE_SYSTEM` prompt in `pipeline/answer.py`. It also returns search
  terms in annual-report wording, which are added to the search query.
- **Chart-figure shortcut.** Used only when the question does not name exactly one company, mentions revenue,
  net profit, earnings per share, employees or attrition, uses comparing words, and asks nothing narrower
  (growth, segment, earlier year, standalone and so on).
- **Context.** About 11,000 characters are shared between the retrieved pages; a long page is cut to the part
  that best matches the query.
- **Quote check.** A quote must appear on the page. Small spacing or punctuation differences are allowed;
  changed words or digits are not. If a quote skips other columns of a table row, and only table cells lie in
  between, the page's own full span is shown.

## 4. Chart path (Chart tab)

For each of 3 companies and 5 metrics (revenue, net profit, basic earnings per share, permanent employees,
attrition):

1. Search with fixed queries for that metric; try the best 4 pages, then the next 4.
2. The model returns the value, unit, period, basis, definition, source and quote.
3. The same quote check as the question path runs, and the value must be inside the quote.
4. Further checks reject: a year other than FY2025-26, a unit not printed on the page, a standalone figure, an
   implausible value, a male-column attrition rate, a profit row other than "profit for the year", and a note
   number mistaken for earnings per share.
5. A quote not found on its page, or a failed check in step 4, is retried without that page.

| Status | Meaning |
|---|---|
| `verified` | passed every check; drawn with its page number |
| `not_disclosed` | pages were read but nothing passed the checks |
| `pending` | the model could not be reached; retried on the next run |

Results are saved after every figure in `data/metrics_raw.json`; `data/metrics.csv` holds money in INR crore.
The chart offers the metrics verified for all three companies and shows the definition each report uses.

## Outcomes of a question

| Outcome | When |
|---|---|
| Answered with citations | passed every gate |
| Answered without citations | the question was about the tool itself |
| Not found in the reports | off topic, or any gate failed |
| Could not get an answer | no key, rate limit or network error; nothing is claimed either way |
