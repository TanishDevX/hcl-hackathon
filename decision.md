# Design decisions

Each decision with its reason and what it costs. The steps themselves are in [flow.md](flow.md).

## Retrieval

### 1. One chunk per PDF page
- **Why:** every citation maps to exactly one page, which can be shown and highlighted.
- **Cost:** only the first 1,024 tokens of a long page are embedded. Keyword search still covers the whole page.

### 2. Hybrid search, one company at a time
- **Why:** on 20 answerable gold questions, search found a gold page for 16 with hybrid ranking, against 14 with
  vectors alone and 13 with BM25 alone ([results](eval/results/summary.md)). Filtering by company stops one
  report crowding out the others.
- **Cost:** two rankers to run, and 4 of the 20 questions still missed their gold page.

### 3. Local embeddings, ChromaDB
- **Why:** `Qwen3-Embedding-0.6B` needs no key and no report text leaves the machine for indexing.
- **Cost:** the first build took over 30 minutes on an 8 GB Apple M1.

### 4. Verified chart pages are searched first
- **Why:** live questions about headcount were refused because the right page ranked just below the cut-off.
- **Cost:** the retrieval figures above were measured on search alone, without this step.

## Trust

### 5. The model never supplies a page number
- **Why:** the model picks a source and quotes it; company, report and page come from the stored page, so a
  citation cannot be invented.

### 6. One verifier for the chart and the questions
- **Why:** a figure on screen is held to the same quote and number checks whichever path produced it.
- **Cost:** the check proves a figure is printed on the page, not that the model chose the right row or year.

### 7. Tolerate skipped table columns, nothing else
- **Why:** correct answers were refused when the model left other columns out of a table quote.
- **Rule:** accepted only if nothing but figures, dashes or "NA" lies between the quoted words, and the page's
  own full span is displayed. A label can never be joined to a figure from another labelled row.

### 8. Extra deterministic checks on chart figures
- **Why:** early runs returned a male-column attrition rate, profit before tax as net profit, and a note number
  as earnings per share, each with a genuine quote.
- **Cost:** the checks are written around the table layouts in these three reports and may not fit others.

### 9. "Could not answer" is not "not found"
- **Why:** a rate limit or network error says nothing about the reports, so questions report the failure and
  chart figures stay "pending".

## Behaviour

### 10. Scope check before searching
- **Why:** off-topic questions such as the weather should be turned away without searching. It is a separate
  model call because the answering prompt only runs after search.
- **Also:** the retrieval-score threshold (0.35) blocked none of the 10 unanswerable gold questions (they score
  up to 0.709, answerable ones as low as 0.596), so it cannot do this job.
- **Cost:** one more call per question, and the model can misjudge a question.

### 11. Questions about the tool are answered directly
- **Why:** "which three companies are we analysing" was refused as off topic. The reply is built from the
  configuration and marked as not quoted from a report.

### 12. Company comparisons reuse the chart's figures
- **Why:** a live net-profit comparison cited figures for two companies that did not match the chart. Reusing
  verified figures keeps both tabs consistent and needs no second model call.
- **Cost:** pattern matching decides which questions qualify; unusual wording goes to search instead.

### 13. Chart only like-for-like metrics, with definitions
- **Why:** a metric is offered once it is verified for all three companies. Headcount means permanent
  employees; attrition is defined differently by each company, so each definition is printed.

## Model use

### 14. `gpt-oss-120b`, with `gpt-oss-20b` beside it
- **Why:** the free tier allows 8,000 tokens a minute per model. The smaller model runs the scope check and
  answers when the larger one is rate limited; its quotes pass the same checks. Chart extraction uses only the
  larger model.
- **Cost:** answers can come from either model, and questions are best spaced about a minute apart.

### 15. Small excerpts and cached figures
- **Why:** page excerpts keep requests within the rate limit, and chart figures are extracted once and saved
  after each one, so an interrupted run continues where it stopped.
- **Cost:** text outside an excerpt is not seen by the model.

## Not yet measured

The evaluation covers retrieval and the score threshold. The full question-answering evaluation
(`python -m report_comparator.evaluation --llm`) has not been run.
