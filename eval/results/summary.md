# Evaluation

30 questions in eval/gold.jsonl.

## Retrieval

| mode | questions | gold page retrieved | MRR |
|---|---|---|---|
| bm25 | 20 | 13/20 | 0.562 |
| vector | 20 | 14/20 | 0.368 |
| hybrid | 20 | 16/20 | 0.633 |

Questions with no gold page in the hybrid results: q06, q09, q16, q17

## Gate 1 (retrieval score)

- threshold: 0.35
- answerable: lowest score 0.596, wrongly blocked 0/20
- unanswerable: highest score 0.709, blocked by this gate 0/10 (the rest rely on the LLM and quote gates)
