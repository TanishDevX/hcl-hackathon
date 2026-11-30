# PLAN

> Copy of hackathon plan. Source: IDE_C.md / prompt. Do not edit §4 without confirming with A and B.

## §4 Contracts

### §4.1 Chunk schema
```json
{
  "chunk_id": "string",
  "company":  "TCS | Infosys | HCLTech",
  "pdf_file": "TCS_26.pdf | INFOSYS_26.pdf | HCLTech_26.pdf",
  "printed_page": "string (page as printed in report)",
  "pdf_page": "integer (1-based PDF page index)",
  "text": "string"
}
```

### §4.4 Facts schema
```json
{
  "company":       "string",
  "metric":        "revenue | headcount | attrition",
  "label":         "string (exact label from report)",
  "value":         "number | null",
  "unit":          "string (e.g. INR crore | number | %)",
  "basis":         "consolidated | standalone",
  "period":        "FY2025-26",
  "printed_page":  "string | null",
  "pdf_page":      "integer | null",
  "evidence_line": "string | null (verbatim text from report)",
  "verified":      "boolean",
  "entered_by":    "A | B | C | null",
  "checked_by":    "A | B | C | null",
  "notes":         "string"
}
```

### §4.5 answer() contract
```python
answer(question: str, company_filter: str | None, use_llm: bool) -> dict
# Keys: not_found, answer_text, citations, mode, gate_reason, latency_s
# citations[]: chunk_id, company, pdf_file, printed_page, pdf_page, quote
# Invariant: not_found == True  <=>  citations == []
```

## §14 REPORT headings
1. Problem Statement
2. System Architecture
3. Data Sources
4. Retrieval Design
5. Facts Verification
6. Evaluation
7. Limitations
8. Contributions
