# IDE A Log — Ingestion, Facts (TCS, Infosys), Evaluation

## Step 0 Findings
- PDFs audited via `pymupdf==2.2` in `.venv` (Python 3.11.14 via `uv`):
  - `HCLTech_26.pdf`: 462 pages, 0 spreads (`width > 1.3 * height`), 6 pages `< 200` chars. Uses Unicode `₹` (`₹130,144 crores`) and legacy `` ` `` glyph in CSR sections (`average annual income of \`1,29,351`).
  - `INFOSYS_26.pdf`: 383 pages, 31 spreads (PDF pp. 3–33), 3 pages `< 200` chars. Uses both `₹` and legacy `` ` `` glyph in statutory tables (`` `1,78,650 cr ``, `` (in ` terms) ``) with Indian digit grouping (`1,78,650`).
  - `TCS_26.pdf`: 360 pages, 32 spreads (PDF pp. 2–33), 1 page `< 200` chars. Uses `₹` in prose (`₹2,67,021 crore`) and `H` glyph in Consolidated P&L (`(H crores)`, `H84,329 crore`), mixing Indian (`2,67,021`) and Western (`584,519`) grouping.

## Failed attempts
1. **16:30 — `pymupdf` `get_text("text", sort=True)` interleaved 2-column BRSR/overview text and exploded chunk count to 6,054 (1,329 `low_trust` fragments).**
   - *Why:* `sort=True` sorts lines globally by `(y, x)` across two-column pages, mixing left and right columns mid-sentence (e.g., Infosys p. 145 table/BRSR text became unreadable). Horizontal space padding also inflated chunk lengths.
   - *Next:* Switched to `sort=False` (native block/column order), collapsed >2-space layout padding, merged trailing chunks `< 350` chars, and expanded `detect_printed_page` to match `page_num + report title` lines in top 6 / bottom 5 lines. Result: `2,919` clean chunks, only `26` `low_trust`, `null_printed` reduced to TCS `5/392`, Infosys `32/414`, HCLTech `15/462`, deterministic SHA1 `700f31466adf273b104543d8ba5ca23d58125c65`.
2. **16:29 — `normalise.py` trailing period on `"Cr."` failed `\b` word boundary; `(H crores)` left space before `)`.**
   - *Why:* `\b` after `.` fails on non-word characters, and unit padding added space before `)`.
   - *Next:* Updated regex to `(?:\.|\b)`, added `H` glyph rule for TCS P&L (`(H crores)` -> `(in inr crore)`), and stripped space inside parentheses; all `pytest` checks pass.

## AI-assistant use
- Generated `ingest/normalise.py`, `ingest/build_chunks.py`, `ingest/check_facts.py`, and `tests/test_ingest.py`.
- Verified with `pytest -q tests/test_ingest.py`, two consecutive runs of `python -m ingest.build_chunks` (confirming identical SHA1), `python -m ingest.check_facts`, and a per-company BM25 retrieval test across revenue, headcount, attrition, AI strategy, and refusal trap queries.
