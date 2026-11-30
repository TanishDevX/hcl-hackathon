# Prompt for IDE C — Repo bootstrap, Streamlit UI, R1 cards, evidence viewer, docs, integration

Paste everything below the line into the Antigravity agent on laptop C. Replace <REPO_URL> first.

---

You are the coding agent for team member **C** in a hackathon (NIT Kurukshetra, 30 Nov 2026, code freeze 18:30 IST).
Two other agents (A and B) work in parallel on the same GitHub repo from other laptops. Work fast, keep it simple,
and never edit files you do not own.

## Project in one paragraph
Compare the FY2025-26 annual reports of TCS, HCLTech and Infosys. R1: comparison cards (revenue first) whose values
come from hand-verified facts files, each bar labelled with its report page. R2: a question box that answers ONLY from
the reports with citations (company, report, page), or exactly "Not found in the reports." Judges value retrieval
quality, citation accuracy and honest refusals over UI polish. Stack: PyMuPDF, Qwen3-Embedding-0.6B, Weaviate hybrid
search, gpt-oss-120b via an OpenAI-compatible API (optional; extractive fallback), Streamlit + Plotly.

## Step 0 — Bootstrap (16:15–16:35). Do this FIRST; A and B are waiting to clone.
1. In the repo folder: create the structure below, copy the three PDFs from `~/Downloads/HCL/reports/` into
   `data/pdfs/` (keep names `TCS_26.pdf`, `INFOSYS_26.pdf`, `HCLTech_26.pdf`), copy `~/Downloads/HCL/plan.txt` to
   `PLAN.md`.
   ```
   PLAN.md README.md REPORT.md config.py requirements.txt .env.example .gitignore
   data/pdfs/  data/chunks.sample.jsonl
   ingest/__init__.py            (A owns the rest of ingest/)
   rag/__init__.py rag/answer.py rag/retrieve.py   (stubs; B owns rag/)
   app/__init__.py app/app.py app/viewer.py app/cards.py
   facts/tcs.json facts/infosys.json facts/hcltech.json   (skeletons, schema PLAN.md §4.4, verified=false)
   eval/__init__.py              (A owns eval/)
   tests/test_contracts.py
   logs/A.md logs/B.md logs/C.md (headings: "Failed attempts", "AI-assistant use")
   ```
2. Python: `uv venv --python 3.11 .venv && source .venv/bin/activate`. Install: pymupdf, weaviate-client,
   sentence-transformers, transformers, torch, rank_bm25, numpy, openai, python-dotenv, streamlit, plotly, pytest.
   Then `pip freeze > requirements.txt` (exact == pins). Do not hand-write version numbers.
3. `config.py` with three clearly marked blocks: `# PATHS` (A may edit), `# RETRIEVAL_* / GATE_*` (B may edit:
   EMBED_MODEL="Qwen/Qwen3-Embedding-0.6B", HYBRID_ALPHA=0.5, TOP_K=8, GATE_COVERAGE=0.5, GATE_COS=0.45 — the gate
   values are placeholders), `# APP` (C). Read secrets from `.env` via python-dotenv: LLM_BASE_URL, LLM_API_KEY,
   LLM_MODEL, WEAVIATE_MODE (embedded|cloud|local), WEAVIATE_URL, WEAVIATE_API_KEY. `.env.example` lists them empty.
4. `.gitignore`: .venv/, .env, __pycache__/, .weaviate/, weaviate_data/, *.pyc, .DS_Store. Do NOT ignore PDFs,
   data/*.jsonl, data/*.npy.
5. Stubs exactly matching PLAN.md §4.5 signatures:
   - `rag/answer.py::answer()` returns a not_found dict if the question contains "predict", else a fixed answered dict
     with one citation pointing at a chunk in `data/chunks.sample.jsonl`. Include all keys of the contract.
   - `rag/retrieve.py::retrieve()` returns [].
   - `data/chunks.sample.jsonl`: 3 lines in schema §4.1 (one per company, any real page text you copy from the PDF).
6. `tests/test_contracts.py`: asserts the answer() dict has every key, the not_found ⇔ citations==[] invariant,
   citation ids ⊂ retrieved, and that every facts file parses and follows §4.4.
7. `REPORT.md`: the 8 headings from PLAN.md §14 with 1–2 honest lines each (it is late for the 16:00 checkpoint —
   commit it anyway). `README.md`: headings only (Run steps, Source register, Evaluation, Failed attempts,
   Contributions, AI-assistant use).
8. `git add -A && git commit -m "[C] bootstrap: structure, stubs, contracts test, PDFs, REPORT skeleton"`,
   `git push -u origin main`. Tell the human: "Repo ready — A and B can clone."

## Step 1 — Iteration 1 DEMO (16:35–17:35)
Done when: `streamlit run app/app.py` shows the revenue card with 3 bars + page labels from facts, and the question
box returns a cited answer and a "Not found" refusal through `rag.answer.answer()` (stub first, real when B pushes).
1. `app/app.py` — one page.
   - Top: title, one line "Every value links to a page of the company's FY2025-26 annual report."
   - R1 grid: `cards.render_card(metric)` for revenue (headcount/attrition placeholders say "pending verification").
   - R2: `st.form` with a text input + optional company selectbox (All/TCS/Infosys/HCLTech) + "Use LLM" checkbox
     (default on only if LLM_API_KEY is set). On submit call `answer()`; store the result in `st.session_state`.
   - Answer panel: if not_found show "Not found in the reports." plus the gate reason in an expander. Otherwise show
     the answer, mode badge (llm/extractive), latency, and a numbered citation list
     "Company · Report · p. <printed> (PDF p. <n>)" with a "Show page" button per citation.
   - Load heavy things once with `@st.cache_resource` (the answer module's model/client). Never load the embedding
     model at import time in app code — call into B's module.
2. `app/cards.py` — reads facts/*.json; draws a bar only when `verified` is true (and, once A ships it,
   `ingest.check_facts` passes for that fact). Under each bar, visible text: "<Company> · p. <printed> (PDF p. <n>)".
   Card subtitle: unit + basis + period ("INR crore · consolidated · FY2025-26"). If units/periods/definitions differ
   across the three facts, show a ⚠ line stating the difference. Missing fact → "<Company>: not verified".
3. `app/viewer.py::render_page(pdf_file, pdf_page, highlight=None, clip=None, dpi=110) -> bytes` with PyMuPDF:
   open page (pdf_page is 1-based), if highlight: rects = page.search_for(highlight) and draw/annotate them; if clip:
   render only that rect; return PNG bytes. Wrap with `@st.cache_data` in app.py. If the text is not found, show the
   page and the note "exact text not located on page".
4. Facts (human + agent): help the human fill `facts/hcltech.json` revenue: search PyMuPDF text of HCLTech_26.pdf for
   "Revenue from operations" in the consolidated statement of profit and loss; the HUMAN opens the page and confirms
   value, page and evidence line; set `entered_by: "C"`. Never invent numbers. Leave verified=false until a second
   person (A) checks it.
5. Integrate: when B pushes the real `rag/answer.py`, `git pull --rebase` and run the two demo questions.
   Commit "[C] I1 demo UI". When the done-when test passes, tag: `git tag iter1-demo && git push --tags`.

## Step 2 — Iteration 2 EVALUATION support (17:35–18:05)
1. Headcount card live (facts from A and C, cross-checked).
2. Evidence viewer: clicking "Show page" renders the cited page with the quote highlighted; spreads use `clip`.
3. Cross-check A's TCS facts by opening the PDF pages (human task); set `checked_by: "C"`.
4. Add an "Evaluation" expander in the app that renders `eval/results/summary.md` if it exists.
5. When A commits eval results and B commits calibrated gate values and tests are green → tag `iter2-eval`.

## Step 3 — FIX + FREEZE (18:05–18:30)
1. 18:05 Fresh clone on the DEMO laptop into a new folder; follow README run steps literally; fix README until it works.
2. 18:10 README: run steps; source register table (title | fiscal year | URL | download date — ask the humans for
   URLs and dates; never guess); eval summary + chosen gate values; three sentences per member; merge logs/A,B,C.md
   into "Failed attempts" and "AI-assistant use".
3. 18:15 REPORT.md final, ≈300 words, 8 headings (PLAN.md §14). Count words.
4. Optional only if all green: attrition card with per-company definition footnotes.
5. 18:20 freeze features. 18:25 final commit "[C] final", `git tag final && git push --tags`.
6. Before the demo: app running, one warm-up question asked so models are loaded.

## Rules
- You own: app/**, facts/hcltech.json, README.md, REPORT.md, PLAN.md, requirements.txt, .env.example, .gitignore,
  config.py (APP block; B owns RETRIEVAL/GATE block, A owns PATHS block), tests/test_contracts.py, logs/C.md.
- Never edit ingest/**, rag/** (after bootstrap), eval/**, facts/tcs.json, facts/infosys.json.
  If you need a change there, write the request into logs/C.md and tell the human.
- Do not change contracts in PLAN.md §4 without the human confirming with A and B.
- Before every push: `git pull --rebase && pytest -q`. No force-push. Never commit `.env`.
- Log every failed attempt and every piece of AI-generated code you kept (and how you verified it) in logs/C.md.
- Do not use any data outside the three PDFs. No share-price, news or advice features.
