# IDE B Log — Qwen3 Embeddings, Hybrid Retrieval, Evidence Gate, LangGraph Agent Writer

## Step 0 Findings (16:26–17:04 IST)
- **Environment:** Windows, Python 3.11.0 (`.venv`), CPU-only (no `nvidia-smi` / CUDA, no MPS). Installed `sentence-transformers==6.3.0`, `transformers==5.24.1`, `torch==2.15.0`, `weaviate-client==4.25.0`, `rank_bm25==0.2.2`, `openai==3.60.0`, `langgraph==1.2.24`, `langchain==1.5.2`, `langchain-openai==1.8.5`, `pytest==9.2.0`.
- **Qwen3-Embedding-0.6B (`Qwen/Qwen3-Embedding-0.6B`):**
  - Confirmed `prompts = ['query', 'document']` (`prompt_name="query"` works), output dim `1024`, `normalize_embeddings=True` (`L2 norm ~ 1.0`).
  - Default `bfloat16` on CPU did not complete 50 passages within 4m24s (>4.4h extrapolated for 2,919 chunks).
  - Explicit `torch.float32` on CPU: model load `6.44s`, 5 passages (~1,356 chars each) took `28.41s` (`5.68s/chunk`), extrapolating to `~276.5 min` for `2,919` chunks (>15 min threshold). Single short query encoding in `float32`: `1.08s`.
  - **Action:** Reported to human; `data/embeddings.npy` should be generated once on a faster MPS/CUDA team laptop via `python -m rag.embed` and committed, while `rag/store.py` also supports immediate BM25 retrieval when `embeddings.npy` is absent.
- **Weaviate (`weaviate-client==4.25.0`):**
  - `weaviate.connect_to_embedded()` failed immediately on Windows (`WeaviateStartUpError: Windows is not supported with EmbeddedDB`, plus sandbox permission error on `~/.local`).
  - No Weaviate Cloud credentials in `.env` at 16:45.
  - **Decision:** `WEAVIATE_MODE=local` (`numpy` cosine over `embeddings.npy` + `rank_bm25` + Reciprocal Rank Fusion `k=60`), with `cloud` supported automatically if `WEAVIATE_URL` + `WEAVIATE_API_KEY` are added to `.env`.
- **LLM (`qwen/qwen3.8-27b` via Groq, plain-text `[n]` citations):**
  - Provider: Groq OpenAI-compatible endpoint (`https://api.groq.com/openai/v1`).
  - Selected Qwen3 model from `models.list()`: `qwen/qwen3.8-27b` (0.55s smoke completion).
  - Plain-text output with `[n]` citation markers and `<think>...</think>` stripping; NO JSON output.

## Failed Attempts
1. **16:45 — `weaviate.connect_to_embedded()` on Windows:** `weaviate-client==4.25.0` raises `WeaviateStartUpError: Windows is not supported with EmbeddedDB`. Switched to `WEAVIATE_MODE=local` fallback (numpy cosine + `rank_bm25` + RRF `k=60`).
2. **16:55 — `Qwen/Qwen3-Embedding-0.6B` batch encoding on CPU:** `bfloat16` (>4m24s for 50 chunks) and `float32` (`28.41s` for 5 chunks -> `~276.5 min` for 2,919 chunks) exceed the 15-minute threshold. Query encoding (`1.08s`) is fast; full corpus embedding deferred to a GPU/MPS laptop (`python -m rag.embed`).
3. **17:00 — HuggingFace Inference API (`BAAI/bge-m3`):** Returned `402 Payment Required`. Kept `Qwen/Qwen3-Embedding-0.6B`.
4. **17:10 — Multi-company revenue comparison initially picked Standalone Infosys (`₹148,819 crore`):** Fixed by weighting original query terms 2x over synonym expansions and applying a 1.15x/0.85x consolidated/standalone RRF preference when `standalone` is not requested.

## Step 1 & LangGraph Agent Implementation (17:04–17:35 IST)
- Implemented `config.py`, `rag/embed.py`, `rag/store.py`, `rag/build_index.py`, `rag/retrieve.py`, `rag/gate.py`, `rag/llm.py`, `rag/graph.py`, `rag/agent.py`, `rag/answer.py`, and `tests/test_rag.py`.
- **LangGraph + LangChain Architecture (`rag/graph.py`):** Compiles a `StateGraph` (`scope -> retrieve -> gate -> generate -> verify | extractive | refuse`) with `Document` metadata wrapping, Qwen3 plain-text `[n]` generation (`qwen/qwen3.8-27b` via `ChatOpenAI`, no JSON, `<think>` stripping), and deterministic metadata-only citation construction + extractive fallback.
- **Verification:**
  - Live LangGraph + Qwen3 (`qwen/qwen3.8-27b` on Groq) probe verified TCS consolidated revenue (`₹2,67,021 crore`, `tcs-fy26-p0036-c02`, `pdf_page=36`, `printed_page="66"`, `latency_ms=1644.09`).
  - `pytest -q` verified all ingest, contract, and RAG tests (`tests/test_ingest.py`, `tests/test_contracts.py`, `tests/test_rag.py`).

## AI-Assistant Use
- Antigravity agent (Gemini 4 Hydrogen) generated `config.py`, `rag/*`, and `tests/test_rag.py`. Verified via Step 0 smoke tests, `python -m rag.build_index` (2,919 chunks), live Qwen3 (`qwen/qwen3.8-27b`) probes, and `pytest -q`.
