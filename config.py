"""
Central configuration for the annual-report comparison project.
Section ownership:
  # PATHS        → A may edit
  # RETRIEVAL_*  → B may edit
  # APP          → C owns
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

# ─────────────────────────── PATHS (A may edit) ──────────────────────────────
BASE_DIR = ROOT
DATA_DIR = BASE_DIR / "data"
PDF_DIR = DATA_DIR / "pdfs" if (DATA_DIR / "pdfs").exists() else BASE_DIR / "reports"
CHUNKS_PATH = (
    DATA_DIR / "chunks.jsonl"
    if (DATA_DIR / "chunks.jsonl").exists()
    else DATA_DIR / "chunks.sample.jsonl"
)
FACTS_DIR = BASE_DIR / "facts"
EVAL_DIR = BASE_DIR / "eval" / "results"

PDF_PATHS = {
    "TCS": PDF_DIR / "TCS_26.pdf",
    "Infosys": PDF_DIR / "INFOSYS_26.pdf",
    "HCLTech": PDF_DIR / "HCLTech_26.pdf",
}

# ─────────────────── RETRIEVAL_* / GATE_* (B owns) ───────────────────────────
EMBEDDINGS_PATH = DATA_DIR / "embeddings.npy"
MANIFEST_PATH = DATA_DIR / "manifest.json"

EMBED_MODEL = "Qwen/Qwen3-Embedding-0.6B"
EMBED_MODEL_NAME = EMBED_MODEL
EMBED_DIM = 1024
EMBED_BATCH_SIZE = 32

HYBRID_ALPHA = 0.5      # 0 = BM25 only, 1 = dense only
TOP_K = 8
RETRIEVAL_TOP_K = TOP_K
RETRIEVAL_CANDIDATES = 20
RETRIEVAL_ALPHA = HYBRID_ALPHA
RETRIEVAL_RRF_K = 60

GATE_COVERAGE = 0.25    # min fraction of query content terms covered
GATE_COS = 0.25         # min cosine similarity when vectors are present

# Weaviate ("embedded" | "cloud" | "local"; Windows does not support EmbeddedDB -> "local")
WEAVIATE_URL = os.getenv("WEAVIATE_URL", "").strip()
WEAVIATE_API_KEY = os.getenv("WEAVIATE_API_KEY", "").strip()
WEAVIATE_MODE = os.getenv(
    "WEAVIATE_MODE",
    "cloud" if (WEAVIATE_URL and WEAVIATE_API_KEY) else "local",
).strip().lower()

# LLM (Qwen3 plain-text via LangChain; NO JSON)
LLM_API_KEY = (
    os.getenv("LLM_API_KEY")
    or os.getenv("GROQ_API_KEY")
    or ""
).strip()
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1").strip()
LLM_MODEL = os.getenv("LLM_MODEL", "qwen/qwen3.8-27b").strip()
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "").strip()
LLM_TIMEOUT_S = 25

# ───────────────────────────── APP (C owns) ──────────────────────────────────
APP_TITLE = "Annual Report Comparison — TCS · HCLTech · Infosys FY2025-26"
APP_SUBTITLE = "Every value links to a page of the company's FY2025-26 annual report."
COMPANIES = ["TCS", "Infosys", "HCLTech"]
DEFAULT_USE_LLM = bool(LLM_API_KEY or OLLAMA_MODEL)
VIEWER_DPI = 110
