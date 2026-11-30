"""
Central configuration for the annual-report comparison project.
Section ownership:
  # PATHS        → A may edit
  # RETRIEVAL_*  → B may edit
  # APP           → C owns
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ─────────────────────────── PATHS (A may edit) ──────────────────────────────
BASE_DIR   = Path(__file__).parent
DATA_DIR   = BASE_DIR / "data"
PDF_DIR    = DATA_DIR / "pdfs"
CHUNKS_PATH = DATA_DIR / "chunks.sample.jsonl"
FACTS_DIR  = BASE_DIR / "facts"
EVAL_DIR   = BASE_DIR / "eval" / "results"

PDF_PATHS = {
    "TCS":      PDF_DIR / "TCS_26.pdf",
    "Infosys":  PDF_DIR / "INFOSYS_26.pdf",
    "HCLTech":  PDF_DIR / "HCLTech_26.pdf",
}

# ─────────────────── RETRIEVAL_* / GATE_* (B may edit) ───────────────────────
EMBED_MODEL    = "Qwen/Qwen3-Embedding-0.6B"
HYBRID_ALPHA   = 0.5      # 0 = BM25 only, 1 = dense only
TOP_K          = 8
GATE_COVERAGE  = 0.5      # min fraction of query tokens covered (placeholder)
GATE_COS       = 0.45     # min cosine similarity to best chunk (placeholder)

# Weaviate
WEAVIATE_MODE    = os.getenv("WEAVIATE_MODE", "embedded")  # embedded | cloud | local
WEAVIATE_URL     = os.getenv("WEAVIATE_URL", "")
WEAVIATE_API_KEY = os.getenv("WEAVIATE_API_KEY", "")

# LLM (optional)
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "")
LLM_API_KEY  = os.getenv("LLM_API_KEY", "")
LLM_MODEL    = os.getenv("LLM_MODEL", "gpt-oss-120b")

# ───────────────────────────── APP (C owns) ──────────────────────────────────
APP_TITLE        = "Annual Report Comparison — TCS · HCLTech · Infosys FY2025-26"
APP_SUBTITLE     = "Every value links to a page of the company's FY2025-26 annual report."
COMPANIES        = ["TCS", "Infosys", "HCLTech"]
DEFAULT_USE_LLM  = bool(LLM_API_KEY)
VIEWER_DPI       = 110
