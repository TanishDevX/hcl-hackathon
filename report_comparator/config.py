"""All settings in one place."""
from __future__ import annotations

import os
import re
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

REPORTS_DIR = ROOT / "reports"
DATA_DIR = ROOT / "data"
CHUNKS_PATH = DATA_DIR / "chunks.jsonl"
CHROMA_DIR = DATA_DIR / "chroma"
METRICS_RAW_PATH = DATA_DIR / "metrics_raw.json"
METRICS_CSV_PATH = DATA_DIR / "metrics.csv"

FISCAL_YEAR = "FY2025-26"

REPORTS = {
    "TCS": {"file": "TCS_26.pdf", "title": "TCS Integrated Annual Report 2025-26"},
    "HCLTech": {"file": "HCLTech_26.pdf", "title": "HCLTech Integrated Annual Report 2025-26"},
    "Infosys": {"file": "INFOSYS_26.pdf", "title": "Infosys Integrated Annual Report 2025-26"},
}
COMPANIES = list(REPORTS)

COMPANY_PATTERNS = {
    "TCS": re.compile(r"\b(tcs|tata consultancy( services)?)\b", re.I),
    "HCLTech": re.compile(r"\bhcl(\s?tech(nologies)?)?\b", re.I),
    "Infosys": re.compile(r"\b(infosys|infy)\b", re.I),
}

# --- retrieval ---
EMBED_MODEL = "Qwen/Qwen3-Embedding-0.6B"
EMBED_MAX_TOKENS = 1024
EMBED_BATCH = 4
RRF_K = 60
CANDIDATES = 30          # depth taken from each ranker before fusion
TOP_K = 5                # pages sent to the LLM for a single-company question
TOP_K_PER_COMPANY = 3    # pages per company when several (or none) are named

# Gate 1: best cosine similarity of the retrieved pages. Calibrated with `python -m report_comparator.evaluation`.
MIN_SCORE = 0.35

# --- LLM (kept small: free-tier tokens-per-minute limits are tight) ---
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip()
# Smaller model with its own rate limit: runs the scope check, and stands in when the main model is limited.
GROQ_SMALL_MODEL = os.getenv("GROQ_SMALL_MODEL", "openai/gpt-oss-20b").strip()
LLM_TIMEOUT = 60
LLM_MAX_RETRIES = 5                   # the SDK waits out 429 rate limits between retries
LLM_MAX_TOKENS = 1500
CONTEXT_CHARS_ANSWER = 11000          # whole context for one question
CONTEXT_CHARS_METRIC = 11000          # whole context for one metric call

# --- verification ---
FUZZY_MIN = 92           # rapidfuzz score for a quote that is not an exact substring
MIN_QUOTE_CHARS = 12
MAX_QUOTE_CHARS = 300    # longest page span accepted when other table columns were left out of a quote
