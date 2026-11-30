"""One command: python run.py  ->  ingest, index, extract chart figures, open the app."""
from __future__ import annotations

import subprocess
import sys

from report_comparator import config, llm
from report_comparator.pipeline import extract_metrics
from report_comparator.retrieval import index

if __name__ == "__main__":
    index.build(force="--rebuild" in sys.argv)
    if llm.configured():
        print("Extracting chart figures...")
        extract_metrics.run(force="--rebuild" in sys.argv)
    else:
        print("GROQ_API_KEY is not set: the app will start, but figures and answers need the key (see README).")
    sys.exit(subprocess.call([sys.executable, "-m", "streamlit", "run", str(config.ROOT / "app.py")]))
