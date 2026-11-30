"""PDFs -> data/chunks.jsonl, one chunk per PDF page (PyMuPDF)."""
from __future__ import annotations

import json
import re

import pymupdf

from report_comparator import config

# Some reports encode the rupee sign with a custom font, so it extracts as another character.
_TCS_RUPEE = re.compile(r"\bH(?=\d{1,3}(?:,\d{2,3})+|\d{2,}|\s+(?:crore|lakh))")
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f]")


def clean(text: str, company: str) -> str:
    text = text.replace(" ", " ").replace("­", "")
    text = _CONTROL.sub(" ", text)
    if company == "TCS":
        text = _TCS_RUPEE.sub("₹", text)
    elif company == "Infosys":
        text = text.replace("`", "₹")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" ?\n ?", "\n", text)
    return re.sub(r"\n{2,}", "\n", text).strip()


def ingest() -> list[dict]:
    chunks: list[dict] = []
    for company, meta in config.REPORTS.items():
        path = config.REPORTS_DIR / meta["file"]
        if not path.exists():
            raise FileNotFoundError(f"Missing report: {path} (see README, source register)")
        before = len(chunks)
        with pymupdf.open(path) as doc:
            for number, page in enumerate(doc, start=1):
                text = clean(page.get_text("text"), company)
                if len(text) < 40:          # cover art and blank pages
                    continue
                chunks.append({
                    "id": f"{company}-p{number:04d}",
                    "company": company,
                    "report": meta["title"],
                    "file": meta["file"],
                    "page": number,         # 1-based PDF page
                    "text": text,
                })
        print(f"  {company}: {len(chunks) - before} pages with text")
    config.DATA_DIR.mkdir(exist_ok=True)
    with config.CHUNKS_PATH.open("w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    return chunks


def load_chunks() -> list[dict]:
    with config.CHUNKS_PATH.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


if __name__ == "__main__":
    print(f"Wrote {len(ingest())} page chunks to {config.CHUNKS_PATH}")
