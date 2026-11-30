"""Deterministic verification of facts/*.json against data/chunks.jsonl."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from ingest.normalise import normalise, parse_number

ROOT = Path(__file__).resolve().parent.parent
CHUNKS_PATH = ROOT / "data" / "chunks.jsonl"
FACTS_DIR = ROOT / "facts"
OUT_MD = ROOT / "data" / "facts_check.md"


def _load_page_text_map(chunks_path: Path = CHUNKS_PATH) -> dict[tuple[str, int, str], str]:
    by_unit: dict[tuple[str, int, str], list[str]] = defaultdict(list)
    with chunks_path.open(encoding="utf-8") as f:
        for ln in f:
            row = json.loads(ln)
            key = (row["company"], int(row["pdf_page"]), row.get("half") or "")
            by_unit[key].append(row["text_norm"])
    return {k: " ".join(v) for k, v in by_unit.items()}


def check_fact(fact: dict, company: str, page_map: dict[tuple[str, int, str], str] | None = None) -> tuple[bool, str]:
    """Verify a single fact dict against normalised page text and printed value math."""
    if page_map is None:
        page_map = _load_page_text_map()

    if fact.get("value") is None:
        return False, "value is null"

    key = (company, int(fact["pdf_page"]), fact.get("half") or "")
    page_norm = page_map.get(key)
    if not page_norm:
        return False, f"page unit {key} not found in chunks.jsonl"

    ev_norm = normalise(fact.get("evidence", ""))
    if not ev_norm or ev_norm not in page_norm:
        return False, f"normalise(evidence) not found on {key}"

    val_printed = str(fact.get("value_as_printed", ""))
    if val_printed not in fact.get("evidence", "") and normalise(val_printed) not in ev_norm:
        return False, f"value_as_printed {val_printed!r} not in evidence"

    parsed = parse_number(val_printed)
    if parsed is None:
        return False, f"cannot parse value_as_printed {val_printed!r}"

    expected = float(fact["value"])
    if abs(parsed - expected) > 1e-6:
        return False, f"parsed {parsed} != value {expected}"

    return True, "OK"


def run_all() -> bool:
    page_map = _load_page_text_map()
    results: list[tuple[str, str, bool, str]] = []
    all_ok = True

    for path in sorted(FACTS_DIR.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        company = data["company"]
        for fact in data.get("facts", []):
            ok, reason = check_fact(fact, company, page_map)
            results.append((company, fact["metric"], ok, reason))
            if not ok:
                all_ok = False

    lines = [
        "# Facts Verification Report",
        "",
        "| Company | Metric | Pass | Reason |",
        "|---|---|---:|---|",
    ]
    for company, metric, ok, reason in results:
        lines.append(f"| {company} | {metric} | {'PASS' if ok else 'FAIL'} | {reason} |")

    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return all_ok


if __name__ == "__main__":
    ok = run_all()
    print(OUT_MD.read_text(encoding="utf-8"))
    raise SystemExit(0 if ok else 1)
