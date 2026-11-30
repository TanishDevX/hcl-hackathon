"""Build page-locked chunks (data/chunks.jsonl) and data/ingestion_report.md from PDFs."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Optional

import pymupdf

from ingest.normalise import normalise

ROOT = Path(__file__).resolve().parent.parent

# Prefer data/pdfs if bootstrapped by C, else fallback to reports/
PDF_DIR = ROOT / "data" / "pdfs" if (ROOT / "data" / "pdfs").exists() else ROOT / "reports"
OUT_CHUNKS = ROOT / "data" / "chunks.jsonl"
OUT_REPORT = ROOT / "data" / "ingestion_report.md"

COMPANIES = [
    {
        "code": "tcs",
        "company": "TCS",
        "report": "Integrated Annual Report 2025-26",
        "fiscal_year": "FY2025-26",
        "pdf_file": "TCS_26.pdf",
    },
    {
        "code": "infosys",
        "company": "Infosys",
        "report": "Integrated Annual Report 2025-26",
        "fiscal_year": "FY2025-26",
        "pdf_file": "INFOSYS_26.pdf",
    },
    {
        "code": "hcltech",
        "company": "HCLTech",
        "report": "Integrated Annual Report 2025-26",
        "fiscal_year": "FY2025-26",
        "pdf_file": "HCLTech_26.pdf",
    },
]

SECTION_PATTERNS: list[tuple[re.Pattern[str], str, Optional[str]]] = [
    (re.compile(r"consolidated\s+statement\s+of\s+profit\s+and\s+loss", re.I), "Consolidated Statement of Profit and Loss", "consolidated"),
    (re.compile(r"consolidated\s+balance\s+sheet", re.I), "Consolidated Balance Sheet", "consolidated"),
    (re.compile(r"consolidated\s+statement\s+of\s+cash\s+flows", re.I), "Consolidated Statement of Cash Flows", "consolidated"),
    (re.compile(r"consolidated\s+financial\s+statements", re.I), "Consolidated Financial Statements", "consolidated"),
    (re.compile(r"standalone\s+statement\s+of\s+profit\s+and\s+loss", re.I), "Standalone Statement of Profit and Loss", "standalone"),
    (re.compile(r"standalone\s+balance\s+sheet", re.I), "Standalone Balance Sheet", "standalone"),
    (re.compile(r"standalone\s+statement\s+of\s+cash\s+flows", re.I), "Standalone Statement of Cash Flows", "standalone"),
    (re.compile(r"standalone\s+financial\s+statements", re.I), "Standalone Financial Statements", "standalone"),
    (re.compile(r"business\s+responsibility\s+and\s+sustainability\s+report", re.I), "Business Responsibility and Sustainability Report", "other"),
    (re.compile(r"management\s+discussion\s+and\s+analysis", re.I), "Management Discussion and Analysis", "other"),
    (re.compile(r"corporate\s+governance\s+report|report\s+on\s+corporate\s+governance", re.I), "Corporate Governance", "other"),
    (re.compile(r"board['’]s\s+report", re.I), "Board's Report", "other"),
    (re.compile(r"independent\s+auditor['’]s\s+report", re.I), "Independent Auditor's Report", None),
    (re.compile(r"corporate\s+overview", re.I), "Corporate Overview", "other"),
]


def detect_printed_page(text: str, max_page: int = 650) -> Optional[str]:
    """Detect printed page number in top/bottom lines (standalone or paired with report header/footer)."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return None
    candidates = lines[:6] + lines[-5:]
    for ln in candidates:
        if re.fullmatch(r"0*(\d{1,3})", ln):
            val = int(ln)
            if 1 <= val <= max_page:
                return str(val)
    # Match footer/header lines like "66      Integrated Annual Report 2025-26" or "About the Report   05"
    edge_lines = lines[:3] + lines[-3:]
    for ln in edge_lines:
        for pat in (
            r"^0*(\d{1,3})\s{2,}(?:Integrated|Infosys|HCLTech|TCS|Annual\s+Report|[A-Z])",
            r"(?:Integrated|Infosys|HCLTech|TCS|Annual\s+Report|Overview|Statements|Report)\s{2,}0*(\d{1,3})$",
        ):
            m = re.search(pat, ln, re.I)
            if m:
                val = int(m.group(1))
                if 1 <= val <= max_page:
                    return str(val)
    return None


def detect_section_and_basis(text: str, cur_section: str, cur_basis: str) -> tuple[str, str]:
    """Update section and basis when a known report heading appears in top lines or full text."""
    head = "\n".join(text.splitlines()[:12])
    for pat, sec_name, basis_val in SECTION_PATTERNS:
        if pat.search(head):
            return sec_name, (basis_val if basis_val is not None else cur_basis)
    for pat, sec_name, basis_val in SECTION_PATTERNS:
        if pat.search(text):
            # Only switch on standalone/consolidated statement matches in body if unambiguous
            if basis_val in ("consolidated", "standalone") and "notes forming part" in head.lower():
                return sec_name, basis_val
    return cur_section, cur_basis


def classify_chunk(text: str) -> tuple[str, bool]:
    """Classify chunk_type and low_trust flag without penalising clean financial tables."""
    stripped = text.strip()
    if len(stripped) < 200:
        return "low_text", True

    alpha_words = re.findall(r"[A-Za-z]{2,}", stripped)
    if len(alpha_words) < 12:
        return "low_text", True

    lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
    num_lines = sum(1 for ln in lines if sum(ch.isdigit() for ch in ln) >= 4)
    if lines and (num_lines / len(lines)) >= 0.45:
        return "table_like", False

    return "text", False


def clean_page_text(text: str) -> str:
    """Collapse horizontal layout padding (>2 spaces) while preserving line structure."""
    cleaned_lines = [re.sub(r"[ \t]{3,}", "  ", ln.rstrip()) for ln in text.splitlines()]
    # Collapse 3+ consecutive blank lines into a single blank line
    out = "\n".join(cleaned_lines)
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip()


def split_page_unit(text: str, max_chars: int = 1600, min_tail_chars: int = 350) -> list[str]:
    """Split a single page unit > ~1,600 chars at blank lines (or newlines), merging tiny tails."""
    stripped = clean_page_text(text)
    if not stripped:
        return []
    if len(stripped) <= max_chars:
        return [stripped]

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", stripped) if p.strip()]
    if len(paragraphs) == 1:
        paragraphs = [ln.strip() for ln in stripped.splitlines() if ln.strip()]

    chunks: list[str] = []
    buf: list[str] = []
    cur_len = 0

    for para in paragraphs:
        if len(para) > max_chars and "\n" in para:
            if buf:
                chunks.append("\n\n".join(buf))
                buf, cur_len = [], 0
            for ln in para.splitlines():
                ln = ln.strip()
                if not ln:
                    continue
                if cur_len + len(ln) + 1 > max_chars and buf:
                    chunks.append("\n".join(buf))
                    buf, cur_len = [ln], len(ln)
                else:
                    buf.append(ln)
                    cur_len += len(ln) + 1
            if buf:
                chunks.append("\n".join(buf))
                buf, cur_len = [], 0
            continue

        sep = 2 if buf else 0
        if cur_len + len(para) + sep > max_chars and buf:
            chunks.append("\n\n".join(buf))
            buf, cur_len = [para], len(para)
        else:
            buf.append(para)
            cur_len += len(para) + sep

    if buf:
        tail = "\n\n".join(buf)
        if chunks and len(tail) < min_tail_chars and len(chunks[-1]) + len(tail) + 2 <= max_chars + 450:
            chunks[-1] = chunks[-1] + "\n\n" + tail
        else:
            chunks.append(tail)

    # Merge any remaining small middle/tail chunk if safe
    merged: list[str] = []
    for ch in chunks:
        if merged and len(ch) < min_tail_chars and len(merged[-1]) + len(ch) + 2 <= max_chars + 450:
            merged[-1] = merged[-1] + "\n\n" + ch
        else:
            merged.append(ch)
    return merged


def build_all() -> dict:
    OUT_CHUNKS.parent.mkdir(parents=True, exist_ok=True)
    all_chunks: list[dict] = []
    report_stats: list[dict] = []

    for meta in COMPANIES:
        pdf_path = PDF_DIR / meta["pdf_file"]
        if not pdf_path.exists():
            raise FileNotFoundError(f"Missing PDF: {pdf_path}")

        doc = pymupdf.open(pdf_path)
        cur_section = "Corporate Overview"
        cur_basis = "other"

        page_units = 0
        spreads_split = 0
        file_chunks = 0
        low_trust_count = 0
        null_printed = 0
        spot_checks: list[dict] = []

        step = max(1, len(doc) // 10)
        sample_pages = {min(len(doc), 1 + k * step) for k in range(10)}

        for pdf_page, page in enumerate(doc, start=1):
            rect = page.rect
            is_spread = rect.width > 1.3 * rect.height
            if is_spread:
                spreads_split += 1
                halves = [
                    ("L", [0.0, 0.0, round(rect.width / 2.0, 2), round(rect.height, 2)]),
                    ("R", [round(rect.width / 2.0, 2), 0.0, round(rect.width, 2), round(rect.height, 2)]),
                ]
            else:
                halves = [("", None)]

            for half, clip in halves:
                page_units += 1
                clip_rect = pymupdf.Rect(*clip) if clip else None
                raw_text = page.get_text("text", clip=clip_rect, sort=False)
                printed_page = detect_printed_page(raw_text)
                if printed_page is None:
                    null_printed += 1

                cur_section, cur_basis = detect_section_and_basis(raw_text, cur_section, cur_basis)

                page_basis = cur_basis
                head_low = "\n".join(raw_text.splitlines()[:6]).lower()
                if "consolidated statement" in head_low or "consolidated financial" in head_low:
                    page_basis = "consolidated"
                elif "standalone statement" in head_low or "standalone financial" in head_low:
                    page_basis = "standalone"

                parts = split_page_unit(raw_text)
                if not parts:
                    parts = [raw_text.strip() or "[EMPTY PAGE]"]

                for idx, part in enumerate(parts, start=1):
                    chunk_type, low_trust = classify_chunk(part)
                    if low_trust:
                        low_trust_count += 1
                    chunk_id = f"{meta['code']}-fy26-p{pdf_page:04d}{half}-c{idx:02d}"
                    rec = {
                        "chunk_id": chunk_id,
                        "company": meta["company"],
                        "report": meta["report"],
                        "fiscal_year": meta["fiscal_year"],
                        "pdf_file": meta["pdf_file"],
                        "pdf_page": pdf_page,
                        "half": half,
                        "clip": clip,
                        "printed_page": printed_page,
                        "section": cur_section,
                        "basis": page_basis,
                        "chunk_type": chunk_type,
                        "low_trust": low_trust,
                        "text": part,
                        "text_norm": normalise(part),
                    }
                    all_chunks.append(rec)
                    file_chunks += 1

                if pdf_page in sample_pages and len(spot_checks) < 10 and half in ("", "L"):
                    preview = " ".join(raw_text.split())[:80]
                    spot_checks.append(
                        {
                            "pdf_page": pdf_page,
                            "half": half or "-",
                            "printed_page": printed_page or "null",
                            "section": cur_section,
                            "preview": preview,
                        }
                    )

        report_stats.append(
            {
                "company": meta["company"],
                "pdf_file": meta["pdf_file"],
                "pdf_pages": len(doc),
                "page_units": page_units,
                "spreads_split": spreads_split,
                "chunks": file_chunks,
                "low_trust": low_trust_count,
                "null_printed": null_printed,
                "spot_checks": spot_checks,
            }
        )

    with OUT_CHUNKS.open("w", encoding="utf-8") as f:
        for row in all_chunks:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    sha1 = hashlib.sha1(OUT_CHUNKS.read_bytes()).hexdigest()

    lines = [
        "# Ingestion Report",
        "",
        f"- Output: `{OUT_CHUNKS.relative_to(ROOT)}` (`{len(all_chunks)}` chunks, SHA1 `{sha1}`)",
        "",
        "## Summary per File",
        "",
        "| Company | PDF File | PDF Pages | Page Units | Spreads Split | Chunks | Low-Trust | Null Printed Page |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for st in report_stats:
        lines.append(
            f"| {st['company']} | {st['pdf_file']} | {st['pdf_pages']} | {st['page_units']} | "
            f"{st['spreads_split']} | {st['chunks']} | {st['low_trust']} | {st['null_printed']} |"
        )

    for st in report_stats:
        lines.extend(
            [
                "",
                f"## Spot Checks — {st['company']} (`{st['pdf_file']}`)",
                "",
                "| PDF Page | Half | Printed Page Detected | Section | Preview | OK? |",
                "|---:|:---:|:---:|---|---|---|",
            ]
        )
        for sc in st["spot_checks"]:
            prev = sc["preview"].replace("|", "/")
            lines.append(
                f"| {sc['pdf_page']} | {sc['half']} | {sc['printed_page']} | {sc['section']} | {prev} | [ ] |"
            )

    OUT_REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"total_chunks": len(all_chunks), "sha1": sha1, "stats": report_stats}


if __name__ == "__main__":
    res = build_all()
    print(f"Built {res['total_chunks']} chunks | SHA1: {res['sha1']}")
    for st in res["stats"]:
        print(
            f"  {st['company']}: pages={st['pdf_pages']}, units={st['page_units']}, "
            f"spreads={st['spreads_split']}, chunks={st['chunks']}, "
            f"low_trust={st['low_trust']}, null_printed={st['null_printed']}"
        )
