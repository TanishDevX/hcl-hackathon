"""Evidence gate (G1-G6) for grounded RAG answering and calibrated refusals."""

from __future__ import annotations

import re
from typing import Optional

import config
from ingest.normalise import SYNONYMS, normalise
from rag.retrieve import detect_companies
from rag.store import get_chunk, get_store, tokenise

OUT_OF_SCOPE_COMPANIES: list[tuple[str, re.Pattern[str]]] = [
    ("Wipro", re.compile(r"\bwipro\b", re.I)),
    ("Tech Mahindra", re.compile(r"\btech\s*mahindra\b", re.I)),
    ("LTIMindtree", re.compile(r"\b(?:ltimindtree|lti\s*mindtree|mindtree|l&t\s*infotech)\b", re.I)),
    ("Accenture", re.compile(r"\baccenture\b", re.I)),
    ("Cognizant", re.compile(r"\bcognizant\b", re.I)),
    ("Capgemini", re.compile(r"\bcapgemini\b", re.I)),
    ("Mphasis", re.compile(r"\bmphasis\b", re.I)),
    ("Persistent Systems", re.compile(r"\bpersistent(?:\s+systems)?\b", re.I)),
    ("Coforge", re.compile(r"\bcoforge\b", re.I)),
    ("IBM", re.compile(r"\bibm\b", re.I)),
    ("Oracle", re.compile(r"\boracle\b", re.I)),
    ("SAP", re.compile(r"\bsap\b", re.I)),
    ("Deloitte", re.compile(r"\bdeloitte\b", re.I)),
    ("Reliance", re.compile(r"\breliance\b", re.I)),
    ("Google", re.compile(r"\bgoogle\b", re.I)),
    ("Microsoft", re.compile(r"\bmicrosoft\b", re.I)),
    ("Amazon", re.compile(r"\bamazon\b", re.I)),
    ("Nvidia", re.compile(r"\bnvidia\b", re.I)),
]

# G2 prediction / investment advice patterns (explicitly does NOT block "outlook" or "guidance")
_PREDICTION_RE = re.compile(
    r"(?:"
    r"\bpredict(?:ion|s|ed|ing)?\b"
    r"|\bforecast(?:s|ed|ing)?\b"
    r"|\bprojection(?:s)?\b"
    r"|\btarget\s+price\b"
    r"|\bwill\s+.*\s+be\b"
    r"|\bnext\s+year\b"
    r"|\bshould\s+i\s+(?:buy|sell|invest)\b"
    r"|\bfy\s*[-/]?\s*(?:2026\s*[-–—/]\s*(?:20)?27|2027|27)\b"
    r"|\b2026\s*[-–—]\s*(?:20)?27\b"
    r"|\b20(?:2[7-9]|3\d)\b"
    r")",
    re.IGNORECASE,
)

_YEAR_TOKEN_RE = re.compile(r"\b(fy20\d{2}_\d{2}|20(?:1\d|2\d|3\d))\b", re.IGNORECASE)

_STOPWORDS = {
    "what", "was", "were", "which", "who", "whom", "whose", "when", "where", "why", "how",
    "the", "a", "an", "of", "in", "on", "at", "to", "for", "from", "by", "with", "as",
    "and", "or", "is", "are", "be", "been", "being", "did", "do", "does", "has", "have",
    "had", "its", "their", "they", "this", "that", "these", "those", "much", "many",
    "tell", "me", "give", "show", "list", "compare", "between", "versus", "vs",
    "company", "companies", "report", "reports", "annual", "integrated", "figure", "figures",
    "number", "total", "per", "during", "over", "under", "into", "about",
    "tcs", "tata", "consultancy", "services", "infosys", "infy", "hcltech", "hcl", "technologies", "tech",
}


def _synonym_group(term: str) -> set[str]:
    """Return canonical + synonym tokens associated with a content term."""
    group = {term}
    for key, syns in SYNONYMS.items():
        forms = [key] + list(syns)
        form_tokens: set[str] = set()
        for f in forms:
            form_tokens.update(tokenise(normalise(f)))
        if term in form_tokens:
            group.update(form_tokens)
    return group


def _extract_content_terms(question_norm: str) -> list[str]:
    tokens = tokenise(question_norm)
    terms: list[str] = []
    for tok in tokens:
        if tok in _STOPWORDS:
            continue
        if len(tok) <= 1 and not tok.isdigit():
            continue
        if tok not in terms:
            terms.append(tok)
    return terms


def _compute_coverage(content_terms: list[str], text_norm: str) -> float:
    if not content_terms:
        return 1.0
    chunk_tokens = set(tokenise(text_norm))
    matched = 0
    for term in content_terms:
        alts = _synonym_group(term)
        if any(alt in chunk_tokens or alt in text_norm for alt in alts):
            matched += 1
    return matched / len(content_terms)


def _year_present_in_text(year_tok: str, text_norm: str) -> bool:
    yt = year_tok.lower()
    if yt in text_norm:
        return True
    if yt == "2026" and "fy2025_26" in text_norm:
        return True
    if yt == "2025" and ("fy2024_25" in text_norm or "fy2025_26" in text_norm):
        return True
    if yt == "2024" and "fy2024_25" in text_norm:
        return True
    return False


def _detect_oos_companies(question: str) -> list[str]:
    return [name for name, pat in OUT_OF_SCOPE_COMPANIES if pat.search(question)]


def scope_check(question: str) -> dict:
    """Evaluate scope rules G1 (out-of-scope company) and G2 (prediction/advice/FY2026-27+)."""
    q_norm = normalise(question)
    companies = detect_companies(question)
    oos = _detect_oos_companies(question)
    years = list(dict.fromkeys(_YEAR_TOKEN_RE.findall(q_norm)))

    signals: dict = {
        "companies_in_question": companies,
        "out_of_scope_companies": oos,
        "years_in_question": years,
        "coverage_by_chunk": {},
        "cos_by_chunk": {},
        "has_vectors": False,
    }

    if oos and not companies:
        return {
            "passed": False,
            "rule": "G1",
            "reason": f"Out-of-scope company requested: {', '.join(oos)}.",
            "accepted_chunk_ids": [],
            "passed_companies": [],
            "missing_companies": oos,
            "signals": signals,
        }

    if _PREDICTION_RE.search(question) or "fy2026_27" in q_norm:
        return {
            "passed": False,
            "rule": "G2",
            "reason": "Prediction, target price, investment advice, or future FY2026-27+ query is out of scope.",
            "accepted_chunk_ids": [],
            "passed_companies": [],
            "missing_companies": companies,
            "signals": signals,
        }

    return {
        "passed": True,
        "rule": "PASS",
        "reason": "Scope check passed.",
        "accepted_chunk_ids": [],
        "passed_companies": companies,
        "missing_companies": [],
        "signals": signals,
    }


def evidence_gate(question: str, hits: list[dict], has_vectors: Optional[bool] = None) -> dict:
    """Evaluate evidence gate rules G3, G4, G5 given retrieved hits."""
    q_norm = normalise(question)
    companies = detect_companies(question)
    oos = _detect_oos_companies(question)
    years = list(dict.fromkeys(_YEAR_TOKEN_RE.findall(q_norm)))

    if has_vectors is None:
        try:
            has_vectors = get_store().has_vectors
        except Exception:
            has_vectors = any(float(h.get("cos", 0.0)) != 0.0 for h in hits)

    signals: dict = {
        "companies_in_question": companies,
        "out_of_scope_companies": oos,
        "years_in_question": years,
        "coverage_by_chunk": {},
        "cos_by_chunk": {},
        "has_vectors": bool(has_vectors),
    }

    content_terms = _extract_content_terms(q_norm)
    non_year_terms = [t for t in content_terms if not _YEAR_TOKEN_RE.fullmatch(t)]
    enriched_hits: list[tuple[dict, dict, float, float, float]] = []
    for h in hits:
        cid = h["chunk_id"]
        ch = get_chunk(cid)
        if not ch:
            continue
        text_norm = ch.get("text_norm", "")
        cov = _compute_coverage(content_terms, text_norm)
        non_year_cov = _compute_coverage(non_year_terms, text_norm) if non_year_terms else cov
        cos = float(h.get("cos", 0.0))
        signals["coverage_by_chunk"][cid] = round(cov, 4)
        signals["cos_by_chunk"][cid] = round(cos, 4)
        enriched_hits.append((h, ch, cov, cos, non_year_cov))

    # G3: any year named in question must appear (normalised) in an accepted topic-relevant chunk
    if years:
        year_ok_hits = [
            item
            for item in enriched_hits
            if not item[1].get("low_trust", False)
            and item[4] >= config.GATE_COVERAGE
            and (not has_vectors or item[3] >= config.GATE_COS)
            and all(_year_present_in_text(y, item[1].get("text_norm", "")) for y in years)
        ]
        if not year_ok_hits:
            return {
                "passed": False,
                "rule": "G3",
                "reason": f"Named year(s) {years} not found in retrieved topic-relevant chunks.",
                "accepted_chunk_ids": [],
                "passed_companies": [],
                "missing_companies": companies,
                "signals": signals,
            }

    def _chunk_passes(ch: dict, cov: float, cos: float, non_year_cov: float) -> bool:
        if ch.get("low_trust", False):
            return False
        if years and not all(_year_present_in_text(y, ch.get("text_norm", "")) for y in years):
            return False
        if cov < config.GATE_COVERAGE or (non_year_terms and non_year_cov < config.GATE_COVERAGE):
            return False
        if has_vectors and cos < config.GATE_COS:
            return False
        return True

    # G4 & G5: per target company check in top 5 hits (or top 5 per company)
    if companies:
        passed_companies: list[str] = []
        missing_companies: list[str] = list(oos)  # If an OOS company was mixed with ours, mark it missing
        accepted_ids: list[str] = []

        for comp in companies:
            comp_hits = [item for item in enriched_hits if item[1].get("company") == comp][:5]
            comp_passing = [item[0]["chunk_id"] for item in comp_hits if _chunk_passes(item[1], item[2], item[3], item[4])]
            if comp_passing:
                passed_companies.append(comp)
                for cid in comp_passing:
                    if cid not in accepted_ids:
                        accepted_ids.append(cid)
            else:
                missing_companies.append(comp)

        if not passed_companies:
            return {
                "passed": False,
                "rule": "G4",
                "reason": f"No non-low_trust chunk passed coverage>={config.GATE_COVERAGE}"
                + (f" & cos>={config.GATE_COS}" if has_vectors else "")
                + f" for {companies}.",
                "accepted_chunk_ids": [],
                "passed_companies": [],
                "missing_companies": missing_companies,
                "signals": signals,
            }

        rule = "G5" if missing_companies else "PASS"
        return {
            "passed": True,
            "rule": rule,
            "reason": "Evidence gate passed" + (f" (missing: {missing_companies})" if missing_companies else "."),
            "accepted_chunk_ids": accepted_ids,
            "passed_companies": passed_companies,
            "missing_companies": missing_companies,
            "signals": signals,
        }

    # No explicit company named: check top 5 hits overall
    top5 = enriched_hits[:5]
    accepted_ids = [item[0]["chunk_id"] for item in top5 if _chunk_passes(item[1], item[2], item[3], item[4])]
    if not accepted_ids:
        return {
            "passed": False,
            "rule": "G4",
            "reason": f"No non-low_trust chunk in top 5 met coverage>={config.GATE_COVERAGE}"
            + (f" & cos>={config.GATE_COS}." if has_vectors else "."),
            "accepted_chunk_ids": [],
            "passed_companies": [],
            "missing_companies": [],
            "signals": signals,
        }

    seen_companies = list(dict.fromkeys(get_chunk(cid)["company"] for cid in accepted_ids if get_chunk(cid)))
    return {
        "passed": True,
        "rule": "PASS",
        "reason": "Evidence gate passed.",
        "accepted_chunk_ids": accepted_ids,
        "passed_companies": seen_companies,
        "missing_companies": [],
        "signals": signals,
    }


def gate(question: str, hits: list[dict], has_vectors: Optional[bool] = None) -> dict:
    """Evaluate evidence gate rules G1-G6 in order. First failure wins."""
    sc = scope_check(question)
    if not sc["passed"]:
        return sc
    return evidence_gate(question, hits, has_vectors=has_vectors)
