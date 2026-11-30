"""Hybrid retrieval over FY2025-26 annual report chunks (PLAN.md §4.5 contract)."""

from __future__ import annotations

import re
from typing import Optional

import numpy as np

import config
from ingest.normalise import SYNONYMS, normalise
from rag.embed import embed_query
from rag.store import get_store, tokenise

COMPANY_ALIASES: list[tuple[str, re.Pattern[str]]] = [
    ("TCS", re.compile(r"\b(?:tcs|tata\s+consultancy(?:\s+services)?)\b", re.IGNORECASE)),
    ("Infosys", re.compile(r"\b(?:infosys|infy)\b", re.IGNORECASE)),
    ("HCLTech", re.compile(r"\b(?:hcl\s*tech|hcl\s+technologies|hcl)\b", re.IGNORECASE)),
]


def detect_companies(question: str) -> list[str]:
    """Detect target company names in order of appearance in question."""
    matches: list[tuple[int, str]] = []
    for canonical, pat in COMPANY_ALIASES:
        m = pat.search(question)
        if m:
            matches.append((m.start(), canonical))
    matches.sort(key=lambda item: item[0])
    return [c for _, c in matches]


def _expand_synonym_tokens(query_norm: str) -> list[str]:
    """Expand BM25 query tokens with ingest.normalise.SYNONYMS."""
    extra: list[str] = []
    q_tokens = set(tokenise(query_norm))
    for key, syns in SYNONYMS.items():
        key_tokens = tokenise(key)
        all_forms = [key] + list(syns)
        if any(tok in q_tokens for tok in key_tokens) or any(s in query_norm for s in syns):
            for form in all_forms:
                for tok in tokenise(normalise(form)):
                    if tok not in q_tokens and tok not in extra:
                        extra.append(tok)
    return extra


def retrieve(
    question: str,
    company: Optional[str] = None,
    k: int = config.RETRIEVAL_TOP_K,
    alpha: float = config.RETRIEVAL_ALPHA,
    *,
    company_filter: Optional[str] = None,
    top_k: Optional[int] = None,
) -> list[dict]:
    """Retrieve top-k chunks for `question`.

    Accepts both (company, k) and C's stub kwargs (company_filter, top_k).
    Returns list of dicts: {"chunk_id", "rank", "hybrid_score", "cos"}.
    """
    effective_company = company_filter if company_filter is not None else company
    effective_k = top_k if top_k is not None else k

    store = get_store()
    query_norm = normalise(question)
    extra_tokens = _expand_synonym_tokens(query_norm)

    query_vec: Optional[np.ndarray] = None
    if store.has_vectors:
        query_vec = embed_query(question)

    target_companies = [effective_company] if effective_company else detect_companies(question)

    if len(target_companies) == 1:
        return store.query_hybrid(
            query_norm=query_norm,
            query_vec=query_vec,
            company=target_companies[0],
            k=effective_k,
            alpha=alpha,
            candidates=config.RETRIEVAL_CANDIDATES,
            bm25_extra_tokens=extra_tokens,
        )

    if len(target_companies) > 1:
        per_k = max(4, (effective_k + len(target_companies) - 1) // len(target_companies) + 1)
        per_lists = [
            store.query_hybrid(
                query_norm=query_norm,
                query_vec=query_vec,
                company=comp,
                k=per_k,
                alpha=alpha,
                candidates=config.RETRIEVAL_CANDIDATES,
                bm25_extra_tokens=extra_tokens,
            )
            for comp in target_companies
        ]
        merged: list[dict] = []
        seen: set[str] = set()
        max_len = max((len(lst) for lst in per_lists), default=0)
        for idx in range(max_len):
            for lst in per_lists:
                if idx < len(lst):
                    hit = dict(lst[idx])
                    if hit["chunk_id"] not in seen:
                        seen.add(hit["chunk_id"])
                        merged.append(hit)
                        if len(merged) >= effective_k:
                            break
            if len(merged) >= effective_k:
                break
        for rank_idx, hit in enumerate(merged, start=1):
            hit["rank"] = rank_idx
        return merged

    return store.query_hybrid(
        query_norm=query_norm,
        query_vec=query_vec,
        company=None,
        k=effective_k,
        alpha=alpha,
        candidates=config.RETRIEVAL_CANDIDATES,
        bm25_extra_tokens=extra_tokens,
    )
