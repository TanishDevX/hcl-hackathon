"""Hybrid page search: BM25 + Qwen3 vectors, fused with Reciprocal Rank Fusion, filtered per company."""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from rank_bm25 import BM25Okapi

from report_comparator import config
from report_comparator.retrieval import index
from report_comparator.retrieval.ingest import load_chunks

_STOP = set(
    "a an and are as at be been by did do does for from had has have how in into is it its of on or "
    "per s that the their this to was were what when where which who will with year much many".split()
)


@dataclass
class Hit:
    id: str
    company: str
    report: str
    file: str
    page: int
    text: str
    cos: float      # cosine similarity to the query (used by the first gate)
    rrf: float      # fused rank score (used only for ordering)


def tokens(text: str) -> list[str]:
    text = re.sub(r"(?<=\d),(?=\d)", "", text.lower())
    return [t for t in re.findall(r"[a-z]+|\d+(?:\.\d+)?", text) if t not in _STOP]


@lru_cache(maxsize=1)
def _corpus():
    chunks = load_chunks()
    per_company = {}
    for company in config.COMPANIES:
        rows = [c for c in chunks if c["company"] == company]
        per_company[company] = (rows, BM25Okapi([tokens(c["text"]) for c in rows]))
    return per_company


def rrf(rankings: list[list[str]], k: int = config.RRF_K) -> dict[str, float]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, key in enumerate(ranking, start=1):
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
    return scores


def search(query: str, company: str, k: int = config.TOP_K, mode: str = "hybrid") -> list[Hit]:
    """Top-k pages of one company's report. mode: hybrid | bm25 | vector."""
    rows, bm25 = _corpus()[company]
    by_id = {c["id"]: c for c in rows}
    q_vec = index.embed_query(query)
    col = index.client().get_collection(index.COLLECTION)
    res = col.query(query_embeddings=[q_vec], n_results=min(config.CANDIDATES, len(rows)),
                    where={"company": company})
    vector_ids = res["ids"][0]
    cos = {i: 1.0 - d for i, d in zip(res["ids"][0], res["distances"][0])}

    scores = bm25.get_scores(tokens(query))
    order = np.argsort(scores)[::-1][:config.CANDIDATES]
    bm25_ids = [rows[i]["id"] for i in order if scores[i] > 0]

    rankings = {"hybrid": [vector_ids, bm25_ids], "bm25": [bm25_ids], "vector": [vector_ids]}[mode]
    fused = rrf(rankings)
    top = sorted(fused, key=fused.get, reverse=True)[:k]

    # Pages found only by BM25 still need a cosine score.
    missing = [i for i in top if i not in cos]
    if missing:
        got = col.get(ids=missing, include=["embeddings"])
        for i, vec in zip(got["ids"], got["embeddings"]):
            cos[i] = float(np.dot(q_vec, vec))

    return [Hit(i, company, by_id[i]["report"], by_id[i]["file"], by_id[i]["page"], by_id[i]["text"],
                round(float(cos[i]), 4), fused[i]) for i in top]


def page_hit(company: str, page: int) -> Hit:
    """One known page as a hit, for pages chosen by something other than this query."""
    c = next(c for c in _corpus()[company][0] if c["page"] == page)
    return Hit(c["id"], company, c["report"], c["file"], page, c["text"], 0.0, 0.0)


def excerpt(text: str, query: str, max_chars: int) -> str:
    """The contiguous part of a long page that matches the query best (always a substring of the page)."""
    if len(text) <= max_chars:
        return text
    wanted = set(tokens(query))
    lines = text.split("\n")
    line_hits = [wanted & set(tokens(line)) for line in lines]
    line_nums = [len(re.findall(r"\d[\d,.]{2,}", line)) for line in lines]
    best, best_score = 0, -1.0
    for start in range(len(lines)):
        size, end, found, hits, nums = 0, start, set(), 0, 0
        while end < len(lines) and size + len(lines[end]) + 1 <= max_chars:
            size += len(lines[end]) + 1
            found |= line_hits[end]
            hits += len(line_hits[end])
            nums += line_nums[end]
            end += 1
        score = 10 * len(found) + hits + 0.1 * nums
        if score > best_score:
            best, best_score = start, score
        if end >= len(lines):
            break
    return "\n".join(lines[best:])[:max_chars]


def build_context(hits: list, query: str, budget: int) -> str:
    per_page = budget // max(len(hits), 1)
    return "\n\n".join(
        f"[Source {i}] {h.company} | {h.report} | PDF page {h.page}\n{excerpt(h.text, query, per_page)}"
        for i, h in enumerate(hits, start=1)
    )
