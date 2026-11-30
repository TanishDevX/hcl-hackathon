"""
rag/retrieve.py — owned by B.
Stub created by C during bootstrap. B will replace this with real hybrid search.
Contract: retrieve(query, company_filter, top_k) -> list[dict]
"""

from __future__ import annotations
from typing import Optional


def retrieve(
    query: str,
    company_filter: Optional[str] = None,
    top_k: int = 8,
) -> list[dict]:
    """
    Returns a ranked list of chunk dicts matching §4.1 schema.
    Stub always returns [].
    B: replace body only; keep signature and return type.
    """
    return []
