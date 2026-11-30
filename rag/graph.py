"""LangGraph RAG agent: scope -> retrieve -> gate -> generate (Qwen3 plain text) -> verify | extractive | refuse."""

from __future__ import annotations

import re
from typing import Any, Optional, TypedDict

from langchain_core.documents import Document
from langgraph.graph import END, START, StateGraph

from ingest.normalise import normalise
from rag.gate import _extract_content_terms, _synonym_group, evidence_gate, scope_check
from rag.llm import complete_text, llm_configured, strip_thinking
from rag.retrieve import retrieve
from rag.store import get_chunk, tokenise

_NUMERIC_Q_RE = re.compile(
    r"\b(?:how\s+much|how\s+many|revenue|turnover|income|profit|pat|ebit|margin|headcount|"
    r"employees|workforce|attrition|growth|crore|lakh|percent|percentage|%)\b",
    re.I,
)
_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_CITE_REF_RE = re.compile(r"\[(\d+)\]")

_SYSTEM_PROMPT = (
    "You are a grounded financial QA assistant for FY2025-26 annual reports of TCS, Infosys, and HCLTech.\n"
    "Rules:\n"
    "1. Answer ONLY from the numbered sources provided below.\n"
    "2. Put [n] after every sentence that uses source n (for example: ... [1].).\n"
    "3. Copy all numbers and units verbatim from the sources (do not round or convert units). Never write page numbers.\n"
    "4. If the sources do not contain the answer, reply exactly NOT_FOUND.\n"
    "5. Output plain text only (no JSON, no markdown code blocks)."
)


class RAGState(TypedDict, total=False):
    question: str
    company: Optional[str]
    use_llm: bool
    years: list[str]
    hits: list[dict]
    docs: list[Document]
    accepted_docs: list[Document]
    gate: dict
    draft: Optional[str]
    citations: list[dict]
    mode: str
    status: str
    reason: str


def _split_candidates(text: str) -> list[str]:
    """Split chunk text into verbatim candidate spans (sentences or short table-line groups)."""
    spans: list[str] = []
    for para in re.split(r"\n{2,}", text):
        para = para.strip()
        if not para:
            continue
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", para) if s.strip()]
        for s in sents:
            if len(s) <= 320 and s in text:
                spans.append(s)
            else:
                lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
                for i in range(len(lines)):
                    if lines[i] in text:
                        spans.append(lines[i])
                    if i + 1 < len(lines):
                        combined = f"{lines[i]}\n{lines[i + 1]}"
                        if len(combined) <= 280 and combined in text:
                            spans.append(combined)
        lines = [ln.strip() for ln in para.splitlines() if ln.strip()]
        if len(lines) > 1:
            for i in range(len(lines)):
                for win in (2, 3):
                    if i + win <= len(lines):
                        snippet = "\n".join(lines[i : i + win])
                        if len(snippet) <= 280 and snippet not in spans and snippet in text:
                            spans.append(snippet)

    seen: set[str] = set()
    out: list[str] = []
    for sp in spans:
        if sp not in seen and sp in text:
            seen.add(sp)
            out.append(sp)
    return out


def _score_span(span: str, content_terms: list[str], prefer_numbers: bool) -> tuple[float, int]:
    span_norm = normalise(span)
    span_tokens = set(tokenise(span_norm))
    overlap = 0
    for term in content_terms:
        alts = _synonym_group(term)
        if any(alt in span_tokens or alt in span_norm for alt in alts):
            overlap += 1
    has_num = 1 if (prefer_numbers and re.search(r"\d", span)) else 0
    len_bonus = 0.2 if len(span) >= 25 else 0.0
    return (overlap + 0.5 * has_num + len_bonus, len(span))


def _best_quote_for_chunk(ch: dict, query_or_answer: str) -> str:
    """Pick the best verbatim substring from ch['text'] matching query_or_answer."""
    terms = _extract_content_terms(normalise(query_or_answer))
    prefer_nums = bool(_NUMERIC_Q_RE.search(query_or_answer) or re.search(r"\d", query_or_answer))
    candidates = _split_candidates(ch["text"])
    if candidates:
        best = max(candidates, key=lambda sp: _score_span(sp, terms, prefer_nums))
        if best in ch["text"]:
            return best
    for ln in ch["text"].splitlines():
        s = ln.strip()
        if s and s in ch["text"]:
            return s
    return ch["text"][:200]


def _build_citation(ch: dict, quote: str) -> dict:
    return {
        "chunk_id": ch["chunk_id"],
        "company": ch["company"],
        "report": ch["report"],
        "fiscal_year": ch.get("fiscal_year", "FY2025-26"),
        "pdf_file": ch["pdf_file"],
        "pdf_page": ch["pdf_page"],
        "printed_page": ch.get("printed_page"),
        "half": ch.get("half", ""),
        "quote": quote,
    }


def _extractive_synthesize(question: str, gate_result: dict) -> tuple[str, list[dict]]:
    """Build deterministic extractive answer and verbatim citations from accepted chunks."""
    accepted_ids = gate_result.get("accepted_chunk_ids", [])
    content_terms = _extract_content_terms(normalise(question))
    prefer_numbers = bool(_NUMERIC_Q_RE.search(question))

    passed_companies = gate_result.get("passed_companies") or []
    chunks = [get_chunk(cid) for cid in accepted_ids]
    chunks = [c for c in chunks if c is not None]

    selected: list[tuple[dict, str]] = []
    if len(passed_companies) > 1:
        for comp in passed_companies:
            comp_chunks = [c for c in chunks if c["company"] == comp]
            best_pair: Optional[tuple[float, dict, str]] = None
            for ch in comp_chunks:
                for sp in _split_candidates(ch["text"]):
                    sc, _ = _score_span(sp, content_terms, prefer_numbers)
                    if best_pair is None or sc > best_pair[0]:
                        best_pair = (sc, ch, sp)
            if best_pair is not None:
                selected.append((best_pair[1], best_pair[2]))
    else:
        scored_spans: list[tuple[float, int, dict, str]] = []
        for rank_idx, ch in enumerate(chunks):
            for sp in _split_candidates(ch["text"]):
                sc, _ = _score_span(sp, content_terms, prefer_numbers)
                scored_spans.append((sc, -rank_idx, ch, sp))
        scored_spans.sort(key=lambda item: (item[0], item[1]), reverse=True)

        used_cids: set[str] = set()
        for _, _, ch, sp in scored_spans:
            if ch["chunk_id"] in used_cids:
                continue
            selected.append((ch, sp))
            used_cids.add(ch["chunk_id"])
            if len(selected) >= 3 or (len(selected) >= 2 and len(chunks) > 1):
                break
        if not selected and chunks:
            ch = chunks[0]
            selected.append((ch, _best_quote_for_chunk(ch, question)))

    parts: list[str] = []
    citations: list[dict] = []
    for ch, quote in selected[:3]:
        page_label = ch.get("printed_page") or str(ch["pdf_page"])
        clean_quote = re.sub(r"\s+", " ", quote).strip()
        parts.append(f"{ch['company']} ({ch['report']}, p. {page_label}): {clean_quote}")
        citations.append(_build_citation(ch, quote))

    for comp in gate_result.get("missing_companies") or []:
        parts.append(f"Not found in the reports for {comp}.")

    return " ".join(parts), citations


def _numbers_grounded(answer_text: str, cited_chunks: list[dict]) -> tuple[bool, Optional[str]]:
    """Verify every number in answer_text (with [n] stripped) appears in cited chunks' text_norm."""
    no_refs = _CITE_REF_RE.sub("", answer_text)
    ans_norm = normalise(no_refs)
    combined_norm = " ".join(ch.get("text_norm", "") for ch in cited_chunks)
    combined_tokens = set(tokenise(combined_norm))

    for num_str in _NUMBER_RE.findall(ans_norm):
        variants = {num_str}
        if num_str.endswith(".0"):
            variants.add(num_str[:-2])
        if num_str == "2026":
            variants.add("fy2025_26")
        elif num_str == "2025":
            variants.update({"fy2024_25", "fy2025_26"})
        elif num_str == "2024":
            variants.add("fy2024_25")

        if not any(v in combined_tokens or v in combined_norm for v in variants):
            return False, f"ungrounded_number:{num_str}"
    return True, None


def _node_scope(state: RAGState) -> dict[str, Any]:
    g = scope_check(state["question"])
    return {
        "gate": g,
        "years": g["signals"].get("years_in_question", []),
        "reason": g["reason"],
    }


def _route_after_scope(state: RAGState) -> str:
    return "retrieve" if state["gate"].get("passed") else "refuse"


def _node_retrieve(state: RAGState) -> dict[str, Any]:
    hits = retrieve(state["question"], company=state.get("company"))
    docs: list[Document] = []
    for h in hits:
        ch = get_chunk(h["chunk_id"])
        if not ch:
            continue
        docs.append(
            Document(
                page_content=ch["text"],
                metadata={
                    "chunk_id": ch["chunk_id"],
                    "company": ch["company"],
                    "report": ch["report"],
                    "fiscal_year": ch.get("fiscal_year", "FY2025-26"),
                    "pdf_page": ch["pdf_page"],
                    "printed_page": ch.get("printed_page"),
                    "half": ch.get("half", ""),
                    "section": ch.get("section", ""),
                    "basis": ch.get("basis", ""),
                    "low_trust": ch.get("low_trust", False),
                    "text_norm": ch.get("text_norm", ""),
                    "rank": h["rank"],
                    "hybrid_score": h["hybrid_score"],
                    "cos": h["cos"],
                },
            )
        )
    return {"hits": hits, "docs": docs}


def _node_gate(state: RAGState) -> dict[str, Any]:
    g = evidence_gate(state["question"], state.get("hits", []))
    accepted_set = set(g.get("accepted_chunk_ids", []))
    accepted_docs = [d for d in state.get("docs", []) if d.metadata["chunk_id"] in accepted_set]
    return {"gate": g, "accepted_docs": accepted_docs, "reason": g["reason"]}


def _route_after_gate(state: RAGState) -> str:
    if not state["gate"].get("passed"):
        return "refuse"
    if state.get("use_llm", True) and llm_configured():
        return "generate"
    return "extractive"


def _node_refuse(state: RAGState) -> dict[str, Any]:
    return {
        "status": "not_found",
        "draft": "Not found in the reports.",
        "citations": [],
        "mode": "extractive",
        "reason": state["gate"].get("reason", "Refused by gate."),
    }


def _node_generate(state: RAGState) -> dict[str, Any]:
    accepted_docs = state.get("accepted_docs", [])
    source_blocks: list[str] = []
    for idx, doc in enumerate(accepted_docs, start=1):
        meta = doc.metadata
        source_blocks.append(f"[{idx}] ({meta['company']}, PDF p.{meta['pdf_page']}) {doc.page_content}")

    user_prompt = (
        f"Question: {state['question']}\n\n"
        "Sources:\n\n"
        + "\n\n".join(source_blocks)
    )
    raw = complete_text(_SYSTEM_PROMPT, user_prompt)
    return {"draft": raw}


def _node_verify(state: RAGState) -> dict[str, Any]:
    g = state["gate"]
    accepted_docs = state.get("accepted_docs", [])
    draft = strip_thinking(state.get("draft") or "")

    def _reject(reason: str) -> dict[str, Any]:
        g["signals"]["llm_rejected"] = reason
        return {"status": "verify_failed", "reason": reason}

    if not draft:
        return _reject("llm_empty_or_timeout")

    if draft.strip().upper() == "NOT_FOUND" or (
        draft.strip().upper().startswith("NOT_FOUND") and not _CITE_REF_RE.search(draft)
    ):
        covs = [g["signals"]["coverage_by_chunk"].get(d.metadata["chunk_id"], 0.0) for d in accepted_docs]
        if max(covs, default=0.0) < 0.5:
            return {
                "status": "not_found",
                "draft": "Not found in the reports.",
                "citations": [],
                "mode": "llm",
                "reason": "Model returned NOT_FOUND with weak gate coverage.",
            }
        return _reject("llm_not_found_strong_gate")

    refs = [int(m) for m in _CITE_REF_RE.findall(draft)]
    if not refs:
        return _reject("missing_source_citation_marker")
    if any(r < 1 or r > len(accepted_docs) for r in refs):
        return _reject("citation_index_out_of_range")

    cited_indices = list(dict.fromkeys(refs))
    cited_chunks: list[dict] = []
    citations: list[dict] = []
    for idx in cited_indices:
        doc = accepted_docs[idx - 1]
        ch = get_chunk(doc.metadata["chunk_id"])
        if not ch:
            return _reject("cited_chunk_missing")
        cited_chunks.append(ch)
        quote = _best_quote_for_chunk(ch, f"{state['question']} {draft}")
        citations.append(_build_citation(ch, quote))

    ok_nums, num_err = _numbers_grounded(draft, cited_chunks)
    if not ok_nums:
        return _reject(num_err or "ungrounded_number")

    final_draft = draft.strip()
    for comp in g.get("missing_companies") or []:
        notice = f"Not found in the reports for {comp}."
        if notice.lower() not in final_draft.lower():
            final_draft = f"{final_draft} {notice}"

    return {
        "status": "answered",
        "draft": final_draft,
        "citations": citations,
        "mode": "llm",
        "reason": "Verified LLM answer.",
    }


def _route_after_verify(state: RAGState) -> str:
    return "extractive" if state.get("status") == "verify_failed" else "end"


def _node_extractive(state: RAGState) -> dict[str, Any]:
    ans_text, cites = _extractive_synthesize(state["question"], state["gate"])
    return {
        "status": "answered",
        "draft": ans_text,
        "citations": cites,
        "mode": "extractive",
        "reason": state.get("reason") or "Extractive fallback.",
    }


def build_rag_graph():
    """Compile the LangGraph RAG workflow per fix_B.md §3."""
    graph = StateGraph(RAGState)
    graph.add_node("scope", _node_scope)
    graph.add_node("retrieve", _node_retrieve)
    graph.add_node("gate", _node_gate)
    graph.add_node("generate", _node_generate)
    graph.add_node("verify", _node_verify)
    graph.add_node("extractive", _node_extractive)
    graph.add_node("refuse", _node_refuse)

    graph.add_edge(START, "scope")
    graph.add_conditional_edges(
        "scope",
        _route_after_scope,
        {"retrieve": "retrieve", "refuse": "refuse"},
    )
    graph.add_edge("retrieve", "gate")
    graph.add_conditional_edges(
        "gate",
        _route_after_gate,
        {"refuse": "refuse", "generate": "generate", "extractive": "extractive"},
    )
    graph.add_edge("generate", "verify")
    graph.add_conditional_edges(
        "verify",
        _route_after_verify,
        {"end": END, "extractive": "extractive"},
    )
    graph.add_edge("refuse", END)
    graph.add_edge("extractive", END)
    return graph.compile()


_GRAPH = None


def get_graph():
    """Return cached compiled LangGraph RAG workflow."""
    global _GRAPH
    if _GRAPH is None:
        _GRAPH = build_rag_graph()
    return _GRAPH
