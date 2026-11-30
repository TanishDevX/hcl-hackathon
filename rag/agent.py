"""Backwards-compatible re-export of compiled LangGraph RAG agent."""

from rag.graph import RAGState, build_rag_graph, get_graph

get_agent = get_graph

__all__ = ["RAGState", "build_rag_graph", "get_agent", "get_graph"]
