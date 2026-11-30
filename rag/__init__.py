"""RAG package for Qwen3 embeddings, hybrid retrieval, evidence gate, and grounded answering."""

from rag.answer import answer, warm
from rag.gate import gate
from rag.retrieve import retrieve

__all__ = ["answer", "gate", "retrieve", "warm"]
