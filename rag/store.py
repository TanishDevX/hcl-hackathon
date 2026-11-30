"""Hybrid vector + BM25 store (WEAVIATE_MODE=local fallback, cloud, or embedded)."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Optional

import numpy as np
from rank_bm25 import BM25Okapi

import config
from ingest.normalise import normalise
from rag.embed import load_chunks_raw, load_embeddings

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9_]+(?:\.[a-z0-9_]+)?")


def tokenise(text_norm: str) -> list[str]:
    """Tokenise already-normalised text for BM25."""
    return _TOKEN_RE.findall(text_norm)


class LocalHybridStore:
    """In-process hybrid store: rank_bm25 over text_norm + numpy cosine over embeddings.npy + RRF."""

    def __init__(
        self,
        chunks_path: Path = config.CHUNKS_PATH,
        emb_path: Path = config.EMBEDDINGS_PATH,
        manifest_path: Path = config.MANIFEST_PATH,
    ) -> None:
        self.chunks_path = chunks_path
        self.emb_path = emb_path
        self.manifest_path = manifest_path

        self.chunks: list[dict] = load_chunks_raw(chunks_path)
        self.id_to_row: dict[str, int] = {ch["chunk_id"]: i for i, ch in enumerate(self.chunks)}

        corpus_tokens = [tokenise(ch.get("text_norm") or normalise(ch.get("text", ""))) for ch in self.chunks]
        self.bm25 = BM25Okapi(corpus_tokens)

        self.embeddings: Optional[np.ndarray] = None
        if emb_path.exists() and manifest_path.exists():
            self.embeddings = load_embeddings(chunks_path, emb_path, manifest_path)
        else:
            logger.warning(
                "embeddings.npy / manifest.json not found at %s; running BM25-only local retrieval.",
                emb_path,
            )

    @property
    def has_vectors(self) -> bool:
        return self.embeddings is not None

    def get_chunk(self, chunk_id: str) -> Optional[dict]:
        row = self.id_to_row.get(chunk_id)
        return self.chunks[row] if row is not None else None

    def query_hybrid(
        self,
        query_norm: str,
        query_vec: Optional[np.ndarray] = None,
        company: Optional[str] = None,
        k: int = config.RETRIEVAL_TOP_K,
        alpha: float = config.RETRIEVAL_ALPHA,
        candidates: int = config.RETRIEVAL_CANDIDATES,
        bm25_extra_tokens: Optional[list[str]] = None,
    ) -> list[dict]:
        """Run BM25 + vector cosine + RRF (k=60). Returns [{chunk_id, rank, hybrid_score, cos}]."""
        n = len(self.chunks)
        if n == 0:
            return []

        if company:
            valid_rows = [i for i, ch in enumerate(self.chunks) if ch.get("company") == company]
        else:
            valid_rows = list(range(n))

        if not valid_rows:
            return []

        q_tokens = tokenise(query_norm)
        if bm25_extra_tokens:
            q_tokens = (q_tokens * 2) + bm25_extra_tokens

        bm25_scores = self.bm25.get_scores(q_tokens) if q_tokens else np.zeros(n, dtype=np.float64)
        valid_arr = np.array(valid_rows, dtype=np.int64)
        bm25_sub = bm25_scores[valid_arr]
        bm25_order = valid_arr[np.argsort(-bm25_sub, kind="mergesort")][:candidates]
        bm25_ranks = {int(row): r + 1 for r, row in enumerate(bm25_order) if bm25_scores[row] > 0}

        cos_all: Optional[np.ndarray] = None
        vec_ranks: dict[int, int] = {}
        if self.embeddings is not None and query_vec is not None:
            cos_all = self.embeddings @ query_vec.astype(np.float32)
            cos_sub = cos_all[valid_arr]
            vec_order = valid_arr[np.argsort(-cos_sub, kind="mergesort")][:candidates]
            vec_ranks = {int(row): r + 1 for r, row in enumerate(vec_order)}

        pool = set(bm25_ranks.keys()) | set(vec_ranks.keys())
        if not pool:
            # Fallback to top BM25 order even if scores are 0
            pool = set(int(r) for r in bm25_order[:k])

        rrf_k = config.RETRIEVAL_RRF_K
        prefer_consolidated = "standalone" not in query_norm
        scored: list[tuple[float, int]] = []
        for row in pool:
            if vec_ranks and bm25_ranks:
                s_bm25 = (1.0 - alpha) / (rrf_k + bm25_ranks[row]) if row in bm25_ranks else 0.0
                s_vec = alpha / (rrf_k + vec_ranks[row]) if row in vec_ranks else 0.0
                score = s_bm25 + s_vec
            elif vec_ranks:
                score = 1.0 / (rrf_k + vec_ranks[row]) if row in vec_ranks else 0.0
            else:
                score = 1.0 / (rrf_k + bm25_ranks[row]) if row in bm25_ranks else 0.0
            if prefer_consolidated:
                basis = self.chunks[row].get("basis")
                if basis == "consolidated":
                    score *= 1.15
                elif basis == "standalone":
                    score *= 0.85
            scored.append((score, row))

        scored.sort(key=lambda item: (-item[0], item[1]))
        top = scored[:k]

        results: list[dict] = []
        for rank_idx, (h_score, row) in enumerate(top, start=1):
            cos_val = float(cos_all[row]) if cos_all is not None else 0.0
            results.append(
                {
                    "chunk_id": self.chunks[row]["chunk_id"],
                    "rank": rank_idx,
                    "hybrid_score": round(float(h_score), 6),
                    "cos": round(cos_val, 6),
                }
            )
        return results


def _connect_weaviate():
    """Connect to Weaviate per config.WEAVIATE_MODE (cloud or embedded)."""
    import weaviate
    from weaviate.classes.init import Auth

    if config.WEAVIATE_MODE == "cloud":
        if not config.WEAVIATE_URL or not config.WEAVIATE_API_KEY:
            raise ValueError("WEAVIATE_URL and WEAVIATE_API_KEY must be set for WEAVIATE_MODE=cloud")
        return weaviate.connect_to_weaviate_cloud(
            cluster_url=config.WEAVIATE_URL,
            auth_credentials=Auth.api_key(config.WEAVIATE_API_KEY),
        )
    if config.WEAVIATE_MODE == "embedded":
        return weaviate.connect_to_embedded()
    raise ValueError(f"Weaviate client requested for mode={config.WEAVIATE_MODE}")


def build_weaviate_index() -> int:
    """Create Chunk collection in Weaviate and batch-import chunks + embeddings."""
    from weaviate.classes.config import Configure, DataType, Property
    from weaviate.util import generate_uuid5

    chunks = load_chunks_raw()
    embeddings = load_embeddings()
    if len(chunks) != len(embeddings):
        raise ValueError(f"Chunk count {len(chunks)} != embedding count {len(embeddings)}")

    client = _connect_weaviate()
    try:
        if client.collections.exists("Chunk"):
            client.collections.delete("Chunk")

        collection = client.collections.create(
            name="Chunk",
            vector_config=Configure.Vectors.self_provided(),
            properties=[
                Property(name="chunk_id", data_type=DataType.TEXT),
                Property(name="company", data_type=DataType.TEXT),
                Property(name="report", data_type=DataType.TEXT),
                Property(name="fiscal_year", data_type=DataType.TEXT),
                Property(name="pdf_file", data_type=DataType.TEXT),
                Property(name="pdf_page", data_type=DataType.INT),
                Property(name="half", data_type=DataType.TEXT),
                Property(name="printed_page", data_type=DataType.TEXT),
                Property(name="section", data_type=DataType.TEXT),
                Property(name="basis", data_type=DataType.TEXT),
                Property(name="chunk_type", data_type=DataType.TEXT),
                Property(name="low_trust", data_type=DataType.BOOL),
                Property(name="text", data_type=DataType.TEXT),
                Property(name="text_norm", data_type=DataType.TEXT),
            ],
        )

        with collection.batch.fixed_size(batch_size=100) as batch:
            for ch, vec in zip(chunks, embeddings):
                props = {
                    "chunk_id": ch["chunk_id"],
                    "company": ch["company"],
                    "report": ch["report"],
                    "fiscal_year": ch.get("fiscal_year", ""),
                    "pdf_file": ch["pdf_file"],
                    "pdf_page": int(ch["pdf_page"]),
                    "half": ch.get("half") or "",
                    "printed_page": ch.get("printed_page") or "",
                    "section": ch.get("section") or "",
                    "basis": ch.get("basis") or "",
                    "chunk_type": ch.get("chunk_type") or "",
                    "low_trust": bool(ch.get("low_trust", False)),
                    "text": ch["text"],
                    "text_norm": ch["text_norm"],
                }
                batch.add_object(
                    properties=props,
                    uuid=generate_uuid5(ch["chunk_id"]),
                    vector=vec.tolist(),
                )

        if collection.batch.failed_objects:
            raise RuntimeError(f"Weaviate batch import had {len(collection.batch.failed_objects)} failures")

        agg = collection.aggregate.over_all(total_count=True)
        total = agg.total_count
        if total != len(chunks):
            raise RuntimeError(f"Weaviate count mismatch: {total} != {len(chunks)}")
        return total
    finally:
        client.close()


_STORE: Optional[LocalHybridStore] = None


def get_store(reload: bool = False) -> LocalHybridStore:
    """Return cached LocalHybridStore singleton."""
    global _STORE
    if _STORE is None or reload:
        _STORE = LocalHybridStore()
    return _STORE


def get_chunk(chunk_id: str) -> Optional[dict]:
    """Lookup a chunk dict by chunk_id."""
    return get_store().get_chunk(chunk_id)


def build_index() -> dict:
    """Build index for configured WEAVIATE_MODE."""
    if config.WEAVIATE_MODE in ("cloud", "embedded"):
        try:
            count = build_weaviate_index()
            return {"mode": config.WEAVIATE_MODE, "count": count}
        except Exception as exc:
            logger.warning("Weaviate mode %s failed (%s); falling back to local index.", config.WEAVIATE_MODE, exc)

    store = get_store(reload=True)
    return {
        "mode": "local",
        "count": len(store.chunks),
        "has_vectors": store.has_vectors,
    }


if __name__ == "__main__":
    info = build_index()
    print(f"Index ready: {info}")
