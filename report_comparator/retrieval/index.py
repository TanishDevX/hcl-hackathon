"""Embed page chunks with Qwen3 and store them in ChromaDB. (BM25 is built in memory by search.py.)"""
from __future__ import annotations

import fcntl
import hashlib
import sys
import threading
from functools import lru_cache

import chromadb
from chromadb.config import Settings

from report_comparator import config
from report_comparator.retrieval.ingest import ingest, load_chunks

COLLECTION = "pages"


@lru_cache(maxsize=1)
def model():
    import torch
    from sentence_transformers import SentenceTransformer

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    kwargs = dict(device=device, model_kwargs={"torch_dtype": torch.float16 if device == "mps" else torch.float32})
    try:
        m = SentenceTransformer(config.EMBED_MODEL, local_files_only=True, **kwargs)
    except Exception:       # first run: download the model
        m = SentenceTransformer(config.EMBED_MODEL, **kwargs)
    m.max_seq_length = config.EMBED_MAX_TOKENS
    return m


_ENCODING = threading.Lock()      # the app extracts figures and answers questions on different threads


def embed_query(text: str) -> list[float]:
    with _ENCODING:
        return model().encode([text], prompt_name="query", normalize_embeddings=True)[0].tolist()


def client():
    return chromadb.PersistentClient(path=str(config.CHROMA_DIR), settings=Settings(anonymized_telemetry=False))


def fingerprint(chunks: list[dict]) -> str:
    h = hashlib.sha1(f"{config.EMBED_MODEL}|{config.EMBED_MAX_TOKENS}".encode())
    for c in chunks:
        h.update(c["id"].encode())
        h.update(c["text"].encode())
    return h.hexdigest()


def is_current(chunks: list[dict]) -> bool:
    try:
        col = client().get_collection(COLLECTION)
    except Exception:
        return False
    return (col.metadata or {}).get("fingerprint") == fingerprint(chunks) and col.count() == len(chunks)


def build(force: bool = False) -> None:
    """Ingest if needed, then embed. Does nothing when the index already matches the chunks."""
    if force or not config.CHUNKS_PATH.exists():
        print("Reading PDFs...")
        ingest()
    chunks = load_chunks()
    if not force and is_current(chunks):
        return

    target = fingerprint(chunks)
    with open(config.DATA_DIR / "index.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)          # only one build at a time
        if not force and is_current(chunks):
            return
        _embed(chunks, target, force)
    print("Index ready.")


def _embed(chunks: list[dict], target: str, force: bool) -> None:
    db = client()
    try:
        col = db.get_collection(COLLECTION)
    except Exception:
        col = None
    # An interrupted build of the same chunks is resumed; anything else starts again.
    if col is not None and (force or (col.metadata or {}).get("target") != target):
        db.delete_collection(COLLECTION)
        col = None
    if col is None:
        col = db.create_collection(COLLECTION, metadata={"target": target},
                                   configuration={"hnsw": {"space": "cosine"}})
    done = set(col.get(include=[])["ids"])

    # Longest first keeps padding low inside each batch.
    todo = sorted((c for c in chunks if c["id"] not in done), key=lambda c: len(c["text"]), reverse=True)
    step = 32
    print(f"Embedding {len(todo)} of {len(chunks)} pages with {config.EMBED_MODEL} (first run only)...", flush=True)
    for start in range(0, len(todo), step):
        part = todo[start:start + step]
        vectors = model().encode([c["text"] for c in part], batch_size=config.EMBED_BATCH,
                                 normalize_embeddings=True, show_progress_bar=False)
        col.add(ids=[c["id"] for c in part], embeddings=vectors.tolist(),
                metadatas=[{"company": c["company"], "page": c["page"]} for c in part])
        print(f"  {len(done) + start + len(part)}/{len(chunks)}", flush=True)
        if model().device.type == "mps":
            import torch
            torch.mps.empty_cache()
    col.modify(metadata={"target": target, "fingerprint": target})


if __name__ == "__main__":
    build(force="--force" in sys.argv)
