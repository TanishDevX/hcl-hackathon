"""Qwen3-Embedding-0.6B embedding builder, manifest verifier, and query encoder."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

import config

_MODEL: Optional[SentenceTransformer] = None


def _select_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_model() -> SentenceTransformer:
    """Return a cached singleton SentenceTransformer for Qwen/Qwen3-Embedding-0.6B."""
    global _MODEL
    if _MODEL is None:
        device = _select_device()
        model_kwargs = {"dtype": torch.float32} if device == "cpu" else {}
        try:
            _MODEL = SentenceTransformer(
                config.EMBED_MODEL_NAME,
                device=device,
                local_files_only=True,
                model_kwargs=model_kwargs,
            )
        except Exception:
            _MODEL = SentenceTransformer(
                config.EMBED_MODEL_NAME,
                device=device,
                model_kwargs=model_kwargs,
            )
    return _MODEL


def load_chunks_raw(chunks_path: Path = config.CHUNKS_PATH) -> list[dict]:
    """Read chunks JSONL preserving file order."""
    chunks: list[dict] = []
    with chunks_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    return chunks


def compute_manifest(chunks: Iterable[dict]) -> dict:
    """Compute deterministic manifest over ordered chunk_ids."""
    h = hashlib.sha1()
    count = 0
    for ch in chunks:
        h.update(ch["chunk_id"].encode("utf-8"))
        h.update(b"\n")
        count += 1
    return {
        "model": config.EMBED_MODEL_NAME,
        "dim": config.EMBED_DIM,
        "n": count,
        "chunk_ids_sha1": h.hexdigest(),
    }


def embed_texts(texts: list[str], batch_size: int = config.EMBED_BATCH_SIZE) -> np.ndarray:
    """Embed document passages (no prompt) with L2 normalization -> float32 [N, 1024]."""
    if not texts:
        return np.zeros((0, config.EMBED_DIM), dtype=np.float32)
    model = get_model()
    vecs = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=len(texts) >= 64,
    )
    arr = np.asarray(vecs, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    return arr


def embed_query(question: str) -> np.ndarray:
    """Embed a user query using Qwen3 prompt_name='query' -> float32 [1024]."""
    model = get_model()
    kwargs: dict = {"normalize_embeddings": True, "show_progress_bar": False}
    if "query" in getattr(model, "prompts", {}):
        kwargs["prompt_name"] = "query"
    vec = model.encode([question], **kwargs)
    arr = np.asarray(vec, dtype=np.float32)
    return arr[0]


def load_embeddings(
    chunks_path: Path = config.CHUNKS_PATH,
    emb_path: Path = config.EMBEDDINGS_PATH,
    manifest_path: Path = config.MANIFEST_PATH,
) -> np.ndarray:
    """Load embeddings.npy and assert manifest matches chunks.jsonl (n + sha1 of chunk_ids)."""
    if not emb_path.exists():
        raise FileNotFoundError(f"Embeddings file not found: {emb_path}")
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest file not found: {manifest_path}")

    chunks = load_chunks_raw(chunks_path)
    expected = compute_manifest(chunks)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    if manifest.get("n") != expected["n"] or manifest.get("chunk_ids_sha1") != expected["chunk_ids_sha1"]:
        raise ValueError(
            f"Manifest mismatch: manifest={manifest} vs expected={expected}. "
            "Re-run `python -m rag.embed` after chunks.jsonl changed."
        )

    emb = np.load(emb_path)
    if emb.dtype != np.float32:
        emb = emb.astype(np.float32)
    if emb.shape != (expected["n"], config.EMBED_DIM):
        raise ValueError(
            f"Embeddings shape mismatch: got {emb.shape}, expected ({expected['n']}, {config.EMBED_DIM})"
        )
    return emb


def build_and_save_embeddings(
    chunks_path: Path = config.CHUNKS_PATH,
    emb_path: Path = config.EMBEDDINGS_PATH,
    manifest_path: Path = config.MANIFEST_PATH,
    batch_size: int = config.EMBED_BATCH_SIZE,
) -> tuple[np.ndarray, dict]:
    """Read chunks.jsonl, embed `text` in file order, save embeddings.npy and manifest.json."""
    chunks = load_chunks_raw(chunks_path)
    manifest = compute_manifest(chunks)
    texts = [ch["text"] for ch in chunks]
    emb = embed_texts(texts, batch_size=batch_size)
    if emb.shape != (manifest["n"], config.EMBED_DIM):
        raise ValueError(f"Unexpected embedding shape {emb.shape}")

    emb_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_emb = emb_path.with_suffix(".npy.tmp")
    with tmp_emb.open("wb") as f:
        np.save(f, emb)
    tmp_emb.replace(emb_path)

    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return emb, manifest


if __name__ == "__main__":
    arr, mf = build_and_save_embeddings()
    print(f"Saved embeddings {arr.shape} ({arr.dtype}) and manifest: {mf}")
