"""Embedding backends.

sentence-transformers  the real thing (default BAAI/bge-small-en-v1.5, 384-d), on Apple-silicon GPU (mps) if present.
hash                   feature hashing of word unigrams + bigrams. No download, deterministic, fast: used by the
                       tests and handy for a dry run of the whole pipeline. It is a lexical model, so do not quote
                       its numbers as "dense retrieval".
"""
from __future__ import annotations

import hashlib

import numpy as np

from gridrag.text import tokenize


class HashEmbedder:
    def __init__(self, dim: int = 256):
        self.dim = dim
        self.name = f"hash-{dim}"

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        toks = tokenize(text)
        feats = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
        for f in feats:
            h = int.from_bytes(hashlib.blake2b(f.encode(), digest_size=8).digest(), "little")
            v[h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed_docs(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._vec(t) for t in texts]) if texts else np.zeros((0, self.dim), np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self._vec(text)


class SentenceTransformerEmbedder:
    def __init__(self, model: str, device: str = "auto", batch_size: int = 64, query_prefix: str = ""):
        from sentence_transformers import SentenceTransformer

        if device == "auto":
            import torch

            device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = SentenceTransformer(model, device=device)
        self.dim = int(getattr(self.model, "get_embedding_dimension", None) and self.model.get_embedding_dimension() or self.model.get_sentence_embedding_dimension())
        self.name = model
        self.batch_size = batch_size
        self.query_prefix = query_prefix

    def embed_docs(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                                 convert_to_numpy=True, show_progress_bar=len(texts) > 2000).astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self.model.encode([self.query_prefix + text], normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)[0].astype(np.float32)


def get_embedder(settings):
    if settings.embed_backend == "hash":
        return HashEmbedder(int(settings.get("embedding", "hash_dim", 256)))
    prefix = settings.get("embedding", "query_prefix", "") if "bge" in settings.embed_model.lower() else ""
    return SentenceTransformerEmbedder(settings.embed_model, settings.embed_device,
                                       int(settings.get("embedding", "batch_size", 64)), prefix)
