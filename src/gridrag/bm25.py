"""Okapi BM25 over the chunk table, as a sparse matrix (no extra dependency, supports date filters).

Weights are precomputed per (chunk, term):  idf(t) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len/avg_len)),
so a query is a column slice plus a row sum. Filtering by report date is a boolean mask over rows.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import sparse

from gridrag.text import tokenize


class BM25Index:
    def __init__(self, chunk_ids: np.ndarray, dates: np.ndarray, vocab: dict[str, int], weights: sparse.csc_matrix,
                 params: dict):
        self.chunk_ids = chunk_ids
        self.dates = dates                    # date.toordinal() per row
        self.vocab = vocab
        self.weights = weights
        self.params = params

    @classmethod
    def build(cls, rows, k1: float = 1.5, b: float = 0.75) -> "BM25Index":
        """rows: iterable of (chunk_id, report_date, text)."""
        ids, dates, counts = [], [], []
        vocab: dict[str, int] = {}
        for chunk_id, d, text in rows:
            c = Counter(tokenize(text))
            ids.append(chunk_id)
            dates.append(d.toordinal())
            counts.append({vocab.setdefault(t, len(vocab)): n for t, n in c.items()})
        n_docs = len(ids)
        lengths = np.array([sum(c.values()) for c in counts], dtype=np.float64)
        avg = lengths.mean() if n_docs else 1.0
        df = np.zeros(len(vocab), dtype=np.float64)
        for c in counts:
            for t in c:
                df[t] += 1
        idf = np.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
        r, cidx, vals = [], [], []
        for i, c in enumerate(counts):
            norm = k1 * (1 - b + b * lengths[i] / avg)
            for t, tf in c.items():
                r.append(i)
                cidx.append(t)
                vals.append(idf[t] * tf * (k1 + 1) / (tf + norm))
        w = sparse.csc_matrix((np.array(vals, np.float32), (np.array(r), np.array(cidx))), shape=(n_docs, len(vocab)))
        return cls(np.array(ids, np.int64), np.array(dates, np.int32), vocab, w,
                   {"k1": k1, "b": b, "n_docs": n_docs, "avg_len": float(avg)})

    def search(self, query: str, k: int = 50, dates=None) -> list[tuple[int, float]]:
        terms = [self.vocab[t] for t in tokenize(query) if t in self.vocab]
        if not terms or len(self.chunk_ids) == 0:
            return []
        scores = np.asarray(self.weights[:, terms].sum(axis=1)).ravel()
        if dates is not None:
            mask = np.isin(self.dates, [d.toordinal() for d in dates])
            scores = np.where(mask, scores, -np.inf)
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [(int(self.chunk_ids[i]), float(scores[i])) for i in top if np.isfinite(scores[i]) and scores[i] > 0]

    # --- persistence -----------------------------------------------------------------
    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        sparse.save_npz(path.with_suffix(".npz"), self.weights)
        np.savez(path.with_suffix(".ids.npz"), chunk_ids=self.chunk_ids, dates=self.dates)
        path.with_suffix(".json").write_text(json.dumps({"params": self.params, "vocab": self.vocab}), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "BM25Index":
        path = Path(path)
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        arrs = np.load(path.with_suffix(".ids.npz"))
        return cls(arrs["chunk_ids"], arrs["dates"], meta["vocab"], sparse.load_npz(path.with_suffix(".npz")).tocsc(),
                   meta["params"])


def index_path(index_dir: Path, strategy: str) -> Path:
    return Path(index_dir) / f"bm25_{strategy}"


def build_from_db(conn, strategy: str, index_dir: Path) -> BM25Index:
    rows = conn.execute(
        "SELECT chunk_id, report_date, CASE WHEN header = '' THEN body ELSE header || E'\\n' || body END "
        "FROM rag.chunk WHERE strategy = %s ORDER BY chunk_id", (strategy,)
    ).fetchall()
    idx = BM25Index.build(rows)
    idx.save(index_path(index_dir, strategy))
    return idx
