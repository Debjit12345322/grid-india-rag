"""Retrieval: dense (pgvector), BM25, hybrid (reciprocal rank fusion), date filter, optional reranker.

A configuration is a point in the ablation grid:
    strategy   which chunks (fixed | section | section_noctx | row)
    retriever  dense | bm25 | hybrid
    filter     none | date | dategeo
               date: keep only chunks from the report for the date(s) named in the question
               dategeo: date filter, then chunks covering the state/region named in the question go first
    rerank     False | True  (cross-encoder over the fused candidates)
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field

from psycopg import sql

from gridrag.bm25 import BM25Index, index_path
from gridrag.query import QueryInfo, parse_query


@dataclass(frozen=True)
class RetrievalConfig:
    strategy: str = "section"
    retriever: str = "hybrid"
    filter: str = "date"
    rerank: bool = False
    k: int = 10
    candidates: int = 50
    rrf_k: int = 60

    @property
    def name(self) -> str:
        return f"{self.strategy}/{self.retriever}/{self.filter if self.filter in ('date', 'dategeo') else 'nofilter'}" + ("/rerank" if self.rerank else "")

    @classmethod
    def parse(cls, name: str, **kw) -> "RetrievalConfig":
        """'section/hybrid/date/rerank' -> config (the format used on the command line)."""
        parts = name.split("/")
        return cls(strategy=parts[0], retriever=parts[1] if len(parts) > 1 else "hybrid",
                   filter=parts[2] if len(parts) > 2 and parts[2] in ("date", "dategeo") else "none",
                   rerank=len(parts) > 3 and parts[3] == "rerank", **kw)


@dataclass
class Hit:
    chunk_id: int
    score: float
    rank: int = 0
    doc_id: int = 0
    report_date: dt.date | None = None
    section: str = ""
    file_name: str = ""
    header: str = ""
    body: str = ""
    sources: dict = field(default_factory=dict)   # rank in each retriever, for analysis

    @property
    def text(self) -> str:
        return f"{self.header}\n{self.body}" if self.header else self.body


class Retriever:
    def __init__(self, conn, settings, embedder, cfg: RetrievalConfig, reranker=None):
        self.conn = conn
        self.settings = settings
        self.embedder = embedder
        self.cfg = cfg
        self.reranker = reranker
        self._bm25: BM25Index | None = None
        conn.execute(sql.SQL("SET hnsw.ef_search = {}").format(sql.Literal(int(settings.get("retrieval", "hnsw_ef_search", 100)))))

    # --- individual retrievers ---------------------------------------------------------
    def dense(self, question: str, n: int, dates: list[dt.date] | None) -> list[tuple[int, float]]:
        q = self.embedder.embed_query(question)
        dim = sql.SQL(str(int(self.embedder.dim)))
        model, strat = sql.Literal(self.embedder.name), sql.Literal(self.cfg.strategy)
        if dates is None:
            # Literal predicates + the same cast expression as the partial HNSW index -> index scan.
            stmt = sql.SQL(
                "SELECT chunk_id, 1 - (embedding::vector({d}) <=> %s::vector({d})) AS score FROM rag.embedding "
                "WHERE model = {m} AND strategy = {s} ORDER BY embedding::vector({d}) <=> %s::vector({d}) LIMIT %s"
            ).format(d=dim, m=model, s=strat)
            rows = self.conn.execute(stmt, (q, q, n)).fetchall()
        else:
            # A date filter leaves a few dozen chunks: exact search over them (an ANN index would post-filter
            # its candidate list and could return fewer than n rows).
            stmt = sql.SQL(
                "WITH cand AS MATERIALIZED (SELECT chunk_id, embedding FROM rag.embedding "
                "  WHERE model = {m} AND strategy = {s} AND report_date = ANY(%s)) "
                "SELECT chunk_id, 1 - (embedding::vector({d}) <=> %s::vector({d})) AS score FROM cand "
                "ORDER BY score DESC LIMIT %s"
            ).format(d=dim, m=model, s=strat)
            rows = self.conn.execute(stmt, (dates, q, n)).fetchall()
        return [(int(c), float(s)) for c, s in rows]

    def bm25(self, question: str, n: int, dates: list[dt.date] | None) -> list[tuple[int, float]]:
        if self._bm25 is None:
            self._bm25 = BM25Index.load(index_path(self.settings.index_dir, self.cfg.strategy))
        return self._bm25.search(question, n, dates)

    # --- the pipeline ------------------------------------------------------------------
    def search(self, question: str, info: QueryInfo | None = None) -> tuple[list[Hit], QueryInfo]:
        cfg = self.cfg
        info = info or parse_query(question)
        dates = info.dates if (cfg.filter in ("date", "dategeo") and info.dates) else None
        n = max(cfg.candidates, cfg.k)
        lists: dict[str, list[tuple[int, float]]] = {}
        if cfg.retriever in ("dense", "hybrid"):
            lists["dense"] = self.dense(question, n, dates)
        if cfg.retriever in ("bm25", "hybrid"):
            lists["bm25"] = self.bm25(question, n, dates)
        if cfg.retriever not in ("dense", "bm25", "hybrid"):
            raise ValueError(f"unknown retriever {cfg.retriever!r}")
        fused = rrf(lists, cfg.rrf_k) if len(lists) > 1 else [(c, s, {next(iter(lists)): i + 1})
                                                               for i, (c, s) in enumerate(next(iter(lists.values())))]
        if cfg.filter == "dategeo" and info.geos and fused:
            fused = self._geo_first(fused, set(info.geos))
        if cfg.rerank and self.reranker is not None and fused:
            pool = fused[: int(self.settings.get("reranker", "candidates", 30))]
            hits = self._load([c for c, _, _ in pool], {c: (s, src) for c, s, src in pool})
            scores = self.reranker.score(question, [h.text for h in hits])
            for h, s in zip(hits, scores):
                h.sources["fused_score"] = h.score
                h.score = float(s)
            hits.sort(key=lambda h: -h.score)
            hits = hits[: cfg.k]
        else:
            top = fused[: cfg.k]
            hits = self._load([c for c, _, _ in top], {c: (s, src) for c, s, src in top})
        for i, h in enumerate(hits, 1):
            h.rank = i
        return hits, info

    def _geo_first(self, fused: list, geos: set[str]) -> list:
        """Stable re-order: chunks whose geo_codes include a place named in the question come first
        (a state question needs its region's state table; 'which state in the Eastern Region' needs C:ER)."""
        ids = [c for c, _, _ in fused]
        tags = dict(self.conn.execute("SELECT chunk_id, geo_codes FROM rag.chunk WHERE chunk_id = ANY(%s)", (ids,)).fetchall())
        return sorted(fused, key=lambda item: 0 if geos & set(tags.get(item[0]) or ()) else 1)

    def _load(self, ids: list[int], meta: dict[int, tuple[float, dict]]) -> list[Hit]:
        if not ids:
            return []
        rows = self.conn.execute(
            """SELECT c.chunk_id, c.doc_id, c.report_date, c.section, d.file_name, c.header, c.body
               FROM rag.chunk c JOIN rag.document d USING (doc_id) WHERE c.chunk_id = ANY(%s)""", (ids,)
        ).fetchall()
        by_id = {r[0]: r for r in rows}
        out = []
        for cid in ids:
            r = by_id.get(cid)
            if r is None:
                continue
            score, src = meta[cid]
            out.append(Hit(cid, score, 0, r[1], r[2], r[3], r[4], r[5], r[6], dict(src)))
        return out


def rrf(lists: dict[str, list[tuple[int, float]]], k: int = 60) -> list[tuple[int, float, dict]]:
    """Reciprocal rank fusion: score(chunk) = sum over retrievers of 1 / (k + rank)."""
    scores: dict[int, float] = {}
    sources: dict[int, dict] = {}
    for name, items in lists.items():
        for rank, (cid, _s) in enumerate(items, 1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
            sources.setdefault(cid, {})[name] = rank
    return [(cid, s, sources[cid]) for cid, s in sorted(scores.items(), key=lambda kv: -kv[1])]


class CrossEncoderReranker:
    def __init__(self, model: str, device: str = "auto"):
        from sentence_transformers import CrossEncoder

        if device == "auto":
            import torch

            device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.model = CrossEncoder(model, device=device, max_length=512)
        self.name = model

    def score(self, question: str, texts: list[str]) -> list[float]:
        return [float(s) for s in self.model.predict([(question, t) for t in texts])]


def get_reranker(settings):
    return CrossEncoderReranker(settings.rerank_model, settings.embed_device)
