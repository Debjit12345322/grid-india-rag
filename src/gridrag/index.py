"""Index the pipeline's current reports: extract -> chunk -> embed -> pgvector, plus a BM25 matrix.

Every step is resumable: extraction is cached by file hash, chunks are only built for documents that
lack them for the strategy, and only chunks without an embedding for the current model are embedded.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path

from psycopg import sql

from gridrag.bm25 import build_from_db
from gridrag.chunking import ChunkParams, DocMeta, chunk_document
from gridrag.chunking.base import batched
from gridrag.db import sync_documents
from gridrag.extract import extract_many, load_cached

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class DocRow:
    file_id: int
    sha256: str
    report_date: dt.date
    reporting_date: dt.date | None
    file_format: str
    file_name: str
    local_path: str


def current_documents(conn, since: dt.date | None = None, until: dt.date | None = None,
                      limit: int | None = None) -> list[DocRow]:
    q = ("SELECT file_id, sha256, report_date, reporting_date, file_format, file_name, local_path "
         "FROM psp.raw_file WHERE is_current AND report_date IS NOT NULL")
    params: list = []
    if since:
        q += " AND report_date >= %s"
        params.append(since)
    if until:
        q += " AND report_date <= %s"
        params.append(until)
    q += " ORDER BY report_date"
    if limit:
        q += " LIMIT %s"
        params.append(limit)
    return [DocRow(*r) for r in conn.execute(q, params).fetchall()]


def resolve_path(doc: DocRow, settings) -> Path | None:
    p = Path(doc.local_path)
    candidates = [p] if p.is_absolute() else [settings.pipeline_root / p, Path.cwd() / p]
    candidates.append(settings.pipeline_root / "data" / "raw" / f"{doc.report_date.year:04d}" / doc.file_name)
    return next((c for c in candidates if c.exists()), None)


def extract_documents(settings, docs: list[DocRow], workers: int = 4) -> dict:
    items, missing = [], []
    for d in docs:
        p = resolve_path(d, settings)
        if p is None:
            missing.append(d.file_name)
        else:
            items.append((d.sha256, p))
    stats = extract_many(items, settings.cache_dir, workers)
    stats["missing_files"] = missing
    return stats


def upsert_documents(conn, docs: list[DocRow]) -> None:
    with conn.cursor() as cur:
        cur.executemany(
            """INSERT INTO rag.document (doc_id, report_date, reporting_date, file_format, file_name, sha256)
               VALUES (%s, %s, %s, %s, %s, %s)
               ON CONFLICT (doc_id) DO UPDATE SET report_date = EXCLUDED.report_date,
                   reporting_date = EXCLUDED.reporting_date, file_format = EXCLUDED.file_format,
                   file_name = EXCLUDED.file_name, sha256 = EXCLUDED.sha256""",
            [(d.file_id, d.report_date, d.reporting_date, d.file_format, d.file_name, d.sha256) for d in docs],
        )


def chunk_documents(conn, settings, docs: list[DocRow], strategy: str, rebuild: bool = False) -> dict:
    params = ChunkParams.from_settings(settings)
    done = {r[0] for r in conn.execute("SELECT DISTINCT doc_id FROM rag.chunk WHERE strategy = %s", (strategy,))}
    todo = docs if rebuild else [d for d in docs if d.file_id not in done]
    stats = {"docs": 0, "chunks": 0, "skipped_existing": len(docs) - len(todo), "not_extracted": 0}
    for batch in batched(todo, 50):
        rows, ids = [], []
        for d in batch:
            data = load_cached(settings.cache_dir, d.sha256)
            if data is None:
                stats["not_extracted"] += 1
                continue
            meta = DocMeta(d.file_id, d.report_date, d.reporting_date, d.file_format, d.file_name)
            chunks = chunk_document(meta, data, strategy, params)
            ids.append(d.file_id)
            rows += [(d.file_id, strategy, i, c.section, d.report_date, c.geo_codes, c.header, c.body, c.n_words)
                     for i, c in enumerate(chunks)]
            stats["docs"] += 1
            stats["chunks"] += len(chunks)
        if not ids:
            continue
        with conn.transaction():
            conn.execute("DELETE FROM rag.chunk WHERE strategy = %s AND doc_id = ANY(%s)", (strategy, ids))
            with conn.cursor() as cur, cur.copy(
                "COPY rag.chunk (doc_id, strategy, ord, section, report_date, geo_codes, header, body, n_words) FROM STDIN"
            ) as cp:
                for r in rows:
                    cp.write_row(r)
    return stats


def embed_missing(conn, embedder, strategy: str, batch: int = 512) -> int:
    """Embed chunks of `strategy` that have no vector for this model yet (keyset-paginated)."""
    n, last = 0, 0
    while True:
        rows = conn.execute(
            """SELECT c.chunk_id, c.report_date, c.header, c.body FROM rag.chunk c
               WHERE c.strategy = %s AND c.chunk_id > %s
                 AND NOT EXISTS (SELECT 1 FROM rag.embedding e WHERE e.model = %s AND e.chunk_id = c.chunk_id)
               ORDER BY c.chunk_id LIMIT %s""",
            (strategy, last, embedder.name, batch),
        ).fetchall()
        if not rows:
            return n
        vecs = embedder.embed_docs([f"{h}\n{b}" if h else b for _, _, h, b in rows])
        with conn.transaction(), conn.cursor() as cur, cur.copy(
            "COPY rag.embedding (model, chunk_id, strategy, report_date, embedding) FROM STDIN WITH (FORMAT BINARY)"
        ) as cp:
            cp.set_types(["text", "int8", "text", "date", "vector"])
            for (cid, d, _, _), v in zip(rows, vecs):
                cp.write_row((embedder.name, cid, strategy, d, v))
        n += len(rows)
        last = rows[-1][0]
        if n % (batch * 10) == 0:
            log.info("embedded %d chunks (%s)", n, strategy)


def hnsw_index_name(model: str, strategy: str, dim: int) -> str:
    return "emb_hnsw_" + hashlib.md5(f"{model}|{strategy}|{dim}".encode()).hexdigest()[:12]


def ensure_hnsw(conn, model: str, strategy: str, dim: int) -> str:
    """One partial HNSW index per (model, strategy), on embedding::vector(dim). Queries must use the same
    expression and literal predicates (see retrieve.py) for Postgres to pick it."""
    name = hnsw_index_name(model, strategy, dim)
    conn.execute("SET maintenance_work_mem = '512MB'")
    conn.execute(sql.SQL(
        "CREATE INDEX IF NOT EXISTS {} ON rag.embedding USING hnsw ((embedding::vector({})) vector_cosine_ops) "
        "WHERE model = {} AND strategy = {}"
    ).format(sql.Identifier(name), sql.SQL(str(int(dim))), sql.Literal(model), sql.Literal(strategy)))
    return name


def index_strategy(conn, settings, embedder, strategy: str, docs: list[DocRow], rebuild: bool = False) -> dict:
    removed = sync_documents(conn)
    upsert_documents(conn, docs)
    stats = chunk_documents(conn, settings, docs, strategy, rebuild)
    stats["removed_stale_docs"] = removed
    stats["embedded"] = embed_missing(conn, embedder, strategy)
    stats["hnsw_index"] = ensure_hnsw(conn, embedder.name, strategy, embedder.dim)
    conn.execute("ANALYZE rag.chunk")
    conn.execute("ANALYZE rag.embedding")
    bm = build_from_db(conn, strategy, settings.index_dir)
    stats["bm25_rows"] = int(bm.params["n_docs"])
    return stats
