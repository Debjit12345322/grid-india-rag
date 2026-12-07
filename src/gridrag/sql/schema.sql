-- RAG tables, in their own schema next to the pipeline's `psp` schema. Idempotent.
-- Needs the pgvector extension (Docker image pgvector/pgvector:pg16, or apt postgresql-16-pgvector).

CREATE EXTENSION IF NOT EXISTS vector;
CREATE SCHEMA IF NOT EXISTS rag;

-- One row per indexed report: the pipeline's *current* file for a date (XLS beats PDF).
CREATE TABLE IF NOT EXISTS rag.document (
    doc_id         integer PRIMARY KEY REFERENCES psp.raw_file (file_id) ON DELETE CASCADE,
    report_date    date NOT NULL,          -- the day the data describes
    reporting_date date,                   -- the day it was published (normally +1)
    file_format    text NOT NULL,
    file_name      text NOT NULL,
    sha256         char(64) NOT NULL,
    indexed_at     timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS document_date_idx ON rag.document (report_date);

-- Chunks. Several chunking strategies coexist; every query names one.
CREATE TABLE IF NOT EXISTS rag.chunk (
    chunk_id    bigserial PRIMARY KEY,
    doc_id      integer NOT NULL REFERENCES rag.document (doc_id) ON DELETE CASCADE,
    strategy    text NOT NULL,             -- fixed | section | section_noctx | row
    ord         integer NOT NULL,          -- position within the document
    section     text NOT NULL,             -- A, C:NR, TS 06:00-07:45, sheet:IR-Line:1, window 3, ...
    report_date date NOT NULL,             -- copied from the document, for filtering
    geo_codes   text[] NOT NULL DEFAULT '{}',
    header      text NOT NULL DEFAULT '',  -- contextual header (date, section description); '' for baselines
    body        text NOT NULL,
    n_words     integer NOT NULL,
    UNIQUE (doc_id, strategy, ord)
);
CREATE INDEX IF NOT EXISTS chunk_strategy_date_idx ON rag.chunk (strategy, report_date);

-- Embeddings, one row per (model, chunk). The column has no fixed dimension so several models can be
-- compared; each (model, strategy) gets its own partial HNSW index on embedding::vector(dim),
-- created by `gridrag index` (see gridrag/index.py).
CREATE TABLE IF NOT EXISTS rag.embedding (
    model       text NOT NULL,
    chunk_id    bigint NOT NULL REFERENCES rag.chunk (chunk_id) ON DELETE CASCADE,
    strategy    text NOT NULL,
    report_date date NOT NULL,
    embedding   vector NOT NULL,
    PRIMARY KEY (model, chunk_id)
);
CREATE INDEX IF NOT EXISTS embedding_filter_idx ON rag.embedding (model, strategy, report_date);
CREATE INDEX IF NOT EXISTS embedding_chunk_idx ON rag.embedding (chunk_id);
