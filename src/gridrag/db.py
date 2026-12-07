"""Postgres connection and the `rag` schema."""
from __future__ import annotations

from importlib import resources


def connect(url: str):
    import psycopg

    conn = psycopg.connect(url, autocommit=True)
    register(conn)
    return conn


def register(conn) -> bool:
    """Teach psycopg the `vector` type. Returns False if the extension is not installed yet."""
    from pgvector.psycopg import register_vector

    try:
        register_vector(conn)
        return True
    except Exception:  # noqa: BLE001 - extension missing; init_db creates it
        return False


def schema_sql() -> str:
    return resources.files("gridrag").joinpath("sql/schema.sql").read_text(encoding="utf-8")


def init_db(conn) -> None:
    has_psp = conn.execute("SELECT to_regclass('psp.raw_file') IS NOT NULL").fetchone()[0]
    if not has_psp:
        raise RuntimeError("psp.raw_file not found: point DATABASE_URL at the pipeline's warehouse "
                           "(run `gridindia db-init` and `gridindia load` there first)")
    conn.execute(schema_sql())
    register(conn)


def sync_documents(conn) -> int:
    """Drop indexed documents that are no longer the pipeline's current file for their date."""
    cur = conn.execute(
        """DELETE FROM rag.document d
           WHERE NOT EXISTS (SELECT 1 FROM psp.raw_file r WHERE r.file_id = d.doc_id AND r.is_current)"""
    )
    return cur.rowcount
