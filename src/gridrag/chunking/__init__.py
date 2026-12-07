"""Chunking strategies (the main retrieval ablation).

fixed          naive baseline: extracted text cut into ~200-word windows with overlap, no context.
section        one chunk per report section (state table: one per region), rendered as a table,
               with a contextual header naming the data date in several formats and describing the section.
section_noctx  the same chunks without the contextual header (isolates the effect of the header).
row            one chunk per table row as "label: column = value; ..." with the contextual header.
"""
from __future__ import annotations

from gridrag.chunking.base import Chunk, ChunkParams
from gridrag.chunking.fixed import fixed_chunks
from gridrag.chunking.render import DocMeta

STRATEGIES = ("fixed", "section", "section_noctx", "row")

__all__ = ["Chunk", "ChunkParams", "DocMeta", "STRATEGIES", "chunk_document"]


def chunk_document(meta: DocMeta, data: dict, strategy: str, params: ChunkParams | None = None) -> list[Chunk]:
    p = params or ChunkParams()
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}; choose from {STRATEGIES}")
    if strategy == "fixed":
        chunks = fixed_chunks(data, p)
    else:
        mode = "row" if strategy == "row" else "section"
        if data["kind"] == "workbook":
            from gridrag.chunking.workbook import workbook_chunks

            chunks = workbook_chunks(meta, data, mode, p)
        else:
            from gridrag.chunking.pdf import pdf_chunks

            chunks = pdf_chunks(meta, data, mode, p)
        if strategy == "section_noctx":
            for c in chunks:
                c.header = ""
    return [c for c in chunks if c.body.strip()]
