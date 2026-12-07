"""The naive baseline: dump the file to text and cut it into fixed-size windows with overlap.

This is what a generic "chat with your PDFs" pipeline does (a recursive character splitter over
extracted text). No section awareness and no date header: only the first window of a report
contains its "Date of Reporting" line.
"""
from __future__ import annotations

from gridrag.chunking.base import Chunk, ChunkParams


def document_lines(data: dict) -> list[str]:
    if data["kind"] == "pdf":
        return list(data["lines"])
    lines: list[str] = []
    for sheet in data["sheets"]:
        lines.append(sheet["name"])
        lines += [" ".join(c for c in row if c) for row in sheet["rows"] if any(row)]
    return lines


def fixed_chunks(data: dict, p: ChunkParams) -> list[Chunk]:
    chunks: list[Chunk] = []
    cur: list[str] = []
    cur_words = 0

    def emit() -> None:
        chunks.append(Chunk(f"window {len(chunks) + 1}", "\n".join(cur)))

    for line in document_lines(data):
        n = len(line.split())
        if cur and cur_words + n > p.fixed_words:
            emit()
            keep, kept = [], 0
            for prev in reversed(cur):  # carry the last ~fixed_overlap words into the next window
                w = len(prev.split())
                if kept + w > p.fixed_overlap:
                    break
                keep.insert(0, prev)
                kept += w
            cur, cur_words = keep, kept
        cur.append(line)
        cur_words += n
    if cur:
        emit()
    return chunks
