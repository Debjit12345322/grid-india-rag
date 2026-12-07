"""Extract once, chunk many times.

Reading a report is the slow step (pdfplumber takes a few seconds per PDF), so each file is read once
into a small JSON cache keyed by its SHA-256: workbook cells as display text, or PDF text lines. Every
chunking strategy then works from the cache, and re-chunking 3,000+ reports takes seconds.
"""
from __future__ import annotations

import gzip
import json
import logging
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from gridrag.text import fmt_cell

log = logging.getLogger(__name__)
EXTRACT_VERSION = 1


def extract_file(path: str | Path) -> dict:
    from gridrag.pipeline import load_workbook, pdf_lines, sniff_path

    path = Path(path)
    fmt = sniff_path(path)
    if fmt in ("xls", "xlsx"):
        sheets = []
        for sh in load_workbook(path, fmt):
            rows = []
            for row in sh.rows:
                cells = [fmt_cell(v) for v in row]
                while cells and not cells[-1]:
                    cells.pop()
                rows.append(cells)
            sheets.append({"name": sh.name, "rows": rows})
        return {"version": EXTRACT_VERSION, "kind": "workbook", "format": fmt, "sheets": sheets}
    if fmt == "pdf":
        return {"version": EXTRACT_VERSION, "kind": "pdf", "format": fmt, "lines": pdf_lines(path)}
    raise ValueError(f"{path.name}: not an XLS, XLSX or PDF file")


def cache_path(cache_dir: Path, sha256: str) -> Path:
    return Path(cache_dir) / "extract" / sha256[:2] / f"{sha256}.json.gz"


def load_cached(cache_dir: Path, sha256: str) -> dict | None:
    p = cache_path(cache_dir, sha256)
    if not p.exists():
        return None
    with gzip.open(p, "rt", encoding="utf-8") as f:
        data = json.load(f)
    return data if data.get("version") == EXTRACT_VERSION else None


def save_cached(cache_dir: Path, sha256: str, data: dict) -> None:
    p = cache_path(cache_dir, sha256)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    tmp.replace(p)


def _work(sha256: str, path: str, cache_dir: str) -> tuple[str, str]:
    try:
        save_cached(Path(cache_dir), sha256, extract_file(path))
        return sha256, "ok"
    except Exception as exc:  # noqa: BLE001 - one bad file must not stop the batch
        return sha256, f"error: {type(exc).__name__}: {exc}"


def extract_many(items: list[tuple[str, Path]], cache_dir: Path, workers: int = 4) -> dict:
    """items: (sha256, path). Skips files already cached. Returns counts and the failures."""
    todo = [(sha, p) for sha, p in items if load_cached(cache_dir, sha) is None]
    stats = {"cached_before": len(items) - len(todo), "extracted": 0, "failed": []}
    if not todo:
        return stats
    if workers <= 1:
        results = (_work(sha, str(p), str(cache_dir)) for sha, p in todo)
        for i, (sha, status) in enumerate(results, 1):
            _tally(stats, sha, status, i, len(todo))
        return stats
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_work, sha, str(p), str(cache_dir)) for sha, p in todo]
        for i, fut in enumerate(as_completed(futures), 1):
            sha, status = fut.result()
            _tally(stats, sha, status, i, len(todo))
    return stats


def _tally(stats: dict, sha: str, status: str, i: int, n: int) -> None:
    if status == "ok":
        stats["extracted"] += 1
    else:
        stats["failed"].append((sha, status))
        log.warning("%s: %s", sha[:12], status)
    if i % 200 == 0 or i == n:
        log.info("extracted %d/%d", i, n)
