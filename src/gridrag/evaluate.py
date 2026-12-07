"""Retrieval evaluation and the ablation grid.

Metrics, on answerable single-report questions:
  doc@k       a chunk from the gold report is in the top k
  evidence@k  a chunk from the gold report that contains the gold value (and its row label) is in the top k
  MRR         mean reciprocal rank of the first evidence chunk
Each run writes one JSON line per question to runs/ so failures can be inspected later.
"""
from __future__ import annotations

import datetime as dt
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from gridrag.evalset import LOOKUP_TYPES
from gridrag.metrics import first_ranks, mrr, paired_bootstrap, recall_at, wilson
from gridrag.retrieve import RetrievalConfig, Retriever

KS = (1, 3, 5, 10)


def run_retrieval(conn, settings, embedder, cfg: RetrievalConfig, questions: list[dict], reranker=None,
                  out_dir: Path | None = None) -> list[dict]:
    retriever = Retriever(conn, settings, embedder, cfg, reranker)
    rows = []
    for q in questions:
        if q["type"] not in LOOKUP_TYPES:
            continue
        t = time.perf_counter()
        hits, info = retriever.search(q["question"])
        doc_rank, ev_rank = first_ranks(q, hits)
        rows.append({
            "qid": q["qid"], "type": q["type"], "file_format": q.get("file_format"), "split": q["split"],
            "doc_rank": doc_rank, "evidence_rank": ev_rank, "parsed_dates": [d.isoformat() for d in info.dates],
            "date_parsed_ok": q["report_date"] in [d.isoformat() for d in info.dates],
            "top": [{"chunk_id": h.chunk_id, "doc_id": h.doc_id, "date": h.report_date.isoformat() if h.report_date else None,
                     "section": h.section, "score": round(h.score, 5), "sources": h.sources} for h in hits[:5]],
            "latency_ms": round((time.perf_counter() - t) * 1000, 1),
        })
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        path = out_dir / f"retrieval_{cfg.name.replace('/', '_')}_{embedder.name.replace('/', '_')}_{stamp}.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    return rows


def summarize(rows: list[dict], ks=KS) -> dict:
    n = len(rows)
    out: dict = {"n": n}
    if not n:
        return out
    for k in ks:
        out[f"doc@{k}"] = wilson(int(recall_at([r["doc_rank"] for r in rows], k).sum()), n)
        out[f"evidence@{k}"] = wilson(int(recall_at([r["evidence_rank"] for r in rows], k).sum()), n)
    out["mrr"] = mrr([r["evidence_rank"] for r in rows])
    out["date_parse_rate"] = float(np.mean([r["date_parsed_ok"] for r in rows]))
    out["latency_ms_p50"] = float(np.median([r["latency_ms"] for r in rows]))
    return out


def by_group(rows: list[dict], key: str, k: int = 5) -> dict[str, tuple[float, float, float, int]]:
    groups = defaultdict(list)
    for r in rows:
        groups[r.get(key)].append(r)
    return {str(g): (*wilson(int(recall_at([r["evidence_rank"] for r in rs], k).sum()), len(rs)), len(rs))
            for g, rs in sorted(groups.items(), key=lambda kv: str(kv[0]))}


def pct(t) -> str:
    p, lo, hi = t
    return f"{100 * p:.1f} ({100 * lo:.0f}-{100 * hi:.0f})"


def ablation_table(results: dict[str, list[dict]], baseline: str | None = None, k: int = 5) -> str:
    """Markdown table: one row per configuration, 95% intervals, and the paired difference vs the baseline."""
    names = list(results)
    base = baseline or names[0]
    lines = [f"| configuration | n | doc@{k} | evidence@1 | evidence@{k} | MRR | Δ evidence@{k} vs `{base}` |",
             "|---|---|---|---|---|---|---|"]
    base_rows = {r["qid"]: r for r in results[base]}
    for name in names:
        rows = results[name]
        s = summarize(rows)
        if not rows:
            continue
        common = [r["qid"] for r in rows if r["qid"] in base_rows]
        if name == base or not common:
            delta = "-"
        else:
            mine = {r["qid"]: r for r in rows}
            a = recall_at([base_rows[q]["evidence_rank"] for q in common], k)
            b = recall_at([mine[q]["evidence_rank"] for q in common], k)
            d, lo, hi = paired_bootstrap(a, b)
            delta = f"{100 * d:+.1f} ({100 * lo:+.0f} to {100 * hi:+.0f})"
        lines.append(f"| `{name}` | {s['n']} | {pct(s[f'doc@{k}'])} | {pct(s['evidence@1'])} | {pct(s[f'evidence@{k}'])} "
                     f"| {s['mrr']:.3f} | {delta} |")
    lines.append("")
    lines.append("Percentages with 95% Wilson intervals; Δ is a paired bootstrap over the same questions (2,000 resamples).")
    return "\n".join(lines)


DEFAULT_GRID = (
    "fixed/dense/none", "fixed/hybrid/none",
    "section_noctx/dense/none", "section/dense/none", "section/bm25/none", "section/hybrid/none",
    "section/dense/date", "section/hybrid/date",
    "row/hybrid/date",
)
