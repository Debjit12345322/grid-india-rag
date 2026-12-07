"""Retrieval metrics with uncertainty: recall@k, MRR, Wilson intervals, paired bootstrap."""
from __future__ import annotations

import math

import numpy as np

from gridrag.text import close, label_in, numbers_in, time_in


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    """Proportion with a Wilson score interval (behaves well near 0 and 1, unlike p +/- 1.96 se)."""
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return p, max(0.0, centre - half), min(1.0, centre + half)


def recall_at(ranks: list[int | None], k: int) -> np.ndarray:
    return np.array([r is not None and r <= k for r in ranks], dtype=bool)


def mrr(ranks: list[int | None]) -> float:
    return float(np.mean([1.0 / r if r else 0.0 for r in ranks])) if ranks else float("nan")


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Difference in means (b - a) on the same questions, with a 95% percentile interval."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    diffs = b[idx].mean(axis=1) - a[idx].mean(axis=1)
    return float(b.mean() - a.mean()), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def has_evidence(text: str, ev: dict) -> bool:
    """Does this chunk contain the answer? The gold label (state/region name) must appear, and so must the
    gold number (within the unit tolerance) or the gold time."""
    if ev.get("labels") and not any(label_in(text, lab) for lab in ev["labels"]):
        return False
    if ev.get("number") is not None:
        target = float(ev["number"])
        if not any(close(x, target, ev.get("abs_tol", 0.0), ev.get("rel_tol", 0.0)) for x in numbers_in(text)):
            return False
    if ev.get("time") and not time_in(text, ev["time"]):
        return False
    return True


def first_ranks(question: dict, hits) -> tuple[int | None, int | None]:
    """(rank of the first chunk from a gold report, rank of the first chunk from a gold report holding the answer)."""
    gold = set(question.get("gold_doc_ids") or [])
    doc_rank = ev_rank = None
    for h in hits:
        if h.doc_id in gold:
            doc_rank = doc_rank or h.rank
            if ev_rank is None and has_evidence(h.text, question["evidence"]):
                ev_rank = h.rank
        if doc_rank and ev_rank:
            break
    return doc_rank, ev_rank
