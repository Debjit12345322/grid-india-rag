"""Scoring generated answers, and labelling the wrong ones.

Outcomes
  answerable question:    correct | wrong | abstained
  unanswerable question:  correct_abstain | hallucinated
Headline numbers: accuracy (answerable), hallucination rate (confident wrong answers over all questions
answered), and abstention on unanswerable questions.

Wrong numbers are traced back through the warehouse to say *why* they are wrong: the right figure from an
adjacent day (date confusion), another state or region on the same day (wrong row), another metric for the
same place and day (wrong column), or nothing found (unexplained / made up).
"""
from __future__ import annotations

import datetime as dt
import re
from collections import Counter

import numpy as np

from gridrag.metrics import wilson
from gridrag.text import close, find_dates, numbers_in


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", s.lower())


def score(q: dict, pred: dict) -> dict:
    ans = q["answer"]
    kind = ans["kind"]
    if kind == "unknown":
        return {"outcome": "unscored"}
    abstained = bool(pred.get("abstain"))
    if kind == "abstain":
        return {"outcome": "correct_abstain" if abstained else "hallucinated"}
    if abstained:
        return {"outcome": "abstained"}
    ok = False
    if kind == "number":
        vals = [pred["value"]] if isinstance(pred.get("value"), (int, float)) else numbers_in(str(pred.get("answer", "")))
        ok = any(close(float(v), ans["value"], ans["abs_tol"], ans["rel_tol"]) for v in vals if v is not None)
    elif kind == "time":
        t = str(pred.get("time") or pred.get("answer") or "")
        m = re.search(r"(\d{1,2})[:.](\d{2})", t)
        ok = bool(m) and f"{int(m.group(1)):02d}:{m.group(2)}" == ans["hhmm"]
    elif kind == "entity":
        said = _norm(str(pred.get("entity") or "") + " " + str(pred.get("answer") or ""))
        ok = any(_norm(lab) and _norm(lab) in said for lab in ans["labels"])
    elif kind == "date":
        ds = [d for _, _, d in find_dates(str(pred.get("answer") or ""))]
        ok = ans["date"] in [d.isoformat() for d in ds]
    return {"outcome": "correct" if ok else "wrong"}


def explain_wrong_number(conn, q: dict, pred: dict) -> str:
    """Why is this number wrong? Look for it elsewhere in the warehouse."""
    v = pred.get("value")
    if not isinstance(v, (int, float)) or q["answer"].get("kind") != "number" or not q.get("report_date"):
        return "unexplained"
    d = dt.date.fromisoformat(q["report_date"])
    a, r = q["answer"]["abs_tol"], q["answer"]["rel_tol"]
    rows = conn.execute(
        """SELECT report_date, geo_code, metric_code, value FROM psp.v_daily
           WHERE report_date BETWEEN %s AND %s AND abs(value - %s) <= greatest(%s, %s * abs(%s))""",
        (d - dt.timedelta(days=3), d + dt.timedelta(days=3), v, a, r, v)).fetchall()
    same_geo_metric_other_day = any(rd != d and g == q.get("geo_code") and m == q.get("metric_code") for rd, g, m, _ in rows)
    same_day_other_geo = any(rd == d and g != q.get("geo_code") and m == q.get("metric_code") for rd, g, m, _ in rows)
    same_day_geo_other_metric = any(rd == d and g == q.get("geo_code") and m != q.get("metric_code") for rd, g, m, _ in rows)
    if same_geo_metric_other_day:
        return "wrong_day"
    if same_day_other_geo:
        return "wrong_row"
    if same_day_geo_other_metric:
        return "wrong_column"
    if any(close(v * f, q["answer"]["value"], a, r) for f in (1000, 0.001)):
        return "unit"
    return "unexplained"


def summarize_answers(rows: list[dict]) -> dict:
    """rows: dicts with 'type', 'answerable' and 'outcome'."""
    ans = [r for r in rows if r.get("answerable") is True]
    una = [r for r in rows if r.get("answerable") is False]
    answered = [r for r in rows if r["outcome"] in ("correct", "wrong", "hallucinated")]
    out = {
        "n_answerable": len(ans), "n_unanswerable": len(una),
        "accuracy": wilson(sum(r["outcome"] == "correct" for r in ans), len(ans)),
        "abstain_when_answerable": wilson(sum(r["outcome"] == "abstained" for r in ans), len(ans)),
        "abstain_when_unanswerable": wilson(sum(r["outcome"] == "correct_abstain" for r in una), len(una)),
        "hallucination_rate": wilson(sum(r["outcome"] in ("wrong", "hallucinated") for r in answered), len(answered)),
        "by_type": {t: dict(Counter(r["outcome"] for r in rows if r["type"] == t)) for t in sorted({r["type"] for r in rows})},
        "error_kinds": dict(Counter(r.get("error_kind") for r in rows if r.get("error_kind"))),
    }
    lat = [r["latency_ms"] for r in rows if r.get("latency_ms") is not None]
    out["latency_ms_p50"] = float(np.median(lat)) if lat else None
    return out


def conformal_threshold(scores: np.ndarray, wrong: np.ndarray, alpha: float) -> float:
    """Conformal risk control for selective answering (week 3).

    Answer only when the confidence score s >= lambda. Loss_i(lambda) = 1[s_i >= lambda and answer i wrong],
    which shrinks as lambda grows. Pick the smallest lambda with (n * risk_hat + 1) / (n + 1) <= alpha; on
    exchangeable test questions the expected rate of confident wrong answers is then <= alpha.
    """
    scores, wrong = np.asarray(scores, float), np.asarray(wrong, bool)
    n = len(scores)
    for lam in np.unique(np.concatenate([scores, [np.inf]])):
        risk = np.mean((scores >= lam) & wrong) if n else 0.0
        if (n * risk + 1) / (n + 1) <= alpha:
            return float(lam)
    return float("inf")
