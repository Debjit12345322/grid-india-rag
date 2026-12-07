"""Check data/handwritten.csv against the warehouse and write data/handwritten_resolved.csv for add-handwritten.

The CSV names places in words ("Kerala", "Western Region", "All India"); this script turns them into warehouse
codes, confirms every answerable row has a value, and suggests the nearest dates that do when one is missing.
It also warns when the date written in a question differs from its report_date column.

Run from the grid-india-rag folder:
    python scripts/prepare_handwritten.py
then:
    gridrag add-handwritten data/handwritten_resolved.csv --evalset data/handwritten.jsonl
"""
from __future__ import annotations

import csv
import datetime as dt
import sys
from pathlib import Path

from gridrag.config import load_settings
from gridrag.db import connect
from gridrag.pipeline import R
from gridrag.text import find_dates, fmt_num, minutes_to_hhmm

SRC, OUT = Path("data/handwritten.csv"), Path("data/handwritten_resolved.csv")
REGION_WORDS = {"all india": "ALL", "india": "ALL", "northern region": "NR", "western region": "WR",
                "southern region": "SR", "eastern region": "ER", "north-eastern region": "NER",
                "north eastern region": "NER"}


def resolve(place: str) -> str | None:
    p = place.strip()
    if not p:
        return None
    if p.lower() in REGION_WORDS:
        return REGION_WORDS[p.lower()]
    if p.upper() in R.REGIONS or p.upper() == "ALL":
        return p.upper()
    return R.resolve_entity(p)


def main() -> int:
    rows = [r for r in csv.DictReader(open(SRC, newline="", encoding="utf-8")) if (r.get("question") or "").strip()]
    problems, out = [], []
    with connect(load_settings().database_url) as conn:
        metrics = {m for (m,) in conn.execute("SELECT metric_code FROM psp.dim_metric")}
        for i, r in enumerate(rows, 2):                      # line 1 is the header
            q, metric = r["question"].strip(), r["metric_code"].strip()
            d = dt.date.fromisoformat(r["report_date"].strip())
            said = [x for _, _, x in find_dates(q)]
            if said and said[0] != d:
                problems.append(f"line {i}: the question says {said[0]} but report_date is {d}")
            if metric == "abstain":
                out.append({"question": q, "report_date": d.isoformat(), "geo_code": "", "metric_code": "abstain"})
                print(f"line {i:2d}  {d}  {'-':4s} {'abstain':28s} expected: refuse")
                continue
            code = resolve(r["place"])
            if code is None:
                problems.append(f"line {i}: cannot match the place {r['place']!r} to a warehouse code")
                continue
            if metric not in metrics:
                problems.append(f"line {i}: unknown metric_code {metric!r}")
                continue
            row = conn.execute("SELECT value, unit FROM psp.v_daily WHERE report_date = %s AND geo_code = %s "
                               "AND metric_code = %s", (d, code, metric)).fetchone()
            if row is None:
                near = conn.execute(
                    "SELECT report_date FROM psp.v_daily WHERE geo_code = %s AND metric_code = %s "
                    "AND report_date BETWEEN %s AND %s ORDER BY abs(report_date - %s::date) LIMIT 3",
                    (code, metric, d - dt.timedelta(days=10), d + dt.timedelta(days=10), d)).fetchall()
                hint = ", ".join(x.isoformat() for (x,) in near) or "none within 10 days"
                problems.append(f"line {i}: no {metric} for {code} on {d}; nearest dates with a value: {hint}")
                continue
            value = minutes_to_hhmm(row[0]) if row[1] == "min_of_day" else f"{fmt_num(row[0])} {row[1]}"
            print(f"line {i:2d}  {d}  {code:4s} {metric:28s} expected: {value}")
            out.append({"question": q, "report_date": d.isoformat(), "geo_code": code, "metric_code": metric})
    if problems:
        print("\nFix these in data/handwritten.csv (change the date in BOTH the question and report_date), then rerun:")
        print("\n".join("  " + p for p in problems))
        return 1
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["question", "report_date", "geo_code", "metric_code"])
        w.writeheader()
        w.writerows(out)
    print(f"\nall {len(out)} rows check out -> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
