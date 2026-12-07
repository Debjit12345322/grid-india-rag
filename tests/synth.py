"""Build a small synthetic multi-day corpus from one real report, for integration tests.

Each day is the 26 May 2026 workbook with its dates shifted and every number perturbed by a few percent,
written as .xlsx. That gives what makes this corpus hard: many reports with identical layout and similar
numbers, distinguishable only by their date.
"""
from __future__ import annotations

import datetime as dt
import random
from pathlib import Path

ORIGINAL_REPORTING = "27-May-2026"


def _decimals(v: float) -> int:
    if float(v).is_integer():
        return 0
    return min(3, len(repr(float(v)).split(".")[1]))


def build_corpus(source: Path, out_dir: Path, last_day: dt.date, n_days: int, skip: set[dt.date] = frozenset(),
                 seed: int = 1) -> list[dt.date]:
    import openpyxl

    from gridrag.pipeline import load_workbook, sniff_path

    sheets = load_workbook(source, sniff_path(source))
    days = []
    for k in range(n_days):
        d = last_day - dt.timedelta(days=k)
        if d in skip:
            continue
        rng = random.Random(seed * 100_003 + k)
        wb = openpyxl.Workbook()
        wb.remove(wb.active)
        new_reporting = f"{(d + dt.timedelta(days=1)).day:02d}-{(d + dt.timedelta(days=1)):%b-%Y}"
        for sh in sheets:
            ws = wb.create_sheet(sh.name)
            for row in sh.rows:
                out = []
                for v in row:
                    if isinstance(v, str) and v.strip() == ORIGINAL_REPORTING:
                        v = new_reporting
                    elif isinstance(v, float) and v != 0 and k > 0:
                        v = round(v * (1 + rng.uniform(-0.06, 0.06)), _decimals(v))
                        v = float(int(v)) if _decimals(v) == 0 else v
                    out.append(v)
                ws.append(out)
        path = out_dir / f"{d.year:04d}" / f"{d:%d.%m.%y}_NLDC_PSP_{900 + k}.xlsx"
        path.parent.mkdir(parents=True, exist_ok=True)
        wb.save(path)
        days.append(d)
    return days
