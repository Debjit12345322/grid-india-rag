"""Turning report tables into chunk text: header merging, label expansion and contextual headers."""
from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass

from gridrag.pipeline import R, entity_name
from gridrag.text import date_phrases, is_numeric


@dataclass(frozen=True)
class DocMeta:
    doc_id: int
    report_date: dt.date          # the day the data describes
    reporting_date: dt.date | None
    file_format: str
    file_name: str


SECTION_DESC: dict[str, str] = {
    "header": "Report header.",
    "A": ("Section A: power supply position at All-India and regional level (NR Northern, WR Western, SR Southern, "
          "ER Eastern, NER North-Eastern; TOTAL = All India): demand met during evening peak, peak shortage, "
          "energy met, hydro, wind and solar generation, energy shortage, maximum demand met during the day "
          "and its time."),
    "B": "Section B: All-India frequency profile: frequency variation index (FVI) and % of time in frequency bands.",
    "C": ("Section C: power supply position in states, {region_name} ({region}): {entities}. Columns: maximum "
          "demand met during the day, shortage during maximum demand, energy met, drawal schedule, "
          "over-drawal/under-drawal, maximum OD/UD, energy shortage."),
    "D": "Section D: transnational exchanges with Bhutan, Nepal and Bangladesh (import +, export -).",
    "E": "Section E: inter-regional import/export by region: schedule, actual, over/under-drawal (MU).",
    "F": "Section F: generation capacity under outage (MW) by region: central sector, state sector, total.",
    "G": ("Section G: source-wise gross generation (MU) by region: coal, lignite, hydro, nuclear, "
          "gas/naphtha/diesel, RES (wind, solar, biomass), total, and shares."),
    "H": "Section H: All-India demand diversity factor (based on regional and on state maximum demands).",
    "I": "Section I: All-India peak demand and shortage at solar and non-solar hours, with their times.",
    "TS": ("15-minute All-India SCADA time series, {span}: frequency, demand met, nuclear, wind, solar, hydro, "
           "gas, thermal, storage and other generation, net demand met, total generation."),
    "annex": "Annexure: {title}.",
}

_REGION_EXPANSION = {code: f"{code} ({name})" for code, name in R.REGIONS.items()}
_REGION_EXPANSION.update({"ALL": "All India", "TOTAL": "TOTAL (All India)", "ALL INDIA": "All India"})


def context_header(meta: DocMeta, description: str) -> str:
    published = f" Published {meta.reporting_date.day} {meta.reporting_date:%B %Y}." if meta.reporting_date else ""
    return (f"Grid-India daily Power Supply Position (PSP) report. Data date: {date_phrases(meta.report_date)}."
            f"{published} {description}")


def section_description(keys: str, **fmt) -> str:
    parts = []
    for k in keys.split("+"):
        tmpl = SECTION_DESC.get(k)
        if tmpl:
            parts.append(tmpl.format(**fmt) if fmt else tmpl)
    return " ".join(parts) if parts else f"Section {keys}."


# --------------------------------------------------------------------------- tables

def used_columns(rows: list[list[str]]) -> list[int]:
    cols = set()
    for row in rows:
        cols.update(c for c, v in enumerate(row) if v)
    return sorted(cols)


def project(rows: list[list[str]], cols: list[int]) -> list[list[str]]:
    return [[row[c] if c < len(row) else "" for c in cols] for row in rows]


def is_value(cell: str) -> bool:
    return is_numeric(cell) or bool(re.match(r"^-?\d{1,2}:\d{2}$", cell)) or cell.strip() in ("-", "--")


def split_header(rows: list[list[str]]) -> tuple[list[list[str]], list[list[str]]]:
    """Leading rows without any value cell are the (possibly multi-row) column header."""
    i = 0
    while i < len(rows) and not any(is_value(c) for c in rows[i] if c):
        i += 1
    return rows[:i], rows[i:]


def merge_header(header_rows: list[list[str]], ncols: int) -> list[str]:
    merged = []
    for c in range(ncols):
        parts = [r[c] for r in header_rows if c < len(r) and r[c]]
        merged.append(" ".join(parts))
    return [expand_region(h) for h in merged]


def expand_region(cell: str) -> str:
    key = cell.strip().upper()
    return _REGION_EXPANSION.get(key, cell)


def render_row(cells: list[str]) -> str:
    cells = list(cells)
    while cells and not cells[-1]:
        cells.pop()
    return " | ".join(cells).strip()


def expand_entity(raw: str) -> tuple[str, str | None]:
    """'UP' -> ('UP (Uttar Pradesh)', 'UP'); unknown labels come back unchanged."""
    code = R.resolve_entity(raw)
    if code is None:
        return raw, None
    full = entity_name(code)
    return (raw if R.norm(raw) == R.norm(full) else f"{raw} ({full})"), code


def kv_row(label: str, header: list[str], cells: list[str], skip: set[int]) -> str:
    pairs = [f"{header[c] or f'col{c}'} = {v}" for c, v in enumerate(cells) if c not in skip and v]
    return f"{label}: " + "; ".join(pairs)
