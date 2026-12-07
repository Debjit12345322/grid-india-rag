"""Text helpers shared by chunking, BM25, query parsing and scoring.

The one idea worth knowing: dates are normalised before tokenising, so "05.03.2021", "2021-03-05",
"5 March 2021" and "March 5th, 2021" all become the tokens [5, march, 2021] on both the
document side and the query side.
"""
from __future__ import annotations

import calendar
import datetime as dt
import math
import re

MONTHS = [m.lower() for m in calendar.month_name[1:]]
_MONTH_LOOKUP = {m: i + 1 for i, m in enumerate(MONTHS)}
_MONTH_LOOKUP.update({m[:3]: i + 1 for i, m in enumerate(MONTHS)})
_MONTH_LOOKUP["sept"] = 9
_MONTH_RE = r"(january|february|march|april|may|june|july|august|september|october|november|december|jan|feb|mar|apr|jun|jul|aug|sept|sep|oct|nov|dec)"
_ORD = r"(?:st|nd|rd|th)?"


# --------------------------------------------------------------------------- numbers / cells

def fmt_num(v: float | int | None) -> str:
    """Display a number the way a reader would type it: 1785.3, 13997, -0.21 (at most 3 decimals)."""
    if v is None:
        return ""
    f = float(v)
    if math.isnan(f):
        return ""
    if f.is_integer():
        return str(int(f))
    s = f"{f:.3f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def fmt_cell(v: object) -> str:
    """Render one workbook cell (as loaded by the pipeline) as text."""
    if v is None:
        return ""
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, (int, float)):
        return fmt_num(v)
    if isinstance(v, dt.datetime):
        return f"{v.day:02d}-{v:%b}-{v.year}"
    if isinstance(v, dt.time):
        return f"{v.hour}:{v.minute:02d}"
    if isinstance(v, dt.date):
        return f"{v.day:02d}-{v:%b}-{v.year}"
    return re.sub(r"\s+", " ", str(v)).strip()


_NUMERIC_CELL = re.compile(r"^[+-]?\d[\d,]*(\.\d+)?$|^[+-]?\.\d+$")


def is_numeric(text: str) -> bool:
    return bool(_NUMERIC_CELL.match(text.strip()))


_NUM_IN_TEXT = re.compile(r"(?<![\w.])[+-]?\d[\d,]*(?:\.\d+)?(?![\w.]*\d)")


def numbers_in(text: str) -> list[float]:
    out = []
    for m in _NUM_IN_TEXT.finditer(text):
        try:
            out.append(float(m.group(0).replace(",", "")))
        except ValueError:
            continue
    return out


def close(a: float, b: float, abs_tol: float, rel_tol: float) -> bool:
    return abs(a - b) <= max(abs_tol, rel_tol * abs(b))


def minutes_to_hhmm(minutes: float) -> str:
    m = int(round(minutes)) % 1440
    return f"{m // 60:02d}:{m % 60:02d}"


def time_in(text: str, hhmm: str) -> bool:
    h, m = hhmm.split(":")
    return re.search(rf"(?<![\d:])0?{int(h)}[:.]{m}(?![\d])", text) is not None


def label_in(text: str, label: str) -> bool:
    """Case-sensitive whole-token match for short codes (NR, UP), case-insensitive otherwise."""
    pat = rf"(?<![A-Za-z0-9]){re.escape(label)}(?![A-Za-z0-9])"
    flags = 0 if (len(label) <= 3 and label.isupper()) else re.IGNORECASE
    return re.search(pat, text, flags) is not None


# --------------------------------------------------------------------------- dates

def date_phrases(d: dt.date) -> str:
    """Several spellings of one date, for contextual chunk headers."""
    return f"{d:%A} {d.day} {d:%B} {d.year} ({d.isoformat()}; {d:%d.%m.%Y}; {d:%d/%m/%Y}; {d.day:02d}-{d:%b}-{d.year})"


def _year(y: str) -> int:
    return int(y) + 2000 if len(y) == 2 else int(y)


def _mk(y: int, m: int, d: int) -> dt.date | None:
    try:
        return dt.date(y, m, d)
    except ValueError:
        return None


_DATE_PATTERNS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"(?<!\d)(\d{4})-(\d{1,2})-(\d{1,2})(?!\d)"), "ymd"),
    (re.compile(r"(?<![\d.])(\d{1,2})[./-](\d{1,2})[./-](\d{4}|\d{2})(?![\d.]*\d)"), "dmy"),
    (re.compile(rf"(?<!\d)(\d{{1,2}}){_ORD}(?:\s+of)?[\s-]+{_MONTH_RE}\.?[\s,-]+(\d{{4}}|\d{{2}})(?!\d)", re.I), "d_mon_y"),
    (re.compile(rf"\b{_MONTH_RE}\.?\s+(\d{{1,2}}){_ORD},?\s+(\d{{4}})(?!\d)", re.I), "mon_d_y"),
]


def find_dates(text: str) -> list[tuple[int, int, dt.date]]:
    """All calendar dates in `text` as (start, end, date), left to right, non-overlapping."""
    found: list[tuple[int, int, dt.date]] = []
    for pat, kind in _DATE_PATTERNS:
        for m in pat.finditer(text):
            if any(s < m.end() and m.start() < e for s, e, _ in found):
                continue
            g = m.groups()
            if kind == "ymd":
                d = _mk(int(g[0]), int(g[1]), int(g[2]))
            elif kind == "dmy":
                d = _mk(_year(g[2]), int(g[1]), int(g[0]))
            elif kind == "d_mon_y":
                d = _mk(_year(g[2]), _MONTH_LOOKUP[g[1].lower()], int(g[0]))
            else:
                d = _mk(int(g[2]), _MONTH_LOOKUP[g[0].lower()], int(g[1]))
            if d is not None and 1990 <= d.year <= 2100:
                found.append((m.start(), m.end(), d))
    return sorted(found)


_MONTH_YEAR = re.compile(rf"\b{_MONTH_RE}\.?,?\s+(\d{{4}})\b", re.I)


def find_month_ranges(text: str) -> list[tuple[dt.date, dt.date]]:
    """'October 2023' -> (2023-10-01, 2023-10-31), skipping months that are part of a full date."""
    taken = [(s, e) for s, e, _ in find_dates(text)]
    out = []
    for m in _MONTH_YEAR.finditer(text):
        if any(s <= m.start() < e for s, e in taken):
            continue
        y, mo = int(m.group(2)), _MONTH_LOOKUP[m.group(1).lower()]
        out.append((dt.date(y, mo, 1), dt.date(y, mo, calendar.monthrange(y, mo)[1])))
    return out


def normalize_dates(text: str) -> str:
    parts, last = [], 0
    for s, e, d in find_dates(text):
        parts.append(text[last:s])
        parts.append(f" {d.day} {MONTHS[d.month - 1]} {d.year} ")
        last = e
    parts.append(text[last:])
    return "".join(parts)


# --------------------------------------------------------------------------- tokens (BM25, hashing)

STOPWORDS = frozenset(
    "a an and are as at be by did do does during for from had has have how in is it its of on or "
    "the to was were what when which who with much many day".split()
)
_TOKEN = re.compile(r"[a-z]+|\d+(?:\.\d+)?")


def tokenize(text: str) -> list[str]:
    out = []
    for tok in _TOKEN.findall(normalize_dates(text).lower()):
        if tok[0].isdigit():
            tok = tok.rstrip("0").rstrip(".") if "." in tok else (tok.lstrip("0") or "0")
            tok = tok or "0"
        elif tok in STOPWORDS:
            continue
        out.append(tok)
    return out
