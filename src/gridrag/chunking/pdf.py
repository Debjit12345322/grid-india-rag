"""Section-aware chunks for PDF reports (2017-2022).

PDF text comes as lines (pdfplumber, the same call the pipeline uses), with display-rounded values and
labels that wrap around their numbers. Sections are found with the pipeline's anchor regexes; the
state table is split by region using the entity registry.
"""
from __future__ import annotations

import re

from gridrag.chunking import render as rd
from gridrag.chunking.base import Chunk, ChunkParams, batched
from gridrag.pipeline import (REGION_NAMES, R, entity_name, entity_region, pdf_anchors, pdf_header_cols,
                              pdf_split_values, pdf_state_order)

REGION_TABLES = {"A", "B", "D", "E", "F", "G"}
END_OF_SUMMARY = re.compile(r"^(executive director|inter-?regional exchanges|cross border|15 min)", re.I)
_VALUE_TOKEN = re.compile(r"^(-+|[+-]?\d[\d,]*(\.\d+)?|\d{1,2}:\d{2}|\d+/)$")
_TAIL = re.compile(r"^\(|^\d{1,2}:\d{2}\s*hrs", re.I)
KV_TABLES = {"A", "E", "F", "G"}
COLUMN_NAMES = {**{c: f"{c} ({n})" for c, n in R.REGIONS.items()}, "ALL": "TOTAL (All India)", "EXTRA": "% Share"}
STATE_COLUMN_NAMES = {
    "max_demand_met_mw": "Max.Demand Met during the day (MW)", "shortage_at_max_demand_mw": "Shortage during maximum Demand (MW)",
    "energy_met_mu": "Energy Met (MU)", "drawal_schedule_mu": "Drawal Schedule (MU)", "od_ud_mu": "OD(+)/UD(-) (MU)",
    "@od_ud_max": "Max OD(+)/UD(-) (MW)", "energy_shortage_mu": "Energy Shortage (MU)",
}


def _n_values(line: str) -> int:
    return sum(1 for t in line.split() if _VALUE_TOKEN.match(t))


def pdf_chunks(meta: rd.DocMeta, data: dict, mode: str, p: ChunkParams) -> list[Chunk]:
    lines: list[str] = data["lines"]
    anchors = pdf_anchors(lines)
    if not anchors:
        return windows(meta, lines, "page-text", p)
    groups: dict[int, list[str]] = {}
    for key, i in anchors.items():
        groups.setdefault(i, []).append(key)
    starts = sorted(groups)
    last = starts[-1]
    end = next((j for j in range(last + 1, len(lines)) if END_OF_SUMMARY.match(lines[j])),
               min(len(lines), last + p.max_table_rows))
    out: list[Chunk] = []
    if starts[0] > 0:
        out.append(Chunk("header", "\n".join(lines[:starts[0]]), rd.context_header(meta, rd.SECTION_DESC["header"]), ["ALL"]))
    for i, s in enumerate(starts):
        e = starts[i + 1] if i + 1 < len(starts) else end
        keys = "+".join(sorted(groups[s]))
        body = lines[s + 1:e]
        if "C" in groups[s]:
            out += _states(meta, keys, lines[s], body, mode, p)
        else:
            out += _block(meta, keys, lines[s], body, mode, p)
    if end < len(lines):
        out += windows(meta, lines[end:], "annex", p)
    return out


def region_kv(body: list[str]) -> list[str] | None:
    """PDF region tables carry their columns only by position. Name every value with its column, using the
    pipeline's own positional rule: 'Energy Met (MU): NR (Northern Region) = 1884; WR (Western Region) = 1785; ...'."""
    hdr_i = next((i for i, ln in enumerate(body[:4]) if sum(c in R.REGIONS for c in pdf_header_cols(ln)) >= 4), None)
    if hdr_i is None:
        return None
    cols = pdf_header_cols(body[hdr_i])
    items: list[list] = []
    pending: list[str] = []
    for ln in body[hdr_i + 1:]:
        split = pdf_split_values(ln, len(cols))
        if split:
            label, vals = split
            items.append([" ".join(pending + ([label] if label else [])).strip(), vals])
            pending = []
        elif items and not pending and _TAIL.match(ln):
            items[-1][0] += " " + ln                 # "(at" ... "20:00 hrs; from RLDCs)" wraps below the numbers
        else:
            pending.append(ln)
    if not items:
        return None
    lines = [f"{label or 'value'}: " + "; ".join(f"{COLUMN_NAMES.get(c, c)} = {v}" for c, v in zip(cols, vals))
             for label, vals in items]
    return lines + pending


def _block(meta, keys: str, title: str, body: list[str], mode: str, p: ChunkParams) -> list[Chunk]:
    ctx = rd.context_header(meta, rd.section_description(keys))
    geos = ["ALL", *R.REGIONS] if keys in ("A", "E", "F", "G") else ["ALL"]
    kv = region_kv(body) if keys in KV_TABLES else None
    if kv is not None:
        if mode == "row":
            return [Chunk(keys, f"{title}\n{line}", ctx, geos) for line in kv]
        body = kv
    elif mode == "row" and keys in REGION_TABLES:
        hdr_i = next((i for i, ln in enumerate(body) if sum(t in R.REGIONS for t in ln.split()) >= 4 or "FVI" in ln), None)
        header = body[hdr_i] if hdr_i is not None else ""
        out = []
        for i, ln in enumerate(body):
            if i == hdr_i or _n_values(ln) < 2:
                continue
            parts = []
            if i > 0 and i - 1 != hdr_i and _n_values(body[i - 1]) == 0:
                parts.append(body[i - 1])
            parts.append(ln)
            nxt = body[i + 1] if i + 1 < len(body) else ""
            if nxt and (_n_values(nxt) == 0 or (_n_values(nxt) < 2 and nxt[:1] in "0123456789(")):
                parts.append(nxt)
            out.append(Chunk(keys, "\n".join([title, f"Columns: {header}" if header else ""] + parts).replace("\n\n", "\n"), ctx, geos))
        if out:
            return out
    result = []
    parts = batched(body, p.max_table_rows)
    for i, part in enumerate(parts, 1):
        result.append(Chunk(keys if len(parts) == 1 else f"{keys}:{i}", "\n".join([title] + part), ctx, geos))
    return result


def _entity_line(line: str) -> tuple[str, str, str] | None:
    """'NR UP 27644 0 623.4 ...' -> ('UP', 'UP (Uttar Pradesh) [NR]: Max.Demand Met during the day (MW) = 27644; ...', 'NR')."""
    line = re.sub(r"(-?\d+(?:\.\d+)?)/\s+(-?\d+(?:\.\d+)?)", r"\1/\2", line)   # '0/ 0' -> '0/0'
    toks = line.split()
    if toks and toks[0] in R.REGIONS and len(toks) > 1:
        toks = toks[1:]                            # merged "Region" marker printed on one row of the block
    name = []
    while toks and not _VALUE_TOKEN.match(toks[0]) and not re.match(r"^-?\d", toks[0]):
        name.append(toks.pop(0))
    if not name or not toks:
        return None
    display, code = rd.expand_entity(" ".join(name))
    if code is None:
        return None
    region = entity_region(code) or "?"
    order = pdf_state_order()
    if len(toks) == len(order):                    # same positional rule as the pipeline
        text = f"{display} [{region}]: " + "; ".join(f"{STATE_COLUMN_NAMES[m]} = {v}" for m, v in zip(order, toks))
    else:
        text = " ".join([display] + toks)
    return code, text, region


def _states(meta, keys: str, title: str, body: list[str], mode: str, p: ChunkParams) -> list[Chunk]:
    parsed = [(i, _entity_line(ln)) for i, ln in enumerate(body)]
    ent = [(i, x) for i, x in parsed if x]
    if not ent:
        return _block(meta, keys, title, body, mode, p)
    header_lines = body[:ent[0][0]]
    blocks: dict[str, list[tuple[str, str]]] = {}
    for _i, (code, text, reg) in ent:
        blocks.setdefault(reg, []).append((code, text))
    out = []
    for reg, items in blocks.items():
        region_name = REGION_NAMES.get(reg, reg)
        desc = rd.section_description("C", region=reg, region_name=region_name,
                                      entities=", ".join(entity_name(c) for c, _ in items))
        ctx = rd.context_header(meta, desc)
        heading = f"{title} - {region_name} ({reg})"
        if mode == "row":
            cols = " / ".join(header_lines)
            for code, text in items:
                body = f"{heading}\n{text}" if "]: " in text else f"{heading}\nColumns: {cols}\n{text} [{reg}]"
                out.append(Chunk(f"C:{reg}", body, ctx, [reg, code]))
        else:
            kv = all("]: " in t for _, t in items)
            out.append(Chunk(f"C:{reg}", "\n".join([heading] + ([] if kv else header_lines) + [t for _, t in items]), ctx,
                             [reg] + [c for c, _ in items]))
    return out


def windows(meta, lines: list[str], prefix: str, p: ChunkParams) -> list[Chunk]:
    out = []
    for i, part in enumerate(batched(lines, p.max_table_rows), 1):
        if not part:
            continue
        title = next((ln for ln in part if ln.isupper() and len(ln) > 8), part[0])[:120]
        ctx = rd.context_header(meta, rd.SECTION_DESC["annex"].format(title=title))
        out.append(Chunk(f"{prefix}:{i}", "\n".join(part), ctx, []))
    return out
