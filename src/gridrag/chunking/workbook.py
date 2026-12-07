"""Section-aware chunks for XLS/XLSX reports (2023 onwards).

Sections are located with the pipeline's own title regexes (A. Power Supply Position ..., C. ...),
never by fixed cell positions. Section C (states) is split into one chunk per region so each chunk
stays well inside the embedding model's 512-token window.
"""
from __future__ import annotations

import re

from gridrag.chunking import render as rd
from gridrag.chunking.base import Chunk, ChunkParams, batched
from gridrag.pipeline import REGION_NAMES, R, Sheet, entity_name, entity_region, pick_main_sheet

REGION_TABLES = {"A", "B", "D", "E", "F", "G"}   # one row = one metric across regions (row strategy -> key/value)
_TIME = re.compile(r"^\d{1,2}:\d{2}$")


def _sheets(data: dict) -> list[Sheet]:
    return [Sheet(s["name"], [[c if c else None for c in row] for row in s["rows"]]) for s in data["sheets"]]


def _rows(sheet: Sheet, r0: int, r1: int) -> list[list[str]]:
    return [[sheet.text(r, c) for c in range(len(sheet.rows[r]))] for r in range(max(r0, 0), min(r1, sheet.nrows))]


def workbook_chunks(meta: rd.DocMeta, data: dict, mode: str, p: ChunkParams) -> list[Chunk]:
    sheets = _sheets(data)
    main, anchors = pick_main_sheet(sheets)
    ts = find_timeseries(sheets)
    out: list[Chunk] = []
    if main is not None and anchors:
        out += _main_sheet(meta, main, anchors, mode, p)
    elif main is not None:
        out += _annex_sheet(meta, main, p)
    for sh in sheets:
        if sh is main:
            continue
        if ts and sh is ts[0]:
            out += _timeseries(meta, sh, ts[1], p)
        else:
            out += _annex_sheet(meta, sh, p)
    return out


# --------------------------------------------------------------------------- main sheet (sections A-I)

def _main_sheet(meta, main: Sheet, anchors: dict, mode: str, p: ChunkParams) -> list[Chunk]:
    groups: dict[int, list[str]] = {}
    for key, (r, _c) in anchors.items():
        groups.setdefault(r, []).append(key)   # H and I share a row in current layouts
    starts = sorted(groups)
    out: list[Chunk] = []
    pre = [r for r in _rows(main, 0, starts[0]) if any(r)]
    if pre:
        out.append(Chunk("header", "\n".join(rd.render_row(r) for r in pre),
                         rd.context_header(meta, rd.SECTION_DESC["header"]), ["ALL"]))
    for i, r0 in enumerate(starts):
        r1 = starts[i + 1] if i + 1 < len(starts) else main.nrows
        keys = "+".join(sorted(groups[r0]))
        title = " / ".join(c for c in _rows(main, r0, r0 + 1)[0] if c)
        body = [r for r in _rows(main, r0 + 1, r1) if any(r)]
        if "C" in groups[r0]:
            out += states_chunks(meta, keys, title, body, mode, p)
        else:
            out += table_chunks(meta, keys, title, body, mode, p)
    return out


def table_chunks(meta, keys: str, title: str, rows: list[list[str]], mode: str, p: ChunkParams) -> list[Chunk]:
    if not rows:
        return [Chunk(keys, title, rd.context_header(meta, rd.section_description(keys)), ["ALL"])]
    cols = rd.used_columns(rows)
    cells = rd.project(rows, cols)
    hdr_rows, data_rows = rd.split_header(cells)
    header = rd.merge_header(hdr_rows, len(cols)) if hdr_rows else []
    header_line = rd.render_row(header) if header else ""
    ctx = rd.context_header(meta, rd.section_description(keys))
    geos = ["ALL", *R.REGIONS] if keys in ("A", "E", "F", "G") else ["ALL"]
    if mode == "row" and keys in REGION_TABLES and header and data_rows:
        out = []
        for r in data_rows:
            li = next((i for i, v in enumerate(r) if v and not rd.is_value(v)), None)
            label = r[li] if li is not None else ""
            out.append(Chunk(keys, f"{title}\n" + rd.kv_row(label, header, r, {li} if li is not None else set()), ctx, geos))
        return out
    lines = [rd.render_row(r) for r in (data_rows if header else cells)]
    parts = batched(lines, p.max_table_rows)
    out = []
    for i, part in enumerate(parts, 1):
        body = "\n".join([title] + ([header_line] if header_line else []) + part)
        out.append(Chunk(keys if len(parts) == 1 else f"{keys}:{i}", body, ctx, geos))
    return out


def states_chunks(meta, keys: str, title: str, rows: list[list[str]], mode: str, p: ChunkParams) -> list[Chunk]:
    """Section C, one chunk per region (section strategy) or per state/UT (row strategy)."""
    ent_rows = []
    for i, r in enumerate(rows):
        for c in range(min(len(r), 4)):
            code = R.resolve_entity(r[c]) if r[c] else None
            if code:
                ent_rows.append((i, c, code))
                break
    if not ent_rows:
        return table_chunks(meta, keys, title, rows, mode, p)
    ecol = ent_rows[0][1]
    keep = [c for c in rd.used_columns(rows) if c >= ecol]          # drop the merged "Region" marker column
    header = rd.merge_header(rd.project(rows[:ent_rows[0][0]], keep), len(keep))
    header_line = rd.render_row(header)
    e_idx = keep.index(ecol) if ecol in keep else 0
    blocks: dict[str, list[tuple[str, list[str]]]] = {}
    for i, c, code in ent_rows:
        cells = rd.project([rows[i]], keep)[0]
        cells[e_idx], _ = rd.expand_entity(rows[i][c])
        blocks.setdefault(entity_region(code) or "?", []).append((code, cells))
    out: list[Chunk] = []
    for reg, items in blocks.items():
        region_name = REGION_NAMES.get(reg, reg)
        desc = rd.section_description("C", region=reg, region_name=region_name,
                                      entities=", ".join(entity_name(code) for code, _ in items))
        ctx = rd.context_header(meta, desc)
        heading = f"{title} - {region_name} ({reg})"
        if mode == "row":
            for code, cells in items:
                body = f"{heading}\n" + rd.kv_row(f"{cells[e_idx]} [{reg}]", header, cells, {e_idx})
                out.append(Chunk(f"C:{reg}", body, ctx, [reg, code]))
        else:
            body = "\n".join([heading, header_line] + [rd.render_row(cells) for _, cells in items])
            out.append(Chunk(f"C:{reg}", body, ctx, [reg] + [code for code, _ in items]))
    return out


# --------------------------------------------------------------------------- 15-minute sheet and annexures

def find_timeseries(sheets: list[Sheet]) -> tuple[Sheet, int] | None:
    for sh in sheets:
        for r in range(min(sh.nrows, 12)):
            found = {R.match_label(sh.text(r, c), R.TIMESERIES_COLUMNS) for c in range(len(sh.rows[r])) if sh.text(r, c)}
            if "@time" in found and "ts_demand_met_mw" in found:
                return sh, r
    return None


def _timeseries(meta, sh: Sheet, hrow: int, p: ChunkParams) -> list[Chunk]:
    hdr = [sh.text(hrow, c) for c in range(len(sh.rows[hrow]))]
    tcol = next(c for c, v in enumerate(hdr) if v and R.match_label(v, R.TIMESERIES_COLUMNS) == "@time")
    cols = [c for c, v in enumerate(hdr) if v]
    header_line = rd.render_row(rd.project([hdr], cols)[0])
    data, notes = [], []
    for r in range(hrow + 1, sh.nrows):
        row = [sh.text(r, c) for c in range(len(sh.rows[r]))]
        if tcol < len(row) and _TIME.match(row[tcol]):
            data.append(rd.project([row], cols)[0])
        elif data and any(row):
            notes.append(" ".join(v for v in row if v))
    out: list[Chunk] = []
    for block in batched(data, p.ts_block_slots):
        if not block:
            continue
        span = f"{block[0][cols.index(tcol)]}-{block[-1][cols.index(tcol)]}"
        ctx = rd.context_header(meta, rd.SECTION_DESC["TS"].format(span=span.replace("-", " to ")))
        body = "\n".join(["15-minute All-India SCADA data (instantaneous)", header_line] + [rd.render_row(b) for b in block])
        out.append(Chunk(f"TS {span}", body, ctx, ["ALL"]))
    return out


def _annex_sheet(meta, sh: Sheet, p: ChunkParams) -> list[Chunk]:
    rows = [r for r in _rows(sh, 0, sh.nrows) if any(r)]
    if not rows:
        return []
    title = " ".join(c for c in rows[0] if c)[:150]
    cols = rd.used_columns(rows)
    cells = rd.project(rows, cols)
    hidx = next((i for i, r in enumerate(cells) if sum(1 for v in r if v and not rd.is_value(v)) >= 3), None)
    header_line = rd.render_row(cells[hidx]) if hidx is not None else ""
    data = cells[hidx + 1:] if hidx is not None else cells[1:]
    lines = [rd.render_row(r) for r in data if any(r)]
    ctx = rd.context_header(meta, rd.SECTION_DESC["annex"].format(title=f"sheet '{sh.name}' - {title}"))
    out = []
    for i, part in enumerate(batched(lines, max(8, p.max_table_rows // 2)), 1):   # wide annex rows: smaller blocks
        body = "\n".join([f"Sheet {sh.name}: {title}"] + ([header_line] if header_line else []) + part)
        out.append(Chunk(f"sheet:{sh.name}:{i}", body, ctx, []))
    return out
