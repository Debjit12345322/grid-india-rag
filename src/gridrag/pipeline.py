"""The only module that imports the pipeline package (repo grid-india-pipeline, package `gridindia`).

Reusing it means the RAG side finds report sections with exactly the same title regexes, workbook
loaders and state/UT aliases that built the warehouse, so a layout change only has to be taught once.
"""
from __future__ import annotations

try:
    from gridindia import registry as R  # noqa: F401
    from gridindia.parse.grid import Sheet, load_workbook, sniff_path  # noqa: F401
    from gridindia.parse.workbook_report import pick_main_sheet  # noqa: F401
except ImportError as exc:  # pragma: no cover - environment problem, not a code path
    raise ImportError(
        "grid-india-rag needs the pipeline package in the same environment: "
        "pip install -e ../grid-india-pipeline"
    ) from exc


def pdf_lines(path):
    from gridindia.parse.pdf_report import pdf_lines as _pdf_lines

    return _pdf_lines(path)


def pdf_anchors(lines: list[str]) -> dict[str, int]:
    """{section letter: line index}. Private helper in the pipeline; wrapped here so a rename breaks one place."""
    from gridindia.parse.pdf_report import _anchors

    return _anchors(lines)


REGION_NAMES: dict[str, str] = {**R.REGIONS, "ALL": "All India"}


def entity_region(code: str) -> str | None:
    e = R.ENTITY_BY_CODE.get(code)
    return e.region if e else None


def entity_name(code: str) -> str:
    e = R.ENTITY_BY_CODE.get(code)
    return e.name if e else REGION_NAMES.get(code, code)


def geo_labels(code: str) -> list[str]:
    """Every spelling a report may use for a geography (used by evidence checks)."""
    if code == "ALL":
        return ["TOTAL", "All India", "All-India"]
    if code in R.REGIONS:
        return [code, R.REGIONS[code]]
    e = R.ENTITY_BY_CODE[code]
    return sorted({e.name, *e.aliases}, key=len, reverse=True)


def pdf_split_values(line: str, k: int):
    """'Energy Met (MU) 1884 1785 ...' -> ('Energy Met (MU)', last k value tokens), as the pipeline reads it."""
    from gridindia.parse.pdf_report import _split_values

    return _split_values(line, k)


def pdf_header_cols(line: str) -> list[str]:
    """'NR WR SR ER NER TOTAL' -> ['NR', 'WR', 'SR', 'ER', 'NER', 'ALL'] (the pipeline's positional column rule)."""
    from gridindia.parse.pdf_report import _header_cols

    return _header_cols(line)


def pdf_state_order() -> tuple[str, ...]:
    from gridindia.parse.pdf_report import STATE_ORDER_7

    return STATE_ORDER_7
