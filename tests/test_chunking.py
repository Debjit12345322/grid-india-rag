from gridrag.chunking import chunk_document
from gridrag.metrics import has_evidence

CORE = {"A", "B", "C:NR", "C:WR", "C:SR", "C:ER", "C:NER", "D", "E", "F", "G", "H+I"}


def _by_section(chunks):
    out = {}
    for c in chunks:
        out.setdefault(c.section, []).append(c)
    return out


def test_workbook_section_chunks(may26, meta):
    chunks = chunk_document(meta, may26, "section")
    secs = _by_section(chunks)
    assert CORE <= set(secs)
    assert sum(s.startswith("TS ") and s != "TS notes" for s in secs) == 24   # 96 slots / 4 per chunk
    er = secs["C:ER"][0]
    assert "Data date: Tuesday 26 May 2026" in er.header and "2026-05-26" in er.header
    assert "Bihar | 8031 | 0 | 142.89" in er.body and "DVC (Damodar Valley Corporation)" in er.body
    assert set(er.geo_codes) >= {"ER", "BR", "WB", "OD"}
    assert "UP (Uttar Pradesh)" in secs["C:NR"][0].body
    assert max(c.n_words for c in chunks) < 450                                # stays inside a 512-token encoder
    assert has_evidence(er.text, {"labels": ["Bihar"], "number": 142.89, "abs_tol": 0.051, "rel_tol": 5e-4})
    assert not has_evidence(er.text, {"labels": ["Bihar"], "number": 150.0, "abs_tol": 0.051, "rel_tol": 5e-4})
    assert not has_evidence(er.text, {"labels": ["Punjab"], "number": 142.89, "abs_tol": 0.051, "rel_tol": 5e-4})


def test_noctx_and_fixed_have_no_header(may26, meta):
    assert all(c.header == "" for c in chunk_document(meta, may26, "section_noctx"))
    fixed = chunk_document(meta, may26, "fixed")
    assert all(c.header == "" for c in fixed) and len(fixed) > 10
    assert "27-May-2026" in fixed[0].body                                     # only the first window knows the date
    assert sum("27-May-2026" in c.body for c in fixed) < len(fixed) / 2


def test_workbook_row_chunks(may26, meta):
    rows = chunk_document(meta, may26, "row")
    bihar = [c for c in rows if c.body.split("\n")[-1].startswith("Bihar [ER]")]
    assert len(bihar) == 1 and "Energy Met (MU) = 142.89" in bihar[0].body and bihar[0].geo_codes == ["ER", "BR"]
    energy = [c for c in rows if c.section == "A" and "Energy Met (MU):" in c.body]
    assert energy and "WR (Western Region) = 1785.3" in energy[0].body


def test_pdf_section_chunks(may26_pdf, meta):
    chunks = chunk_document(meta, may26_pdf, "section")
    secs = _by_section(chunks)
    assert CORE <= set(secs)
    er = secs["C:ER"][0].body
    # PDF columns are positional; chunks name every value with its column (PDF values are display-rounded)
    assert "Bihar [ER]: Max.Demand Met during the day (MW) = 8031" in er and "Energy Met (MU) = 142.9;" in er
    assert "DVC (Damodar Valley Corporation) [ER]" in er
    assert "Energy Met (MU): NR (Northern Region) = 1884; WR (Western Region) = 1785;" in secs["A"][0].body
    assert "Time Of Maximum Demand Met: NR (Northern Region) = 22:24;" in secs["A"][0].body
    assert any(s.startswith("annex") for s in secs)                                    # line-flow pages kept separately


def test_pdf_row_chunks_keep_wrapped_labels(may26_pdf, meta):
    rows = [c for c in chunk_document(meta, may26_pdf, "row") if c.section == "A"]
    evening = next(c for c in rows if "80203" in c.body)
    assert "Demand Met during Evening Peak" in evening.body and "20:00 hrs; from RLDCs)" in evening.body
