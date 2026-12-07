from __future__ import annotations

import datetime as dt
import os
from pathlib import Path

import pytest

FIXTURES = Path(__file__).parent / "fixtures"
MAY_26 = FIXTURES / "26.05.26_NLDC_PSP_536.xls"                    # public NLDC report, data date 26 May 2026
MAY_26_PDF = FIXTURES / "26.05.26_NLDC_PSP_536_libreoffice.pdf"    # the same workbook printed to PDF
APR_01 = FIXTURES / "01.04.26_NLDC_PSP_726.xls"


@pytest.fixture(scope="session")
def may26():
    from gridrag.extract import extract_file

    return extract_file(MAY_26)


@pytest.fixture(scope="session")
def may26_pdf():
    from gridrag.extract import extract_file

    return extract_file(MAY_26_PDF)


@pytest.fixture()
def meta():
    from gridrag.chunking import DocMeta

    return DocMeta(1, dt.date(2026, 5, 26), dt.date(2026, 5, 27), "xls", MAY_26.name)


@pytest.fixture()
def pg_url():
    """A throwaway database (its psp and rag schemas are dropped). Skips if TEST_DATABASE_URL is unset."""
    url = os.environ.get("TEST_DATABASE_URL")
    if not url:
        pytest.skip("set TEST_DATABASE_URL to a throwaway database with pgvector to run the integration tests")
    try:
        import psycopg

        with psycopg.connect(url, autocommit=True, connect_timeout=3) as conn:
            conn.execute("DROP SCHEMA IF EXISTS rag CASCADE")
            conn.execute("DROP SCHEMA IF EXISTS psp CASCADE")
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"database not reachable: {exc}")
    return url
