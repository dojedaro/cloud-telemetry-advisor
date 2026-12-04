"""PostgreSQL integration tests. They run only when CTA_TEST_POSTGRES_URL points at an empty, disposable database,
for example: docker run -d -e POSTGRES_PASSWORD=cta -e POSTGRES_USER=cta -e POSTGRES_DB=cta -p 55432:5432 postgres:16
             CTA_TEST_POSTGRES_URL=postgresql://cta:cta@localhost:55432/cta pytest tests/test_postgres.py
The pipeline tables of that database are dropped and recreated."""

import os
import sqlite3
from pathlib import Path

import pytest
from conftest import SERIES
from fastapi.testclient import TestClient
from rdflib.compare import isomorphic

from cta import advisor, dashboard, ontology, pipeline, sources
from cta.api import create_app
from cta.db import TABLES, connect, connect_ro, split_statements

URL = os.environ.get("CTA_TEST_POSTGRES_URL")
pytestmark = pytest.mark.skipif(not URL, reason="set CTA_TEST_POSTGRES_URL to run the PostgreSQL integration tests")


@pytest.fixture(scope="module")
def pg_url(raw_dir):
    pipeline.run(sources.CsvSource(raw_dir), URL, raw_dir / "labels" / "combined_windows.json", series_ids=SERIES)
    return URL


def rows(db_or_path, table):
    if isinstance(db_or_path, Path):
        conn = sqlite3.connect(db_or_path)
        cur = conn.execute(f"SELECT * FROM {table}")
        return sorted(repr(tuple(r)) for r in cur.fetchall())
    sql = f"SELECT * FROM {table}" + (" WHERE key <> 'generated_at'" if table == "run_info" else "")
    return sorted(repr(tuple(r.values())) for r in db_or_path.query(sql))


@pytest.mark.parametrize("table", TABLES)
def test_every_table_equals_the_sqlite_run(pg_url, results_db, table):
    pg = connect_ro(pg_url)
    want = rows(results_db, table)
    if table == "run_info":
        want = [r for r in want if "generated_at" not in r]
    assert len(want) > 0
    assert rows(pg, table) == want


def test_rerun_replaces_the_previous_run(pg_url, raw_dir):
    pipeline.run(sources.CsvSource(raw_dir), pg_url, raw_dir / "labels" / "combined_windows.json", series_ids=SERIES)
    assert connect_ro(pg_url).one("SELECT COUNT(*) AS n FROM series")["n"] == 2


def test_postgres_connection_is_read_only(pg_url):
    ro = connect_ro(pg_url)
    with pytest.raises(Exception, match="read-only"):
        ro.query("DELETE FROM series")
    assert connect(pg_url).dialect == "postgresql"


def test_example_sql_gives_the_same_rows_on_both_engines(pg_url, results_db):
    sql = (Path(__file__).parent.parent / "sql" / "examples.sql").read_text(encoding="utf-8")
    pg, lite = connect_ro(pg_url), connect_ro(results_db)
    for stmt in split_statements(sql):
        a = [tuple(float(v) if hasattr(v, "as_tuple") else v for v in r.values()) for r in pg.query(stmt)]
        b = [tuple(r.values()) for r in lite.query(stmt)]
        assert a == b, stmt


def test_api_serves_from_postgres(pg_url):
    client = TestClient(create_app(pg_url))
    assert client.get("/health").json() == {"status": "ok", "series": 2}
    sid = SERIES[0]
    assert client.get(f"/series/{sid}/anomalies").json()["events"]
    assert client.get("/metrics/forecast").json()
    assert client.get(f"/series/{sid}/capacity").json()["series_id"] == sid
    assert client.post("/advisor/ask", json={"question": f"capacity of {sid}"}).json()["citations"]


def test_graph_dashboard_and_advisor_match_sqlite(pg_url, results_db, tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    g_pg, g_lite = ontology.build_graph(connect_ro(pg_url)), ontology.build_graph(connect_ro(results_db))
    assert isomorphic(g_pg, g_lite)
    d_pg = dashboard.export(connect_ro(pg_url), tmp_path / "pg.js")
    d_lite = dashboard.export(connect_ro(results_db), tmp_path / "lite.js")
    d_pg.pop("generated_at"), d_lite.pop("generated_at")
    for a, b in zip(d_pg["forecast_summary"], d_lite["forecast_summary"], strict=True):  # AVG() may differ in the last bit
        assert a.pop("mean_mase") == pytest.approx(b.pop("mean_mase"), rel=1e-12) and a == b
    d_pg.pop("forecast_summary"), d_lite.pop("forecast_summary")
    assert d_pg == d_lite
    q = "When will the cpu hit its threshold?"
    a1, a2 = advisor.ask(connect_ro(pg_url), q, use_llm=False), advisor.ask(connect_ro(results_db), q, use_llm=False)
    assert a1.answer == a2.answer and a1.citations
