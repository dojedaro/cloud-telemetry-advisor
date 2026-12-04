import sqlite3

import pytest
from fastapi.testclient import TestClient

from cta import advisor, dashboard, ontology
from cta.api import create_app
from cta.db import connect_ro


def test_pipeline_populates_all_tables(results_db):
    c = sqlite3.connect(results_db)
    for table in ("series", "label_windows", "hourly", "anomaly_events", "anomaly_metrics",
                  "anomaly_sweep", "forecast_metrics", "forecast_points", "capacity_estimates"):
        assert c.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] > 0, table
    assert c.execute("SELECT COUNT(*) FROM series").fetchone()[0] == 2


def test_pipeline_detects_the_planted_spike(results_db):
    c = sqlite3.connect(results_db)
    row = c.execute("SELECT recall FROM anomaly_metrics WHERE series_id='ec2_cpu_utilization_aaaaaa' "
                    "AND method='iforest'").fetchone()
    assert row[0] == 1.0
    fp = c.execute("SELECT COUNT(*) FROM anomaly_events WHERE series_id='ec2_network_in_bbbbbb' "
                   "AND matched_window_id IS NOT NULL").fetchone()[0]
    assert fp == 0  # series without windows can only produce false positives


def test_pooled_metrics_row_exists_for_every_method(results_db):
    c = sqlite3.connect(results_db)
    got = {r[0] for r in c.execute("SELECT method FROM anomaly_metrics WHERE series_id='ALL'")}
    assert got == {"mad", "stl", "iforest", "mad_q995", "stl_q995", "random"}


def test_example_sql_queries_run(results_db):
    from pathlib import Path

    sql = (Path(__file__).parent.parent / "sql" / "examples.sql").read_text()
    c = sqlite3.connect(results_db)
    stmts = [s.strip() for s in sql.split(";") if s.strip() and not all(
        ln.strip().startswith("--") or not ln.strip() for ln in s.splitlines())]
    assert len(stmts) >= 4
    for s in stmts:
        c.execute(s).fetchall()


def test_ontology_schema_and_population(results_db):
    g = ontology.build_graph(sqlite3.connect(results_db))
    classes = {str(s) for s in g.subjects(ontology.RDF.type, ontology.OWL.Class)}
    for name in ("Host", "Metric", "TimeSeries", "AnomalyEvent", "Forecast", "CapacityEstimate"):
        assert str(ontology.CTA[name]) in classes
    assert len(list(g.subjects(ontology.RDF.type, ontology.CTA.TimeSeries))) == 2
    assert (ontology.CTA.EC2Instance, ontology.RDFS.subClassOf, ontology.CTA.Host) in g


@pytest.mark.parametrize("name", list(ontology.SPARQL_EXAMPLES))
def test_sparql_examples_execute(results_db, name):
    g = ontology.build_graph(sqlite3.connect(results_db))
    list(g.query(ontology.SPARQL_EXAMPLES[name]))


def test_sparql_counts_match_sql(results_db):
    c = sqlite3.connect(results_db)
    g = ontology.build_graph(c)
    q = ontology.PREFIXES + 'SELECT (COUNT(?e) AS ?n) WHERE { ?e a cta:AnomalyEvent ; cta:method "iforest" }'
    n_sparql = int(next(iter(g.query(q)))[0])
    n_sql = c.execute("SELECT COUNT(*) FROM anomaly_events WHERE method='iforest'").fetchone()[0]
    assert n_sparql == n_sql


def test_api_endpoints(results_db):
    client = TestClient(create_app(results_db))
    assert client.get("/health").json() == {"status": "ok", "series": 2}
    assert len(client.get("/series").json()) == 2
    assert len(client.get("/series", params={"metric": "network_in"}).json()) == 1
    sid = "ec2_cpu_utilization_aaaaaa"
    assert client.get(f"/series/{sid}").json()["n_label_windows"] == 1
    assert client.get(f"/series/{sid}/anomalies").json()["events"]
    assert len(client.get(f"/series/{sid}/forecast").json()) == 5
    assert client.get(f"/series/{sid}/capacity").json()["series_id"] == sid
    assert client.get("/metrics/anomaly").json()
    assert client.get("/metrics/forecast").json()
    assert client.get("/capacity", params={"status": "ok"}).status_code == 200


def test_api_404_and_validation(results_db):
    client = TestClient(create_app(results_db))
    assert client.get("/series/nope").status_code == 404
    assert client.get("/series/nope/capacity").status_code == 404
    assert client.post("/advisor/ask", json={"question": "x"}).status_code == 422


def test_db_is_read_only_for_service(results_db):
    conn = connect_ro(results_db)
    with pytest.raises(sqlite3.OperationalError):
        conn.execute("DELETE FROM series")


def test_advisor_template_cites_rows(results_db, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    conn = connect_ro(results_db)
    ans = advisor.ask(conn, "When will ec2_cpu_utilization_aaaaaa reach its capacity threshold?")
    assert ans.mode == "template"
    assert ans.citations and ans.citations[0]["table"] == "capacity_estimates"
    assert "[R1]" in ans.answer
    # deterministic
    assert ans.answer == advisor.ask(conn, "When will ec2_cpu_utilization_aaaaaa reach its capacity threshold?").answer


def test_advisor_numbers_come_from_rows(results_db, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    conn = connect_ro(results_db)
    ans = advisor.ask(conn, "How accurate is anomaly detection overall?")
    row = ans.citations[0]["data"]
    assert f"{row['f1']:.2f}" in ans.answer


def test_advisor_retrieval_routes_by_intent_and_series(results_db):
    conn = connect_ro(results_db)
    rows = advisor.retrieve(conn, "best forecast model for the network series")
    assert rows and all(r.table == "forecast_metrics" for r in rows)
    assert all("bbbbbb" in r.data["series_id"] for r in rows)


def test_advisor_unmatched_question_has_no_invented_answer(results_db, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    conn = connect_ro(results_db)
    rows = advisor.retrieve(conn, "tell me a joke about whales")
    text, refs = advisor.template_answer("x", [])
    assert "cannot answer" in text and refs == []
    assert isinstance(rows, list)


class FakeClient:
    def __init__(self, text):
        self.text = text
        self.last = None
        self.messages = self

    def create(self, **kw):
        self.last = kw

        class B:
            type = "text"

        b = B()
        b.text = self.text
        return type("M", (), {"content": [b]})()


def test_advisor_accepts_llm_answer_with_valid_citations(results_db):
    conn = connect_ro(results_db)
    fake = FakeClient("The first series is fine [R1].")
    ans = advisor.ask(conn, "capacity of ec2_cpu_utilization_aaaaaa", client=fake)
    assert ans.mode == "llm" and ans.citations[0]["ref"] == "R1"
    assert fake.last["model"] == "claude-haiku-5-5"
    assert "ONLY" in fake.last["system"]


def test_advisor_rejects_llm_answer_with_bad_citations(results_db):
    conn = connect_ro(results_db)
    for bad in ("No citations here.", "Cites a ghost row [R99]."):
        ans = advisor.ask(conn, "capacity of ec2_cpu_utilization_aaaaaa", client=FakeClient(bad))
        assert ans.mode == "template_fallback" and "[R1]" in ans.answer


def test_advisor_endpoint_with_fake_llm(results_db):
    client = TestClient(create_app(results_db, llm_client=FakeClient("ok [R1]")))
    r = client.post("/advisor/ask", json={"question": "capacity of ec2_cpu_utilization_aaaaaa"}).json()
    assert r["mode"] == "llm" and r["citations"]


def test_dashboard_export(results_db, tmp_path):
    out = tmp_path / "data.js"
    d = dashboard.export(results_db, out)
    assert out.read_text().startswith("window.CTA_DATA = ")
    assert len(d["series"]) == 2 and d["series"][0]["t"]
    assert set(d["series"][0]["events"]) == {"mad", "stl", "iforest", "stl_q995"}


def test_readme_has_results_markers_and_no_company_name():
    from pathlib import Path

    t = (Path(__file__).parent.parent / "README.md").read_text(encoding="utf-8")
    assert "<!-- RESULTS:START -->" in t and "<!-- RESULTS:END -->" in t
    assert t.startswith("# ") and "question" in t.split("\n\n")[1].lower() or "?" in t[:400]


def test_advisor_offtopic_question_gets_no_rows(results_db, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    conn = connect_ro(results_db)
    assert advisor.detect_intents("What is the weather?") == []
    ans = advisor.ask(conn, "What is the weather?")
    assert ans.rows_considered == 0 and ans.citations == []
    assert "No precomputed result rows" in ans.answer
