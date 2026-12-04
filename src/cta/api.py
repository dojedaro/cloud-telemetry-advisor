"""FastAPI statistics service: serves precomputed results; never recomputes."""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from . import advisor
from .db import connect_ro

DEFAULT_DB = Path(os.environ.get("CTA_DB", "data/out/results.db"))


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)


def create_app(db_path: Path | str | None = None, llm_client=None) -> FastAPI:
    db = Path(db_path) if db_path else DEFAULT_DB
    app = FastAPI(
        title="cloud-telemetry-advisor statistics service",
        description="Precomputed anomaly, forecast and capacity results over NAB AWS CloudWatch series.",
        version="0.1.0",
    )
    conn = connect_ro(db)

    def one(sql: str, *args):
        return conn.execute(sql, args).fetchone()

    def many(sql: str, *args) -> list[dict]:
        return [dict(r) for r in conn.execute(sql, args).fetchall()]

    def require_series(series_id: str) -> dict:
        r = one("SELECT * FROM series WHERE series_id=?", series_id)
        if r is None:
            raise HTTPException(404, f"unknown series {series_id!r}")
        return dict(r)

    @app.get("/health")
    def health():
        n = one("SELECT COUNT(*) AS n FROM series")["n"]
        return {"status": "ok", "series": n}

    @app.get("/series")
    def list_series(metric: str | None = None, service: str | None = None):
        sql, args = "SELECT * FROM v_series_overview WHERE 1=1", []
        if metric:
            sql += " AND metric = ?"
            args.append(metric)
        if service:
            sql += " AND service = ?"
            args.append(service.upper())
        return many(sql + " ORDER BY series_id", *args)

    @app.get("/series/{series_id}")
    def get_series(series_id: str):
        s = require_series(series_id)
        s["label_windows"] = many("SELECT * FROM label_windows WHERE series_id=?", series_id)
        return s

    @app.get("/series/{series_id}/anomalies")
    def anomalies(series_id: str, method: str = "iforest", only_false_positives: bool = False):
        require_series(series_id)
        sql = "SELECT * FROM anomaly_events WHERE series_id=? AND method=?"
        if only_false_positives:
            sql += " AND matched_window_id IS NULL"
        return {
            "metrics": many("SELECT * FROM anomaly_metrics WHERE series_id=? AND method=?", series_id, method),
            "events": many(sql + " ORDER BY start_ts", series_id, method),
        }

    @app.get("/series/{series_id}/forecast")
    def forecast(series_id: str):
        require_series(series_id)
        return many("SELECT * FROM forecast_metrics WHERE series_id=? ORDER BY rank_in_series", series_id)

    @app.get("/series/{series_id}/capacity")
    def capacity(series_id: str):
        require_series(series_id)
        return dict(one("SELECT * FROM capacity_estimates WHERE series_id=?", series_id))

    @app.get("/metrics/anomaly")
    def anomaly_metrics(series_id: str = Query("ALL")):
        return many("SELECT * FROM anomaly_metrics WHERE series_id=? ORDER BY f1 DESC", series_id)

    @app.get("/metrics/forecast")
    def forecast_summary():
        return many(
            "SELECT method, COUNT(*) AS n_series, AVG(mase) AS mean_mase, SUM(is_best) AS n_best "
            "FROM forecast_metrics GROUP BY method ORDER BY mean_mase"
        )

    @app.get("/capacity")
    def capacity_all(status: str | None = None):
        if status:
            return many("SELECT * FROM capacity_estimates WHERE status=? ORDER BY series_id", status)
        return many("SELECT * FROM capacity_estimates ORDER BY series_id")

    @app.post("/advisor/ask")
    def ask(q: Question):
        ans = advisor.ask(conn, q.question, client=llm_client)
        return {
            "question": ans.question, "answer": ans.answer, "mode": ans.mode,
            "citations": ans.citations, "rows_considered": ans.rows_considered,
        }

    return app


def app_from_env() -> FastAPI:  # uvicorn cta.api:app_from_env --factory
    return create_app()
