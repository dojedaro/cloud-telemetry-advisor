"""Advisor: answers questions ONLY from precomputed result rows, and cites them.

Mode 1 (ANTHROPIC_API_KEY set): Claude (claude-haiku-5-5) gets the retrieved rows and must
cite them as [R1], [R2]... Answers that cite nothing or cite unknown rows are rejected.
Mode 2 (no key, or LLM rejected/failed): a deterministic template built from the same rows.
Nothing is ever recomputed here; retrieval is plain SQL over the results database.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
from dataclasses import dataclass, field

MODEL = "claude-haiku-5-5"
CITE_RE = re.compile(r"\[R(\d+)\]")

SERIES_WORDS = {
    "cpu": ("metric", "cpu_utilization"),
    "network": ("metric", "network_in"),
    "disk": ("metric", "disk_write_bytes"),
    "request": ("metric", "request_count"),
    "ec2": ("service", "EC2"),
    "rds": ("service", "RDS"),
    "database": ("service", "RDS"),
    "elb": ("service", "ELB"),
    "load balancer": ("service", "ELB"),
    "asg": ("service", "ASG"),
}
INTENTS = {
    "capacity": ("capacity", "threshold", "run out", "grow", "growth", "size", "sizing", "scale",
                 "headroom", "when will", "how long", "days", "limit"),
    "anomaly": ("anomal", "spike", "alert", "incident", "detect", "precision", "recall", "f1",
                "false positive", "outlier", "delay"),
    "forecast": ("forecast", "predict", "accuracy", "mase", "mae", "best model", "best method",
                 "ets", "holt", "seasonal", "gbm", "naive"),
}

SYSTEM_PROMPT = (
    "You are a capacity and observability advisor. You are given numbered result rows "
    "from a precomputed statistics database. Answer the user's question using ONLY those rows. "
    "Cite every claim with the row reference in square brackets, e.g. [R2]. Never invent "
    "numbers, never compute new statistics beyond quoting or comparing the given values, and "
    "if the rows do not contain the answer, say so plainly. Keep the answer under 150 words. "
    "These results come from about two weeks of 5-minute data per series, so state uncertainty "
    "where the rows show it (status, bands, p-values)."
)


@dataclass
class Row:
    ref: str
    table: str
    key: str
    data: dict

    def as_dict(self) -> dict:
        return {"ref": self.ref, "table": self.table, "key": self.key, "data": self.data}


@dataclass
class Answer:
    question: str
    answer: str
    mode: str  # llm | template | template_fallback
    citations: list[dict] = field(default_factory=list)
    rows_considered: int = 0


def _round(d: dict) -> dict:
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}


def detect_intents(question: str) -> list[str]:
    q = question.lower()
    found = [name for name, words in INTENTS.items() if any(w in q for w in words)]
    return found


def _fmt_p(p) -> str:
    return "n/a" if p is None else ("<0.001" if p < 0.001 else f"{p:.3f}" if p < 0.01 else f"{p:.2f}")


def match_series(conn: sqlite3.Connection, question: str) -> list[str]:
    """Series ids mentioned by id/host, else by service/metric words."""
    q = question.lower()
    rows = conn.execute("SELECT series_id, service, metric, host FROM series ORDER BY series_id").fetchall()
    exact = [r["series_id"] for r in rows if r["series_id"].lower() in q or
             re.search(rf"\b{re.escape(r['host'].lower())}\b", q)]
    if exact:
        return exact
    filters: dict[str, set[str]] = {}
    for word, (kind, val) in SERIES_WORDS.items():
        if re.search(rf"\b{re.escape(word)}", q):
            filters.setdefault(kind, set()).add(val)
    if not filters:
        return []
    out = []
    for r in rows:
        if all(r[kind] in vals for kind, vals in filters.items()):
            out.append(r["series_id"])
    return out


def retrieve(conn: sqlite3.Connection, question: str, max_rows: int = 24) -> list[Row]:
    conn.row_factory = sqlite3.Row
    intents = detect_intents(question)
    ids = match_series(conn, question)
    rows: list[Row] = []

    def add(table: str, key: str, data) -> None:
        rows.append(Row(f"R{len(rows) + 1}", table, key, _round(dict(data))))

    scope = ids
    if not scope:
        # no series named: for capacity use only the series that have an actionable status
        scope = []
    for intent in intents:
        if intent == "capacity":
            if scope:
                for sid in scope:
                    r = conn.execute("SELECT * FROM capacity_estimates WHERE series_id=?", (sid,)).fetchone()
                    if r:
                        add("capacity_estimates", f"series_id={sid}", r)
            else:
                for r in conn.execute(
                    "SELECT * FROM capacity_estimates WHERE status IN ('ok','already_exceeded') "
                    "ORDER BY COALESCE(days_to_threshold, 0)"
                ):
                    add("capacity_estimates", f"series_id={r['series_id']}", r)
        elif intent == "anomaly":
            if scope:
                for sid in scope:
                    for r in conn.execute(
                        "SELECT * FROM anomaly_metrics WHERE series_id=? ORDER BY f1 DESC", (sid,)
                    ):
                        add("anomaly_metrics", f"series_id={sid},method={r['method']}", r)
            else:
                for r in conn.execute("SELECT * FROM anomaly_metrics WHERE series_id='ALL' ORDER BY f1 DESC"):
                    add("anomaly_metrics", f"series_id=ALL,method={r['method']}", r)
        elif intent == "forecast":
            if scope:
                for sid in scope:
                    for r in conn.execute(
                        "SELECT * FROM forecast_metrics WHERE series_id=? ORDER BY rank_in_series", (sid,)
                    ):
                        add("forecast_metrics", f"series_id={sid},method={r['method']}", r)
            else:
                for r in conn.execute(
                    "SELECT method, COUNT(*) AS n_series, AVG(mase) AS mean_mase, SUM(is_best) AS n_best "
                    "FROM forecast_metrics GROUP BY method ORDER BY mean_mase"
                ):
                    add("forecast_metrics", f"aggregate,method={r['method']}", r)
    return rows[:max_rows]


# ---------------------------------------------------------------- deterministic template
def _fmt(v, digits=1):
    return "n/a" if v is None else f"{v:.{digits}f}"


def template_answer(question: str, rows: list[Row]) -> tuple[str, list[str]]:
    """Deterministic text built straight from the rows. Returns (text, cited refs)."""
    if not rows:
        return ("No precomputed result rows match this question, so I cannot answer it.", [])
    parts: list[str] = []
    cited: list[str] = []
    for r in rows:
        d = r.data
        if r.table == "capacity_estimates":
            sid = d["series_id"]
            st = d["status"]
            if st == "ok":
                s = (f"{sid}: trend of daily p95 reaches the threshold ({_fmt(d['threshold'], 2)}) in about "
                     f"{_fmt(d['days_to_threshold'], 0)} days (80% band {_fmt(d['days_pessimistic'], 0)} to "
                     f"{_fmt(d['days_optimistic'], 0)} days); 30-day sizing factor {_fmt(d['sizing_factor_30d'], 2)}")
            elif st == "already_exceeded":
                s = f"{sid}: the fitted daily p95 is already at or above the threshold ({_fmt(d['threshold'], 2)})"
            elif st == "no_significant_growth":
                s = (f"{sid}: no statistically significant trend (slope p={_fmt_p(d['slope_p_value'])}), "
                     f"so no time-to-threshold is reported; sizing factor {_fmt(d['sizing_factor_30d'], 2)} "
                     f"is based on the highest observed daily p95")
            elif st == "declining":
                s = (f"{sid}: the daily p95 is significantly declining (slope p={_fmt_p(d['slope_p_value'])}), "
                     f"so no growth or time-to-threshold applies; sizing factor "
                     f"{_fmt(d['sizing_factor_30d'], 2)} is based on the highest observed daily p95")
            elif st == "beyond_horizon":
                s = f"{sid}: growth is significant but the threshold is not reached within 365 days"
            else:
                s = f"{sid}: insufficient history ({d['n_days']} days) for a capacity estimate"
            parts.append(f"{s} [{r.ref}].")
            cited.append(r.ref)
        elif r.table == "anomaly_metrics":
            who = "all series pooled" if d["series_id"] == "ALL" else d["series_id"]
            parts.append(
                f"{d['method']} on {who}: precision {_fmt(d['precision'], 2)}, recall {_fmt(d['recall'], 2)}, "
                f"F1 {_fmt(d['f1'], 2)}, {_fmt(d['n_events'], 0)} events, mean delay "
                f"{_fmt(d['mean_delay_min'], 0)} min [{r.ref}].")
            cited.append(r.ref)
        elif r.table == "forecast_metrics":
            if "mean_mase" in d:
                parts.append(f"{d['method']}: mean MASE {_fmt(d['mean_mase'], 2)} over {d['n_series']} series, "
                             f"best on {int(d['n_best'])} [{r.ref}].")
            else:
                best = " (best)" if d["is_best"] else ""
                parts.append(f"{d['series_id']} {d['method']}: MASE {_fmt(d['mase'], 2)}, "
                             f"MAE {_fmt(d['mae'], 3)}{best} [{r.ref}].")
            cited.append(r.ref)
    return " ".join(parts), cited


# ---------------------------------------------------------------- LLM path
def llm_answer(question: str, rows: list[Row], client=None) -> str:
    if client is None:
        import anthropic

        client = anthropic.Anthropic()
    payload = json.dumps([r.as_dict() for r in rows], default=str)
    msg = client.messages.create(
        model=MODEL,
        max_tokens=500,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": f"Result rows:\n{payload}\n\nQuestion: {question}"}],
    )
    return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text").strip()


def valid_citations(text: str, rows: list[Row]) -> list[str]:
    """Return cited refs if every [Rn] exists and at least one is present; else []."""
    refs = [f"R{n}" for n in CITE_RE.findall(text)]
    known = {r.ref for r in rows}
    if not refs or any(x not in known for x in refs):
        return []
    return list(dict.fromkeys(refs))


def ask(conn: sqlite3.Connection, question: str, client=None, use_llm: bool | None = None) -> Answer:
    rows = retrieve(conn, question)
    use = bool(os.environ.get("ANTHROPIC_API_KEY")) if use_llm is None else use_llm
    if client is not None and use_llm is None:
        use = True
    if rows and use:
        try:
            text = llm_answer(question, rows, client)
            refs = valid_citations(text, rows)
            if refs:
                return Answer(question, text, "llm", [r.as_dict() for r in rows if r.ref in refs], len(rows))
            mode = "template_fallback"  # the model did not cite properly: do not trust it
        except Exception:  # noqa: BLE001 - network/auth errors fall back to the template
            mode = "template_fallback"
    else:
        mode = "template"
    text, refs = template_answer(question, rows)
    return Answer(question, text, mode, [r.as_dict() for r in rows if r.ref in refs], len(rows))
