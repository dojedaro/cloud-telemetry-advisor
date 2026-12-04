"""Results store on SQLite (default) or PostgreSQL, behind one small adapter.

All SQL in this package is written once, with ``?`` placeholders and the common subset of both
dialects; the adapter rewrites the placeholders for PostgreSQL and returns every row as a dict.
The schema (``schema.sql``) is shared too.
"""

from __future__ import annotations

import sqlite3
import threading
from importlib import resources
from pathlib import Path
from typing import Any

PG_PREFIXES = ("postgres://", "postgresql://")
SQLITE_PREFIX = "sqlite:///"

# Creation order (parents first); dropped in reverse when a run rebuilds a PostgreSQL schema.
TABLES = (
    "series",
    "label_windows",
    "hourly",
    "anomaly_events",
    "anomaly_metrics",
    "anomaly_sweep",
    "forecast_metrics",
    "forecast_points",
    "capacity_estimates",
    "run_info",
)
VIEWS = ("v_series_overview",)


def schema_sql() -> str:
    return resources.files("cta").joinpath("schema.sql").read_text(encoding="utf-8")


def split_statements(sql: str) -> list[str]:
    """Split a SQL file into statements, dropping ``--`` comment lines (statements must not contain ';' inside strings)."""
    stmts = []
    for part in sql.split(";"):
        body = "\n".join(ln for ln in part.splitlines() if not ln.strip().startswith("--")).strip()
        if body:
            stmts.append(body)
    return stmts


def is_postgres(url: str | Path) -> bool:
    return str(url).startswith(PG_PREFIXES)


def sqlite_path(url: str | Path) -> Path:
    return Path(str(url).removeprefix(SQLITE_PREFIX))


class Database:
    """Adapter over a DB-API connection. Use ``query``/``one`` for reads, ``insert_many`` for writes."""

    def __init__(self, conn: Any, dialect: str, reconnect: Any = None) -> None:
        self._conn = conn
        self.dialect = dialect
        self._reconnect = reconnect  # callable returning a fresh connection (read-only PostgreSQL only)
        self._lock = threading.RLock()  # one connection is shared by FastAPI's worker threads

    def _sql(self, sql: str) -> str:
        """Rewrite ``?`` to ``%s`` for PostgreSQL. Limitation: a ``?`` or ``%`` inside a SQL string literal
        (for example ``LIKE 'cpu%'``) is not supported; pass such values as parameters instead."""
        if self.dialect != "postgresql":
            return sql
        if "%" in sql:
            raise ValueError("'%' in SQL text is not supported on PostgreSQL; pass the value as a parameter")
        return sql.replace("?", "%s")

    def query(self, sql: str, *params: Any) -> list[dict]:
        """Run one statement and return all rows as dicts (empty for statements without a result)."""
        text = self._sql(sql)
        with self._lock:
            try:
                return self._run(text, params)
            except Exception as e:
                if self._reconnect is None or not _is_connection_error(e):
                    raise
                self._conn = self._reconnect()  # e.g. PostgreSQL restarted: reconnect once and retry
                return self._run(text, params)

    def _run(self, text: str, params: tuple) -> list[dict]:
        cur = self._conn.execute(text, params)
        if cur.description is None:
            return []
        return [dict(r) for r in cur.fetchall()]

    def one(self, sql: str, *params: Any) -> dict | None:
        rows = self.query(sql, *params)
        return rows[0] if rows else None

    def insert_many(self, table: str, rows: list[dict]) -> None:
        if not rows:
            return
        cols = list(rows[0])
        marks = ", ".join("?" for _ in cols)
        sql = self._sql(f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({marks})")
        values = [tuple(r[c] for c in cols) for r in rows]
        if self.dialect == "postgresql":
            with self._conn.cursor() as cur:
                cur.executemany(sql, values)
        else:
            self._conn.executemany(sql, values)

    def commit(self) -> None:
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()


def _is_connection_error(e: Exception) -> bool:
    try:
        import psycopg
    except ImportError:  # pragma: no cover
        return False
    return isinstance(e, psycopg.OperationalError | psycopg.InterfaceError)


def _connect_postgres(dsn: str, *, read_only: bool) -> Database:
    try:
        import psycopg
        from psycopg.rows import dict_row
    except ImportError as e:  # pragma: no cover - depends on the optional extra
        raise RuntimeError('PostgreSQL needs the optional driver: pip install "cloud-telemetry-advisor[postgres]"') from e

    def open_conn():
        conn = psycopg.connect(dsn, row_factory=dict_row, autocommit=read_only)
        if read_only:
            conn.execute("SET default_transaction_read_only = on")
        return conn

    return Database(open_conn(), "postgresql", reconnect=open_conn if read_only else None)


def connect(url: str | Path, *, read_only: bool = False) -> Database:
    """Open an existing results store (read-only for the API and the advisor)."""
    if is_postgres(url):
        return _connect_postgres(str(url), read_only=read_only)
    path = sqlite_path(url)
    if read_only:
        conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, check_same_thread=False)
    else:
        conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    return Database(conn, "sqlite")


def connect_ro(url: str | Path) -> Database:
    return connect(url, read_only=True)


def create(url: str | Path) -> Database:
    """Create an empty results store with the schema, replacing any previous run's tables."""
    if is_postgres(url):
        db = _connect_postgres(str(url), read_only=False)
        drops = [f"DROP VIEW IF EXISTS {v}" for v in VIEWS]
        drops += [f"DROP TABLE IF EXISTS {t} CASCADE" for t in reversed(TABLES)]
        db._conn.execute(";\n".join(drops))
        db._conn.execute(schema_sql())
        return db
    path = sqlite_path(url)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.executescript(schema_sql())
    return Database(conn, "sqlite")
