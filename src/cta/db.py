"""SQLite persistence for precomputed results."""

from __future__ import annotations

import sqlite3
from importlib import resources
from pathlib import Path


def schema_sql() -> str:
    return resources.files("cta").joinpath("schema.sql").read_text(encoding="utf-8")


def create_db(path: Path | str) -> sqlite3.Connection:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    conn = sqlite3.connect(path)
    conn.executescript(schema_sql())
    return conn


def connect_ro(path: Path | str) -> sqlite3.Connection:
    """Open read-only (the API and advisor never write)."""
    uri = Path(path).resolve().as_uri() + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def insert_many(conn: sqlite3.Connection, table: str, rows: list[dict]) -> None:
    if not rows:
        return
    cols = list(rows[0])
    sql = f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({', '.join('?' for _ in cols)})"
    conn.executemany(sql, [tuple(r[c] for c in cols) for r in rows])
