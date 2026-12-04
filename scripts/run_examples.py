"""Run sql/examples.sql on a results store (SQLite path or PostgreSQL DSN) and print each result as text.

Used to show that the same SQL file returns the same rows on both engines.
"""

from __future__ import annotations

import sys
from pathlib import Path

from cta.db import connect_ro, split_statements


def main() -> None:
    db = connect_ro(sys.argv[1])
    sql = (Path(__file__).parent.parent / "sql" / "examples.sql").read_text(encoding="utf-8")
    for i, stmt in enumerate(split_statements(sql), 1):
        print(f"-- query {i}")
        for row in db.query(stmt):
            print("  " + " | ".join("NULL" if v is None else str(float(v)) if hasattr(v, "as_tuple") else str(v) for v in row.values()))


if __name__ == "__main__":
    main()
