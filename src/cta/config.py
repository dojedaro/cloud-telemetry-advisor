"""Run-time configuration: one place for every default and environment variable.

Environment variables (all optional; command line flags override them):

* ``CTA_DB_URL``    results store. A SQLite file path, ``sqlite:///path``, or a PostgreSQL DSN
                    (``postgresql://user:pass@host:5432/dbname``). Default ``data/out/results.db``.
* ``CTA_RAW_DIR``   NAB csv files and ``labels/combined_windows.json``. Default ``data/raw``.
* ``CTA_OUT_DIR``   generated artefacts that are not committed (graph, OpenMetrics). Default ``data/out``.
* ``CTA_DOCS_DIR``  dashboard assets written by ``cta run``. Default ``docs``.
* ``CTA_PROM_URL``  Prometheus base URL for ``--source promql``. Default ``http://localhost:9090``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    db_url: str
    raw_dir: Path
    out_dir: Path
    docs_dir: Path
    prom_url: str

    @classmethod
    def from_env(cls) -> Settings:
        env = os.environ.get
        return cls(
            db_url=env("CTA_DB_URL", "data/out/results.db"),
            raw_dir=Path(env("CTA_RAW_DIR", "data/raw")),
            out_dir=Path(env("CTA_OUT_DIR", "data/out")),
            docs_dir=Path(env("CTA_DOCS_DIR", "docs")),
            prom_url=env("CTA_PROM_URL", "http://localhost:9090"),
        )
