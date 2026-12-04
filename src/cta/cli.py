"""Command line: cta download | run | serve | ask | sparql | export-openmetrics."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from .config import Settings


def _parser(cfg: Settings) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="cta")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add_db(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--db", default=cfg.db_url, help="results store: SQLite path or PostgreSQL DSN (env CTA_DB_URL)")

    sub.add_parser("download", help="download NAB realAWSCloudwatch data into the raw directory")
    run = sub.add_parser("run", help="run the full pipeline and write the results store, graph and dashboard data")
    add_db(run)
    run.add_argument("--source", choices=("csv", "promql"), default="csv", help="where the telemetry is read from")
    run.add_argument("--prom-url", default=cfg.prom_url, help="Prometheus base URL for --source promql (env CTA_PROM_URL)")
    sv = sub.add_parser("serve", help="serve the statistics API")
    add_db(sv)
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8000)
    ask = sub.add_parser("ask", help="ask the advisor a question")
    add_db(ask)
    ask.add_argument("question")
    ask.add_argument("--no-llm", action="store_true")
    add_db(sub.add_parser("sparql", help="run the example SPARQL queries"))
    om = sub.add_parser("export-openmetrics", help="write the NAB series as OpenMetrics text for promtool backfill")
    om.add_argument("--out", type=Path, default=cfg.out_dir / "nab.om")
    return p


def main(argv: list[str] | None = None) -> int:
    cfg = Settings.from_env()
    args = _parser(cfg).parse_args(argv)

    if args.cmd == "download":
        from .data import download

        paths = download(cfg.raw_dir)
        print(f"{len(paths)} files in {cfg.raw_dir}")
    elif args.cmd == "run":
        from . import dashboard, ontology, pipeline, sources
        from .db import connect_ro

        source = sources.PromQLSource(args.prom_url) if args.source == "promql" else sources.CsvSource(cfg.raw_dir)
        pipeline.run(source, args.db, cfg.raw_dir / "labels" / "combined_windows.json", verbose=True)
        cfg.docs_dir.mkdir(parents=True, exist_ok=True)
        ontology.save_ontology(cfg.docs_dir / "ontology.ttl")
        db = connect_ro(args.db)
        g = ontology.build_graph(db)
        cfg.out_dir.mkdir(parents=True, exist_ok=True)
        g.serialize(destination=str(cfg.out_dir / "graph.ttl"), format="turtle")
        dashboard.export(db, cfg.docs_dir / "data.js")
        print(f"results: {args.db}  triples: {len(g)}")
    elif args.cmd == "serve":
        import uvicorn

        os.environ["CTA_DB_URL"] = args.db
        uvicorn.run("cta.api:app_from_env", factory=True, host=args.host, port=args.port)
    elif args.cmd == "ask":
        from . import advisor
        from .db import connect_ro

        ans = advisor.ask(connect_ro(args.db), args.question, use_llm=False if args.no_llm else None)
        print(f"[{ans.mode}] {ans.answer}")
        for c in ans.citations:
            print(f"  {c['ref']}: {c['table']} {c['key']}")
    elif args.cmd == "sparql":
        from . import ontology
        from .db import connect_ro

        g = ontology.build_graph(connect_ro(args.db))
        for name, q in ontology.SPARQL_EXAMPLES.items():
            print(f"-- {name}")
            for row in g.query(q):
                print("  ", [str(x) for x in row])
    elif args.cmd == "export-openmetrics":
        from .sources import to_openmetrics

        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf-8", newline="\n") as fh:  # promtool rejects CRLF
            fh.write(to_openmetrics(cfg.raw_dir))
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
