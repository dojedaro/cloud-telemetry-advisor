"""Command line: cta download | run | serve | ask | export."""

from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path

RAW = Path("data/raw")
DB = Path("data/out/results.db")
DOCS = Path("docs")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="cta")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("download", help="download NAB realAWSCloudwatch data into data/raw")
    sub.add_parser("run", help="run the full pipeline and write the results DB, graph and dashboard data")
    sv = sub.add_parser("serve", help="serve the statistics API")
    sv.add_argument("--port", type=int, default=8000)
    a = sub.add_parser("ask", help="ask the advisor a question")
    a.add_argument("question")
    a.add_argument("--no-llm", action="store_true")
    sub.add_parser("sparql", help="run the example SPARQL queries")
    args = p.parse_args(argv)

    if args.cmd == "download":
        from .data import download

        paths = download(RAW)
        print(f"{len(paths)} files in {RAW}")
    elif args.cmd == "run":
        from . import dashboard, ontology, pipeline
        from .db import connect_ro

        pipeline.run(RAW, DB, verbose=True)
        ontology.save_ontology(DOCS / "ontology.ttl")
        g = ontology.build_graph(connect_ro(DB))
        g.serialize(destination=str(DB.parent / "graph.ttl"), format="turtle")
        dashboard.export(DB, DOCS / "data.js")
        print(f"results: {DB}  triples: {len(g)}")
    elif args.cmd == "serve":
        import uvicorn

        uvicorn.run("cta.api:app_from_env", factory=True, port=args.port)
    elif args.cmd == "ask":
        from . import advisor
        from .db import connect_ro

        ans = advisor.ask(connect_ro(DB), args.question, use_llm=False if args.no_llm else None)
        print(f"[{ans.mode}] {ans.answer}")
        for c in ans.citations:
            print(f"  {c['ref']}: {c['table']} {c['key']}")
    elif args.cmd == "sparql":
        from . import ontology

        conn = sqlite3.connect(DB)
        g = ontology.build_graph(conn)
        for name, q in ontology.SPARQL_EXAMPLES.items():
            print(f"-- {name}")
            for row in g.query(q):
                print("  ", [str(x) for x in row])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
