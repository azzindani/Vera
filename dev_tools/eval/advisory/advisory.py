"""The advisory test: an agent answers lay questions through Vera's MCP tools, and the
provisions it cites are scored against the issue sets' labels. stdlib + psycopg.

    python dev_tools/eval/advisory/advisory.py scenarios [--per-set 12]
    python dev_tools/eval/advisory/advisory.py score runs/<label>.jsonl

`scenarios` writes `scenarios.json`: id and question only, ✗ the labels, so the agent
sees what a client would ask and nothing the scorer knows. `score` reads the agent's
run (one JSON line per scenario: `id`, `answer`, `cited`, a list of chunk ids) and, per
scenario, resolves each labelled provision to its chunks in the set's schema
(`chunks.identifier`, as `e2e.py` does) and counts the provisions the agent cited a chunk
of. The brief the agent follows is `BRIEF.md`.

! Cited, ✗ retrieved: the agent may search ten times and cite two chunks, and what it
cites is what its client reads. A provision it found and did not cite is not counted.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).parent
EVAL = HERE.parent
# The issue sets this test draws from, and the schema each one's labels live in.
SETS = {
    "issues_uk_legislation.json": "uk_legislation",
    "issues_at_ris.json": "at_ris",
    "issues_fr_legi.json": "fr_legi",
}


def _issues(name: str) -> list[dict]:
    data = json.loads((EVAL / "sets" / "issues" / name).read_text(encoding="utf-8"))
    return data["queries"] if isinstance(data, dict) else data


def pick(cases: list[dict], per_set: int) -> list[dict]:
    """`per_set` cases spread evenly over the set in id order, holdout first.

    ! Deterministic, ✗ random: a scenario file rebuilt tomorrow is the same file, so two
    runs of the agent are compared on the same questions.
    """
    ordered = sorted(cases, key=lambda q: (not q.get("holdout", False), q["id"]))
    if per_set >= len(ordered):
        return ordered
    step = len(ordered) / per_set
    return [ordered[int(i * step)] for i in range(per_set)]


def coverage(cited: set[str], labels: list[set[str]]) -> tuple[int, int]:
    """(provisions with a cited chunk, provisions that resolve). An unresolved label,
    one with no chunk in the corpus, is left out of both: it measures the label."""
    resolved = [s for s in labels if s]
    return sum(1 for s in resolved if s & cited), len(resolved)


def scenarios(per_set: int) -> None:
    out = []
    for name in SETS:
        for q in pick(_issues(name), per_set):
            out.append({"id": q["id"], "question": q["query"]})
    target = HERE / "scenarios.json"
    target.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{len(out)} scenarios -> {target}")


def score(run: Path) -> None:
    import psycopg

    labels = {q["id"]: (schema, q) for name, schema in SETS.items() for q in _issues(name)}
    rows = [json.loads(x) for x in run.read_text(encoding="utf-8").splitlines() if x.strip()]
    dsn = os.environ.get("DATABASE_URL", "host=127.0.0.1 port=25432 dbname=std user=vera")
    totals: dict[str, list[int]] = {}
    any_hit = 0
    with psycopg.connect(dsn) as conn, conn.cursor() as cur:
        for row in rows:
            if row["id"] not in labels:
                sys.exit(f"{row['id']}: not a scenario of any issue set")
            schema, q = labels[row["id"]]
            sets = []
            for ident in q.get("answer_identifiers", []):
                cur.execute(
                    f'SELECT id FROM "{schema}".chunks WHERE identifier = %s', (ident,)
                )
                sets.append({r[0] for r in cur.fetchall()})
            got, of = coverage(set(row.get("cited", [])), sets)
            t = totals.setdefault(schema, [0, 0, 0, 0])
            t[0] += got
            t[1] += of
            t[2] += 1 if got else 0
            t[3] += 1
            any_hit += 1 if got else 0
            print(f"  {row['id']:8} {got}/{of} provisions cited · {len(row.get('cited', []))} ids")
    print(f"{run.name}: {len(rows)} scenarios")
    for schema, (got, of, hit, n) in totals.items():
        print(f"  {schema:16} provisions cited {got}/{of} ({100 * got / max(of, 1):.1f}%) · "
              f"scenarios with one or more {hit}/{n}")
    print(f"  all              scenarios with one or more {any_hit}/{len(rows)}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scenarios")
    s.add_argument("--per-set", type=int, default=12)
    r = sub.add_parser("score")
    r.add_argument("run", type=Path)
    a = p.parse_args()
    if a.cmd == "scenarios":
        scenarios(a.per_set)
    else:
        score(a.run)


if __name__ == "__main__":
    main()
