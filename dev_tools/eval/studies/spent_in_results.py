"""How often a law no longer in force ranks in Vera's results, and above the answer.

    python -I dev_tools/eval/studies/spent_in_results.py SET.json SCHEMA SPENT.json [--url URL] [--top-k 25]

SPENT.json is a list of source ids no longer in force (for es_boe, the BOE listing's
`vigencia_agotada = S`; the id is matched inside each document's `source_url`). Each question
of SET is searched once through a served engine, as `harvest`'s baseline does; per question it
counts the results from a spent law in the top 10 and top 25, and whether one ranks above the
first result carrying a labelled provision. Read-only: the engine and the database are queried.

Written 2026-12-19 for the agent test's finding that a repealed act (RDL 1/1995) ranks beside
the text that replaced it (`HUMAN.md` §7), to measure the fault before changing anything.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import urllib.request
from pathlib import Path


def search(url: str, query: str, top_k: int) -> list[str]:
    body = {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": "search_knowledge", "arguments": {"query": query, "top_k": top_k}}}  # fmt: skip
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    out = json.loads(urllib.request.urlopen(req, timeout=300).read())
    return [r["id"] for r in json.loads(out["result"]["content"][0]["text"]).get("results") or []]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("set", type=Path)
    p.add_argument("schema")
    p.add_argument("spent", type=Path)
    p.add_argument("--url", default="http://127.0.0.1:8082/mcp")
    p.add_argument("--top-k", type=int, default=25)
    p.add_argument("--dump", type=Path, help="write each question's results here (JSON lines) for --simulate")
    a = p.parse_args()

    import psycopg

    data = json.loads(a.set.read_text(encoding="utf-8"))
    queries = data["queries"] if isinstance(data, dict) else data
    spent = set(json.loads(a.spent.read_text(encoding="utf-8")))
    source_id = re.compile(r"[A-Z]+-[A-Za-z]-\d{4}-\d+")
    dsn = os.environ.get("DATABASE_URL", "host=127.0.0.1 port=25432 dbname=std user=vera")
    n = in10 = in25 = above = questions_with = 0
    dump = a.dump.open("w", encoding="utf-8") if a.dump else None
    with psycopg.connect(dsn) as conn, conn.cursor() as cur:
        for q in queries:
            ids = search(a.url, q["query"], a.top_k)
            if not ids:
                continue
            n += 1
            cur.execute(f'SELECT id, identifier, source_url FROM "{a.schema}".chunks WHERE id = ANY(%s)', (ids,))
            meta = {i: (ident, url) for i, ident, url in cur.fetchall()}
            dead = [i in meta and (m := source_id.search(meta[i][1] or "")) and m[0] in spent for i in ids]
            labels = set(q.get("answer_identifiers", []))
            first_hit = next((k for k, i in enumerate(ids) if i in meta and meta[i][0] in labels), None)
            if dump:
                sources = [(m := source_id.search(meta.get(i, ("", ""))[1] or "")) and m[0] for i in ids]
                hits = [i in meta and meta[i][0] in labels for i in ids]
                dump.write(json.dumps({"id": q.get("id"), "source": sources, "hit": hits, "labels": len(labels)}) + "\n")
            in10 += sum(dead[:10])
            in25 += sum(dead)
            questions_with += any(dead[:10])
            above += first_hit is not None and any(dead[:first_hit])
    print(f"{a.set.name}: {n} questions served")
    print(f"  results from a spent law: top 10 {in10} ({in10 / max(n * 10, 1):.1%}) · top {a.top_k} {in25}")
    print(f"  questions with one in their top 10: {questions_with}/{n}")
    print(f"  questions where one ranks above the first labelled provision: {above}/{n}")


if __name__ == "__main__":
    main()
