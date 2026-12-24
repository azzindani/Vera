"""Two engines, the same questions: do they return the same, and if not, which finds more?

    EVAL_DB_PASSWORD=... python -X utf8 dev_tools/eval/harness/ab_engines.py run out.jsonl \\
        --old http://127.0.0.1:8084 --new http://127.0.0.1:8082 [--articles 8] [--off-topic 2]   # resumes
    python -X utf8 dev_tools/eval/harness/ab_engines.py report out.jsonl

For a change meant to save work and alter nothing: a question whose results are identical cannot have moved any
recall, so only the others need looking at, and `report` prints them. It gives Recall @5/@10/@15/@20/@25 of both
engines and the off-topic questions each refused. The questions are `gate_clusters.py`'s (every human one, some of
each article set by a fixed seed) and `--off-topic` of each article set.

! Each question alone, as written, without rewordings. ! The engine asked second finds the pages cached, so the
order alternates and no time is reported: what a search reads is `search_reads.py`'s to say.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import urllib.request
from pathlib import Path

from domain_verdicts import SETS, cases, own_of
from gate_clusters import SEED, questions

CUTS = (5, 10, 15, 20, 25)


def ask(url: str, query: str) -> list[str]:
    call = {"name": "search_knowledge", "arguments": {"query": query, "top_k": max(CUTS)}}
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": call}).encode()
    req = urllib.request.Request(url.rstrip("/") + "/mcp", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as r:
        reply = json.loads(json.load(r)["result"]["content"][0]["text"])
    if not reply.get("success"):
        raise SystemExit(f"{url}: {reply.get('error')}")
    return [x["id"] for x in reply.get("results") or []]


def off_topic(per_set: int) -> list[dict]:
    out = []
    for path in sorted((SETS / "articles").glob("queries_*.json")):
        off = [q for q in cases(path.name) if q.get("type") == "out_of_domain"]
        some = random.Random(SEED).sample(off, min(per_set, len(off)))
        out += [{"set": path.name, "kind": "off-topic", "own": own_of(path.name), **q} for q in some]
    return out


def tally(rows: list[dict]) -> dict:
    """Per kind: questions, identical ones, and for each engine the hits by cut-off and the refusals."""
    out: dict[str, dict] = {}
    for r in rows:
        t = out.setdefault(r["kind"], {"n": 0, "same": 0, "refused": [0, 0], "hits": [[0] * len(CUTS) for _ in range(2)]})
        t["n"] += 1
        t["same"] += r["old"] == r["new"]
        for e, ids in enumerate((r["old"], r["new"])):
            t["refused"][e] += not ids
            for c, cut in enumerate(CUTS):
                t["hits"][e][c] += bool(set(ids[:cut]) & set(r["targets"]))
    return out


def run(a: argparse.Namespace) -> None:
    import psycopg

    os.environ.setdefault("BM25_VOCAB", "unused-here")
    from run import resolve_targets

    done = {(r["set"], r["id"]) for r in map(json.loads, a.out.read_text("utf-8").splitlines())} if a.out.exists() else set()
    todo = [q for q in questions(a.articles) + off_topic(a.off_topic) if (q["set"], q["id"]) not in done]
    random.Random(SEED).shuffle(todo)  # a run cut short is still a sample of every set
    dsn = f"host=127.0.0.1 port={os.environ.get('EVAL_DB_PORT', '25432')} dbname=std user=vera"
    with psycopg.connect(dsn, password=os.environ["EVAL_DB_PASSWORD"], autocommit=True) as c, a.out.open("a", encoding="utf-8") as f:
        cur = c.cursor()
        for i, q in enumerate(todo, 1):
            cur.execute("SELECT set_config('search_path', %s, false)", (f"{q['own']}, public",))
            targets = [] if q["kind"] == "off-topic" else sorted(resolve_targets(cur, q))
            got = {}
            for name in ("old", "new") if i % 2 else ("new", "old"):
                got[name] = ask(getattr(a, name), q["query"])
            row = {k: q[k] for k in ("set", "kind", "own", "id")} | got | {"targets": targets}
            f.write(json.dumps(row) + "\n")
            f.flush()
            if i % 10 == 0:
                print(f"{i}/{len(todo)}", flush=True)


def report(a: argparse.Namespace) -> None:
    rows = [json.loads(x) for x in a.out.read_text("utf-8").splitlines()]
    for kind, t in tally(rows).items():
        print(f"{kind}: {t['n']} questions, {t['same']} identical · refused, old {t['refused'][0]}, new {t['refused'][1]}")
        if kind != "off-topic":
            for name, hits in zip(("old", "new"), t["hits"], strict=True):
                print(f"   {name}  Recall @5/10/15/20/25  " + " / ".join(f"{100 * h / t['n']:.1f}" for h in hits))
    for r in rows:
        if r["old"] != r["new"]:
            at = [next((n for n, i in enumerate(r[e], 1) if i in set(r["targets"])), None) for e in ("old", "new")]
            print(f"   differs: {r['set']} {r['id']} · the answer at {at[0]} -> {at[1]}, {len(set(r['old']) & set(r['new']))} results shared")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("do", choices=("run", "report"))
    p.add_argument("out", type=Path)
    p.add_argument("--old", default="http://127.0.0.1:8084")
    p.add_argument("--new", default="http://127.0.0.1:8082")
    p.add_argument("--articles", type=int, default=8)
    p.add_argument("--off-topic", type=int, default=2)
    a = p.parse_args()
    run(a) if a.do == "run" else report(a)


if __name__ == "__main__":
    main()
