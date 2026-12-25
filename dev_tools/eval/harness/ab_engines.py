"""Two engines, the same questions: do they return the same, and if not, which finds more?

    EVAL_DB_PASSWORD=... python -X utf8 dev_tools/eval/harness/ab_engines.py run out.jsonl \\
        --old http://127.0.0.1:8084 --new http://127.0.0.1:8082 [--articles 8] [--off-topic 2]   # resumes
    python -X utf8 dev_tools/eval/harness/ab_engines.py report out.jsonl
    python -X utf8 dev_tools/eval/harness/ab_engines.py speed out.jsonl --clients 4 --per-block 12 --blocks 8 [--reads]

For a change meant to save work and alter nothing: a question whose results are identical cannot have moved any
recall, so only the others need looking at, and `report` prints them. It gives Recall @5/@10/@15/@20/@25 of both
engines and the off-topic questions each refused. The questions are `gate_clusters.py`'s (every human one, some of
each article set by a fixed seed) and `--off-topic` of each article set.

`speed` times them: blocks of new human questions, the two engines taking turns, so a disk or a processor another
program slows is slow for both. One engine's whole run after the other's is not a comparison: on 2026-12-24 the disk
changed between them. It reports latency, refusals and what the database read from the disk. `--skip` passes over
questions an earlier run used up: the embedder remembers them. `--reads` opens a passage every 2 s beside the searches,
`--rewordings` sends the agent's rewordings with each question.

! Each question alone, as written, without rewordings. ! The engine asked second finds the pages cached, so the
order alternates and `report` gives no time.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from domain_verdicts import SETS, cases, own_of
from gate_clusters import SEED, questions

CUTS = (5, 10, 15, 20, 25)


def call(url: str, tool: str, args: dict) -> dict:
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": tool, "arguments": args}})
    req = urllib.request.Request(url.rstrip("/") + "/mcp", body.encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.loads(json.load(r)["result"]["content"][0]["text"])


def ask(url: str, query: str) -> list[str]:
    reply = call(url, "search_knowledge", {"query": query, "top_k": max(CUTS)})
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


def timed(url: str, tool: str, args: dict) -> tuple[str, float]:
    t = time.perf_counter()
    try:
        status = "served" if call(url, tool, args).get("success") else "error"
    except urllib.error.HTTPError as e:
        status = "refused" if e.code == 503 else f"http{e.code}"
    return status, time.perf_counter() - t


def disk_read_mb(container: str) -> float:
    """What the container has read from the disk so far, by its cgroup."""
    out = subprocess.run(["docker", "exec", container, "cat", "/sys/fs/cgroup/io.stat"], check=True, capture_output=True, text=True)
    return sum(int(w[7:]) for w in out.stdout.split() if w.startswith("rbytes=")) / 1e6


def summary(rows: list[dict]) -> dict:
    """Per engine and tool: calls by outcome, p50 / p95 / max of the served in seconds, MB read a search."""
    out = {}
    for engine in ("old", "new"):
        mine = [r for r in rows if r["engine"] == engine]
        for tool in ("search", "read"):
            calls = [c for r in mine for c in r[tool]]
            if not calls:
                continue
            took = sorted(d for s, d in calls if s == "served")
            at = lambda p, took=took: took[min(len(took) - 1, int(p * len(took)))] if took else float("nan")
            t = {"calls": {s: sum(c[0] == s for c in calls) for s in sorted({c[0] for c in calls})}}
            t |= {"p50": at(0.5), "p95": at(0.95), "max": at(1)}
            if tool == "search":
                t["mb"] = sum(r["mb"] for r in mine) / len(calls)
            out[engine, tool] = t
    return out


def speed(a: argparse.Namespace) -> None:
    said = json.loads((SETS / "rewrites" / "human_agent_first.json").read_text("utf-8")) if a.rewordings else {}
    asked = [{"query": q["query"], **({"rewordings": said[q["id"]]} if said.get(q["id"]) else {})}
             for p in sorted((SETS / "human").glob("human_*.json")) for q in cases(p.name)]
    random.Random(SEED).shuffle(asked)
    asked = asked[a.skip :]
    if len(asked) < a.blocks * a.per_block:
        raise SystemExit(f"{a.blocks * a.per_block} new questions wanted, {len(asked)} left")
    passages = {name: ask(getattr(a, name), "notice period for ending a tenancy") for name in ("old", "new")}
    rows = []
    for b in range(a.blocks):
        # ! old new new old: neither is always the one that follows the other.
        engine = "old" if b % 4 in (0, 3) else "new"
        url, reads, done = getattr(a, engine), [], threading.Event()

        def reader(url=url, reads=reads, done=done, ids=passages[engine], b=b) -> None:
            for i in range(b, 10_000):
                if done.wait(2):
                    return
                reads.append(timed(url, "read_chunk", {"id": ids[i % len(ids)]}))

        beside = threading.Thread(target=reader)
        before = disk_read_mb(a.db)
        if a.reads:
            beside.start()
        with ThreadPoolExecutor(a.clients) as pool:
            part = asked[b * a.per_block : (b + 1) * a.per_block]
            took = list(pool.map(lambda q, url=url: timed(url, "search_knowledge", q), part))
        done.set()
        if a.reads:
            beside.join()
        rows.append({"engine": engine, "clients": a.clients, "search": took, "read": reads, "mb": disk_read_mb(a.db) - before})
        a.out.write_text("".join(json.dumps(r) + "\n" for r in rows), "utf-8")
    for (engine, tool), t in summary(rows).items():
        mb = f" · {t['mb']:.0f} MB from the disk each" if "mb" in t else ""
        print(f"{engine} {tool}, {a.clients} clients: {t['calls']} · p50 {t['p50']:.1f} p95 {t['p95']:.1f} max {t['max']:.1f} s{mb}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("do", choices=("run", "report", "speed"))
    p.add_argument("out", type=Path)
    p.add_argument("--old", default="http://127.0.0.1:8084")
    p.add_argument("--new", default="http://127.0.0.1:8082")
    p.add_argument("--articles", type=int, default=8)
    p.add_argument("--off-topic", type=int, default=2)
    p.add_argument("--clients", type=int, default=1)
    p.add_argument("--blocks", type=int, default=12)
    p.add_argument("--per-block", type=int, default=5)
    p.add_argument("--skip", type=int, default=0)
    p.add_argument("--reads", action="store_true")
    p.add_argument("--rewordings", action="store_true", help="speed: send the agent's rewordings, as the evaluations do")
    p.add_argument("--db", default="vera-db-2cpu")
    a = p.parse_args()
    {"run": run, "report": report, "speed": speed}[a.do](a)


if __name__ == "__main__":
    main()
