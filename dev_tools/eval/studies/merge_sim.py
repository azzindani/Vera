"""How should several collections' lists become one? Replays merge rules over recorded lists.

    EVAL_DB_PASSWORD=... python -X utf8 dev_tools/eval/studies/merge_sim.py collect out.jsonl \\
        --engine http://127.0.0.1:8084 --embed vera-embed-2cpu [--articles 8]      # resumes
    python -X utf8 dev_tools/eval/studies/merge_sim.py report out.jsonl

`collect` asks an engine started with `DOMAIN_MERGE=grouped`, which returns every collection's list whole, with
the rewordings the evaluations use. For a result only the words found (`scores.dense` 0: never measured) it
reads the real cosine, the largest over the question and its rewordings. `report` merges the lists by each rule
and gives Recall @5/@10/@15/@20/@25, and the questions whose best rank crosses a cut-off against `zero`.

The rules differ only in how near they take an unmeasured result to be, since a collection's own order is kept
and one far result holds back all behind it:
  zero     the farthest of all (the engine until 2026-12-25)
  next     as near as the next measured result of its own list
  true     its real cosine
  aside    it holds nothing back, and is itself placed after every measured result
  named    `next` for a collection searched only when named, `zero` for the others
  back:h   `zero`, and a collection of official guidance (`GUIDANCE`) taken h farther than it lies: HMRC's manual
           answers a tax question in plainer words than the Act, so it lies nearer and fills the first places
  near:h   `back:h`, but only where another collection's best result lies less than `MARGIN` farther than the
           guidance's best (`domains::settle`, served for uk_hmrc at 0.06)
  row:n    `zero`, but after n results of guidance in a row the nearest result of another collection comes next
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "harness"))
from ab_engines import CUTS, call  # noqa: E402
from domain_verdicts import SETS  # noqa: E402
from gate_clusters import SEED, embed, questions  # noqa: E402

TOP_K = 60
REWRITES = ("human_agent_first.json", "unified_all_blind_hyde.json")
WHEN_NAMED = {"fr_juri", "eu_curia", "jp_kokkai"}
GUIDANCE = {"uk_hmrc", "fr_bofip"}
RULES = ("zero", "next", "true", "aside", "named", *(f"back:{h}" for h in (0.02, 0.03, 0.04, 0.05, 0.06, 0.08)),
         *(f"near:{h}" for h in (0.03, 0.05, 0.06, 0.08)), *(f"row:{n}" for n in (1, 2, 3, 4)))
MARGIN = 0.05


def nearness(lst: list[dict], rule: str) -> list[float]:
    """How near each result of one collection's list stands in the merge."""
    if rule == "named":
        rule = "next" if lst and lst[0]["domain"] in WHEN_NAMED else "zero"
    if rule.startswith("back:"):
        back = float(rule[5:]) if lst and lst[0]["domain"] in GUIDANCE else 0.0
        return [r["dense"] - back for r in lst]
    near = [r["true"] if rule == "true" and not r["dense"] else r["dense"] for r in lst]
    if rule == "next":
        after = 0.0
        for i in range(len(near) - 1, -1, -1):
            after = near[i] or after
            near[i] = after
        before = 0.0
        for i, n in enumerate(near):
            before = n or before
            near[i] = before
    return near


def merge(lists: list[list[dict]], rule: str) -> list[dict]:
    """One list of `TOP_K`: each collection's order kept, the nearest next result first."""
    late: list[dict] = []
    if rule.startswith("near:"):
        best = {True: 0.0, False: 0.0}
        for lst in lists:
            guide = bool(lst) and lst[0]["domain"] in GUIDANCE
            best[guide] = max([best[guide], *(r["dense"] for r in lst)])
        rule = f"back:{rule[5:]}" if best[False] and best[True] - best[False] < MARGIN else "zero"
    if rule == "aside":
        late = [r for lst in lists for r in lst if not r["dense"]]
        lists = [[r for r in lst if r["dense"]] for lst in lists]
    near = [nearness(lst, rule) for lst in lists]
    at = [0] * len(lists)
    out: list[dict] = []
    row = int(rule[4:]) if rule.startswith("row:") else TOP_K
    while len(out) < TOP_K:
        heads = [(near[i][at[i]], -i) for i in range(len(lists)) if at[i] < len(lists[i])]
        if not heads:
            break
        if len(out) >= row and all(r["domain"] in GUIDANCE for r in out[-row:]):
            heads = [h for h in heads if lists[-h[1]][0]["domain"] not in GUIDANCE] or heads
        i = -max(heads)[1]
        out.append(lists[i][at[i]])
        at[i] += 1
    return (out + late)[:TOP_K]


def grouped(results: list[dict]) -> list[list[dict]]:
    """A grouped reply's results as one list a collection, in the order they came."""
    lists: dict[str, list[dict]] = {}
    for r in results:
        lists.setdefault(r["domain"], []).append(r)
    return list(lists.values())


def rank(merged: list[dict], targets: set[str]) -> int:
    return next((i for i, r in enumerate(merged, 1) if r["id"] in targets), 999)


def collect(a: argparse.Namespace) -> None:
    import psycopg
    from psycopg import sql

    os.environ.setdefault("BM25_VOCAB", "unused-here")
    from run import resolve_targets

    words: dict[str, list[str]] = {}
    for name in REWRITES:
        words |= json.loads((SETS / "rewrites" / name).read_text("utf-8"))
    done = {(r["set"], r["id"]) for r in map(json.loads, a.out.read_text("utf-8").splitlines())} if a.out.exists() else set()
    own = set(a.own.split(",")) if a.own else None
    todo = [q for q in questions(a.articles) if (q["set"], q["id"]) not in done and (own is None or q["own"] in own)]
    random.Random(SEED).shuffle(todo)
    dsn = f"host=127.0.0.1 port={os.environ.get('EVAL_DB_PORT', '25432')} dbname=std user=vera"

    def ask(q: dict) -> tuple[dict, list[dict]]:
        more = {"rewordings": words[q["id"]]} if words.get(q["id"]) else {}
        reply = call(a.engine, "search_knowledge", {"query": q["query"], "top_k": TOP_K, **more})
        got = [{"id": r["id"], "domain": r["domain"] or "", "dense": r["scores"]["dense"]} for r in reply.get("results") or []]
        return q, got

    with psycopg.connect(dsn, password=os.environ["EVAL_DB_PASSWORD"], autocommit=True) as c, a.out.open("a", encoding="utf-8") as f:
        cur = c.cursor()
        with ThreadPoolExecutor(a.clients) as ex:
            for i, (q, got) in enumerate(ex.map(ask, todo), 1):
                unmeasured = [r for r in got if not r["dense"]] if len({r["domain"] for r in got}) > 1 else []
                if unmeasured:
                    vectors = [str(v) for v in embed([q["query"], *words.get(q["id"], [])], a.embed)]
                    for d in {r["domain"] for r in unmeasured}:
                        ids = [r["id"] for r in unmeasured if r["domain"] == d]
                        cur.execute(
                            sql.SQL(
                                "SELECT c.id, max(1 - (c.dense <=> v::halfvec)) FROM {}.chunk_vectors c,"
                                " unnest(%s::text[]) v WHERE c.id = ANY(%s) GROUP BY 1"
                            ).format(sql.Identifier(d)),
                            (vectors, ids),
                        )
                        true = dict(cur.fetchall())
                        for r in unmeasured:
                            if r["domain"] == d:
                                r["true"] = round(float(true.get(r["id"], 0.0)), 4)
                cur.execute("SELECT set_config('search_path', %s, false)", (f"{q['own']}, public",))
                row = {k: q[k] for k in ("set", "kind", "own", "id")} | {"targets": sorted(resolve_targets(cur, q)), "results": got}
                f.write(json.dumps(row) + "\n")
                f.flush()
                if i % 20 == 0:
                    print(f"{i}/{len(todo)}", flush=True)


def report(a: argparse.Namespace) -> None:
    rows = [json.loads(x) for x in a.out.read_text("utf-8").splitlines()]
    for r in rows:
        for x in r["results"]:
            x.setdefault("true", 0.0)
        r["lists"] = grouped(r["results"])
    several = sum(len(r["lists"]) > 1 for r in rows)
    print(f"{len(rows)} questions, {several} searched in several collections")
    for kind in sorted({f"{r['kind']} {r['own']}" for r in rows} if a.by_corpus else {r["kind"] for r in rows}):
        some = [r for r in rows if kind in (r["kind"], f"{r['kind']} {r['own']}")]
        base = {r["id"]: rank(merge(r["lists"], "zero"), set(r["targets"])) for r in some}
        for rule in RULES:
            got = {r["id"]: rank(merge(r["lists"], rule), set(r["targets"])) for r in some}
            line = " / ".join(f"{100 * sum(v <= c for v in got.values()) / len(some):.1f}" for c in CUTS)
            moved = [f"{i} {base[i]}->{v}" for i, v in got.items() if any((v <= c) != (base[i] <= c) for c in CUTS)]
            print(f"{kind:8} {rule:9} {line}   {'; '.join(moved)}")
    print("own collection's results in the first 25, by rule:")
    for rule in RULES:
        n = Counter(x["domain"] == r["own"] for r in rows if len(r["lists"]) > 1 for x in merge(r["lists"], rule)[:25])
        print(f"  {rule:6} {100 * n[True] / max(1, sum(n.values())):.1f}%")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("collect", "report"))
    ap.add_argument("out", type=Path)
    ap.add_argument("--engine", default="http://127.0.0.1:8084")
    ap.add_argument("--embed", default="vera-embed-2cpu", help="the embedder's container")
    ap.add_argument("--articles", type=int, default=8, help="questions of each article set")
    ap.add_argument("--clients", type=int, default=4)
    ap.add_argument("--own", help="only the questions of these corpora, by commas")
    ap.add_argument("--by-corpus", action="store_true", help="report: each corpus by itself")
    a = ap.parse_args()
    (collect if a.what == "collect" else report)(a)


if __name__ == "__main__":
    main()
