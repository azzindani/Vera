"""Where each provision of a whole answer lands, through the deployed engine.

    VERA_HTTP=http://127.0.0.1:8082 DATABASE_URL=... python dev_tools/eval/studies/provision_map.py \
        [sets/human/*.json ...] [--top-k 60] [--pool 200] [--clients 2] [--out map.jsonl]

For every question labelled with two provisions or more (the ones `e2e.py` scores for
coverage), asks `search_knowledge` for `top_k` results over a `pool`-deep candidate pool and
puts each labelled provision in exactly one bucket:

* `@25`            returned in the first 25, as `coverage@25` counts it
* `26-<top_k>`     retrieved, ranked too low to be read
* `absent, law`    not returned, but another provision of the same instrument (`about`) is
* `absent, country` not returned, nor its instrument, but its corpus was searched
* `absent, routed` its corpus was not among the domains searched

So a low whole-answer score is told apart: ranking (the second bucket), the right law's
other articles crowding the answer out (the third), retrieval (the fourth), routing (the
last). ! The deployed engine's settings, ✗ the eval's: point VERA_HTTP at the engine whose
behaviour is meant.
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import psycopg

SETS = Path(__file__).resolve().parents[1]
URL = os.environ.get("VERA_HTTP", "http://127.0.0.1:8082").rstrip("/") + "/mcp"
BUCKETS = ("@25", "26-top", "absent, law", "absent, country", "absent, routed")


def search(query: str, top_k: int, pool: int) -> dict:
    body = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": "search_knowledge",
            "arguments": {"query": query, "top_k": top_k, "candidate_pool": pool},
        },
    }
    req = urllib.request.Request(
        URL, json.dumps(body).encode(), {"content-type": "application/json"}
    )
    reply = json.loads(urllib.request.urlopen(req, timeout=600).read())
    return json.loads(reply["result"]["content"][0]["text"])


def bucket(rank: int | None, law_seen: bool, own_searched: bool) -> str:
    """One provision's bucket (module docstring)."""
    if rank is not None:
        return "@25" if rank <= 25 else "26-top"
    if law_seen:
        return "absent, law"
    return "absent, country" if own_searched else "absent, routed"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("sets", nargs="*", default=["sets/human/*.json"])
    ap.add_argument("--top-k", type=int, default=60)
    ap.add_argument("--pool", type=int, default=200)
    ap.add_argument("--clients", type=int, default=2)
    ap.add_argument("--out")
    a = ap.parse_args()
    cur = psycopg.connect(os.environ["DATABASE_URL"]).cursor()
    cases = []
    for pattern in a.sets:
        for f in sorted(glob.glob(str(SETS / pattern))):
            own = Path(f).stem.split("_", 1)[1]
            for q in json.loads(Path(f).read_text(encoding="utf-8"))["queries"]:
                if len(q.get("answer_identifiers", [])) >= 2:
                    cases.append((own, q))
    # Each label's chunk ids and instrument, read from its own corpus.
    labels: dict[tuple[str, str], tuple[set[str], str]] = {}
    for own, q in cases:
        for ident in q["answer_identifiers"]:
            cur.execute(
                f"SELECT id, about FROM {own}.chunks WHERE identifier = %s", (ident,)
            )
            rows = cur.fetchall()
            labels[(own, ident)] = ({r[0] for r in rows}, rows[0][1] if rows else "")

    def run(case):
        own, q = case
        return own, q, search(q["query"], a.top_k, a.pool)

    counts: collections.Counter[str] = collections.Counter()
    per_set: dict[str, collections.Counter[str]] = collections.defaultdict(
        collections.Counter
    )
    rows: list[dict] = []
    with ThreadPoolExecutor(a.clients) as pool:
        for own, q, reply in pool.map(run, cases):
            results = reply.get("results", [])
            ids = [r["id"] for r in results]
            # ! A one-domain reply leaves results untagged: they are the detected domain's.
            tag = [r.get("domain") or reply.get("detected_domain") for r in results]
            domains = set(tag)
            own_ids = [r["id"] for r, d in zip(results, tag, strict=True) if d == own]
            abouts: set[str] = set()
            if own_ids:
                cur.execute(
                    f"SELECT DISTINCT about FROM {own}.chunks WHERE id = ANY(%s)",
                    (own_ids,),
                )
                abouts = {r[0] for r in cur.fetchall()}
            row = {"id": q["id"], "set": own, "provisions": []}
            for ident in q["answer_identifiers"]:
                chunk_ids, about = labels[(own, ident)]
                rank = next((i + 1 for i, x in enumerate(ids) if x in chunk_ids), None)
                b = bucket(rank, about in abouts, own in domains)
                counts[b] += 1
                per_set[own][b] += 1
                row["provisions"].append(
                    {"identifier": ident, "rank": rank, "bucket": b}
                )
            rows.append(row)
    if a.out:
        Path(a.out).write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
            encoding="utf-8",
        )
    total = sum(counts.values())
    print(f"{len(cases)} questions, {total} provisions, top_k {a.top_k}, pool {a.pool}")
    for b in BUCKETS:
        print(f"  {b:16} {counts[b]:4}  {100 * counts[b] / max(total, 1):5.1f}%")
    print(
        "per set: "
        + " · ".join(
            f"{s} " + "/".join(str(c[b]) for b in BUCKETS)
            for s, c in sorted(per_set.items())
        )
    )


if __name__ == "__main__":
    main()
