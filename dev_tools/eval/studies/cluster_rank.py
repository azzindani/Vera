"""Where does the dense arm stop looking? The cluster rank of every labelled provision.

The dense arm scans only the `CLUSTERS_PROBED` clusters whose centroids lie nearest the
question (served: 12). A provision in the 13th is never seen by it, however close the
chunk itself. This prints, for each question of the sets named, the rank of the nearest
cluster that holds a chunk of each labelled provision, in the question's own corpus:

    EVAL_DB_PASSWORD=... EMBED_ENDPOINT=http://127.0.0.1:8080 \
        python dev_tools/eval/studies/cluster_rank.py dev_tools/eval/sets/human/*.json \
        [--cases .test/eval/std_human_<label>.*.cases.json] [--out ranks.jsonl]

With `--cases`, each question's rank in that eval run is joined in, so the study says how
many misses a wider probe could reach at all: a provision first found at cluster rank 30
needs `CLUSTERS_PROBED` >= 30, and one inside the probed 12 that is still missed is lost
to ranking, ✗ to routing.

! The routing replayed, ✗ the engine's: one level (every corpus in `std` is under
`TWO_LEVEL_FROM`), cosine distance to the stored centroid, the query embedded with the
instruction the corpus declares. A study, ✗ a gate.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import urllib.request
from pathlib import Path

import numpy as np
import psycopg

EP = os.environ.get("EMBED_ENDPOINT", "http://127.0.0.1:8080").rstrip("/")
BANDS = (12, 24, 48, 96)


def dsn() -> str:
    return (
        f"host={os.environ.get('EVAL_DB_HOST', '127.0.0.1')} "
        f"port={os.environ.get('EVAL_DB_PORT', '25432')} dbname={os.environ.get('EVAL_DB', 'std')} "
        f"user={os.environ.get('EVAL_DB_USER', 'vera')} password={os.environ['EVAL_DB_PASSWORD']}"
    )


def embed(text: str) -> np.ndarray:
    req = urllib.request.Request(
        f"{EP}/embed",
        json.dumps({"inputs": text, "truncate": True}).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        v = np.asarray(json.load(r)[0], dtype=np.float32)
    return v / np.linalg.norm(v)


def vec(text: str) -> np.ndarray:
    v = np.asarray(json.loads(text), dtype=np.float32)
    return v / np.linalg.norm(v)


def identifiers(q: dict) -> list[str]:
    ids = q.get("answer_identifiers", [])
    return ast.literal_eval(ids) if isinstance(ids, str) else list(ids)


def band(rank: int | None) -> str:
    if rank is None:
        return "absent"
    for b in BANDS:
        if rank <= b:
            return f"<={b}"
    return f">{BANDS[-1]}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("sets", nargs="+", type=Path)
    ap.add_argument("--cases", nargs="*", type=Path, default=[])
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    ranks_run = {}
    for f in a.cases:
        ranks_run |= {
            c["id"]: c.get("rank") for c in json.loads(f.read_text(encoding="utf-8"))
        }
    rows = []
    with psycopg.connect(dsn(), autocommit=True) as conn:
        cur = conn.cursor()
        for path in a.sets:
            d = json.loads(path.read_text(encoding="utf-8"))
            schema = d.get("corpus") or path.stem.removeprefix("human_")
            cur.execute(
                f"SELECT dense_query_instruction FROM {schema}.corpus_meta LIMIT 1"
            )
            inst = cur.fetchone()[0] or ""
            cur.execute(f"SELECT id, centroid::text FROM {schema}.clusters ORDER BY id")
            cl = cur.fetchall()
            ids = np.asarray([c[0] for c in cl])
            cent = np.stack([vec(c[1]) for c in cl])
            for q in d["queries"]:
                order = ids[
                    np.argsort(
                        -(
                            cent
                            @ embed(
                                f"Instruct: {inst}\nQuery: {q['query']}"
                                if inst
                                else q["query"]
                            )
                        )
                    )
                ]
                pos = {int(c): i + 1 for i, c in enumerate(order)}
                prov = []
                for ident in identifiers(q):
                    cur.execute(
                        f"SELECT DISTINCT cluster_id FROM {schema}.chunks WHERE identifier = %s"
                        " AND indexable AND dense IS NOT NULL",
                        (ident,),
                    )
                    got = [pos[r[0]] for r in cur.fetchall() if r[0] in pos]
                    prov.append(
                        {"identifier": ident, "cluster_rank": min(got) if got else None}
                    )
                rows.append(
                    {
                        "id": q["id"],
                        "corpus": schema,
                        "clusters": len(ids),
                        "rank": ranks_run.get(q["id"]),
                        "provisions": prov,
                    }
                )
            print(f"{schema:18} {len(d['queries']):3} questions · {len(ids)} clusters")
    if a.out:
        a.out.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
            encoding="utf-8",
        )
    provs = [(r, p) for r in rows for p in r["provisions"]]
    print(
        f"\n{len(provs)} labelled provisions, nearest cluster holding one, by rank among the corpus's clusters:"
    )
    for b in [f"<={x}" for x in BANDS] + [f">{BANDS[-1]}", "absent"]:
        n = sum(1 for _, p in provs if band(p["cluster_rank"]) == b)
        print(f"  {b:7} {n:4}  ({100 * n / max(1, len(provs)):.1f}%)")
    if a.cases:
        miss = [r for r in rows if r["rank"] is None or r["rank"] > 25]

        def best(r):
            got = [p["cluster_rank"] for p in r["provisions"] if p["cluster_rank"]]
            return min(got) if got else None

        print(
            f"\n{len(miss)} questions missed @25 in the cases given; their best provision's cluster rank:"
        )
        for b in [f"<={x}" for x in BANDS] + [f">{BANDS[-1]}", "absent"]:
            print(f"  {b:7} {sum(1 for r in miss if band(best(r)) == b):4}")


if __name__ == "__main__":
    main()
