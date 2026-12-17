"""Why does a human question miss its provision when its own corpus was searched?

    EVAL_DB_PASSWORD=... python -X utf8 dev_tools/eval/studies/citizen_miss.py LABEL \
        [--level 1] [--probes 12] [--out misses.json]

LABEL names an `eval_corpus.py std_human` run (`.test/eval/std_human_<LABEL>.*.cases.json`).
For every question at the level asked whose labelled provisions are all outside the top 25
and whose own corpus answered it, the labelled chunk nearest the question is placed against
its own corpus, exactly (a scan of `chunk_vectors`, ✗ an index):

* `dense rank`    chunks of the corpus nearer the question, plus one
* `cluster rank`  where its cluster stands among the corpus's centroids (the engine probes
                  `--probes`, `CLUSTERS_PROBED`)
* `terms`         the share of the question's words (`simple` config) its text contains

and given one cause, first match wins:

  routing     dense rank <= 50 but its cluster is not probed: wider probing would find it
  dense-deep  dense rank <= 500: the vector sees it, the pool does not reach it
  vocabulary  terms < 0.3: the question and the provision do not share their words
  far         the vector places it nowhere near, though some words are shared

The question is embedded as the engine embeds it: `Instruct: {corpus query instruction}\nQuery: `
before the text, through `EMBED_HTTP` (default the stack's embedder, 127.0.0.1:8080).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import statistics
import urllib.request
from collections import Counter
from pathlib import Path

import psycopg

ROOT = Path(__file__).resolve().parents[3]
SETS = ROOT / "dev_tools/eval/sets/human"
EMBED = os.environ.get("EMBED_HTTP", "http://127.0.0.1:8080").rstrip("/") + "/embed"


def embed(text: str) -> list[float]:
    body = json.dumps({"inputs": text, "truncate": False}).encode()
    req = urllib.request.Request(EMBED, body, {"content-type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=120).read())[0]


def vec(v: list[float]) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in v) + "]"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("label")
    p.add_argument("--level", type=int, default=1)
    p.add_argument("--probes", type=int, default=12)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    pw = os.environ["EVAL_DB_PASSWORD"]
    cur = psycopg.connect(f"host=localhost port=25432 dbname=std user=vera password={pw}",
                          autocommit=True).cursor()
    qs = {q["id"]: q for f in SETS.glob("human_*.json")
          for q in json.loads(f.read_text(encoding="utf-8"))["queries"]}
    cases = [c for f in glob.glob(str(ROOT / f".test/eval/std_human_{a.label}.*.cases.json"))
             for c in json.loads(Path(f).read_text(encoding="utf-8"))]
    missed = [c for c in cases if c.get("level") == a.level and c.get("domain") == c.get("own")
              and not (c.get("rank") and c["rank"] <= 25)]
    print(f"level {a.level}: {len(missed)} missed with their own corpus answering")
    prefix: dict[str, str] = {}
    rows = []
    for c in missed:
        s, q = c["own"], qs[c["id"]]
        if s not in prefix:
            cur.execute(f"SELECT dense_query_instruction FROM {s}.corpus_meta")
            prefix[s] = f"Instruct: {cur.fetchone()[0]}\nQuery: "
        v = vec(embed(prefix[s] + q["query"]))
        cur.execute(f"SELECT c.id, v.dense <=> %s::halfvec, v.cluster_id, c.identifier FROM {s}.chunks c"
                    f" JOIN {s}.chunk_vectors v ON v.id = c.id WHERE c.identifier = ANY(%s)"
                    " ORDER BY 2 LIMIT 1", (v, q["answer_identifiers"]))
        hit = cur.fetchone()
        if not hit:
            continue
        tid, td, tcl, ident = hit
        cur.execute(f"SELECT count(*) FROM {s}.chunk_vectors WHERE dense <=> %s::halfvec < %s", (v, td))
        dense_rank = cur.fetchone()[0] + 1
        cur.execute(f"SELECT count(*) FROM {s}.clusters WHERE centroid <=> %s::halfvec <"
                    f" (SELECT centroid <=> %s::halfvec FROM {s}.clusters WHERE id = %s)", (v, v, tcl))
        cluster_rank = cur.fetchone()[0] + 1
        cur.execute("SELECT array_length(tsvector_to_array(to_tsvector('simple', %s)), 1),"
                    " (SELECT count(*) FROM unnest(tsvector_to_array(to_tsvector('simple', %s))) t"
                    f"  WHERE t = ANY(tsvector_to_array(to_tsvector('simple', (SELECT body FROM {s}.chunks"
                    " WHERE id = %s)))))", (q["query"], q["query"], tid))
        nq, shared = cur.fetchone()
        terms = (shared or 0) / max(nq or 1, 1)
        if dense_rank <= 50 and cluster_rank > a.probes:
            cause = "routing"
        elif dense_rank <= 500:
            cause = "dense-deep"
        elif terms < 0.3:
            cause = "vocabulary"
        else:
            cause = "far"
        rows.append({"id": c["id"], "own": s, "cause": cause, "provision": ident, "cosine": round(1 - td, 3),
                     "dense_rank": dense_rank, "cluster_rank": cluster_rank, "terms": round(terms, 2)})
        print(f"  {c['id']:8} {cause:10} dense {dense_rank:>7}  cluster {cluster_rank:>4}  "
              f"terms {terms:.2f}  {ident[:50]}", flush=True)
    print()
    for cause, k in Counter(r["cause"] for r in rows).most_common():
        sub = [r for r in rows if r["cause"] == cause]
        print(f"{cause:11} {k:3}   median dense rank {statistics.median(r['dense_rank'] for r in sub):>8.0f}"
              f"   median terms {statistics.median(r['terms'] for r in sub):.2f}")
    if a.out:
        a.out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
