"""Would a short copy of each vector shortlist the same passages the full one finds?

    EVAL_DB_PASSWORD=... python -X utf8 dev_tools/eval/studies/short_vectors.py out.jsonl [--human 40] [--articles 3]
    python -X utf8 dev_tools/eval/studies/short_vectors.py out.jsonl --report

Four fifths of what a search reads are 2 KB vectors of `chunk_vectors`. A short copy (the first 512, 256 or 128
dimensions, which Qwen3-Embedding is trained to make meaningful, or one bit a dimension) is a half to a sixteenth of
the pages. Here it only SHORTLISTS: the full vectors of the shortlist are then read and give the order, so nothing is
lost but what the shortlist leaves out. That is what this counts, inside the clusters the engine probes in the
question's own domain: of the full vector's best 1 (what the gate asks) and best 60 (`TOP_K`, what the arm returns),
how many are in the best 10 to 480 of the short one.

! Cosine on a prefix needs no renormalising: `<=>` divides by both lengths. ! The query is cut the same way.
! Nothing is stored: the short forms are computed in the statement, so this says nothing about time.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "harness"))

from gate_clusters import PROBED, SEED, domains, embed, questions

TOP = 60
LISTS = (10, 20, 60, 120, 240, 480)
FORMS = {
    "512": "subvector(dense, 1, 512) <=> subvector(q, 1, 512)",
    "256": "subvector(dense, 1, 256) <=> subvector(q, 1, 256)",
    "128": "subvector(dense, 1, 128) <=> subvector(q, 1, 128)",
    "bits": "binary_quantize(dense) <~> binary_quantize(q)",
}


def held(full: list[str], short: list[str]) -> dict[str, list[float]]:
    """For each shortlist length, whether it holds the best one, and the share of the best `TOP` it holds."""
    return {
        "one": [float(full[0] in short[:n]) for n in LISTS],
        "top": [len(set(full[:TOP]) & set(short[:n])) / len(full[:TOP]) for n in LISTS],
    }


def statement(schema: str) -> str:
    ranks = ", ".join(
        f"row_number() OVER (ORDER BY {e}, id) AS r{n}"
        for n, e in enumerate(FORMS.values())
    )
    keep = " OR ".join(
        [f"f <= {TOP}", *(f"r{n} <= {max(LISTS)}" for n in range(len(FORMS)))]
    )
    return f"""WITH p AS (SELECT %(v)s::text::halfvec(1024) AS q),
        c AS (SELECT id FROM {schema}.clusters, p ORDER BY centroid <=> q, id LIMIT {PROBED})
        SELECT * FROM (SELECT id, row_number() OVER (ORDER BY dense <=> q, id) AS f, {ranks}
                         FROM {schema}.chunk_vectors, p WHERE cluster_id = ANY(ARRAY(SELECT id FROM c))) x WHERE {keep}"""


def collect(a: argparse.Namespace) -> None:
    import psycopg

    asked = questions(a.articles)
    human = [q for q in asked if q["kind"] == "human"]
    todo = random.Random(SEED).sample(human, min(a.human, len(human))) + [
        q for q in asked if q["kind"] != "human"
    ]
    vectors = embed([q["query"] for q in todo], a.embedder)
    conf, dsn = (
        domains(),
        f"host=127.0.0.1 port={os.environ.get('EVAL_DB_PORT', '25432')} dbname=std user=vera",
    )

    def one(job: tuple[dict, list[float]]) -> dict:
        q, v = job
        with psycopg.connect(
            dsn, password=os.environ["EVAL_DB_PASSWORD"], autocommit=True
        ) as c:
            rows = c.execute(
                statement(conf[q["own"]]["schema"]),
                {"v": "[" + ",".join(map(repr, v)) + "]"},
            ).fetchall()
        order = [
            [r[0] for r in sorted(rows, key=lambda r: r[col])]
            for col in range(1, 2 + len(FORMS))
        ]
        return {k: q[k] for k in ("set", "kind", "own", "id")} | {
            n: held(order[0], s) for n, s in zip(FORMS, order[1:], strict=True)
        }

    with ThreadPoolExecutor(a.clients) as run, a.out.open("w", encoding="utf-8") as f:
        for n, row in enumerate(run.map(one, zip(todo, vectors, strict=True)), 1):
            f.write(json.dumps(row) + "\n")
            f.flush()
            if n % 10 == 0:
                print(f"{n}/{len(todo)}", flush=True)


def report(rows: list[dict]) -> None:
    print(
        f"{len(rows)} questions, their own domain, {PROBED} clusters · in a shortlist of "
        + " / ".join(map(str, LISTS))
    )
    for form in FORMS:
        for what, name in (
            ("one", "questions whose best passage is in it"),
            ("top", f"share of the best {TOP} in it"),
        ):
            print(
                f"  {form:5} {name:38} "
                + " / ".join(
                    f"{100 * sum(r[form][what][n] for r in rows) / len(rows):5.1f}"
                    for n in range(len(LISTS))
                )
            )
        n = LISTS.index(240)
        whole = sum(r[form]["top"][n] == 1.0 for r in rows)
        print(
            f"  {form:5} all {TOP} in a shortlist of 240: {whole} of {len(rows)}, the worst question {100 * min(r[form]['top'][n] for r in rows):.0f}%"
        )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("out", type=Path)
    p.add_argument("--human", type=int, default=40)
    p.add_argument("--articles", type=int, default=3)
    p.add_argument("--clients", type=int, default=2)
    p.add_argument("--embedder", default="vera-embed-2cpu")
    p.add_argument("--report", action="store_true")
    a = p.parse_args()
    if not a.report:
        collect(a)
    report([json.loads(x) for x in a.out.read_text("utf-8").splitlines()])


if __name__ == "__main__":
    main()
