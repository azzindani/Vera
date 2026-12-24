"""Does the gate need all the clusters it scans to choose the right domains?

    EVAL_DB_PASSWORD=... VERA_HTTP=http://127.0.0.1:8082 python -X utf8 dev_tools/eval/harness/gate_clusters.py \\
        collect out.jsonl [--articles 8] [--clients 2]      # resumes where it stopped
    python -X utf8 dev_tools/eval/harness/gate_clusters.py report out.jsonl

Every search asks each domain's gate how near its nearest chunk lies, and the gate reads the vectors of
`CLUSTERS_PROBED` clusters to say so: nine tenths of what a search reads (`search_reads.py`). `collect` keeps, for
every question and domain, the nearest chunk of EACH of those clusters, beside the engine's own verdict
(`explain_routing`). One scan then answers for every cheaper gate, and `report` replays them: which domains would
have been searched, whether the question's own is among them, and what the search would have read.

The questions are the human ones that hold an answer, and `--articles` of each article set, drawn by a fixed seed.

! The replay is `domains::pick_by_evidence` with the served weights; at the full width it must agree with the engine
on the nearest chunk, and `collect` stops when it does not. ! It leaves out two things: a citation in the question
(none of these holds one), and `DOMAIN_NAMED`, off as served. ! A baseline is measured at the full width; a narrower
gate keeps it, as an engine given only a new width would.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from domain_verdicts import SETS, cases, own_of, verdicts

DOMAINS = Path(__file__).resolve().parents[3] / "config" / "domains.std.json"
PROMPT = "Instruct: Given a legal or regulatory question, retrieve passages that answer it\nQuery: "
PROBED = 12  # CLUSTERS_PROBED as served
SEARCHED, MARGIN, LEXICAL, LANGUAGE, BASELINE = 3, 0.05, 0.05, 0.05, 0.75  # as served
MB_A_VECTOR = 8 / 1024 / 3  # three rows of chunk_vectors fill a page of 8 KB
SEED = 20261224


def domains() -> dict[str, dict]:
    return {d["name"]: d for d in json.loads(DOMAINS.read_text(encoding="utf-8"))["domains"]}


def names(query: str, name: str) -> bool:
    """`domains::names`: a Latin name is a whole word, any other script a substring."""
    q, n = query.lower(), name.lower()
    if not n.isascii():
        return n in q
    at = q.find(n)
    while at >= 0:
        end = at + len(n)
        if not (at and q[at - 1].isalnum()) and not (end < len(q) and q[end].isalnum()):
            return True
        at = q.find(n, at + 1)
    return False


def nearest(row: dict, width: int) -> float:
    """The nearest chunk in the `width` clusters whose centroids lie nearest."""
    return max((c[2] for c in row["clusters"][:width]), default=-1.0)


def pick(rows: list[dict], near: dict[str, float]) -> list[str]:
    """`domains::pick_by_evidence` over the domains in `near`, best first.

    ! Any gate asked may find the question legal, also one ranked too low to be read in full."""
    if not any(r["serves"] for r in rows if not r["when_named"] or r["named"]):
        return []
    rows = [r for r in rows if r["domain"] in near]
    stand = {
        r["domain"]: near[r["domain"]]
        + LEXICAL * r["lexical"]
        + LANGUAGE * r["same_language"]
        - BASELINE * r["baseline"]
        for r in rows
    }
    order = sorted(rows, key=lambda r: (not r["holds"], -stand[r["domain"]]))
    first, rest = order[0]["domain"], order[1:]
    named = [r["domain"] for r in rest if r["named"]]
    close = [r["domain"] for r in rest if not r["named"] and stand[r["domain"]] >= stand[first] - MARGIN]
    return [first, *(named + close)[: SEARCHED - 1]]


def read_mb(rows: list[dict], width: dict[str, int], chosen: list[str]) -> float:
    """The vectors read: each gate's clusters, then all of them in the domains searched."""
    n = 0
    for r in rows:
        w = PROBED if r["domain"] in chosen else width.get(r["domain"], 0)
        n += sum(c[3] for c in r["clusters"][:w])
    return n * MB_A_VECTOR


def rules(rows: list[dict]) -> dict[str, tuple[dict[str, float], dict[str, int]]]:
    """Every gate replayed: the nearest chunk it would report per domain, and the clusters it reads."""
    live = [r for r in rows if not r["when_named"] or r["named"]]
    out = {"served: 12 clusters, all domains": ({r["domain"]: nearest(r, PROBED) for r in live}, {r["domain"]: PROBED for r in rows})}
    for w in (PROBED, 8, 6, 4, 3, 2, 1):
        out[f"{w} clusters"] = ({r["domain"]: nearest(r, w) for r in live}, {r["domain"]: w for r in live})
    # Two steps: a narrow look everywhere, then the full width in the domains it ranks first
    # and in those the question names or whose language it is in, wherever they rank.
    for w, keep in ((1, 3), (1, 4), (1, 5), (1, 6), (1, 8), (2, 4), (2, 6)):
        near = {r["domain"]: nearest(r, w) for r in live}
        order = pick_order(live, near)
        always = [r["domain"] for r in live if r["named"] or r["same_language"]]
        top = order[:keep] + [d for d in always if d not in order[:keep]]
        width = {r["domain"]: PROBED if r["domain"] in top else w for r in live}
        out[f"{w} clusters, then 12 in the best {keep}"] = (
            {r["domain"]: nearest(r, width[r["domain"]]) for r in live if r["domain"] in top},
            width,
        )
    return out


def pick_order(rows: list[dict], near: dict[str, float]) -> list[str]:
    """Every domain asked, by what the narrow look says of it."""

    def standing(r: dict) -> float:
        bonus = LEXICAL * r["lexical"] + LANGUAGE * r["same_language"] - BASELINE * r["baseline"]
        return near[r["domain"]] + bonus

    return [r["domain"] for r in sorted(rows, key=lambda r: (not r["holds"], -standing(r)))]


def questions(per_set: int) -> list[dict]:
    out = []
    for path in sorted((SETS / "human").glob("*.json")):
        out += [{"set": path.name, "kind": "human", "own": own_of(path.name), **q} for q in cases(path.name)]
    skip = {"queries.json", "queries_us_fr.json"}
    for path in sorted(p for p in (SETS / "articles").glob("*.json") if p.name not in skip):
        real = [q for q in cases(path.name) if q.get("type") != "out_of_domain"]
        some = random.Random(SEED).sample(real, min(per_set, len(real)))
        out += [{"set": path.name, "kind": "article", "own": own_of(path.name), **q} for q in some]
    return out


def embed(texts: list[str], container: str) -> list[list[float]]:
    """The stack's own embedder, which no port of the host reaches."""
    code = (
        "import json,sys,urllib.request as u\n"
        "for t in json.load(sys.stdin):\n"
        " r=u.Request('http://127.0.0.1:80/embed',json.dumps({'inputs':t,'truncate':False}).encode(),{'Content-Type':'application/json'})\n"
        " v=json.load(u.urlopen(r,timeout=120)); print(json.dumps(v[0] if isinstance(v[0],list) else v),flush=True)"
    )
    sent = json.dumps([PROMPT + t for t in texts])
    r = subprocess.run(["docker", "exec", "-i", container, "python", "-c", code], input=sent, capture_output=True, text=True, check=True)
    return [json.loads(x) for x in r.stdout.splitlines()]


def scan(c, schema: str, vector: str) -> list[list]:
    """`[cluster, centroid similarity, nearest chunk, rows]` of the clusters probed, nearest centroid first."""
    from psycopg import sql

    s = sql.Identifier(schema)
    q = sql.SQL(
        "SELECT id, 1 - (centroid <=> %s::text::halfvec) FROM {}.clusters ORDER BY centroid <=> %s::text::halfvec, id LIMIT %s"
    ).format(s)
    top = c.execute(q, (vector, vector, PROBED)).fetchall()
    q = sql.SQL(
        "SELECT cluster_id, 1 - min(dense <=> %s::text::halfvec), count(*) FROM {}.chunk_vectors WHERE cluster_id = ANY(%s) GROUP BY 1"
    ).format(s)
    held = {i: (sim, n) for i, sim, n in c.execute(q, (vector, [i for i, _ in top]))}
    return [[i, round(sim, 5), round(held[i][0], 5), held[i][1]] for i, sim in top if i in held]


def collect(a: argparse.Namespace) -> None:
    import psycopg

    done = {(r["set"], r["id"]) for r in map(json.loads, a.out.read_text("utf-8").splitlines())} if a.out.exists() else set()
    todo = [q for q in questions(a.articles) if (q["set"], q["id"]) not in done and (not a.ids or q["id"] in a.ids)]
    random.Random(SEED).shuffle(todo)  # a run cut short is still a sample of every set
    conf, lock, wrote = domains(), threading.Lock(), [0]
    dsn = f"host=127.0.0.1 port={os.environ.get('EVAL_DB_PORT', '25432')} dbname=std user=vera"
    mine = threading.local()

    def one(q: dict) -> None:
        if not hasattr(mine, "c"):
            mine.c = psycopg.connect(dsn, password=os.environ["EVAL_DB_PASSWORD"], autocommit=True)
        vector = "[" + ",".join(map(repr, embed([q["query"]], a.embedder)[0])) + "]"
        said = {v["domain"]: v for v in verdicts(q["query"])}
        rows = []
        for name, d in conf.items():
            clusters = scan(mine.c, d["schema"], vector)
            v = said[name]
            if abs(max(x[2] for x in clusters) - v["nearest_chunk"]) > 0.002:
                raise SystemExit(f"{q['id']} {name}: scanned {max(x[2] for x in clusters)}, the engine {v['nearest_chunk']}")
            rows.append({
                "domain": name, "serves": v["serves"], "holds": v["holds"], "lexical": v["lexical"],
                "same_language": v["same_language"], "baseline": d.get("baseline", 0.0),
                "named": any(names(q["query"], n) for n in d.get("jurisdiction", [])),
                "when_named": bool(d.get("when_named")), "clusters": clusters,
            })  # fmt: skip
        row = {k: q[k] for k in ("set", "kind", "own", "id")} | {"domains": rows}
        with lock, a.out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            wrote[0] += 1
            if wrote[0] % 10 == 0:
                print(f"{wrote[0]}/{len(todo)}", flush=True)

    with ThreadPoolExecutor(a.clients) as run:
        for f in [run.submit(one, q) for q in todo]:
            f.result()
    print(f"{wrote[0]} written, {len(done)} already there -> {a.out}")


def report(a: argparse.Namespace) -> None:
    data = [json.loads(x) for x in a.out.read_text("utf-8").splitlines()]
    kinds = ("human", "article")
    n = {k: sum(r["kind"] == k for r in data) for k in kinds}
    print(f"questions: {n['human']} human, {n['article']} article · own domain among those searched / searched first")
    print(f"{'gate':38} {'human':>13} {'article':>13} {'same as served':>15} {'MB read':>8}")
    base: list[list[str]] = []
    for rule in rules(data[0]["domains"]):
        got = {k: [0, 0] for k in kinds}
        same, mb = 0, 0.0
        for i, r in enumerate(data):
            near, width = rules(r["domains"])[rule]
            chosen = pick(r["domains"], near)
            if len(base) <= i:
                base.append(chosen)
            got[r["kind"]][0] += r["own"] in chosen
            got[r["kind"]][1] += chosen[:1] == [r["own"]]
            same += set(chosen) == set(base[i])
            mb += read_mb(r["domains"], width, chosen)
        cells = " ".join(f"{got[k][0]:>7} /{got[k][1]:>4}" for k in kinds)
        print(f"{rule:38} {cells} {same:>10}/{len(data)} {mb / len(data):>8.0f}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("do", choices=("collect", "report"))
    p.add_argument("out", type=Path)
    p.add_argument("--ids", nargs="*", help="only these questions, as `ab_engines.py report` names those that differ")
    p.add_argument("--articles", type=int, default=8)
    p.add_argument("--clients", type=int, default=2)
    p.add_argument("--embedder", default="vera-embed-2cpu")
    a = p.parse_args()
    collect(a) if a.do == "collect" else report(a)


if __name__ == "__main__":
    main()
