"""Sample clauses from ANY served corpus for drafting a citation-labelled eval set.

    PGPASSWORD=... python -I dev_tools/eval/draft/sample_corpus.py \
        --dsn "host=... dbname=vera user=vera" --config draft/corpus_ca_laws.json --out <dir>

`sample.py` is the Indonesian sampler, with its strata and markers written in Python. This
one reads them from a config file, one per corpus, in that corpus's language:

    {"corpus": "ca_laws", "seed": 20261122, "min_chars": 200,
     "strata": [{"types": ["Act"], "share": 0.45}, {"types": ["SOR"], "share": 0.45},
                {"types": "*", "share": 0.10}],
     "types": {"definitional": {"marker": "\\\\bmeans\\\\b", "n": 14}, ...},
     "pairs": {"hard_negative": 10, "underspecified": 6}}

It writes one `<type>.json` per type: the clause a drafter turns into a question, with the
citation (`identifier`) and the instrument number (`regulation_number`) the label names
(`answer_identifiers`, `answer_documents`; `run.resolve_targets`). As in `sample.py`, one
clause per document, a type is sampled only where its marker appears, and two types take
more than one clause:

* `hard_negative`: a clause and its nearest neighbour in ANOTHER document (cosine distance
  0.02-0.12), so the question must discriminate between them.
* `underspecified`: a clause with at least three near-identical twins (distance < 0.03) in
  other documents, for a generic question every twin answers.

It also writes `_view.txt`, every sampled clause as `## <type>:<i> | <identifier> | <about>`
and the opening of its text, the key a draft names (`"<type>:<i>": "question"`). `--view`
writes only that, from the samples already in `--out`, and queries nothing.

`--human dev_tools/eval/human/plan.json` samples for the human set instead (`HUMAN.md`):
per kind in the plan, clauses by the corpus's own marker for it, written `human_<kind>.json`;
and `overlap.json`, a clause with a clause of ANOTHER instrument on the same matter
(cosine distance in the plan's `overlap_distance`), for a question that needs both: a law
and its implementing rule, an amendment and what it amends, two regimes that overlap.

! Nothing here writes a question. The drafter writes them under `EVAL.md` §2, and every
draft is machine-checked (`check.py`) before it is scored.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import psycopg

COLS = "id, doc_id, identifier, regulation_type, regulation_number, about, heading_path, body"


def row_dict(r: tuple) -> dict:
    keys = [c.strip() for c in COLS.split(",")]
    return dict(zip(keys, r, strict=True))


def candidates(conn, types, marker: str, limit: int, seed: int, min_chars: int) -> list[tuple]:
    """Servable chunks of these instrument types whose body matches `marker`, in a seeded
    random order. `types == "*"` is every type the other strata do not name."""
    where = ["length(body) >= %s", "body ~* %s", "identifier <> ''"]
    params: list = [min_chars, marker]
    if isinstance(types, list):
        where.append("regulation_type = ANY(%s)")
        params.append(types)
    elif isinstance(types, dict):  # {"not": [...]}
        # ! `IS NULL OR`: a corpus that states no instrument type (de_gii) has NULL for
        # every row, and `NOT (NULL = ANY(...))` is NULL, which would sample nothing.
        where.append("(regulation_type IS NULL OR NOT (regulation_type = ANY(%s)))")
        params.append(types["not"])
    sql = (f"SELECT {COLS} FROM chunks WHERE {' AND '.join(where)}"
           f" ORDER BY md5(id || %s) LIMIT %s")
    with conn.cursor() as cur:
        cur.execute(sql, (*params, str(seed), limit))
        return cur.fetchall()


def take(rows, n: int, seen: set[str]) -> list[tuple]:
    out = []
    for r in rows:
        if r[1] in seen:
            continue
        seen.add(r[1])
        out.append(r)
        if len(out) == n:
            break
    return out


def neighbours(conn, row, k: int = 8) -> list[tuple]:
    """The nearest chunks in other documents, with their cosine distance."""
    with conn.cursor() as cur:
        cur.execute(
            f"SELECT {', '.join('c.' + x.strip() for x in COLS.split(','))},"
            " c.dense <=> q.dense AS d FROM chunks c,"
            " (SELECT dense FROM chunks WHERE id = %s) q"
            " WHERE c.doc_id <> %s ORDER BY c.dense <=> q.dense LIMIT %s",
            (row[0], row[1], k),
        )
        return cur.fetchall()


#: Characters of a clause shown in `_view.txt`: enough to write a question from.
VIEW_CHARS = 900


def view(out: Path, chars: int = VIEW_CHARS) -> str:
    """The samples in `out` as one text to draft from, keyed as a draft names them."""
    lines: list[str] = []
    for path in sorted(out.glob("*.json")):
        name = path.stem
        if name.startswith(("drafts", "queries", "train", "issues")):
            continue
        cases = json.loads(path.read_text(encoding="utf-8"))
        for i, case in enumerate(cases):
            if not isinstance(case, dict):
                continue
            rows = [("", case)] if "body" in case else [
                (k, v) for k, v in case.items() if isinstance(v, dict)]
            for role, row in rows:
                head = f"## {name}:{i}" + (f" ({role})" if role else "")
                lines.append(f"{head} | {row.get('identifier')} | {row.get('about')}")
                lines.append(" ".join(str(row.get("body", "")).split())[:chars])
            for n, twin in enumerate(case.get("twins", [])):
                lines.append(f"## {name}:{i} (twin {n}) | {twin.get('identifier')}")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dsn")
    ap.add_argument("--config", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--human", type=Path, help="sample for the human set from this plan")
    ap.add_argument("--view", action="store_true",
                    help="write only _view.txt from the samples already in --out")
    args = ap.parse_args()
    if args.view:
        (args.out / "_view.txt").write_text(view(args.out), encoding="utf-8")
        return
    if not (args.dsn and args.config):
        ap.error("--dsn and --config are required to sample")
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    seed, min_chars = cfg["seed"], cfg.get("min_chars", 200)
    rng = random.Random(seed)
    named = [t for s in cfg["strata"] if isinstance(s["types"], list) for t in s["types"]]
    strata = [({"not": named} if s["types"] == "*" else s["types"], s["share"])
              for s in cfg["strata"]]
    args.out.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    if args.human:
        human(args, cfg, strata, seed, min_chars, rng, seen)
        return
    with psycopg.connect(args.dsn) as conn:
        for name, t in cfg["types"].items():
            picked: list[tuple] = []
            for types, share in strata:
                want = max(1, round(t["n"] * share))
                rows = candidates(conn, types, t["marker"], 40 * want, seed, min_chars)
                picked += take(rows, want, seen)
            rng.shuffle(picked)
            cases = [row_dict(r) for r in picked[: t["n"]]]
            (args.out / f"{name}.json").write_text(
                json.dumps(cases, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"{name:14} {len(cases)}")

        pairs = cfg.get("pairs", {})
        pool = candidates(conn, "*", ".", 4000, seed + 1, min_chars)
        hard, under = [], []
        for r in pool:
            if len(hard) >= pairs.get("hard_negative", 0) and \
               len(under) >= pairs.get("underspecified", 0):
                break
            if r[1] in seen:
                continue
            near = neighbours(conn, r)
            twins = [n for n in near if n[-1] < 0.03]
            other = next((n for n in near if 0.02 <= n[-1] <= 0.12), None)
            if len(twins) >= 3 and len(under) < pairs.get("underspecified", 0):
                seen.add(r[1])
                under.append({"clause": row_dict(r), "twins": [row_dict(n[:-1]) for n in twins]})
            elif other and len(hard) < pairs.get("hard_negative", 0):
                seen.add(r[1])
                hard.append({"clause": row_dict(r), "neighbour": row_dict(other[:-1]),
                             "distance": round(float(other[-1]), 4)})
        for name, cases in (("hard_negative", hard), ("underspecified", under)):
            (args.out / f"{name}.json").write_text(
                json.dumps(cases, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"{name:14} {len(cases)}")
    (args.out / "_view.txt").write_text(view(args.out), encoding="utf-8")


def human(args, cfg, strata, seed, min_chars, rng, seen) -> None:
    """The human set's samples: clauses per kind, and overlapping-instrument pairs."""
    plan = json.loads(args.human.read_text(encoding="utf-8"))
    with psycopg.connect(args.dsn) as conn:
        for kind, k in plan["kinds"].items():
            marker = cfg["types"][k["marker"]]["marker"]
            picked: list[tuple] = []
            for types, share in strata:
                want = max(1, round(k["n"] * share))
                rows = candidates(conn, types, marker, 40 * want, seed + 7, min_chars)
                picked += take(rows, want, seen)
            rng.shuffle(picked)
            cases = [row_dict(r) for r in picked[: k["n"]]]
            (args.out / f"human_{kind}.json").write_text(
                json.dumps(cases, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"human_{kind:14} {len(cases)}")
        lo, hi = plan["overlap_distance"]
        pool = candidates(conn, "*", ".", 400, seed + 11, min_chars)
        pairs = []
        for r in pool:
            if len(pairs) >= plan["overlap"]:
                break
            if r[1] in seen:
                continue
            other = next((n for n in neighbours(conn, r) if lo <= n[-1] <= hi
                          and n[1] not in seen), None)
            if other:
                seen.update((r[1], other[1]))
                pairs.append({"clause": row_dict(r), "other": row_dict(other[:-1]),
                              "distance": round(float(other[-1]), 4)})
        (args.out / "overlap.json").write_text(
            json.dumps(pairs, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"overlap        {len(pairs)}")
    (args.out / "_view.txt").write_text(view(args.out), encoding="utf-8")


if __name__ == "__main__":
    main()
