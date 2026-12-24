"""What following a result's references to its own law's articles would add · a simulation.

Measured first (`HUMAN.md` §7, 2026-12-19): of the advisory set's 113 provisions Vera alone
misses @25, 22 are named by number in a result from the same law. This reads a run's ranked
ids, finds in each of the top `--seeds` results the articles of its own law it refers to
(`§ 17`, `section 13`, `artículo 53`, `第十七条`), resolves them to chunks of the same document
in the database, inserts them, and scores the provisions again @5..@25 under each policy:

    after    each seed's references directly after it (pushing the rest down)
    tail     all references after the seeds' block, in seed order
    none     the run as it is (must reproduce the run's own numbers)

Read-only. The reference patterns are this study's, a measurement: a built feature reads them
from each corpus file (Ravel), ✗ from here.

    python references_sim.py ../sets/advisory/advisory_levels.json \
        ../advisory/runs/levels-1224-vera.jsonl --seeds 5 --per-seed 4
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import defaultdict

CUTS = (5, 10, 15, 20, 25)

# The number a chunk's `article` column or a reference names, written one way.
_JP = r"第[一二三四五六七八九十百千〇]+条(?:の[一二三四五六七八九十]+)?"


def key(text: str | None) -> str | None:
    """`§ 292` → `292`, `Art. 9` → `9`, `22 §` → `22`, `第三十九条` → itself, `L1234-5` → `L1234-5`."""
    if not text:
        return None
    m = re.search(_JP, text)
    if m:
        return m.group(0)
    m = re.search(r"([LRD]\.?\s?)?(\d+(?:[.\-]\d+)*[A-Za-z]{0,2})\b", text)
    if not m:
        return None
    prefix = (m.group(1) or "").replace(".", "").strip()
    return (prefix + m.group(2)).upper()


# A reference and what may follow it; a following name of another instrument drops it.
_LIST = r"(?:\s*(?:,|and|or|und|oder|og|eller|et|ou|y|o|bis|to)\s*(?:§\s*)?\d+[a-zA-Z]{0,2})*"
PATTERNS = {
    "section": re.compile(
        r"\b(?:sections?|ss?\.|articles?|arts?\.|rules?|regulations?|paragraphs?|pasal)\s+"
        r"(\d+[A-Za-z]{0,2}(?:\.\d+)?" + _LIST + ")",
        re.I,
    ),
    "para": re.compile(r"§§?\s*(\d+[a-z]?(?:\.\d+)?" + _LIST + ")"),
    "fi": re.compile(r"\b(\d+[a-z]?)\s*§"),
    "fr": re.compile(r"\barticles?\s+((?:[LRD]\.?\s?)?\d+(?:-\d+)*)", re.I),
    "es": re.compile(r"\bart(?:ículos?|s?\.)\s+(\d+)", re.I),
    "jp": re.compile(_JP),
    "tw": re.compile(r"第\s*(\d+(?:-\d+)?)\s*條"),
}
# ! "of the Companies Act", "de la Ley 36/2011", "InsO" after a § of the AO: another law.
_ELSEWHERE = re.compile(
    r"^\s*(?:,\s*)?(?:(?:of|de|del|des|du|der)\s+(?!this|ce|cette|la présente|le présent|"
    r"esta|este|la presente|dieses|des vorliegenden)(?:(?:the|la|le|les|el|los|l')\s*)?[A-ZÀ-Ý]"
    r"|[A-Z][A-Za-z]{1,8}\b)"
)


def references(body: str, own_abbrev: str | None = None) -> list[str]:
    """The keys of the articles `body` names, in order, without the ones of another law."""
    out: list[str] = []
    for name, pat in PATTERNS.items():
        for m in pat.finditer(body):
            after = body[m.end() : m.end() + 40]
            follow = _ELSEWHERE.match(after)
            if follow and not (own_abbrev and after.strip().startswith(own_abbrev)):
                continue
            if name in ("jp",):
                found = [m.group(0)]
            elif name == "tw":
                found = [m.group(1)]
            else:
                found = re.findall(r"(?:[LRD]\.?\s?)?\d+(?:[.\-]\d+)*[A-Za-z]{0,2}", m.group(1))
            for f in found:
                k = key(f) if name != "tw" else f
                if k and k not in out:
                    out.append(k)
    return out


def terms(text: str) -> set[str]:
    """Words of four letters or more, and CJK character pairs: enough to compare coverage."""
    t = text.lower()
    words = set(re.findall(r"[^\W\d_]{4,}", t)) - {w for w in re.findall(r"[\u3000-\u9fff]+", t)}
    cjk = "".join(re.findall(r"[\u3040-\u9fff]", t))
    return words | {cjk[i : i + 2] for i in range(len(cjk) - 1)}


def evidence(query: str, body: str) -> float:
    """The share of the query's terms `body` holds."""
    q = terms(query)
    return len(q & terms(body)) / len(q) if q else 0.0


def recall(ranked: list[str], provisions: list[set[str]]) -> dict[int, int]:
    return {k: sum(1 for p in provisions if p & set(ranked[:k])) for k in CUTS}


def insert(ranked: list[str], refs: dict[str, list[str]], seeds: int, policy: str) -> list[str]:
    if policy == "none":
        return list(ranked)
    seen = set(ranked[:seeds])
    head: list[str] = []
    added: list[str] = []
    for sid in ranked[:seeds]:
        head.append(sid)
        for r in refs.get(sid, []):
            if r in seen:
                continue
            seen.add(r)
            (head if policy == "after" else added).append(r)
    head += added
    return head + [x for x in ranked[seeds:] if x not in seen]


def main() -> None:
    import psycopg

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("set")
    ap.add_argument("run")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--per-seed", type=int, default=4)
    ap.add_argument(
        "--gate", type=float, nargs="*", default=[0.0],
        help="admit a reference only at evidence >= this share of its seed's",
    )
    a = ap.parse_args()

    qs = {q["id"]: q for q in json.load(open(a.set, encoding="utf-8"))["queries"]}
    run = {}
    for line in open(a.run, encoding="utf-8"):
        r = json.loads(line)
        run[r["id"]] = r["cited"]
    pw = os.environ.get("EVAL_DB_PASSWORD", "")
    conn = psycopg.connect(f"host=127.0.0.1 port=25432 dbname=std user=vera password={pw}")
    c = conn.cursor()
    c.execute(
        "SELECT table_schema FROM information_schema.tables WHERE table_name = 'chunks' "
        "AND table_schema NOT IN ('public')"
    )
    schemas = [r[0] for r in c.fetchall()]

    # Where each seed lives, and its law's articles.
    seed_ids = sorted({i for ids in run.values() for i in ids[: a.seeds]})
    seed: dict[str, tuple[str, str, str, str | None]] = {}
    for s in schemas:
        c.execute(
            f'SELECT id, doc_id, body, identifier FROM "{s}".chunks WHERE id = ANY(%s)',
            (seed_ids,),
        )
        for i, doc, body, ident in c.fetchall():
            seed[i] = (s, doc, body, ident)
    by_doc: dict[tuple[str, str], dict[str, str]] = {}
    for s, doc in {(v[0], v[1]) for v in seed.values()}:
        c.execute(
            f'SELECT id, article, identifier FROM "{s}".chunks WHERE doc_id = %s ORDER BY seq',
            (doc,),
        )
        arts: dict[str, str] = {}
        for i, art, ident in c.fetchall():
            # es_boe's `article` is `Art`: the number is in the identifier's tail.
            k = key(art) if art and art.strip() != "Art" else key((ident or "").split(",")[-1])
            if k and k not in arts:
                arts[k] = i
        by_doc[(s, doc)] = arts

    refs: dict[str, list[str]] = {}
    named = resolved = 0
    for i, (s, doc, body, ident) in seed.items():
        abbrev = None
        if ident:
            m = re.search(r"\b([A-ZÄÖÜ][A-Za-zÄÖÜäöü]{1,9})$", ident.strip())
            abbrev = m.group(1) if m else None
        own = key(ident) if ident else None
        ks = [k for k in references(body, abbrev) if k != own]
        named += len(ks)
        ids = [by_doc[(s, doc)][k] for k in ks if k in by_doc[(s, doc)]]
        resolved += len(ids)
        refs[i] = [x for x in ids if x != i]
    bodies: dict[str, str] = {i: v[2] for i, v in seed.items()}
    want = sorted({x for v in refs.values() for x in v} - set(bodies))
    for s in schemas:
        c.execute(f'SELECT id, body FROM "{s}".chunks WHERE id = ANY(%s)', (want,))
        bodies.update(dict(c.fetchall()))

    # The provisions, as chunk-id sets.
    provisions: dict[str, list[set[str]]] = defaultdict(list)
    for qid, q in qs.items():
        for p in q["answer_provisions"]:
            c.execute(
                f'SELECT id FROM "{p["corpus"]}".chunks WHERE identifier = %s', (p["identifier"],)
            )
            provisions[qid].append({r[0] for r in c.fetchall()})
    total = sum(len(v) for v in provisions.values())

    print(
        f"seeds {len(seed)} · references named {named} · resolved in the same document "
        f"{resolved} · kept {sum(len(v) for v in refs.values())} (≤ {a.per_seed} a seed)"
    )
    base = {qid: insert(ids, refs, a.seeds, "none") for qid, ids in run.items()}
    for gate in a.gate:
        print(f"-- gate {gate}")
        for policy in ("none", "after", "tail"):
            hits = dict.fromkeys(CUTS, 0)
            whole = gained = lost = 0
            for qid, ids in run.items():
                if qid not in provisions:
                    continue
                query = qs[qid].get("query") or qs[qid].get("question", "")
                kept = {}
                for sid in ids[: a.seeds]:
                    se = evidence(query, bodies.get(sid, ""))
                    kept[sid] = [
                        r for r in refs.get(sid, [])
                        if se > 0 and evidence(query, bodies.get(r, "")) >= gate * se
                    ][: a.per_seed]
                ranked = insert(ids, kept, a.seeds, policy)
                h = recall(ranked, provisions[qid])
                for k in CUTS:
                    hits[k] += h[k]
                whole += h[25] == len(provisions[qid])
                for p in provisions[qid]:
                    was, now = bool(p & set(base[qid][:25])), bool(p & set(ranked[:25]))
                    gained += now and not was
                    lost += was and not now
            cells = "/".join(f"{100 * hits[k] / total:.1f}" for k in CUTS)
            print(
                f"{policy:5}  @5-@25 {cells}  · whole answers {whole}/{len(provisions)}"
                f"  · @25 gained {gained} lost {lost}"
            )


if __name__ == "__main__":
    main()
