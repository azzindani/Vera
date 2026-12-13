"""Score the retrieval arms against the labeled query set · docs/eval/EVAL.md §4.

Reports Recall@k and MRR per arm and for RRF fusion, so a dial change that
helps one arm and hurts the whole is visible rather than averaged away.

! Different question shapes need different scoring, and averaging them into a
single number hides the thing you need to see:

  exact_ref       any chunk of the named regulation counts · mechanical label
  multi_tier      any of several genuinely-correct clauses counts
  underspecified  likewise · the question really does have many right answers
  hard_negative   the right clause must OUTRANK its near-identical siblings
  out_of_domain   there is no right answer · the engine should return nothing.
                  That is an engine-level decision (CLAUDE.md invariant 13),
                  not an arm-level one, so it is measured separately, against
                  the routing score rather than against retrieved rows.

Usage:
    python dev_tools/eval/harness/run.py
    python dev_tools/eval/harness/run.py --dense-column dense_ctx    # compare a candidate column
    python dev_tools/eval/harness/run.py --k 10
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TOOLS / "pre_embed"))
from sparse import Bm25Vectorizer, tokenize  # noqa: E402

PG = os.environ.get(
    "DATABASE_URL", "host=localhost port=5432 dbname=vera user=vera password=vera"
)
TEI = os.environ.get("EMBED_ENDPOINT", "http://localhost:8080")
# ! Must be the vocabulary THIS corpus was built with. Sparse vectors are
# indexed by vocabulary position, so scoring a corpus with another run's vocab
# silently compares unrelated dimensions rather than failing.
# ! No default. A default naming one run is how a corpus gets scored against
# the wrong vocabulary by someone who never set the variable.
if not os.environ.get("BM25_VOCAB"):
    sys.exit("set BM25_VOCAB to the vocabulary this corpus was built with")
VOCAB = Path(os.environ["BM25_VOCAB"])

PER_ARM = 50
RRF_K = 60

# The domain gate's floors, mirroring crates/mcp/src/pipeline.rs. Kept here so
# a threshold change is re-scored against the labelled set before it ships,
# rather than after someone notices real questions coming back empty.
DOMAIN_FLOOR = 0.45          # nearest-centroid similarity
DOMAIN_LEXICAL_FLOOR = 0.40  # IDF mass of the query the evidence accounts for
GATE_SAMPLE = 5

# The domain gate's two floors, mirroring crates/mcp/src/pipeline.rs. Kept here
# so a threshold change can be re-scored against the labelled set before it
# ships, rather than after someone notices real questions coming back empty.
DOMAIN_FLOOR = 0.45          # nearest-centroid similarity
DOMAIN_LEXICAL_FLOOR = 0.40  # IDF mass of the query the evidence accounts for
GATE_SAMPLE = 5
ARMS = ["dense", "sparse", "tsv", "ident", "RRF(all)", "RRF(s+t)", "RRF(s+d)"]

# Mirrors crates/mcp/src/identifier.rs. An exact_ref query is served by the
# global identifier path (invariant 4), NOT by the vector arms — scoring it
# against dense/sparse/tsv alone reports 0% for a path that works.
IDENT_RE = [
    re.compile(r"\b(\d{1,4})\s*/\s*(\d{4})\b"),
    re.compile(r"(?i)\bnomor\s+(\d{1,4})\s+tahun\s+(\d{4})\b"),
    re.compile(r"(?i)\bno\.?\s*(\d{1,4})\s+tahun\s+(\d{4})\b"),
    re.compile(r"(?i)\b(\d{1,4})\s+tahun\s+(\d{4})\b"),
]


def parse_identifier(q):
    for rx in IDENT_RE:
        m = rx.search(q)
        if m:
            return m.group(1), int(m.group(2))
    return None

# OR, not plainto_tsquery. plainto ANDs every term, so a natural question needs
# one chunk holding all its lexemes and matches nothing. See store/search.rs.
ORQ = "array_to_string(tsvector_to_array(to_tsvector('indonesian', %s)), ' | ')::tsquery"


def embed(text):
    body = json.dumps({"inputs": text, "truncate": False}).encode()
    req = urllib.request.Request(
        f"{TEI}/embed", data=body, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)[0]


def evidence(vz, cur, query, sparse_ids):
    """Share of the query's IDF mass the retrieved evidence accounts for.

    Mirrors QueryVectorizer::evidence. Unknown terms are charged the maximum:
    a word this corpus has never seen is the strongest signal it cannot answer.
    """
    terms = set(tokenize(query))
    if not terms:
        return 0.0
    mx = max(vz.idf.values())
    want = {t: vz.idf.get(t, mx) for t in terms}
    total = sum(want.values())
    if total <= 0:
        return 0.0
    ids = sparse_ids[:GATE_SAMPLE]
    if not ids:
        return 0.0
    cur.execute("SELECT body FROM chunks WHERE id = ANY(%s)", (ids,))
    pooled = set()
    for (body,) in cur.fetchall():
        pooled |= set(tokenize(body))
    return sum(w for t, w in want.items() if t in pooled) / total


def evidence(vz, cur, query, sparse_ids):
    """Share of the query's IDF mass the retrieved evidence accounts for.

    Mirrors QueryVectorizer::evidence. Unknown terms are charged the maximum:
    a word this corpus has never seen is the strongest possible evidence that
    it cannot answer the question.
    """
    terms = set(tokenize(query))
    if not terms:
        return 0.0
    mx = max(vz.idf.values())
    want = {t: vz.idf.get(t, mx) for t in terms}
    total = sum(want.values())
    ids = sparse_ids[:GATE_SAMPLE]
    if total <= 0 or not ids:
        return 0.0
    cur.execute("SELECT body FROM chunks WHERE id = ANY(%s)", (ids,))
    pooled = set()
    for (body,) in cur.fetchall():
        pooled |= set(tokenize(body))
    return sum(w for t, w in want.items() if t in pooled) / total


def rank_of(ranked, targets):
    for i, cid in enumerate(ranked, 1):
        if cid in targets:
            return i
    return None


def fuse(*lists):
    f: dict[str, float] = defaultdict(float)
    for ids in lists:
        for i, cid in enumerate(ids, 1):
            f[cid] += 1.0 / (RRF_K + i)
    return [c for c, _ in sorted(f.items(), key=lambda kv: (-kv[1], kv[0]))]


def resolve_targets(cur, q):
    """The set of chunk ids that count as correct for this query.

    ! Labels name ARTICLES, not chunk ids. A chunk id is an artefact of how the
    corpus was split — re-chunking changes every one of them — while an article
    is a property of the law. Any chunk of a labelled article counts, which is
    also the honest reading: if an article is split across three chunks, all
    three are the answer.
    """
    ids = set(q.get("answer_chunks", []))
    # ! A citation (`SOR/2018-108, s. 5`, `Code de commerce, art. L233-3`), for a corpus whose
    # profile states one per chunk: every chunk of that section or article counts, as an
    # article does below. Indonesian labels predate it and name the article's fields.
    for ident in q.get("answer_identifiers", []):
        cur.execute("SELECT id FROM chunks WHERE identifier = %s", (ident,))
        ids |= {r[0] for r in cur.fetchall()}
    for ref in q.get("answer_articles", []):
        # ! `about` disambiguates regional regulations that share type, number and
        # year (PERDA KABUPATEN 1/2010 is 17 documents). It is matched as a PREFIX
        # either way, ✗ exactly: the label's `about` was copied from one corpus's
        # title extraction, and another build of the same law cuts the title at a
        # different place ("E N E R G I" against "E N E R G I DENGAN RAHMAT ...").
        about = ref["about"].strip()
        cur.execute(
            "SELECT id, chapter ILIKE 'PENJELASAN%%' FROM chunks WHERE regulation_type=%s"
            " AND regulation_number=%s AND year=%s AND article=%s AND about <> ''"
            " AND (starts_with(upper(about), upper(%s)) OR starts_with(upper(%s), upper(about)))",
            (ref["regulation_type"], ref["regulation_number"], ref["year"],
             ref["article"], about, about),
        )
        rows = cur.fetchall()
        # ! The article, ✗ its explanation. Ravel puts the PENJELASAN of `Pasal 6` under
        # `article = 'Pasal 6'` with chapter `PENJELASAN - ...`, so matching on the article
        # alone counted the explanation as the answer for 162 of 496 cases (2026-11-15).
        # Only a label whose article exists solely as explanation keeps those chunks.
        operative = {i for i, expl in rows if not expl}
        ids |= operative or {i for i, _ in rows}
    # ! Reviewed alternative answers (`draft/alternatives.py`) count only when asked for.
    # They come from the engine's own misses, so they can only raise the score: the number
    # against the original labels is always the one reported first.
    if os.environ.get("EVAL_ALTERNATIVES") == "1":
        for alt in q.get("alternatives", []):
            if "chunk" in alt:
                ids.add(alt["chunk"])
                continue
            cur.execute(
                "SELECT id FROM chunks WHERE regulation_type=%s AND regulation_number=%s"
                " AND year=%s AND article=%s AND about=%s AND chapter NOT ILIKE 'PENJELASAN%%'",
                (alt["regulation_type"], alt["regulation_number"], alt["year"],
                 alt["article"], alt["about"]),
            )
            ids |= {r[0] for r in cur.fetchall()}
    reg = q.get("answer_regulation")
    if reg:
        cur.execute(
            "SELECT id FROM chunks WHERE regulation_type=%s"
            " AND regulation_number=%s AND year=%s",
            (reg["regulation_type"], reg["regulation_number"], reg["year"]),
        )
        ids |= {r[0] for r in cur.fetchall()}
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dense-column", default="dense")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--by-type", action="store_true", help="break results down by type")
    args = ap.parse_args()
    import psycopg

    spec = json.loads((Path(__file__).resolve().parents[1] / "sets/articles/queries.json").read_text(encoding="utf-8"))
    allq = spec["queries"]
    vz = Bm25Vectorizer.load(VOCAB)
    pg = psycopg.connect(PG)
    cur = pg.cursor()

    # Cluster centroids, for the domain gate that invariant 13 needs.
    cur.execute("SELECT centroid::text FROM clusters")
    cents = []
    for (c,) in cur.fetchall():
        v = [float(x) for x in c.strip("[]").split(",")]
        n = math.sqrt(sum(a * a for a in v)) or 1.0
        cents.append([a / n for a in v])

    scored, ood, hard = [], [], []

    for q in allq:
        qv_raw = embed(q["query"])
        n = math.sqrt(sum(a * a for a in qv_raw)) or 1.0
        qn = [a / n for a in qv_raw]
        domain_score = max(sum(a * b for a, b in zip(qn, c)) for c in cents)

        cur.execute(
            "SELECT id FROM chunks WHERE indexable AND sparse IS NOT NULL"
            " ORDER BY sparse <#> %s::text::sparsevec LIMIT %s",
            (vz.to_sparsevec(vz.query(q["query"])), PER_ARM),
        )
        sparse = [r[0] for r in cur.fetchall()]
        lex = evidence(vz, cur, q["query"], sparse)
        exempt = q["type"] == "exact_ref"   # invariant 4
        refused = not exempt and (
            lex < DOMAIN_LEXICAL_FLOOR or domain_score < DOMAIN_FLOOR
        )

        if q["type"] == "out_of_domain":
            ood.append((q["id"], domain_score, lex, refused, q["query"]))
            continue

        targets = resolve_targets(cur, q)
        if not targets:
            print(f"! {q['id']} has no resolvable target — skipped", file=sys.stderr)
            continue

        qv = "[" + ",".join(f"{x:.6g}" for x in qv_raw) + "]"
        cur.execute(
            f"SELECT id FROM chunks WHERE indexable AND {args.dense_column} IS NOT NULL"
            f" ORDER BY {args.dense_column} <=> %s::text::halfvec LIMIT %s",
            (qv, PER_ARM),
        )
        dense = [r[0] for r in cur.fetchall()]

        cur.execute(
            f"SELECT id FROM chunks WHERE indexable AND tsv @@ {ORQ}"
            f" ORDER BY ts_rank(tsv, {ORQ}) DESC LIMIT %s",
            (q["query"], q["query"], PER_ARM),
        )
        tsv = [r[0] for r in cur.fetchall()]

        ident = []
        got = parse_identifier(q["query"])
        if got:
            cur.execute(
                "SELECT id FROM chunks WHERE regulation_number=%s AND year=%s"
                " ORDER BY chunk_no LIMIT %s", (got[0], got[1], PER_ARM))
            ident = [r[0] for r in cur.fetchall()]

        ranked = {
            "dense": dense, "sparse": sparse, "tsv": tsv, "ident": ident,
            "RRF(all)": fuse(dense, sparse, tsv),
            "RRF(s+t)": fuse(sparse, tsv),
            "RRF(s+d)": fuse(sparse, dense),
        }
        ranks = {a: rank_of(ids, targets) for a, ids in ranked.items()}
        scored.append((q, ranks, domain_score, lex, refused))

        if q["type"] == "hard_negative":
            bad = set(q["must_not_rank_first"])
            row = {}
            for a, ids in ranked.items():
                good_r, bad_r = rank_of(ids, targets), rank_of(ids, bad)
                row[a] = (good_r, bad_r)
            hard.append((q["id"], row))

    # -- headline ----------------------------------------------------------
    n = len(scored)
    print(f"scored {n} retrievable queries · {len(ood)} out-of-domain measured separately")
    print(f"dense column: {args.dense_column}\n")
    print(f"{'arm':<9} {'Recall@' + str(args.k):>9} {'MRR':>7}")
    print("-" * 27)
    for a in ARMS:
        hits = sum(1 for _, r, *_ in scored if r[a] and r[a] <= args.k)
        mrr = sum(1.0 / r[a] for _, r, *_ in scored if r[a])
        print(f"{a:<9} {hits / n:>8.1%} {mrr / n:>7.3f}")

    # -- by question shape -------------------------------------------------
    if args.by_type:
        by = defaultdict(list)
        for q, r, *_ in scored:
            by[q["type"]].append(r)
        print(f"\n{'type':<15} {'n':>3}  " + "  ".join(f"{a:>9}" for a in ARMS))
        print("-" * (20 + 11 * len(ARMS)))
        for t, rs in sorted(by.items()):
            cells = []
            for a in ARMS:
                h = sum(1 for r in rs if r[a] and r[a] <= args.k)
                cells.append(f"{h / len(rs):>8.0%} ")
            print(f"{t:<15} {len(rs):>3}  " + " ".join(cells))

    # -- hard negatives ----------------------------------------------------
    if hard:
        print(f"\nhard negatives (rank of right answer / rank of a look-alike):")
        for qid, row in hard:
            cells = " ".join(
                f"{a}={'-' if g is None else g}/{'-' if b is None else b}"
                for a, (g, b) in row.items() if a in ("sparse", "dense", "tsv")
            )
            # ! Per arm. Requiring every arm to win would let the dead dense
            # arm mark the whole case FAIL and hide that sparse got it right.
            ok = [a for a, (g, b) in row.items()
                  if g is not None and (b is None or g < b)]
            print(f"  {qid} {('OK:' + ','.join(ok)) if ok else 'FAIL (no arm)':<28} {cells}")

    # -- the domain gate ---------------------------------------------------
    # ! Two signals, because neither works alone. Centroid similarity tracks
    # LANGUAGE, not subject: it cannot reject an everyday Indonesian question
    # such as "cara memperbaiki keran air yang bocor di dapur" (0.717, above
    # the in-domain mean). Lexical evidence cannot reject English, whose
    # function words do occur in this corpus ("what is the capital of France"
    # scores 0.789). Each covers the other's blind spot.
    print("")
    print("domain gate · refuse when lexical < "
          f"{DOMAIN_LEXICAL_FLOOR} or centroid < {DOMAIN_FLOOR}"
          "  (identifier queries exempt · invariant 4)")
    gated = [t for t in scored if t[0]["type"] != "exact_ref"]
    false_rejects = [t[0]["id"] for t in gated if t[4]]
    caught = [o for o in ood if o[3]]
    ok = len(caught) == len(ood) and not false_rejects
    print(f"  real questions refused : {len(false_rejects)}/{len(gated)}  {false_rejects}")
    print(f"  out-of-domain refused  : {len(caught)}/{len(ood)}")
    print(f"  verdict                : {'PASS' if ok else 'FAIL'}")
    if gated:
        print(f"  margin · lexical  in-domain min {min(t[3] for t in gated):.3f}"
              f"  floor {DOMAIN_LEXICAL_FLOOR}")
        print(f"  margin · centroid in-domain min {min(t[2] for t in gated):.3f}"
              f"  floor {DOMAIN_FLOOR}")
    for qid, cs, lex, ref, text in sorted(ood, key=lambda x: -x[2]):
        print(f"    {'refused' if ref else 'LEAKED!':<8} lex={lex:.3f} cs={cs:.3f}"
              f"  {qid}  {text[:44]}")


    # -- per query ---------------------------------------------------------
    print(f"\nper-query rank (- = not in top {PER_ARM}):")
    print(f"{'id':<6} {'type':<15} {'dense':>6} {'sparse':>7} {'tsv':>5} {'all':>5} {'s+d':>5}")
    for q, r, *_ in scored:
        f = lambda v: str(v) if v else "-"  # noqa: E731
        print(f"{q['id']:<6} {q['type']:<15} {f(r['dense']):>6} {f(r['sparse']):>7} "
              f"{f(r['tsv']):>5} {f(r['RRF(all)']):>5} {f(r['RRF(s+d)']):>5}")
    pg.close()


if __name__ == "__main__":
    main()
