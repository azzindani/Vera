"""Offline: would a named-article lookup in every language find the article a question names?

    EVAL_DB_PASSWORD=... python -X utf8 dev_tools/eval/studies/named_article_sim.py LABEL \
        [--k 5] [--out sim.json]

LABEL names an `eval_corpus.py std_all` run (`.test/eval/std_all_<LABEL>.*.cases.json`), whose
per-question `rank` is what the engine returned. For every question of the thirteen sets
(Indonesia excepted: it has the exact arm already) the article designations it names are
pulled out with `config/citations.json`, by the languages its own domain declares
(`config/domains.std.json`). Each designation is looked up in that domain: the chunks whose
stored `article`, normalised the same way, equals it, nearest the question first (an exact
scan of `chunks.dense`, ✗ an index), at most `--k`.

Then, as `promote_named` would place them, the looked-up chunks first:

* `found`   a labelled chunk is among them; its new rank is its place there
* `pushed`  it is not; a labelled chunk the engine returned moves down by their number
* `none`    the question names no article, no chunk carries the designation, or (`--cap`)
            more chunks carry it than the engine would rank

Reports per set Recall@5 and @25 before and after, and how many questions each outcome
holds. ! A floor on harm, ✗ exact: `pushed` assumes every looked-up chunk lands above the
labelled one.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import urllib.request
from pathlib import Path

import psycopg

ROOT = Path(__file__).resolve().parents[3]
EMBED = os.environ.get("EMBED_HTTP", "http://127.0.0.1:8080").rstrip("/") + "/embed"


def embed(text: str) -> list[float]:
    body = json.dumps({"inputs": text, "truncate": False}).encode()
    req = urllib.request.Request(EMBED, body, {"content-type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=120).read())[0]


def vec(v: list[float]) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in v) + "]"


def norm(designation: str, strip: re.Pattern[str]) -> str:
    """The key a question's designation and a stored `article` are compared on."""
    key = strip.sub("", designation.strip()).lower()
    key = re.sub(r"\s+", "", key)
    # `L. 251-4` and `L251-4` are one article.
    return re.sub(r"^([a-z])\.", r"\1", key)


def designations(query: str, patterns: list[re.Pattern[str]], strip: re.Pattern[str]) -> list[str]:
    out: list[str] = []
    for p in patterns:
        for m in p.finditer(query):
            k = norm(m.group(1), strip)
            if k and k not in out:
                out.append(k)
    return out


def questions() -> dict[str, dict]:
    qs: dict[str, dict] = {}
    for f in glob.glob(str(ROOT / "dev_tools/eval/sets/*/*.json")):
        try:
            d = json.loads(Path(f).read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        for q in d["queries"] if isinstance(d, dict) and "queries" in d else d if isinstance(d, list) else []:
            if isinstance(q, dict) and "id" in q and "query" in q:
                qs.setdefault(q["id"], q)
    return qs


def title_words(query: str) -> tuple[list[str], list[str]]:
    """What a law's title may share with the question: (whole words, CJK names).

    Whole words: 5+ letters, an abbreviation (two capitals: `ZKG`, `InsO`), or a number
    with a `/` or `-` (`7/2020`, `2008/48/EC`), never a bare number (that is the article). CJK: every 2+ character
    suffix of the run just before 第, the law's name (`依行政訴訟法` gives `行政訴訟法`).
    """
    words: list[str] = []
    for raw in re.split(r"[\s,;:()«»\"'¿?¡!\[\]]+", query):
        raw = raw.strip(".-")
        w = raw.lower()
        if not w or w.isdigit() or any("\u3040" <= ch <= "\u9fff" for ch in w):
            continue
        # ! A function word ("der", "nach", "del") is in half the titles and outvotes the
        # abbreviation that names the law ("§ 272 InsO" lost to the VAG on "die", "der").
        abbreviation = len(raw) >= 2 and sum(ch.isupper() for ch in raw) >= 2
        if len(w) >= 5 or abbreviation or re.search(r"\d[/-]\d", w):
            if w not in words:
                words.append(w)
    cjk: list[str] = []
    for run in re.findall(r"([\u3040-\u9fff]{2,})第", query):
        for k in range(len(run) - 1):
            if run[k:] not in cjk:
                cjk.append(run[k:])
    return words, cjk


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("label")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--cap", type=int, default=0,
                   help="skip a lookup whose designations match more chunks than this (0: never)")
    p.add_argument("--pool", type=int, default=0,
                   help="rank by vector only the POOL matches whose title shares most words with"
                        " the question (0: rank every match by vector)")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    cit = json.loads((ROOT / "config/citations.json").read_text(encoding="utf-8"))
    strip = re.compile(cit["strip"], re.I)
    langs = {l: [re.compile(x, re.I) for x in xs] for l, xs in cit["languages"].items()}
    domains = {d["name"]: d for d in
               json.loads((ROOT / "config/domains.std.json").read_text(encoding="utf-8"))["domains"]}
    pw = os.environ["EVAL_DB_PASSWORD"]
    cur = psycopg.connect(f"host=localhost port=25432 dbname=std user=vera password={pw}",
                          autocommit=True).cursor()
    cur.execute("SET paradedb.planner_warnings = 'off'")
    qs = questions()
    # The same normalisation in SQL: `strip`, lowercased, spaces out, `l.` → `l`.
    sql_key = ("regexp_replace(regexp_replace(lower(regexp_replace(article, %s, '', 'gi')),"
               " '\\s+', '', 'g'), '^([a-z])\\.', '\\1')")
    report, rows = {}, []
    for f in sorted(glob.glob(str(ROOT / f".test/eval/std_all_{a.label}.*.cases.json"))):
        s = Path(f).name.split(".")[1].removeprefix("std_")
        if s == "id_reg_markdown" or s not in domains:
            continue
        pats = [x for l in domains[s].get("languages", []) for x in langs.get(l, [])]
        prefix = None
        stats = {"n": 0, "b5": 0, "b25": 0, "a5": 0, "a25": 0, "found": 0, "pushed": 0, "none": 0}
        for c in json.loads(Path(f).read_text(encoding="utf-8")):
            if "rank" not in c:
                continue
            q = qs.get(c["id"])
            old = c.get("rank")
            stats["n"] += 1
            stats["b5"] += bool(old and old <= 5)
            stats["b25"] += bool(old and old <= 25)
            keys = designations(q["query"], pats, strip) if q else []
            hits: list[tuple[str, str]] = []
            if keys:
                if prefix is None:
                    cur.execute(f"SELECT dense_query_instruction FROM {s}.corpus_meta")
                    prefix = f"Instruct: {cur.fetchone()[0]}\nQuery: "
                common = False
                if a.cap:
                    cur.execute(f"SELECT count(*) FROM (SELECT 1 FROM {s}.chunks WHERE article IS NOT NULL"
                                f" AND {sql_key} = ANY(%s) LIMIT %s) t", (cit["strip"], keys, a.cap + 1))
                    common = cur.fetchone()[0] > a.cap
                v = vec(embed(prefix + q["query"])) if not common else None
            if keys and not common and a.pool:
                words, cjk = title_words(q["query"])
                cur.execute(
                    f"WITH m AS (SELECT id, ' ' || lower(regexp_replace(coalesce(about, '') || ' ' || coalesce(identifier, ''),"
                    " '[][(),;:\"«»]|\\.(\\s|$)', ' ', 'g')) || ' ' t"
                    f"  FROM {s}.chunks WHERE article IS NOT NULL AND {sql_key} = ANY(%s)"
                    "   AND dense IS NOT NULL LIMIT %s),"
                    " s AS (SELECT id, (SELECT count(*) FROM unnest(%s::text[]) w WHERE t LIKE '%% ' || w || ' %%')"
                    "  + (SELECT count(*) FROM unnest(%s::text[]) w WHERE t LIKE '%%' || w || '%%') sc"
                    "  FROM m),"
                    " p AS (SELECT id FROM s WHERE sc = (SELECT max(sc) FROM s)"
                    "   AND (sc > 0 OR (SELECT count(*) FROM s) <= %s) LIMIT %s)"
                    f" SELECT c.id, c.identifier FROM p JOIN {s}.chunks c USING (id)"
                    " ORDER BY c.dense <=> %s::halfvec LIMIT %s",
                    (cit["strip"], keys, a.cap or 20000, words, cjk, a.pool, a.pool, v, a.k))
                hits = cur.fetchall()
            elif keys and not common:
                cur.execute(
                    f"SELECT id, identifier FROM {s}.chunks WHERE article IS NOT NULL"
                    f" AND {sql_key} = ANY(%s) AND dense IS NOT NULL"
                    " ORDER BY dense <=> %s::halfvec LIMIT %s",
                    (cit["strip"], keys, v, a.k))
                hits = cur.fetchall()
            labels = set(q.get("answer_identifiers") or q.get("answer_articles") or []) if q else set()
            pos = next((i + 1 for i, (_, ident) in enumerate(hits) if ident in labels), None)
            if pos:
                new, outcome = pos, "found"
            elif hits:
                new, outcome = (old + len(hits) if old else None), "pushed"
            else:
                new, outcome = old, "none"
            stats[outcome] += 1
            stats["a5"] += bool(new and new <= 5)
            stats["a25"] += bool(new and new <= 25)
            if keys:
                rows.append({"set": s, "id": c["id"], "keys": keys, "old": old, "new": new,
                             "outcome": outcome, "hits": [h[1] for h in hits]})
        report[s] = stats
        pct = lambda x: f"{100 * x / max(stats['n'], 1):.1f}"  # noqa: E731
        print(f"{s:16} n={stats['n']:3}  @5 {pct(stats['b5'])} -> {pct(stats['a5'])}"
              f"  @25 {pct(stats['b25'])} -> {pct(stats['a25'])}"
              f"  found {stats['found']} pushed {stats['pushed']}", flush=True)
    tot = {k: sum(r[k] for r in report.values()) for k in ("n", "b5", "b25", "a5", "a25", "found", "pushed")}
    print(f"{'all':16} n={tot['n']}  @5 {tot['b5']} -> {tot['a5']}  @25 {tot['b25']} -> {tot['a25']}"
          f"  found {tot['found']} pushed {tot['pushed']}")
    if a.out:
        a.out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
