"""A question set written question first, its labels read back from the corpus.

    PGPASSWORD=... python -X utf8 dev_tools/eval/draft/by_label.py questions.txt --corpus us_constitution \\
        --prefix uc --dsn "host=... dbname=std user=vera" --out sets/articles/queries_us_constitution.json
    ... --human --out sets/human/human_se_sfs.json

One question a line, its answers after a bar, a human question's level after another:

    May someone born abroad to non-citizens become President?|U.S. Const. art. II, § 1
    I rent a flat in Umeå and ...|SFS 1970:994 12 kap. 4 §;SFS 1970:994 12 kap. 5 §|1
    How do I prune an apple tree?|-

`check_citation.py` checks questions drafted from sampled clauses. Here the question came first (`HUMAN.md` §2),
so the label is what needs checking: it must exist in the corpus, and the question must not repeat the text it is
labelled with (6 words in a row, a CJK character counting as half a word). A `-` answer is off-topic. Nothing is
written while a line fails.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import date
from pathlib import Path

# ! `check` imports the harness, which wants a vocabulary at import; no query is scored here.
os.environ.setdefault("BM25_VOCAB", "unused-here")
from check import held, longest_run

COPIED = 6


def parse(text: str) -> list[dict]:
    """`{query, answers, level}` a line; a blank line or one that starts with # is none."""
    out = []
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        query, _, rest = line.partition("|")
        answers, _, level = rest.partition("|")
        if not query.strip() or not answers.strip():
            raise SystemExit(f"line {n}: a question, a bar, its answers")
        out.append({"query": query.strip(), "level": int(level) if level.strip() else 1,
                    "answers": [] if answers.strip() == "-" else [a.strip() for a in answers.split(";")]})
    return out


def faults(case: dict, texts: dict[str, list[str]]) -> list[str]:
    """What is wrong with one question, given each label's passages."""
    out = [f"no such citation: {a}" for a in case["answers"] if not texts.get(a)]
    for a in case["answers"]:
        run = max((longest_run(case["query"], body, "") for body in texts.get(a, [])), default=0)
        if run >= COPIED:
            out.append(f"copies {run} words of {a}")
    return out


def build(cases: list[dict], prefix: str, corpus: str, human: bool, documents: dict[str, str]) -> list[dict]:
    today, out, n_in, n_off = date.today().isoformat(), [], 0, 0
    note = "labels read back from the corpus; NOT reviewed by a domain expert"
    for c in cases:
        if not c["answers"]:
            n_off += 1
            qid = f"{prefix}o{n_off:02d}"
            out.append({"id": qid, "type": "out_of_domain", "subtype": "general", "difficulty": "easy", "query": c["query"],
                        "answer_chunks": [], "source": f"not answerable from {corpus}", "provenance": f"written {today}",
                        "holdout": held(qid, 30)})
            continue
        n_in += 1
        qid = f"{prefix}{n_in:02d}" if human else f"{prefix}{n_in:03d}"
        row = {"id": qid, "type": "human" if human else "conceptual", "query": c["query"], "answer_identifiers": c["answers"],
               "holdout": False if human else held(qid, 30), "provenance": f"written {today} question first; {note}"}
        if human:
            row |= {"level": c["level"], "label_provisions": len(c["answers"]),
                    "overlap": len({documents[a] for a in c["answers"]}) > 1}
        else:
            row |= {"answer_documents": sorted({documents[a] for a in c["answers"]})}
        out.append(row)
    return out


def main() -> None:
    import psycopg
    from psycopg import sql

    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("questions", type=Path)
    ap.add_argument("--dsn", required=True)
    ap.add_argument("--corpus", required=True, help="the schema that holds it")
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--human", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    cases = parse(a.questions.read_text("utf-8"))
    wanted = sorted({x for c in cases for x in c["answers"]})
    texts: dict[str, list[str]] = {}
    documents: dict[str, str] = {}
    with psycopg.connect(a.dsn) as conn:
        q = sql.SQL("SELECT identifier, body, coalesce(regulation_number, doc_id) FROM {}.chunks WHERE identifier = ANY(%s)")
        for ident, body, document in conn.execute(q.format(sql.Identifier(a.corpus)), (wanted,)):
            texts.setdefault(ident, []).append(body)
            documents[ident] = document
    bad = [(c["query"], f) for c in cases for f in faults(c, texts)]
    for query, fault in bad:
        print(f"✗ {fault} · {query}")
    if bad:
        raise SystemExit(f"{len(bad)} faults, nothing written")
    rows = build(cases, a.prefix, a.corpus, a.human, documents)
    readme = [(f"{'Human questions' if a.human else 'A citation-labelled set'} on {a.corpus}, written question first and "
              "checked by draft/by_label.py: every label is read back from the database; NOT reviewed by a domain expert.")]
    a.out.write_text(json.dumps({"_README": readme, "queries": rows}, ensure_ascii=False, indent=1) + "\n", "utf-8")
    print(f"{a.out}: {sum(bool(c['answers']) for c in cases)} questions, {sum(not c['answers'] for c in cases)} off-topic")


if __name__ == "__main__":
    main()
