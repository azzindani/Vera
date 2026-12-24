"""Are the articles an agent quotes the articles' words? The third round of `HUMAN.md` §11.

    EVAL_DB_PASSWORD=... python dev_tools/eval/advisory/quotes.py rounds_human20.json SESSION.jsonl [...]

A person who asks for the wording wants the law's own words. For each case's `quote` round this reads the
agent's reply from the session transcript, takes every passage it presents as a quotation (a block quote, or
text in quotation marks), and looks for it in the text of the provisions the round is labelled with and in
what Vera returned during the session.

- **verbatim**: passages found there word for word, of all presented. A paraphrase in quotation marks is
  not found, and is printed.
- **quoted / whole**: labelled provisions with a verbatim passage, and those quoted from end to end.

! Compared without spaces, quotation marks and markdown, which change no word; a passage cut with an ellipsis
is its parts. Case, numbers and every letter must match.
"""

from __future__ import annotations

import json
import os
import re
import sys
import unicodedata
from pathlib import Path

# Shorter runs are a term or a heading, ✗ a quotation; a script without spaces says as much in half.
MIN_CHARS, MIN_CJK = 25, 10
WHOLE = 0.95
MARKS = "\"'“”„‟‘’‚«»‹›「」『』《》"
PAIRS = re.compile(r"“([^“”]+)”|„([^„“”]+)[“”]|«([^«»]+)»|「([^「」]+)」|『([^『』]+)』|\"([^\"\n]+)\"")
CUT = re.compile(r"[\[(（]\s*(?:…+|\.{3,})\s*[\])）]|…+|\.{3,}")
CJK = re.compile(r"[\u3040-\u9fff]")


def norm(s: str) -> str:
    """`s` as its letters, digits and punctuation alone."""
    s = unicodedata.normalize("NFKC", CUT.sub("", s)).replace("\u00ad", "")
    s = re.sub(r"[‐‑‒–—−]", "-", s)
    s = re.sub(r"\]\([^)\s]*\)", "]", s)  # a markdown link's target
    s = s.replace("^#", "")  # the footnote mark Hong Kong's text carries inside a sentence
    return re.sub(rf"[\s*_`\\>\[\]{re.escape(MARKS)}]", "", s)


def unlabelled(p: str) -> str:
    """`p` without the place the agent writes before it: a section number in bold (`**85.04** (1) A
    person …`, `**31(2)** In the case …`), the paragraphs above its own (`(e)(3)(ii) A resident …`, stored
    as `(ii) A resident …`), or the dash of a list it set the paragraphs in (`- (b) give a guarantee …`)."""
    p = re.sub(r"^\s*-\s+(?=\S)", "", p)
    p = re.sub(r"^\s*\*\*(?:§\s*)?\d+[\w.-]*(?:\(\w{1,5}\))*\*\*(?=\s)", "", p)
    return re.sub(r"^\s*(?:\(\w{1,5}\))+(?=\(\w{1,5}\)\s)", "", p)


def passages(answer: str) -> list[str]:
    """What `answer` presents as quotation, a cut passage as its parts, short ones left out."""
    lines = answer.splitlines()
    found = [x.lstrip()[1:] for x in lines if x.lstrip().startswith(">")]
    rest = "\n".join(x for x in lines if not x.lstrip().startswith(">"))
    found += [next(g for g in m.groups() if g) for m in PAIRS.finditer(rest)]
    parts = [p for f in found for p in CUT.split(f)]
    return [p.strip() for p in parts if long(p)]


def long(p: str) -> bool:
    return len(norm(p)) >= (MIN_CJK if CJK.search(p) else MIN_CHARS)


def short_lines(answer: str) -> list[str]:
    """The block-quote lines too short to judge ("(a) the fees paid;"): they count towards how much
    of a provision is quoted, ✗ as passages that must be found."""
    lines = [x.lstrip()[1:] for x in answer.splitlines() if x.lstrip().startswith(">")]
    return [n for p in lines if not long(p) and (n := norm(p))]


def every(n: str, body: str) -> list[tuple[int, int]]:
    """Everywhere `n` stands in `body`: a law repeats its phrases, and a whole quotation holds each."""
    return [(m.start(), m.end()) for m in re.finditer(re.escape(n), body)]


def judge(answer: str, labels: dict[str, str], seen: list[str]) -> dict:
    """`answer` against its labels' texts and the other texts the agent was given (`seen`)."""
    bodies = {k: norm(v) for k, v in labels.items()}
    others = [norm(s) for s in seen]
    spans, wrong = {k: [] for k in bodies}, []
    said = passages(answer)
    for p in said:
        n, hit = norm(p), False
        if not any(n in b for b in [*bodies.values(), *others]):
            n = norm(unlabelled(p))
        for k, body in bodies.items():
            if n in body:
                spans[k] += every(n, body)
                hit = True
        if not hit and not any(n in o for o in others):
            wrong.append(p)
    for k, body in bodies.items():
        if spans[k]:  # only beside a passage that is this provision's
            spans[k] += [x for n in short_lines(answer) for x in every(n, body)]
    covered = {}
    for k, body in bodies.items():
        held = set()
        for a, b in spans[k]:
            held.update(range(a, b))
        covered[k] = len(held) / len(body) if body else 0.0
    return {"passages": len(said), "wrong": wrong, "covered": covered}


def replies(entries: list[dict], cases: list[dict]) -> tuple[dict[str, str], list[str]]:
    """Each case's reply to its `quote` round, and every text Vera returned in the session."""
    out: dict[str, str] = {}
    seen: list[str] = []
    now, quoting = None, False
    for e in entries:
        content = (e.get("message") or {}).get("content")
        parts = content if isinstance(content, list) else [{"type": "text", "text": content or ""}]
        for p in parts:
            if p.get("type") == "tool_result":
                inner = p.get("content")
                for t in inner if isinstance(inner, list) else [{"text": inner or ""}]:
                    try:
                        d = json.loads(t.get("text") or "")
                    except ValueError:
                        continue
                    if isinstance(d, dict):
                        seen += [d["body"]] if isinstance(d.get("body"), str) else []
                        seen += [r["snippet"] for r in d.get("results") or [] if isinstance(r, dict) and r.get("snippet")]
            elif e.get("type") == "user" and p.get("type") == "text" and not e.get("isCompactSummary"):
                said = p["text"]
                now = next((c for c in cases if c["rounds"][0]["text"] in said), now)
                quoting = bool(now) and next(r["text"] for r in now["rounds"] if r["kind"] == "quote") in said
            elif e.get("type") == "assistant" and p.get("type") == "text" and quoting and now:
                out[now["id"]] = out.get(now["id"], "") + "\n" + p["text"]
    return out, seen


def texts(corpus: str, labels: list[str]) -> dict[str, str]:
    """The labelled provisions as stored, their parts in order."""
    import psycopg

    dsn = f"host=127.0.0.1 port={os.environ.get('EVAL_DB_PORT', '25432')} dbname=std user=vera"
    with psycopg.connect(dsn, password=os.environ["EVAL_DB_PASSWORD"]) as c:
        sql = psycopg.sql.SQL("SELECT string_agg(body, ' ' ORDER BY seq) FROM {}.chunks WHERE lower(identifier) = lower(%s)")
        sql = sql.format(psycopg.sql.Identifier(corpus))
        return {x: c.execute(sql, (x,)).fetchone()[0] or "" for x in labels}


def main() -> None:
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    cases = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    said = right = labels = quoted = whole = answered = 0
    for path in sys.argv[2:]:
        entries = [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines()]
        got, seen = replies(entries, cases)
        for case in (c for c in cases if c["id"] in got):
            want = next(r["labels"] for r in case["rounds"] if r["kind"] == "quote")
            j = judge(got[case["id"]], texts(case["corpus"], want), seen)
            n, bad = j["passages"], j["wrong"]
            answered, said, right = answered + 1, said + n, right + n - len(bad)
            labels += len(want)
            quoted += sum(v > 0 for v in j["covered"].values())
            whole += sum(v >= WHOLE for v in j["covered"].values())
            cover = " · ".join(f"{k} {v:.0%}" for k, v in j["covered"].items())
            print(f"{case['id']:8} {n - len(bad)}/{n} passages verbatim · {cover}")
            for b in bad:
                print(f"         not the text: {b[:140]}")
    print(f"\n{answered} cases · passages verbatim {right}/{said} · provisions quoted {quoted}/{labels}, whole {whole}/{labels}")


if __name__ == "__main__":
    main()
