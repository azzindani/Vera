"""The advisory test: an agent answers lay questions through Vera's MCP tools, and the
provisions it cites are scored against the issue sets' labels. stdlib + psycopg.

    python dev_tools/eval/advisory/advisory.py scenarios [--per-set 12]
    python dev_tools/eval/advisory/advisory.py scenarios --human [--per-set 1]
    python dev_tools/eval/advisory/advisory.py scenarios --levels
    python dev_tools/eval/advisory/advisory.py vera scenarios_levels.json runs/<label>.jsonl [--top-k 25]
    python dev_tools/eval/advisory/advisory.py harvest SESSION.jsonl scenarios_levels.json runs/<label>.jsonl
    python dev_tools/eval/advisory/advisory.py score runs/<label>.jsonl
    python dev_tools/eval/advisory/advisory.py audit scenarios_levels.json SESSION.jsonl [SESSION.jsonl ...]

`--human` draws from the human sets (`sets/human/human_<corpus>.json`, `HUMAN.md`): a
person's situation in their own words, citizen to enterprise, every language. A run's row
may carry `searches` and `reads`, counted from the agent's transcript (✗ its own account),
and the score reports them beside the provisions.

`--levels` draws the whole levelled set (`sets/advisory/advisory_levels.json`), L1 one
fact to L5 cross-border. Its labels name their corpus (`answer_provisions`), since a
comparison or a choice of law spans several, and its score is reported per level.

`scenarios` writes `scenarios.json`: id and question only, ✗ the labels, so the agent
sees what a client would ask and nothing the scorer knows. `score` reads the agent's
run (one JSON line per scenario: `id`, `answer`, `cited`, a list of chunk ids) and, per
scenario, resolves each labelled provision to its chunks in the set's schema
(`chunks.identifier`, as `e2e.py` does) and counts the provisions the agent cited a chunk
of. The brief the agent follows is `BRIEF.md`.

`vera` is the baseline: each question searched once, as written, through a served engine's
`search_knowledge`, and its top k ids written as a run, so `score` reads Vera alone and the
agent the same way.

`harvest` reads the agent's session transcript (Claude Code's `<session>.jsonl`): each
user turn carrying a scenario's question opens it, and the advisor's answer before the next
question closes it: the provisions it cites are its links, `[citation](publisher page)`, each
mapped to the chunk id Vera returned with that citation in the same conversation (an older
run's `CITED: <ids>` line is read too), with the searches and reads between counted from the tool calls. It appends only
questions the run does not hold yet. ! A turn holding two questions is not guessed at: the
agent may answer them in any order or skip one (it did, 2026-12-18, ten queued at once),
so such questions are reported and left out. Send one question at a time, or a batch whose
answers are tagged: a line `ANSWER <id>` opens each, and it is paired by its tag (searches and
reads are not counted, since a batch shares them).

`audit` reads the same transcripts for what a score cannot show: the questions whose answer used
a source outside Vera, any tool call that names this repository or its labels (a leak), the
questions whose first search Vera refused, and the searches answered "at capacity".

A file of rounds (`rounds_human20.json`, `HUMAN.md` §11) serves wherever a scenario file does: each
case's question is `<id>.1` and its follow-up `<id>.2`, with their own labels (`score RUN --rounds
FILE`); a request to quote ends the turn before it and is scored by `quotes.py`.

! Cited, ✗ retrieved: the agent may search ten times and cite two chunks, and what it
cites is what its client reads. A provision it found and did not cite is not counted.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent
EVAL = HERE.parent
# The issue sets this test draws from, and the schema each one's labels live in.
SETS = {
    "issues_uk_legislation.json": "uk_legislation",
    "issues_at_ris.json": "at_ris",
    "issues_fr_legi.json": "fr_legi",
}


def _human() -> dict[str, str]:
    """Every human set and the schema its labels live in: `human_<corpus>.json` -> corpus."""
    return {f.name: f.stem.removeprefix("human_") for f in sorted((EVAL / "sets" / "human").glob("human_*.json"))}


LEVELS = "advisory_levels.json"


def _issues(name: str) -> list[dict]:
    kind = "human" if name.startswith("human_") else "advisory" if name.startswith("advisory_") else "issues"
    data = json.loads((EVAL / "sets" / kind / name).read_text(encoding="utf-8"))
    return data["queries"] if isinstance(data, dict) else data


def pick(cases: list[dict], per_set: int) -> list[dict]:
    """`per_set` cases spread evenly over the set in id order, holdout first.

    ! Deterministic, ✗ random: a scenario file rebuilt tomorrow is the same file, so two
    runs of the agent are compared on the same questions.
    """
    ordered = sorted(cases, key=lambda q: (not q.get("holdout", False), q["id"]))
    if per_set >= len(ordered):
        return ordered
    step = len(ordered) / per_set
    return [ordered[int(i * step)] for i in range(per_set)]


def coverage(cited: set[str], labels: list[set[str]]) -> tuple[int, int]:
    """(provisions with a cited chunk, provisions that resolve). An unresolved label,
    one with no chunk in the corpus, is left out of both: it measures the label."""
    resolved = [s for s in labels if s]
    return sum(1 for s in resolved if s & cited), len(resolved)


def provisions(q: dict, schema: str | None) -> list[tuple[str, str]]:
    """(corpus, identifier) per labelled provision: a levelled question names each one's
    corpus, a single-corpus set's labels live in the set's schema."""
    if "answer_provisions" in q:
        return [(p["corpus"], p["identifier"]) for p in q["answer_provisions"]]
    return [(schema, i) for i in q.get("answer_identifiers", [])]


def asked_in(scenario_file: Path) -> tuple[dict[str, str], set[str]]:
    """(question -> id, the texts that only end a turn) of a scenario file or a file of rounds."""
    data = json.loads(scenario_file.read_text(encoding="utf-8"))
    if not any("rounds" in s for s in data):
        return {s["question"]: s["id"] for s in data}, set()
    texts = {r["text"]: f"{c['id']}.{n}" for c in data for n, r in enumerate(c["rounds"], 1) if r["kind"] != "quote"}
    return texts, {r["text"] for c in data for r in c["rounds"] if r["kind"] == "quote"}


def round_labels(rounds_file: Path) -> dict[str, tuple[str, dict]]:
    """`<id>.<round>` -> (corpus, its labels as a question's), for the rounds `asked_in` names."""
    return {f"{c['id']}.{n}": (c["corpus"], {"answer_identifiers": r["labels"], "kind": r["kind"]})
            for c in json.loads(rounds_file.read_text(encoding="utf-8"))
            for n, r in enumerate(c["rounds"], 1) if r["kind"] != "quote"}  # fmt: skip


def scenarios(per_set: int, human: bool = False, levels: bool = False) -> None:
    out = []
    if levels:
        out = [{"id": q["id"], "question": q["query"]} for q in _issues(LEVELS)]
    for name in [] if levels else _human() if human else SETS:
        for q in pick(_issues(name), per_set):
            out.append({"id": q["id"], "question": q["query"]})
    target = HERE / ("scenarios_levels.json" if levels else "scenarios_human.json" if human else "scenarios.json")
    target.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{len(out)} scenarios -> {target}")


def vera(scenario_file: Path, run: Path, url: str, top_k: int, args: dict | None = None) -> None:
    """One search per question, its top k as the run. `args` adds per-request arguments
    (`{"expand": ["siblings"]}`, `TOOL_SURFACE.md`)."""
    import urllib.request

    rows = []
    for s in json.loads(scenario_file.read_text(encoding="utf-8")):
        body = {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                "params": {"name": "search_knowledge", "arguments": {"query": s["question"], "top_k": top_k, **(args or {})}}}  # fmt: skip
        req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
        out = json.loads(urllib.request.urlopen(req, timeout=300).read())
        res = json.loads(out["result"]["content"][0]["text"])
        rows.append({"id": s["id"], "answer": "", "cited": [r["id"] for r in res.get("results") or []]})
    run.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8", newline="\n")
    print(f"{len(rows)} questions, top {top_k} each -> {run}")


CITED = re.compile(r"\b[0-9a-f]{32}\b")
TAGGED = re.compile(r"^\W*ANSWER\s+([\w-]+)", re.MULTILINE)


def tagged(text: str) -> list[tuple[str, str, list[str]]]:
    """(id, first line, cited ids) per `ANSWER <id>` section that ends in a `CITED:` line."""
    marks = list(TAGGED.finditer(text))
    out = []
    for m, end in zip(marks, [*marks[1:], None], strict=True):
        body = text[m.end() : end.start() if end else len(text)].partition("\n")[2]  # past the tag's line
        cited = [x for x in body.splitlines() if x.strip().startswith("CITED:")]
        if cited:
            first = next((x.strip() for x in body.splitlines() if x.strip()), "")
            out.append((m[1], first[:200], CITED.findall(cited[-1])))
    return out


PERSISTED = re.compile(r"(?:Full output saved to|has been saved to|saved to):?\s+(.+?\.txt)")  # two wordings, by size
PRINTED_SEEN: dict[str, str] = {}  # citation -> id from reprinted results: an exact-match fallback only
PRINTED = re.compile(r"^\s*\|?\s*([0-9a-f]{32})\s+\|?\s*(.{3,200}?)\s*\|", re.MULTILINE)
STATUS = re.compile(r"\s+(?:None|[a-z]+(?:_[a-z]+)+|in_force|revoked|repealed)$")
LINK = re.compile(r"\[([^\]]{2,200})\]\(([a-z][a-z0-9+.-]*://[^)\s]+)\)")  # any scheme: a corpus may cite `hf://`
REF_DEF = re.compile(r"^\s*\[([^\]]+)\]:\s*(\S+)", re.MULTILINE)
REF_USE = re.compile(r"\[([^\]]{2,200})\]\[([^\]]+)\]")


def inline_refs(text: str) -> str:
    """`[Code du travail, art. L1226-7][legi]` with `[legi]: https://…` defined below, as the
    inline link `[Code du travail, art. L1226-7](https://…)`: an agent may write either."""
    defs = {k.lower(): v for k, v in REF_DEF.findall(text)}
    return REF_USE.sub(lambda m: f"[{m.group(1)}]({defs[m.group(2).lower()]})" if m.group(2).lower() in defs else m.group(0), text)


def _read(path: Path) -> str:
    """A kept tool result. Vera's own is UTF-8; one the agent printed through a Windows
    console is cp1252, and must not stop the harvest."""
    raw = path.read_bytes()
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace")


def _seen(entry: dict) -> tuple[dict[str, str], set[str], dict[str, set[str]]]:
    """`citation -> chunk id` for every result, `refers_to` and read the tool results in
    `entry` hold, the ids reached through `refers_to`, and `citation -> the links Vera gave
    for it`: its `page` and its `url` (a page behind a bot check has none, and the agent links
    the url), and a `refers_to` target, the same law's, its result's. A large result Claude
    Code keeps in a file beside the transcript is read from there."""
    out: dict[str, str] = {}
    pointed: set[str] = set()
    pages: dict[str, set[str]] = {}
    printed = PRINTED_SEEN

    def links(source: dict) -> set[str]:
        return {u for u in (source.get("page"), source.get("url")) if u}
    content = (entry.get("message") or {}).get("content")
    for part in content if isinstance(content, list) else []:
        if part.get("type") != "tool_result":
            continue
        inner = part.get("content")
        texts = [inner] if isinstance(inner, str) else [c.get("text", "") for c in inner or []]
        for text in texts:
            saved = PERSISTED.search(text or "")
            if saved and Path(saved.group(1)).exists():
                text = _read(Path(saved.group(1)))
            try:
                body = json.loads(text)
            except (TypeError, ValueError):  # a result the agent reprinted (`<id> <citation> <status> | …`)
                for cid, cite in PRINTED.findall(text or ""):
                    printed.setdefault(_plain(STATUS.sub("", cite)), cid)
                continue
            if not isinstance(body, dict):
                continue
            cite = (body.get("source") or {}).get("citation")  # a read_chunk
            if cite and body.get("id"):
                out.setdefault(cite, body["id"])
                pages.setdefault(cite, set()).update(links(body.get("source") or {}))
            elif body.get("id"):  # a read that names no citation: its page, under its id (`linked`)
                pages.setdefault(body["id"], set()).update(links(body.get("source") or {}))
            for x in body.get("exact_matches") or []:  # a provision the question named, by id
                cite = (x.get("matched_on") or "").removeprefix("article ").removeprefix("citation ").strip()
                if cite and x.get("id"):
                    out.setdefault(cite, x["id"])
            for r in body.get("results", []):
                cite = (r.get("source") or {}).get("citation")
                law = links(r.get("source") or {})
                if cite:
                    out.setdefault(cite, r["id"])
                    pages.setdefault(cite, set()).update(law)
                for ref in r.get("refers_to", []):
                    pointed.add(ref["id"])
                    if ref.get("citation"):
                        out.setdefault(ref["citation"], ref["id"])
                        pages.setdefault(ref["citation"], set()).update(law)
    return out, pointed, pages


LOCATOR = re.compile(r"(?:ss?\.|§|Art(?:icle|\.)?|art\.|para\.|Sch\.|Pasal|Artículo)\s*[0-9][0-9A-Za-z.-]*|第\s*[0-9〇一二三四五六七八九十百千]+\s*[条條]")


def _plain(s: str) -> str:
    return " ".join(s.replace("\u2019", "'").replace("\u2018", "'").split())


_KANJI = dict(zip("\u3007\u4e00\u4e8c\u4e09\u56db\u4e94\u516d\u4e03\u516b\u4e5d", range(10)))
_UNIT = {"\u5341": 10, "\u767e": 100, "\u5343": 1000}


def _kanji(s: str) -> str:
    """`\u4e09\u767e\u5341\u56db` as `314`: Japanese statutes number articles in kanji, an agent in digits."""
    total = digit = 0
    for ch in s:
        if ch in _KANJI:
            digit = _KANJI[ch]
        else:
            total += (digit or 1) * _UNIT[ch]
            digit = 0
    return str(total + digit)


_CJK = re.compile(r"(\u9644\u5247)?\u7b2c\s*([0-9\u3007\u4e00\u4e8c\u4e09\u56db\u4e94\u516d\u4e03\u516b\u4e5d\u5341\u767e\u5343]+)((?:\s*[-\u4e4b]\s*[0-9]+)*)\s*[\u6761\u689d]((?:\s*[\u306e\u4e4b-]\s*[0-9\u3007\u4e00\u4e8c\u4e09\u56db\u4e94\u516d\u4e03\u516b\u4e5d\u5341\u767e\u5343]+)*)")
_PLURAL = re.compile(r"\u00a7\u00a7|\b(?:Articles|Art\u00edculos|[Aa]rts\.|ss\.|paras\.)")
_MARK = re.compile(r"(?:\u00a7|\bArt(?:icles?|\u00edculos?|s?\.)?|\bart\.|\bss?\.|\bPasal|\bpara\.|\bSch\.)\s*([A-Z]{0,2}\d+[A-Za-z]*(?:[-.]\d+[A-Za-z]*)*)")


_ES = {w: n for n, ws in enumerate([
    "", "primero uno", "segundo dos", "tercero tres", "cuarto cuatro", "quinto cinco", "sexto seis",
    "séptimo siete", "octavo ocho", "noveno nueve", "décimo diez", "once undécimo", "doce duodécimo",
    "trece", "catorce", "quince", "dieciséis", "diecisiete", "dieciocho", "diecinueve", "veinte",
    "veintiuno", "veintidós", "veintitrés", "veinticuatro", "veinticinco"]) for w in ws.split()}  # fmt: skip


def section(text: str) -> str | None:
    """The section a citation or a link names, in one spelling across languages: `\u7b2c\u4e09\u5341\u4e03\u6761\u306e\u4e8c`
    and `\u7b2c37\u6761\u306e2` are `37-2`, `\u7b2c 73-1 \u689d` is `73-1`, `Art. 1 \u00a7 20 Abs. 2` is `20` (the last
    marker; `Abs.` is a paragraph), `art. 438.5` is `438.5`, `s. 23(3A)` is `23`."""
    # Full-width too: `附則（令和三年六月九日法律第五八号）第五条` is a supplementary article 5, ✗ the law's own.
    text = re.sub(r"\([^)]*\)|（[^）]*）", "", text)
    cjk = _CJK.findall(text)
    if cjk:
        sup, num, mid, rest = cjk[-1]
        rest = mid + rest  # Taiwan: `第73-1條`; Japan: `第三十七条の二`
        num = num if num.isdigit() else _kanji(num)
        parts = [p if p.isdigit() else _kanji(p) for p in re.findall(r"[0-9\u3007\u4e00\u4e8c\u4e09\u56db\u4e94\u516d\u4e03\u516b\u4e5d\u5341\u767e\u5343]+", rest)]
        return sup + "-".join([num, *parts])
    word = re.search(r"\bArt[íi]culo\s+(\w+)\s*$", text)  # Ley 49/1960: `Artículo diecisiete`
    if word and word.group(1).lower() in _ES:
        return str(_ES[word.group(1).lower()])
    marks = _MARK.findall(text)
    if marks:
        return marks[-1].rstrip(".")
    annex = re.search(r"\b(?:Appendix|Annexe?|Anhang|Anlage|Anexo|Lampiran)\s+(\w+)\s*$", text, re.IGNORECASE)
    if annex:  # an annex's number is not an article's: `Annex XVII, Appendix 6` beside `Article 6`
        return "annex " + annex.group(1)
    bare = re.findall(r"(?<![\w.])\d+(?:\.\d+)*[A-Z]?$", text.strip())
    return bare[-1] if bare else None


def named(text: str) -> list[str]:
    """Each provision one link names: `地方税法第37条の2、第314条の7` is two, `§ 131 AktG, Abs. 1` one."""
    pieces, plural = [], False
    for p in re.split(r"[、,;・]|\s(?:and|und|et|y|og|dan)\s", text):
        if _MARK.search(p) or _CJK.search(p):
            plural = bool(_PLURAL.search(p))
            pieces.append(p)
        elif plural and re.match(r"\s*\d+[A-Za-z]?\b", p):  # `Artículos 848 y 849`, `§§ 97 und 98 UrhG`
            pieces.append("\u00a7 " + p.strip())
    return pieces if len(pieces) > 1 else []


def linked(text: str, citations: dict[str, str], pages: dict[str, str | set[str]] | None = None,
           printed: dict[str, str] | None = None) -> list[str]:
    """The chunk ids of the provisions `text` links, in order: each link's text is a citation
    Vera returned (`[Employment Rights Act 1996 s. 111](https://…)`), matched exactly (quotes
    and spaces aside), else the longest citation the link text contains, else the one
    citation of the linked page that ends in the link's section (`[TULRCA 1992 s. 188]`,
    `[s. 23(3A)]`: an agent shortens what it cites), else the same for the first section
    written after the link on its line (`[must not be given](https://…) (s. 215)`: an agent
    that links the words it quotes cites beside them). A link that names several provisions
    cites each; one that names only a law (`[Directive 2009/48/EC](https://…)` over a list whose
    lines end in `(Art. 4)`) cites every section written before the next link; a section that law
    does not have is one of the laws linked before it (`The regulations are [A](…) and the Act is
    [B](…)`, then `(s. 19)`), if exactly one of them has it."""
    plain = {_plain(c): i for c, i in citations.items()}

    def on_page(written: str, url: str) -> str | None:
        want = section(written)
        if not want or not pages:
            return None
        on = {k for k, pg in pages.items() if url in ({pg} if isinstance(pg, str) else pg)}
        here = {c: section(c) for c, i in citations.items() if c in on or i in on}  # by citation, or by a read's id
        while want:  # `art. 438.5` is apartado 5 of `Artículo 438`, if nothing on the page is 438.5
            same = {citations[c] for c, s in here.items() if s == want}
            if len(same) > 1:  # `Sch. 8B s. 2` beside the law's own `s. 2`: the link's whole wording decides
                same = {citations[c] for c, s in here.items() if s == want and _plain(c).endswith(" " + _plain(written))}
            if same:
                return same.pop() if len(same) == 1 else None
            want = want.rsplit(".", 1)[0] if "." in want else ""
        return None

    def of_law(written: str, url: str) -> str | None:
        hit = on_page(written, url)
        before = {h for u in laws if u != url and (h := on_page(written, u))} if hit is None else set()
        return before.pop() if len(before) == 1 else hit

    ids: list[str] = []
    laws: list[str] = []  # the pages linked by a law's name alone, so far
    text = inline_refs(text)
    found = list(LINK.finditer(text))
    for k, m in enumerate(found):
        name, url = _plain(m.group(1)), m.group(2)
        hit = plain.get(name)
        if hit is None:
            inside = [c for c in plain if c in name]
            hit = plain[max(inside, key=len)] if inside else None
        if hit is None:
            hit = on_page(name, url)
        if hit is None:
            hit = (printed or {}).get(name) or (printed or {}).get(re.sub(r"[^\x00-\x7f]", "?", name))  # a cp1252 console
        if hit is None:
            stop = found[k + 1].start() if k + 1 < len(found) else len(text)
            tail = text[m.end():stop].split("\n", 1)[0]
            first = LOCATOR.search(tail)
            hit = on_page(first.group(0), url) if first else None
        hits = [hit, *(on_page(p, url) for p in named(name))]
        if not _MARK.search(name) and not _CJK.search(name):
            stop = found[k + 1].start() if k + 1 < len(found) else len(text)
            hits += [of_law(x.group(0), url) for x in LOCATOR.finditer(text[m.end():stop])]
            laws.append(url)
        for h in hits:
            if h and h not in ids:
                ids.append(h)
    return ids


def harvest(transcript: Path, scenario_file: Path, run: Path) -> None:
    questions, ends = asked_in(scenario_file)
    PRINTED_SEEN.clear()
    done = {json.loads(x)["id"] for x in run.read_text(encoding="utf-8").splitlines() if x.strip()} if run.exists() else set()
    pending: list[str] = []
    searches = reads = refs = 0
    rows, skipped, unlinked = [], [], []
    citations: dict[str, str] = {}
    pages: dict[str, set[str]] = {}
    answer: str | None = None  # the linked answer to the one pending question
    last: str | None = None  # the turn's last text, its answer when nothing in it is linked
    refers: set[str] = set()

    def close() -> None:
        """End the turn: its one pending question takes the linked answer. A turn that ends
        with no linked answer is reported and dropped, ✗ carried into the next question (a
        session asked one question at a time would otherwise pile them all onto one turn)."""
        nonlocal answer, last, pending, searches, reads, refs
        if answer is not None and len(pending) == 1 and pending[0] not in done:
            rows.append({"id": pending[0], "answer": answer.strip().split("\n", 1)[0][:200],
                         "cited": linked(answer, citations, pages, PRINTED_SEEN), "searches": searches, "reads": reads,
                         "refers_to_reads": refs})  # fmt: skip
            done.add(pending[0])
        elif len(pending) > 1:
            skipped.extend(pending)
        elif len(pending) == 1 and pending[0] not in done and last:  # answered, citing nothing (a refusal)
            rows.append({"id": pending[0], "answer": last.strip().split("\n", 1)[0][:200], "cited": [],
                         "searches": searches, "reads": reads, "refers_to_reads": refs})  # fmt: skip
            done.add(pending[0])
            unlinked.append(pending[0])
        pending, searches, reads, refs = [], 0, 0, 0
        answer = last = None

    for line in transcript.read_text(encoding="utf-8").splitlines():
        entry = json.loads(line)
        if entry.get("isCompactSummary"):  # a recap of earlier turns, quoting their questions
            continue
        content =(entry.get("message") or {}).get("content")
        parts = content if isinstance(content, list) else [{"type": "text", "text": content or ""}]
        queued = (entry.get("attachment") or {}).get("type") == "queued_command"
        if queued:  # a question sent while a turn ran joins that turn
            entry, parts = {"type": "user"}, [{"type": "text", "text": entry["attachment"].get("prompt", "")}]
        found, pointed, paged = _seen(entry)
        citations.update({k: v for k, v in found.items() if k not in citations})
        for k, v in paged.items():
            pages.setdefault(k, set()).update(v)
        refers |= pointed
        for part in parts:
            if entry.get("type") == "user" and part.get("type") == "text":
                asked = [i for q, i in questions.items() if q in part["text"]]
                if not asked and not queued and any(q in part["text"] for q in ends):
                    close()
                if asked and not queued and not set(asked) <= set(pending):  # a new turn; a queued one joins this
                    close()
                    refers = set()
                pending += [i for i in asked if i not in pending and i not in done]
            elif entry.get("type") == "assistant" and part.get("type") == "tool_use":
                name = part["name"].rsplit("__", 1)[-1]
                searches += name == "search_knowledge"
                reads += name == "read_chunk"
                refs += name == "read_chunk" and (part.get("input") or {}).get("id") in refers
            elif entry.get("type") == "assistant" and part.get("type") == "text" and TAGGED.search(part["text"]):
                ids = set(questions.values())
                for qid, first, cited in tagged(part["text"]):
                    if qid in ids and qid not in done:
                        rows.append({"id": qid, "answer": first, "cited": cited, "batched": True})
                        done.add(qid)
                pending = [i for i in pending if i not in done]
                searches = reads = 0
            elif entry.get("type") == "assistant" and part.get("type") == "text" and "CITED:" in part["text"]:
                line_ = next(x for x in part["text"].splitlines() if x.startswith("CITED:"))
                if len(pending) == 1 and pending[0] not in done:
                    rows.append({"id": pending[0], "answer": part["text"].split("\n", 1)[0][:200],
                                 "cited": CITED.findall(line_), "searches": searches, "reads": reads})  # fmt: skip
                    done.add(pending[0])
                elif len(pending) > 1:
                    skipped += pending
                pending, searches, reads = [], 0, 0
            elif entry.get("type") == "assistant" and part.get("type") == "text" and LINK.search(inline_refs(part["text"])):
                if len(part["text"]) > 400:  # the answer, perhaps in parts; ✗ a one-line research note
                    answer = (answer or "") + "\n" + part["text"]
            elif entry.get("type") == "assistant" and part.get("type") == "text" and len(part["text"]) > 400:
                last = part["text"]
    close()
    with run.open("a", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    print(f"{len(rows)} answers appended -> {run}")
    if skipped:
        print(f"  left out, several questions in one turn: {' '.join(dict.fromkeys(skipped))}")
    if unlinked:
        print(f"  answered with no link, cited nothing: {' '.join(dict.fromkeys(unlinked))}")


OUTSIDE = re.compile(r"WebSearch|WebFetch|Browser|chrome|^Agent$|^Task$")
LEAK = re.compile(r"Github[\\/]+(?:Vera|Ravel)|sets[\\/]+human|answer_identifiers", re.IGNORECASE)


def audit_entries(entries: list[dict], questions: dict[str, str]) -> dict:
    """What one transcript's tool calls say, per question: see `audit`."""
    out: dict = {"asked": [], "outside": {}, "leaks": [], "refused": [], "searches": 0, "capacity": 0}
    now: str | None = None
    open_calls: dict[str, str | None] = {}
    first: set[str | None] = set()
    for entry in entries:
        content = (entry.get("message") or {}).get("content")
        parts = content if isinstance(content, list) else [{"type": "text", "text": content or ""}]
        for part in parts:
            kind = part.get("type")
            if entry.get("type") == "user" and kind == "text" and not entry.get("isCompactSummary"):
                for q, i in questions.items():
                    if q in part["text"] and i not in out["asked"]:
                        now = i
                        out["asked"].append(i)
            elif kind == "tool_use":
                name = part["name"]
                if name.endswith("__search_knowledge"):
                    open_calls[part["id"]] = now
                if OUTSIDE.search(name):
                    out["outside"].setdefault(now, []).append(name)
                if not name.startswith("mcp__vera__") and LEAK.search(json.dumps(part.get("input") or {})):
                    out["leaks"].append((now, name))
            elif kind == "tool_result" and part.get("tool_use_id") in open_calls:
                i = open_calls.pop(part["tool_use_id"])
                text = json.dumps(part.get("content"), ensure_ascii=False)
                out["searches"] += 1
                if "at capacity" in text:
                    out["capacity"] += 1
                elif i not in first:  # the first search Vera answered, ✗ one it had no slot for
                    first.add(i)
                    if "does not appear to cover" in text:
                        out["refused"].append(i)
    return out


def audit(scenario_file: Path, transcripts: list[Path]) -> None:
    questions, _ = asked_in(scenario_file)
    seen = [audit_entries([json.loads(x) for x in t.read_text(encoding="utf-8").splitlines()], questions)
            for t in transcripts]  # fmt: skip
    total = {k: sum(s[k] for s in seen) for k in ("searches", "capacity")}
    print(f"{sum(len(s['asked']) for s in seen)} questions asked in {len(seen)} sessions")
    print(f"  searches {total['searches']} · at capacity {total['capacity']}")
    print("  first search refused:", " ".join(i or "?" for s in seen for i in s["refused"]) or "none")
    print("  used a source outside Vera:", " ".join(i or "?" for s in seen for i in s["outside"]) or "none")
    print("  named the repository or the labels:", [x for s in seen for x in s["leaks"]] or "none")


def score(run: Path, rounds: Path | None = None) -> None:
    import psycopg

    labels = {q["id"]: (schema, q) for name, schema in {**SETS, **_human()}.items() for q in _issues(name)}
    labels |= {q["id"]: (None, q) for q in _issues(LEVELS)}
    if rounds:
        labels = round_labels(rounds)
    rows = [json.loads(x) for x in run.read_text(encoding="utf-8").splitlines() if x.strip()]
    dsn = os.environ.get("DATABASE_URL", "host=127.0.0.1 port=25432 dbname=std user=vera")
    totals: dict[str, list[int]] = {}
    any_hit = whole = 0
    abroad: list[str] = []  # answers that cite mostly another corpus than the question's own
    with psycopg.connect(dsn) as conn, conn.cursor() as cur:
        for row in rows:
            if row["id"] not in labels:
                sys.exit(f"{row['id']}: not a scenario of any issue set")
            schema, q = labels[row["id"]]
            sets = []
            for corpus, ident in provisions(q, schema):
                cur.execute(
                    f'SELECT id FROM "{corpus}".chunks WHERE identifier = %s', (ident,)
                )
                sets.append({r[0] for r in cur.fetchall()})
            got, of = coverage(set(row.get("cited", [])), sets)
            if schema:
                cited = list(set(row.get("cited", [])))
                cur.execute(f'SELECT count(DISTINCT id) FROM "{schema}".chunks WHERE id = ANY(%s)', (cited,))
                own = cur.fetchone()[0]
                if own == 0 or 2 * own < len(cited):
                    abroad.append(f"{row['id']} {own}/{len(cited)}")
            t = totals.setdefault(q.get("kind") or schema or f"level {q['level']}", [0, 0, 0, 0])
            t[0] += got
            t[1] += of
            t[2] += 1 if got else 0
            t[3] += 1
            any_hit += 1 if got else 0
            whole += 1 if of and got == of else 0
            effort = "".join(f" · {k} {row[k]}" for k in ("searches", "reads") if k in row)
            print(f"  {row['id']:8} {got}/{of} provisions cited · {len(row.get('cited', []))} ids{effort}")
    print(f"{run.name}: {len(rows)} scenarios")
    for schema, (got, of, hit, n) in totals.items():
        print(f"  {schema:16} provisions cited {got}/{of} ({100 * got / max(of, 1):.1f}%) · "
              f"scenarios with one or more {hit}/{n}")
    got = sum(t[0] for t in totals.values())
    of = sum(t[1] for t in totals.values())
    print(f"  all              provisions cited {got}/{of} ({100 * got / max(of, 1):.1f}%) · "
          f"scenarios with one or more {any_hit}/{len(rows)} · whole answer {whole}/{len(rows)}")
    print(f"  cites mostly another corpus than the question's own: {len(abroad)} {' · '.join(abroad)}")
    for k in ("searches", "reads"):
        xs = [row[k] for row in rows if k in row]
        if xs:
            print(f"  {k:16} mean {sum(xs) / len(xs):.1f} · max {max(xs)}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scenarios")
    s.add_argument("--per-set", type=int, default=12)
    s.add_argument("--human", action="store_true", help="draw from the human sets")
    s.add_argument("--levels", action="store_true", help="the whole levelled set, L1-L5")
    v = sub.add_parser("vera", help="Vera alone: one search per question, its top k as the run")
    v.add_argument("scenarios", type=Path)
    v.add_argument("run", type=Path)
    v.add_argument("--url", default="http://127.0.0.1:8082/mcp")
    v.add_argument("--top-k", type=int, default=25)
    v.add_argument("--args", type=json.loads, default=None, help='per-request arguments, JSON')
    h = sub.add_parser("harvest", help="the agent's answers from its session transcript, as a run")
    h.add_argument("transcript", type=Path)
    h.add_argument("scenarios", type=Path)
    h.add_argument("run", type=Path)
    r = sub.add_parser("score")
    r.add_argument("run", type=Path)
    r.add_argument("--rounds", type=Path, default=None, help="the file of rounds the run answers")
    u = sub.add_parser("audit", help="outside sources, leaks, refusals and capacity replies in the transcripts")
    u.add_argument("scenarios", type=Path)
    u.add_argument("transcripts", type=Path, nargs="+")
    a = p.parse_args()
    if a.cmd == "scenarios":
        scenarios(a.per_set, a.human, a.levels)
    elif a.cmd == "harvest":
        harvest(a.transcript, a.scenarios, a.run)
    elif a.cmd == "vera":
        vera(a.scenarios, a.run, a.url, a.top_k, a.args)
    elif a.cmd == "audit":
        audit(a.scenarios, a.transcripts)
    else:
        score(a.run, a.rounds)


if __name__ == "__main__":
    main()
