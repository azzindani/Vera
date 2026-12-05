"""Issue questions: a problem stated in a person's words, answered by several provisions.

    python -I dev_tools/eval/draft/issues.py sample-at \
        --judikatur <Ravel>/sources/AT_JUDIKATUR/listing/20261205 \
        --brkons <Ravel>/sources/AT_RIS/listing/20261205 --n 300 --out <dir>/at.json

A labelled set where one question has one right provision (`check_citation.py`) measures
whether the engine finds a provision someone could name. A person names an issue ("can the
state refuse my building permit because of the neighbours?"), and what answers it is
several provisions, often across several laws. Nobody here can say which ones; a court
can, and did: a decision states the provisions it applied.

* **Labels come from the court, never from the drafter.** RIS records each decision's
  norms (`Judikatur.Normen`: "UStG 1994 §3a Abs8", "B-VG Art7"). Each is mapped to the
  identifier `at_ris` gives the provision (`§ 3a Umsatzsteuergesetz 1994`) through the
  abbreviation and short title RIS states for every provision in force. A norm that does
  not map, or names a provision no longer in force, is dropped and counted, ✗ guessed.
* **The question is drafted from the court's own statement of the issue** (`Leitsatz`),
  rewritten as a person would ask it, without the norms: `check-issues` rejects a draft
  that names a labelled law's abbreviation or short title, or shares six words in a row
  with the Leitsatz.
* **Only decisions with two or more substantive provisions.** The courts' own procedure
  (VfGG, VwGG, VwGVG, and B-VG Art. 129-148, which say what a court may hear) is dropped:
  it is why the court could decide, ✗ what the person asked.
* **What a label set can and cannot prove.** A court applies what the case needed, ✗
  everything relevant to the issue, and nobody reviewed it as an answer key. So these
  labels give a floor: a provision the court applied is relevant; one it did not apply
  may still be. Coverage (the share of labelled provisions found) is reported against
  them, never as completeness.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

# The courts' own procedure: why the court could decide, ✗ what the person asked.
PROCEDURAL = {"VfGG", "VwGG", "VwGVG"}
COURT_ARTICLES = range(129, 149)  # B-VG Art. 129-148: the courts and what they hear
# ! The constitution's general guarantees (equality, property, the lawful judge, the
# legality principle, the freedoms of the 1867 Staatsgrundgesetz and the EMRK) are what a
# constitutional court measured a law against, ✗ what answers a person's problem: "are
# gifts counted toward my compulsory share?" is answered by the ABGB, not by Art. 7 B-VG.
GENERAL = re.compile(
    r"^Art\. (2|5|7|18|83) Bundes-Verfassungsgesetz$|Staatsgrundgesetz|Menschenrechte"
)
# A Leitsatz that rejects an application as inadmissible states the court's procedure.
PROCEDURE = re.compile(
    r"^(Zurückweisung|Ablehnung|Einstellung|Abweisung (des|eines) (Verfahrenshilfe|Antrags auf Verfahrenshilfe))"
    r"|mangels (Präjudizialität|Legitimation|Zuständigkeit)|Anfechtungsumfang",
    re.IGNORECASE,
)

NORM = re.compile(
    r"^(?P<abbr>.+?)\s+(?P<kind>§|Art|Anl)\s*(?P<num>\d+[a-z]*)\b", re.IGNORECASE
)


def _items(folder: Path):
    """Every item of the kept RIS listing pages, in file order."""
    for path in sorted(folder.glob("*.txt")):
        try:
            page = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        rows = page.get("OgdSearchResult", {}).get("OgdDocumentResults", {})
        rows = rows.get("OgdDocumentReference", [])
        yield from rows if isinstance(rows, list) else [rows]


def _list(value) -> list[str]:
    if value is None:
        return []
    value = value.get("item", value) if isinstance(value, dict) else value
    return [str(v) for v in (value if isinstance(value, list) else [value])]


def provisions_in_force(brkons: Path) -> tuple[dict[str, str], set[str]]:
    """Abbreviation -> short title, and every identifier `at_ris` gives a provision in force.

    ! The identifier is `<ArtikelParagraphAnlage> <Kurztitel>`, as the `at_ris` profile
    builds it (`§ 20 Allgemeines bürgerliches Gesetzbuch`): read from the same listing the
    corpus was fetched from, so a label names a provision the corpus holds.
    """
    titles: dict[str, Counter[str]] = defaultdict(Counter)
    held: set[str] = set()
    for item in _items(brkons):
        meta = item["Data"]["Metadaten"].get("Bundesrecht", {})
        title = (meta.get("Kurztitel") or "").strip()
        cons = meta.get("BrKons", {})
        marker = (cons.get("ArtikelParagraphAnlage") or "").strip()
        abbr = (cons.get("Abkuerzung") or "").strip()
        if title and marker:
            held.add(f"{marker} {title}")
        if title and abbr:
            titles[abbr][title] += 1
    # An abbreviation two short titles share is ambiguous: neither is taken.
    return {a: t.most_common(1)[0][0] for a, t in titles.items() if len(t) == 1}, held


def _title(abbr: str, titles: dict[str, str]) -> str | None:
    """The short title for a norm's abbreviation.

    ! Decisions write the year RIS leaves out: "FPG 2005" for the abbreviation `FPG`, whose
    short title is "Fremdenpolizeigesetz 2005". The bare abbreviation is taken only when its
    title carries that year, so "FPG 1997" never reads as the 2005 act.
    """
    if abbr in titles:
        return titles[abbr]
    bare = re.match(r"^(?P<a>.+?)\s+(?P<y>(?:18|19|20)\d\d)$", abbr)
    if bare and bare["a"] in titles and titles[bare["a"]].endswith(bare["y"]):
        return titles[bare["a"]]
    return None


def map_norm(norm: str, titles: dict[str, str], held: set[str]) -> list[str] | None | bool:
    """`at_ris`'s identifiers for one RIS norm; None if none map; False if procedural.

    A norm may list several provisions of one law: "GewO 1994 §2 Abs1 Z22, §340 Abs3".
    """
    found = NORM.match(norm.strip())
    if not found:
        return None
    abbr = found["abbr"].strip()
    if re.sub(r"\s+(18|19|20)\d\d$", "", abbr) in PROCEDURAL:
        return False
    title = _title(abbr, titles)
    out: list[str] = []
    court_only = True
    for kind, num in re.findall(r"(§|Art|Anl)\s*(\d+[a-z]*)\b", norm[found.start("kind"):], re.I):
        if abbr == "B-VG" and kind.lower() == "art" and int(re.sub(r"\D", "", num)) in COURT_ARTICLES:
            continue
        court_only = False
        if title is None:
            continue
        marker = {"§": "§", "art": "Art.", "anl": "Anl."}[kind.lower()]
        ident = f"{marker} {num} {title}"
        if ident in held and ident not in out:
            out.append(ident)
    if court_only:
        return False
    return out or None


def sample_at(args: argparse.Namespace) -> None:
    titles, held = provisions_in_force(Path(args.brkons))
    tally: Counter[str] = Counter()
    by_area: dict[str, list[dict]] = defaultdict(list)
    for item in _items(Path(args.judikatur)):
        meta = item["Data"]["Metadaten"]
        jud = meta["Judikatur"]
        court = meta["Technisch"]["Applikation"]
        detail = jud.get(court, {})
        leitsatz = (detail.get("Leitsatz") or "").strip()
        tally["items"] += 1
        if not leitsatz:
            tally["no Leitsatz"] += 1
            continue
        labels: list[str] = []
        for norm in _list(jud.get("Normen")):
            mapped = map_norm(norm, titles, held)
            tally["norms"] += 1
            if mapped is False:
                tally["norms procedural"] += 1
            elif mapped is None:
                tally["norms unmapped"] += 1
            else:
                labels += [m for m in mapped if m not in labels]
        if PROCEDURE.search(leitsatz):
            tally["Leitsatz on the court's procedure"] += 1
            continue
        labels = [lab for lab in labels if not GENERAL.search(lab)]
        if len(labels) < 2:
            tally["fewer than 2 substantive provisions"] += 1
            continue
        tally["kept"] += 1
        area = (_list(detail.get("Indizes")) or ["?"])[0]
        by_area[area].append(
            {
                "source": meta["Technisch"]["ID"],
                "court": court,
                "case": " ".join(_list(jud.get("Geschaeftszahl"))),
                "date": jud.get("Entscheidungsdatum", ""),
                "issue": leitsatz,
                "keywords": jud.get("Schlagworte", ""),
                "area": area,
                "labels": labels,
                "url": meta["Allgemein"].get("DokumentUrl", ""),
            }
        )
    # ! Spread over the subject areas RIS indexes, round robin: a sample drawn by order
    # would be one year of one court's busiest field.
    rng = random.Random(args.seed)
    for rows in by_area.values():
        rng.shuffle(rows)
    picked: list[dict] = []
    areas = sorted(by_area)
    while len(picked) < args.n and any(by_area[a] for a in areas):
        for area in areas:
            if by_area[area] and len(picked) < args.n:
                picked.append(by_area[area].pop())
    for i, row in enumerate(picked):
        row["key"] = f"issue:{i}"
    out = {
        "_README": "Issue candidates for at_ris, from VfGH/VwGH decisions' Leitsatz and "
        "Normen (dev_tools/eval/draft/issues.py). Labels are the court's norms mapped to "
        "at_ris identifiers; NOT reviewed by a domain expert.",
        "seed": args.seed,
        "tally": dict(tally),
        "areas": len(by_area),
        "candidates": picked,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"tally": dict(tally), "areas": len(by_area), "picked": len(picked)}))


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def longest_shared_run(a: str, b: str) -> int:
    x, y = _words(a), _words(b)
    best = 0
    prev = [0] * (len(y) + 1)
    for i in range(1, len(x) + 1):
        cur = [0] * (len(y) + 1)
        for j in range(1, len(y) + 1):
            if x[i - 1] == y[j - 1]:
                cur[j] = prev[j - 1] + 1
                best = max(best, cur[j])
        prev = cur
    return best


def held_out(qid: str, per_100: int) -> bool:
    return int(hashlib.md5(qid.encode()).hexdigest(), 16) % 100 < per_100


def check_issues(args: argparse.Namespace) -> None:
    """Drafts + candidates -> a labelled set, rejecting leaks and unresolvable labels."""
    import psycopg  # only the check needs the database

    cands = {c["key"]: c for c in json.loads(Path(args.candidates).read_text("utf-8"))["candidates"]}
    drafts: dict[str, str] = {}
    for path in args.drafts:
        drafts |= json.loads(Path(path).read_text("utf-8"))
    rejected: list[tuple[str, str]] = []
    queries: list[dict] = []
    with psycopg.connect(args.dsn) as conn, conn.cursor() as cur:
        for key, question in drafts.items():
            cand = cands.get(key)
            if cand is None:
                rejected.append((key, "no such candidate"))
                continue
            run = longest_shared_run(question, cand["issue"])
            if run >= 6:
                rejected.append((key, f"shares {run} words in a row with the Leitsatz"))
                continue
            named = [
                lab for lab in cand["labels"]
                if lab.split(" ", 2)[-1].lower() in question.lower()
            ]
            if named:
                rejected.append((key, f"names a labelled law: {named[0]}"))
                continue
            resolved = []
            for lab in cand["labels"]:
                cur.execute("SELECT 1 FROM chunks WHERE identifier = %s LIMIT 1", (lab,))
                if cur.fetchone():
                    resolved.append(lab)
            if len(resolved) < 2:
                rejected.append((key, f"{len(resolved)} of {len(cand['labels'])} labels resolve"))
                continue
            qid = f"{args.prefix}{len(queries) + 1:03d}"
            queries.append(
                {
                    "id": qid,
                    "type": "issue",
                    "difficulty": "hard",
                    "query": question,
                    "source": f"{cand['court']} {cand['case']} ({cand['date']})",
                    "answer_identifiers": resolved,
                    "label_provisions": len(resolved),
                    "provenance": f"drafted {args.today} from the Leitsatz of {cand['source']} "
                    f"({cand['url']}); labels are the court's Normen mapped to {args.corpus} "
                    "identifiers; NOT reviewed by a domain expert",
                    "holdout": held_out(qid, 36),
                }
            )
    out = {
        "_README": f"Issue questions on {args.corpus} (dev_tools/eval/draft/issues.py): a "
        "problem in a person's words, labelled with the provisions a court applied to it. "
        "Every labelled provision counts toward coverage; NOT reviewed by a domain expert.",
        "queries": queries,
    }
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"kept": len(queries), "rejected": len(rejected)}))
    for key, why in rejected:
        print(f"  rejected {key}: {why}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample-at")
    s.add_argument("--judikatur", required=True)
    s.add_argument("--brkons", required=True)
    s.add_argument("--n", type=int, default=300)
    s.add_argument("--seed", type=int, default=20261205)
    s.add_argument("--out", required=True)
    s.set_defaults(fn=sample_at)
    c = sub.add_parser("check-issues")
    c.add_argument("--dsn", required=True)
    c.add_argument("--corpus", required=True)
    c.add_argument("--prefix", required=True)
    c.add_argument("--candidates", required=True)
    c.add_argument("--drafts", nargs="+", required=True)
    c.add_argument("--today", required=True)
    c.add_argument("--out", required=True)
    c.set_defaults(fn=check_issues)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
