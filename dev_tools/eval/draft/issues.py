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
  with the Leitsatz; `precheck` flags the same without a database, at five words.
* **Only decisions with two or more substantive provisions.** The courts' own procedure
  (VfGG, VwGG, VwGVG, and B-VG Art. 129-148, which say what a court may hear) is dropped:
  it is why the court could decide, ✗ what the person asked.
* **One sampler a source, one form of label.** `sample-at`: VfGH `Leitsatz` + `Normen`
  (at_ris). `sample-fr`: Cour de cassation / Conseil d'État abstracts (`ANA`) since 2017
  + the articles their `LIENS` name (fr_legi; older decisions cite pre-2016 numbering).
  `sample-de`: federal decisions' `titelzeile`/headnote + `<norm>` (de_gii, the same
  "§ 4 InsO" form). `sample-uk`: GOV.UK detailed guides + the sections of Acts they link
  or name (uk_legislation): a guide is the government's own account of what applies.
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
import time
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


MONTHS = ("janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août",
          "septembre", "octobre", "novembre", "décembre")
# One article number as decisions write it: `L. 144-3`, `R351-28`, `1240`, `L59`.
ART = r"(?:[LRDA]\.?\s?\*?)?\d+(?:-\d+)*(?:\s?(?:bis|ter|quater))?"


def _article(raw: str) -> str:
    return re.sub(r"[\s.*]", "", raw).replace("bis", " bis").replace("ter", " ter")


def _act(kind: str, number: str | None, date: str) -> list[str]:
    """`Loi 65-557 1965-07-10` -> how fr_legi names it: `Loi n° 65-557 du 10 juillet 1965`."""
    y, m, d = (int(x) for x in date.split("-"))
    days = ["1er", "1"] if d == 1 else [str(d)]
    out = []
    for day in days:
        when = f"du {day} {MONTHS[m - 1]} {y}"
        out.append(f"{kind} n° {number} {when}" if number else f"{kind} {when}")
    return out


def french_citations(text: str, codes: dict[str, str]) -> list[str]:
    """fr_legi identifiers a decision's `<LIEN>` text names; unmatched forms are dropped.

    Three forms, all as DILA writes them: `Code du travail R351-28, L351-1`; `articles
    L. 144-3 et L. 144-10 du code de commerce`; `Loi 65-557 1965-07-10 art. 6`.
    """
    text = " ".join(text.split())
    found: list[str] = []
    low = text.lower()
    # `articles X, Y et Z du code de ...`
    for m in re.finditer(rf"articles?\s+((?:{ART}(?:\s*,\s*|\s+et\s+)?)+)\s+du\s+(code [^;,.()]+)", text, re.I):
        code = codes.get(m.group(2).strip().lower())
        if code:
            found += [f"{code}, art. {_article(a)}" for a in re.findall(ART, m.group(1))]
    # `Code du travail R351-28, L351-1`
    for name, canon in codes.items():
        if low.startswith(name + " "):
            rest = text[len(name):]
            found += [f"{canon}, art. {_article(a)}" for a in re.findall(rf"(?<![\w-])({ART})(?![\w-])", rest)]
    # `Loi 65-557 1965-07-10 art. 6`, `Décret 72-788 1972-08-28 ART. 23`
    m = re.match(r"^(Loi|Décret|Ordonnance)\s+(?:(\d+-\d+)\s+)?(\d{4}-\d\d-\d\d)\s+(.*)$", text, re.I)
    if m:
        kind = m.group(1).capitalize()
        for a in re.findall(rf"art\.?\s*({ART})", m.group(4), re.I):
            found += [f"{act}, art. {_article(a)}" for act in _act(kind, m.group(2), m.group(3))]
    return found


# ! What a decision cites by number is the article as it stood that day. The Code civil's
# contract law was renumbered in 2016 (art. 1382, tort, is now art. 1240, and 1382 says
# something else), the Code du travail in 2008: a label taken from an older decision names
# the wrong provision. Only decisions from `--since` on are read.
# The courts' own procedure and legal aid: what any decision cites, ✗ the issue.
FR_PROCEDURAL = re.compile(
    r"^(Code de justice administrative|Code de procédure civile|Code de procédure pénale"
    r"|Code de l'organisation judiciaire|Loi n° 91-647 du 10 juillet 1991|Loi du 20 avril 1810)"
)


def sample_fr(args: argparse.Namespace) -> None:
    """Cassation and Conseil d'État decisions with an abstract and 2+ fr_legi provisions."""
    from concurrent.futures import ThreadPoolExecutor

    held = set(Path(args.identifiers).read_text("utf-8").splitlines())
    codes = {i.split(",", 1)[0].lower(): i.split(",", 1)[0] for i in held if i.startswith("Code")}
    root = Path(args.juri)
    listed = [x.strip() for x in (root / "current.txt").read_text("utf-8").splitlines()
              if x.strip() and not x.startswith("#") and x.startswith(("CASS", "JADE"))]
    rng = random.Random(args.seed)
    files = rng.sample(listed, min(args.scan, len(listed)))

    def read(rel: str) -> dict | None:
        t = (root / rel).read_text("utf-8", errors="replace")
        ana = " ".join(re.findall(r"<ANA[^>]*>(.*?)</ANA>", t, re.S)).strip()
        date = re.search(r"<DATE_DEC>([^<]*)</DATE_DEC>", t)
        if not ana:
            return None
        if not date or date.group(1) < args.since:
            return {"old": True}
        sct = re.search(r"<SCT[^>]*>(.*?)</SCT>", t, re.S)
        titre = re.search(r"<TITRE>(.*?)</TITRE>", t, re.S)
        labels: list[str] = []
        for txt in re.findall(r"<LIEN [^>]*>(.*?)</LIEN>", t, re.S):
            for ident in french_citations(re.sub(r"<[^>]+>", " ", txt), codes):
                if ident in held and ident not in labels and not FR_PROCEDURAL.match(ident):
                    labels.append(ident)
        return {
            "source": rel.rsplit("/", 1)[-1].removesuffix(".xml"),
            "court": rel.split("/", 1)[0],
            "case": (titre.group(1).strip() if titre else ""),
            "date": date.group(1),
            "issue": re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", ana)).strip(),
            "keywords": re.sub(r"\s+", " ", sct.group(1)).strip() if sct else "",
            "labels": labels,
            "url": "https://www.legifrance.gouv.fr/juri/id/" + rel.rsplit("/", 1)[-1].removesuffix(".xml"),
        }

    tally: Counter[str] = Counter()
    by_area: dict[str, list[dict]] = defaultdict(list)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for row in pool.map(read, files):
            tally["scanned"] += 1
            if row is None:
                tally["no abstract"] += 1
                continue
            if row.get("old"):
                tally[f"decided before {args.since}"] += 1
                continue
            if len(row["labels"]) < 2:
                tally["fewer than 2 fr_legi provisions"] += 1
                continue
            tally["kept"] += 1
            area = (row["keywords"].split(" - ")[0] or "?").strip()[:60]
            row["area"] = area
            by_area[area].append(row)
    picked = _round_robin(by_area, args.n, rng)
    out = {
        "_README": "Issue candidates for fr_legi, from Cour de cassation and Conseil d'État "
        "decisions' abstracts (ANA) and the provisions their LIENS name "
        "(dev_tools/eval/draft/issues.py). NOT reviewed by a domain expert.",
        "seed": args.seed,
        "tally": dict(tally),
        "areas": len(by_area),
        "candidates": picked,
    }
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"tally": dict(tally), "areas": len(by_area), "picked": len(picked)}))


# A guide's link to a section of a UK public general Act, and the same citation in words.
UK_LINK = re.compile(r"legislation\.gov\.uk/(?:id/)?(ukpga/\d{4}/\d+)/section/([0-9]+[A-Z]*)", re.I)
UK_WORDS = re.compile(r"\bsections? ([0-9]+[A-Z]*) of the ((?:[A-Z][\w'()-]*,? )+?(?:and )?(?:[A-Z][\w'()-]* )*Act \d{4})")
GOVUK = "https://www.gov.uk"


def _govuk_body(item: dict) -> str:
    """A GOV.UK content item's text: `details.body` and every part's body, as HTML."""
    details = item.get("details", {})
    chunks = [details.get("body", "")] + [p.get("body", "") for p in details.get("parts") or []]
    return " ".join(
        c if isinstance(c, str) else " ".join(x.get("content", "") for x in c) for c in chunks
    )


def sample_uk(args: argparse.Namespace) -> None:
    """GOV.UK detailed guides that cite 2+ sections of an Act uk_legislation holds."""
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor

    def get(url: str) -> dict:
        req = urllib.request.Request(url, headers={"User-Agent": "vera-eval"})
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=60) as r:  # noqa: S310 — GOV.UK API
                    return json.load(r)
            except Exception:  # noqa: BLE001 — a page that fails is skipped after retries
                if attempt == 3:
                    raise
                time.sleep(2.0 * (attempt + 1))
        raise AssertionError

    # `identifier|source_url`, as `psql -At` exports uk_legislation's provisions.
    held: set[str] = set()
    titles: dict[str, str] = {}
    for line in Path(args.identifiers).read_text("utf-8").splitlines():
        ident, _, url = line.partition("|")
        held.add(ident)
        m = re.match(r"(.+) s\. \S+$", ident)
        act = re.search(r"/(ukpga/\d{4}/\d+)/", url)
        if m and act:
            titles.setdefault(act.group(1), m.group(1))
    known = set(titles.values())

    links: list[str] = []
    start = 0
    while True:
        page = get(f"{GOVUK}/api/search.json?filter_content_store_document_type=detailed_guide"
                   f"&count=1000&start={start}&fields=link")
        links += [r["link"] for r in page["results"] if r["link"].startswith("/")]
        start += 1000
        if start >= page["total"]:
            break

    def read(link: str) -> dict | None:
        try:
            item = get(f"{GOVUK}/api/content{link}")
        except Exception:  # noqa: BLE001
            return None
        body = _govuk_body(item)
        labels: list[str] = []
        for act, sec in UK_LINK.findall(body):
            if act.lower() in titles:
                labels.append(f"{titles[act.lower()]} s. {sec}")
        text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", body))
        for sec, title in UK_WORDS.findall(text):
            if title in known:
                labels.append(f"{title} s. {sec}")
        labels = [x for x in dict.fromkeys(labels) if x in held]
        orgs = item.get("links", {}).get("organisations") or [{}]
        return {
            "source": link,
            "court": orgs[0].get("title", "GOV.UK"),
            "case": item.get("title", ""),
            "date": (item.get("public_updated_at") or "")[:10],
            "issue": f"{item.get('title', '')}. {item.get('description') or ''}".strip(),
            "keywords": orgs[0].get("title", ""),
            "labels": labels,
            "url": GOVUK + link,
        }

    tally: Counter[str] = Counter()
    by_area: dict[str, list[dict]] = defaultdict(list)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for row in pool.map(read, links):
            tally["guides"] += 1
            if row is None:
                tally["unreadable"] += 1
            elif len(row["labels"]) < 2:
                tally["fewer than 2 uk_legislation sections"] += 1
            else:
                tally["kept"] += 1
                row["area"] = row["keywords"][:60] or "?"
                by_area[row["area"]].append(row)
    picked = _round_robin(by_area, args.n, random.Random(args.seed))
    out = {
        "_README": "Issue candidates for uk_legislation, from GOV.UK detailed guides and the "
        "sections of Acts they cite (dev_tools/eval/draft/issues.py). A guide is the "
        "government's own account of what applies; NOT reviewed by a domain expert.",
        "seed": args.seed,
        "tally": dict(tally),
        "areas": len(by_area),
        "candidates": picked,
    }
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"tally": dict(tally), "areas": len(by_area), "picked": len(picked)}))


# The federal courts' own procedure: why a court could decide, ✗ what the person asked.
DE_PROCEDURAL = {"ZPO", "VwGO", "FGO", "SGG", "ArbGG", "StPO", "GVG", "BVerfGG", "FamFG",
                 "RVG", "GKG", "FamGKG", "ZVG", "EGGVG", "BRAO", "PatKostG"}
DE_NORM = re.compile(r"(§§?|Art\.?)\s*([0-9]+[a-z]?)\b[^,;]*?\s([A-Za-zÄÖÜäöüß][\w/-]*)\s*$")


def german_norms(norm: str) -> list[str]:
    """`<norm>` "§ 4 InsO, § 13 Abs 1 ZPO" -> ["§ 4 InsO", "§ 13 ZPO"], de_gii's form."""
    out: list[str] = []
    for part in re.split(r"[,;]", norm):
        m = DE_NORM.search(part.strip())
        if m:
            sign = "Art" if m.group(1).startswith("Art") else "§"
            out.append(f"{sign} {m.group(2)} {m.group(3)}")
    return out


def sample_de(args: argparse.Namespace) -> None:
    """Federal court decisions (rii-dok) whose `<norm>` names 2+ de_gii provisions."""
    held = set(Path(args.identifiers).read_text("utf-8").splitlines())
    root = Path(args.rii)
    files = sorted(root.rglob("*.xml"))
    tally: Counter[str] = Counter()
    by_area: dict[str, list[dict]] = defaultdict(list)
    for path in files:
        tally["decisions"] += 1
        t = path.read_text("utf-8", errors="replace")

        def field(tag: str, text: str = t) -> str:
            m = re.search(rf"<{tag}>(.*?)</{tag}>", text, re.S)
            return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", m.group(1))).strip() if m else ""

        date = field("entsch-datum")
        if date < args.since.replace("-", ""):
            tally[f"decided before {args.since}"] += 1
            continue
        issue = " ".join(x for x in (field("titelzeile"), field("leitsatz")) if x)
        if not issue:
            tally["no headline or headnote"] += 1
            continue
        labels = [
            x for x in dict.fromkeys(german_norms(field("norm")))
            if x in held and x.rsplit(" ", 1)[-1] not in DE_PROCEDURAL
        ]
        if len(labels) < 2:
            tally["fewer than 2 substantive de_gii provisions"] += 1
            continue
        tally["kept"] += 1
        court = field("gertyp")
        row = {
            "source": field("doknr") or path.stem,
            "court": court,
            "case": field("aktenzeichen"),
            "date": f"{date[:4]}-{date[4:6]}-{date[6:]}",
            "issue": issue,
            "keywords": field("norm"),
            "labels": labels,
            "url": f"https://www.rechtsprechung-im-internet.de/jportal/?quelle=jlink&docid={field('doknr') or path.stem}",
            # ! Area = court + the first substantive law: no court spans every law.
            "area": f"{court} {labels[0].rsplit(' ', 1)[-1]}",
        }
        by_area[row["area"]].append(row)
    picked = _round_robin(by_area, args.n, random.Random(args.seed))
    out = {
        "_README": "Issue candidates for de_gii, from federal court decisions on "
        "rechtsprechung-im-internet.de: the headline (`titelzeile`) and headnote, labelled "
        "with the provisions in `<norm>` (dev_tools/eval/draft/issues.py). NOT reviewed by a "
        "domain expert.",
        "seed": args.seed,
        "tally": dict(tally),
        "areas": len(by_area),
        "candidates": picked,
    }
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"tally": dict(tally), "areas": len(by_area), "picked": len(picked)}))


def _round_robin(by_area: dict[str, list[dict]], n: int, rng: random.Random) -> list[dict]:
    """Up to `n` rows, one area at a time, so no single area fills the set; keyed issue:N."""
    for rows in by_area.values():
        rng.shuffle(rows)
    areas = sorted(by_area)
    picked: list[dict] = []
    while len(picked) < n and any(by_area[a] for a in areas):
        for area in areas:
            if by_area[area] and len(picked) < n:
                picked.append(by_area[area].pop())
    for i, row in enumerate(picked):
        row["key"] = f"issue:{i}"
    return picked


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


LEAK_RUN = 6
"""Words in a row a draft may not share with the source's summary."""


def _label_title(label: str) -> str:
    """The law a label names: 'Code civil, art. 1240' -> 'Code civil'; '§ 4 InsO' -> 'InsO';
    'Housing Act 1988 s. 21' -> 'Housing Act 1988'."""
    if ", art. " in label:
        return label.split(", art. ")[0]
    if " s. " in label:
        return label.split(" s. ")[0]
    return label.split(" ", 2)[-1]


def leak(question: str, cand: dict, run: int = LEAK_RUN) -> str | None:
    """Why a draft gives its answer away, or None: it shares `run` words in a row with the
    source's summary, or names a labelled law."""
    shared = longest_shared_run(question, cand["issue"])
    if shared >= run:
        return f"shares {shared} words in a row with the source's summary"
    named = [lab for lab in cand["labels"] if _label_title(lab).lower() in question.lower()]
    if named:
        return f"names a labelled law: {named[0]}"
    return None


def _load(candidates: str, drafts: list[str]) -> tuple[dict[str, dict], dict[str, str]]:
    cands = {c["key"]: c for c in json.loads(Path(candidates).read_text("utf-8"))["candidates"]}
    merged: dict[str, str] = {}
    for path in drafts:
        merged |= json.loads(Path(path).read_text("utf-8"))
    return cands, merged


def precheck(args: argparse.Namespace) -> int:
    """Drafts against their candidates, no database: what `check-issues` would reject as a
    leak, at a run one word shorter so a redraft clears it with margin. Exit 1 if any."""
    cands, drafts = _load(args.candidates, args.drafts)
    flagged = 0
    for key, question in drafts.items():
        cand = cands.get(key)
        why = "no such candidate" if cand is None else leak(question, cand, args.run)
        if why:
            flagged += 1
            print(f"  {key}: {why} | {question[:90]}")
    print(json.dumps({"drafts": len(drafts), "flagged": flagged}))
    return 1 if flagged else 0


def check_issues(args: argparse.Namespace) -> None:
    """Drafts + candidates -> a labelled set, rejecting leaks and unresolvable labels."""
    import psycopg  # only the check needs the database

    cands, drafts = _load(args.candidates, args.drafts)
    rejected: list[tuple[str, str]] = []
    queries: list[dict] = []
    wanted = sorted({lab for k in drafts if k in cands for lab in cands[k]["labels"]})
    with psycopg.connect(args.dsn) as conn, conn.cursor() as cur:
        # one pass over the corpus: identifier carries no index of its own
        cur.execute("SELECT DISTINCT identifier FROM chunks WHERE identifier = ANY(%s)", (wanted,))
        present = {row[0] for row in cur.fetchall()}
    for key, question in drafts.items():
        cand = cands.get(key)
        if cand is None:
            rejected.append((key, "no such candidate"))
            continue
        why = leak(question, cand)
        if why:
            rejected.append((key, why))
            continue
        resolved = [lab for lab in cand["labels"] if lab in present]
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
                "provenance": f"drafted {args.today} from the court's summary of {cand['source']} "
                f"({cand['url']}); labels are the provisions it applied, mapped to {args.corpus} "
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
    f = sub.add_parser("sample-fr")
    f.add_argument("--juri", required=True)
    f.add_argument("--identifiers", required=True, help="fr_legi identifiers, one a line")
    f.add_argument("--scan", type=int, default=40000)
    f.add_argument("--since", default="2017-01-01")
    f.add_argument("--n", type=int, default=300)
    f.add_argument("--seed", type=int, default=20261205)
    f.add_argument("--out", required=True)
    f.set_defaults(fn=sample_fr)
    u = sub.add_parser("sample-uk")
    u.add_argument("--identifiers", required=True, help="uk_legislation identifier|source_url")
    u.add_argument("--workers", type=int, default=4)
    u.add_argument("--n", type=int, default=300)
    u.add_argument("--seed", type=int, default=20261205)
    u.add_argument("--out", required=True)
    u.set_defaults(fn=sample_uk)

    g = sub.add_parser("sample-de")
    g.add_argument("--rii", required=True, help="the unpacked rii-dok XML, any depth")
    g.add_argument("--identifiers", required=True, help="de_gii identifiers, one a line")
    g.add_argument("--since", default="2010-01-01")
    g.add_argument("--n", type=int, default=300)
    g.add_argument("--seed", type=int, default=20261205)
    g.add_argument("--out", required=True)
    g.set_defaults(fn=sample_de)

    pc = sub.add_parser("precheck")
    pc.add_argument("--candidates", required=True)
    pc.add_argument("--drafts", nargs="+", required=True)
    pc.add_argument("--run", type=int, default=LEAK_RUN - 1)
    pc.set_defaults(fn=precheck)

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
    raise SystemExit(args.fn(args) or 0)


if __name__ == "__main__":
    main()
