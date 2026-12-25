"""Whose words should choose the collections to search? Replays rules over recorded gate verdicts.

    VERA_HTTP=http://127.0.0.1:8084 python -X utf8 dev_tools/eval/studies/choice_sim.py collect out.jsonl
    python -X utf8 dev_tools/eval/studies/choice_sim.py report out.jsonl

`collect` asks `explain_routing` for every human question and for its rewordings, as `<id>#0`, `#1`, `#2`, and for
the question and its first rewording as one text, `#9` (resumes). `report` gives, per rule, how many questions have their own collection first and among those
searched, and how many collections are searched a question:
  question     the person's words choose (`DOMAIN_CHOICE=question`)
  rewording    the agent's first rewording chooses, the question still decides whether to answer and
               which place it names (`DOMAIN_CHOICE=rewording`)
  both         the question and the first rewording as one text choose (`DOMAIN_CHOICE=both`, served)
  nearest      the better standing of the two, by collection
  mean         the mean of the two
Each also with the partners `DOMAINS_FILE` declares searched too (`+beside`: a country's statutes and regulations).

! The human questions alone cannot choose the rule: by them `rewording` and `both` look the same, and on 2,144
article questions the rewording alone lost 0.4 @25, because it leaves out what the question names.

! The gate is the engine's own; standing, names and the choice are `domains::gates` and `domains::select`
written again, at `std`'s settings. Offline a rule costs nothing; only a scored run accepts one.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "harness"))
from domain_verdicts import SETS  # noqa: E402

LEXICAL, LANGUAGE, BASELINE, MARGIN, AT_MOST = 0.05, 0.05, 0.75, 0.05, 3
RULES = ("question", "rewording", "both", "nearest", "mean")
JOINED = 9


def names(query: str, name: str) -> bool:
    """`domains::names`: a whole word, or anywhere in a script written without spaces."""
    query, name = query.lower(), name.lower()
    if not name.isascii():
        return name in query
    return re.search(r"(?<![^\W_])" + re.escape(name) + r"(?![^\W_])", query) is not None


def standing(verdict: dict, baseline: float) -> float:
    near = verdict["nearest_chunk"] + LEXICAL * verdict["lexical"]
    return near + (LANGUAGE if verdict["same_language"] else 0.0) - BASELINE * baseline


def choose(question: str, asked: list[dict], reworded: list[dict] | None, config: dict,
           rule: str = "question", beside: bool = False) -> list[str]:
    """The collections searched for `question`, best first; none when no gate serves it."""
    if not any(v["serves"] and not v["failed"] for v in asked):
        return []
    second = {v["domain"]: v for v in reworded or []}
    ranked = []
    for v in asked:
        d = config[v["domain"]]
        named = any(names(question, n) for n in d["jurisdiction"])
        if d.get("when_named") and not named:
            continue
        holds, score = v["holds"], standing(v, d["baseline"])
        if (w := second.get(v["domain"])) and rule != "question":
            other = standing(w, d["baseline"])
            score = {"rewording": other, "both": other, "nearest": max(score, other), "mean": (score + other) / 2}[rule]
            holds = w["holds"] if rule in ("rewording", "both") else holds or w["holds"]
        ranked.append((holds, score, v["domain"], named))
    if not ranked:
        return []
    ranked.sort(key=lambda r: r[:2], reverse=True)
    first, rest = ranked[0], ranked[1:]
    chosen = [first] + ([r for r in rest if r[3]]
                        + [r for r in rest if not r[3] and r[1] >= first[1] - MARGIN])[:AT_MOST - 1]
    out = [r[2] for r in chosen]
    if beside:
        out += [name for name, d in config.items() if name not in out and set(d.get("beside", [])) & set(out)]
    return out


def human() -> dict[str, tuple[str, list[str]]]:
    """Every human question by id, with the rewordings the evaluations send."""
    said = json.loads((SETS / "rewrites" / "human_agent_first.json").read_text(encoding="utf-8"))
    return {q["id"]: (q["query"], said.get(q["id"], [])[:2])
            for f in sorted(SETS.glob("human/human_*.json"))
            for q in json.loads(f.read_text(encoding="utf-8"))["queries"]}


def texts(question: str, rewordings: list[str]) -> list[tuple[int, str]]:
    """What `collect` asks the gates, by its number."""
    joined = [(JOINED, f"{question}\n{rewordings[0]}")] if rewordings else []
    return [*enumerate([question, *rewordings]), *joined]


def collect(out: Path, clients: int) -> None:
    import subprocess
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        files = []
        for f in sorted(SETS.glob("human/human_*.json")):
            asked = human()
            rows = [{"id": f"{q['id']}#{k}", "type": "human", "query": text}
                    for q in json.loads(f.read_text(encoding="utf-8"))["queries"]
                    for k, text in texts(*asked[q["id"]])]
            files.append(Path(tmp) / f.name)
            files[-1].write_text(json.dumps({"queries": rows}, ensure_ascii=False), encoding="utf-8")
        tool = Path(__file__).resolve().parents[1] / "harness" / "domain_verdicts.py"
        subprocess.run([sys.executable, "-X", "utf8", str(tool), str(out), *map(str, files),
                        "--clients", str(clients)], check=True)


def report(rows: list[dict], questions: dict, config: dict) -> list[str]:
    seen: dict[str, dict[int, dict]] = defaultdict(dict)
    rules = list(RULES)
    for r in rows:
        qid, k = r["id"].rsplit("#", 1)
        seen[qid][int(k)] = r
    if not any(JOINED in v for v in seen.values()):
        rules.remove("both")
    lines = [f"{'rule':16} {'n':>4} {'first':>6} {'searched':>9} {'collections a question':>23}"]
    for rule in rules:
        for beside in (False, True):
            first = among = searched = 0
            for qid, v in seen.items():
                words = v.get(JOINED if rule == "both" else 1)
                got = choose(questions[qid][0], v[0]["domains"], words and words["domains"], config, rule, beside)
                own = v[0]["own"]
                first += got[:1] == [own]
                among += own in got
                searched += len(got)
            label = rule + ("+beside" if beside else "")
            lines.append(f"{label:16} {len(seen):4} {first:6} {among:9} {searched / max(1, len(seen)):23.2f}")
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=("collect", "report"))
    ap.add_argument("out", type=Path)
    ap.add_argument("--clients", type=int, default=4)
    ap.add_argument("--domains", type=Path, default=ROOT / "config" / "domains.std.json")
    a = ap.parse_args()
    if a.step == "collect":
        collect(a.out, a.clients)
        return
    config = {d["name"]: d for d in json.loads(a.domains.read_text(encoding="utf-8"))["domains"]}
    rows = [json.loads(line) for line in a.out.read_text(encoding="utf-8").splitlines()]
    print("\n".join(report(rows, human(), config)))


if __name__ == "__main__":
    main()
