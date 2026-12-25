"""Every domain's gate verdict on every question of the sets named, through a running
multi-domain engine, so a domain-selection rule is chosen from data. stdlib only.

    VERA_HTTP=http://127.0.0.1:8082 python dev_tools/eval/harness/domain_verdicts.py \
        out.jsonl queries_at_ris.json issues_at_ris.json [...] [--clients 4]

One JSON line per question: `id`, `set`, `own` (the corpus the set was drafted from,
`None` for an off-topic question), `type`, and `domains`: the engine's own
`explain_routing` verdict per domain (`serves`, `holds`, `nearest_chunk`, `lexical`,
`centroid`), in the order `domains::gates` ranked them. `simulate` in this file replays a
selection rule over such a file.

! The engine's verdicts, ✗ a re-implementation: the gate this measures is the one that
serves. A question already in `out.jsonl` is skipped, so a cut-off run resumes.
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SETS = Path(__file__).resolve().parents[1] / "sets"
URL = os.environ.get("VERA_HTTP", "http://127.0.0.1:8082").rstrip("/") + "/mcp"


def own_of(name: str) -> str:
    """The corpus a set was drafted from: `queries_at_ris.json`, `issues_at_ris.json`,
    `calibration/at_ris.train.json`."""
    stem = Path(name).stem
    # ! A calibration set is named `<corpus>.<split>.json`: before 2026-12-17 every one of
    # them fell through to Indonesia.
    if stem.endswith((".train", ".holdout")):
        return stem.rsplit(".", 1)[0]
    if stem in ("queries", "queries_fresh"):
        return "id_reg_markdown"
    for prefix in ("queries_", "issues_", "human_"):
        if stem.startswith(prefix):
            return stem[len(prefix):]
    return "id_reg_markdown"


def cases(name: str) -> list[dict]:
    # A set is named by its file (`issues_uk_legislation.json`) and found under sets/<kind>/.
    path = Path(name) if Path(name).is_file() else next(SETS.glob(f"*/{Path(name).name}"))
    data = json.loads(path.read_text(encoding="utf-8"))
    return data["queries"] if isinstance(data, dict) else data


def verdicts(query: str) -> list[dict]:
    body = {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": "explain_routing", "arguments": {"query": query}}}
    req = urllib.request.Request(URL, json.dumps(body).encode(),
                                 {"content-type": "application/json"})
    reply = json.loads(urllib.request.urlopen(req, timeout=600).read())
    text = json.loads(reply["result"]["content"][0]["text"])
    # ! An engine that serves one domain reports no list: empty rows would read as no noise.
    if not text.get("domains"):
        raise SystemExit("explain_routing lists no domains: serve two or more (DOMAINS_FILE)")
    return [{"domain": d["domain"], "serves": d["would_serve"], "holds": d["holds_query"],
             "nearest_chunk": d["nearest_chunk"], "lexical": d["lexical_evidence"],
             "centroid": d["centroid_similarity"], "failed": d["gate_failed"],
             "same_language": d.get("same_language", False)}
            for d in text["domains"]]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("out", type=Path)
    p.add_argument("sets", nargs="+")
    p.add_argument("--clients", type=int, default=4)
    a = p.parse_args()
    done = set()
    if a.out.exists():
        done = {(r["set"], r["id"]) for r in map(json.loads, a.out.read_text("utf-8").splitlines())}
    todo = []
    for name in a.sets:
        own = own_of(name)
        for q in cases(name):
            if (name, q["id"]) in done:
                continue
            off = q.get("type") == "out_of_domain"
            todo.append({"id": q["id"], "set": name, "own": None if off else own,
                         "type": q.get("type"), "query": q["query"]})
    lock = threading.Lock()
    written = [0]

    def run(case: dict) -> None:
        row = {k: v for k, v in case.items() if k != "query"}
        row["domains"] = verdicts(case["query"])
        with lock, a.out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            written[0] += 1
            if written[0] % 50 == 0:
                print(f"{written[0]}/{len(todo)}", flush=True)

    with ThreadPoolExecutor(a.clients) as pool:
        list(pool.map(run, todo))
    print(f"{written[0]} written, {len(done)} already there -> {a.out}")


def simulate(rows: list[dict], pick) -> dict:
    """Replay a selection rule: `pick(domains) -> list of domain names searched`. Counts, per
    set, the in-domain questions whose own corpus is among those searched."""
    out: dict[str, list[int]] = {}
    for r in rows:
        if r["own"] is None:
            continue
        t = out.setdefault(r["set"], [0, 0])
        t[0] += 1 if r["own"] in pick(r["domains"]) else 0
        t[1] += 1
    return out


if __name__ == "__main__":
    main()
