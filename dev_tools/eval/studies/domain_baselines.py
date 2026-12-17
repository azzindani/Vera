"""Each domain's `baseline`: how near its nearest chunk lies to questions that are NOT its own.

    python -I dev_tools/eval/studies/domain_baselines.py VERDICTS.jsonl [--percentile 99] \
        [--write config/domains.std.json]

VERDICTS is `harness/domain_verdicts.py`'s output: every domain's gate on every question,
with `own`, the corpus the question was drafted from. For each domain, the questions owned
by another corpus are its off-topic sample, and their `nearest_chunk` its noise; the
percentile of that noise is its baseline. `--write` stores it as each entry's `baseline`
in a `DOMAINS_FILE`; without it the numbers are printed.

! Fit on questions the scored sets do not hold (`sets/calibration/*.train.json`): fitted on
the article sets, the article sets' gain would be measured on the questions it was fitted to.

! Why: the nearest chunk is a maximum, and a maximum over 2.6M chunks lies higher than one
over 47k for the same unrelated question, so a big corpus outranks the right small one
(`domains::gates`, `EVAL.md` §3, 2026-12-17).
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def baselines(rows: list[dict], percentile: int) -> dict[str, tuple[float, int]]:
    """Per domain: (the percentile of its nearest chunk on others' questions, sample size)."""
    noise: dict[str, list[float]] = {}
    for r in rows:
        if not r.get("own"):
            continue
        for d in r["domains"]:
            if d.get("failed") or d["domain"] == r["own"]:
                continue
            noise.setdefault(d["domain"], []).append(d["nearest_chunk"])
    out = {}
    for name, xs in noise.items():
        cut = statistics.quantiles(xs, n=100, method="inclusive")[percentile - 1] if len(xs) > 1 else xs[0]
        out[name] = (round(cut, 4), len(xs))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("verdicts", type=Path)
    p.add_argument("--percentile", type=int, default=99)
    p.add_argument("--write", type=Path, help="a DOMAINS_FILE to store each `baseline` in")
    a = p.parse_args()
    if not 1 <= a.percentile <= 99:
        raise SystemExit("--percentile must be 1..99")
    rows = [json.loads(line) for line in a.verdicts.read_text(encoding="utf-8").splitlines() if line.strip()]
    found = baselines(rows, a.percentile)
    for name, (b, n) in sorted(found.items(), key=lambda kv: -kv[1][0]):
        print(f"{name:18} p{a.percentile} {b:.4f}  n={n}")
    if a.write:
        body = json.loads(a.write.read_text(encoding="utf-8"))
        entries = body["domains"] if isinstance(body, dict) else body
        missing = [e["name"] for e in entries if e["name"] not in found]
        if missing:
            raise SystemExit(f"no off-topic sample for {missing}: record verdicts with them served")
        for e in entries:
            e["baseline"] = found[e["name"]][0]
        a.write.write_text(json.dumps(body, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(f"wrote {len(entries)} baselines to {a.write}")


if __name__ == "__main__":
    main()
