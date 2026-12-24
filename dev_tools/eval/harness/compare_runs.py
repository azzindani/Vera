"""Two runs of `eval_corpus.py`, question by question: what the second gained and lost.

    python -X utf8 dev_tools/eval/harness/compare_runs.py std_all_all1224cite std_all_gate2 [--out .test/eval]

Reads the `<run>.<set>.cases.json` files both runs wrote. Two totals can agree while questions trade places, and a
total can move because a set is missing from one of them: only sets both have are compared, and the others are named.
A question of either run that the other lacks is an error, not a miss. Off-topic questions are counted by
refusal, but for those another corpus serves (`served_by`), as `eval_corpus.py` counts them.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

CUTS = (5, 10, 15, 20, 25)


def runs(out: Path, stem: str) -> dict[str, dict[str, dict]]:
    """Set name -> case id -> case."""
    return {
        f.name[len(stem) + 1 : -len(".cases.json")]: {c["id"]: c for c in json.loads(f.read_text("utf-8"))}
        for f in sorted(out.glob(f"{stem}.*.cases.json"))
    }


def recall(ranks: list[int | None]) -> list[float]:
    return [100 * sum(r is not None and r <= cut for r in ranks) / len(ranks) for cut in CUTS]


def moved(old: dict[str, dict], new: dict[str, dict]) -> list[tuple[str, int | None, int | None]]:
    """The questions whose answer crossed a cut-off, with its rank before and after."""

    def band(rank: int | None) -> int:
        return sum(rank is None or rank > cut for cut in CUTS)

    if old.keys() != new.keys():
        raise SystemExit(f"not the same questions: {sorted(old.keys() ^ new.keys())[:5]}")
    pairs = [(i, old[i]["rank"], new[i]["rank"]) for i in old if "rank" in old[i]]
    return [p for p in pairs if band(p[1]) != band(p[2])]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("old")
    p.add_argument("new")
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[3] / ".test" / "eval")
    a = p.parse_args()
    old, new = runs(a.out, a.old), runs(a.out, a.new)
    both = [s for s in old if s in new]
    if not both:
        raise SystemExit(f"no set in both runs under {a.out}")
    if old.keys() != new.keys():
        print(f"in one run only: {', '.join(sorted(old.keys() ^ new.keys()))}")

    def show(cases: list[dict]) -> str:
        off = [c["refused"] for c in cases if "rank" not in c and not c.get("served_by")]
        found = " / ".join(f"{r:.1f}" for r in recall([c["rank"] for c in cases if "rank" in c]))
        return found + (f" · refused {sum(off)}/{len(off)}" if off else "")

    for s in both:
        crossed = moved(old[s], new[s])
        print(f"{s}  n={len(old[s])}  {show([*old[s].values()])}  ->  {show([*new[s].values()])}")
        for i, before, after in crossed:
            print(f"    {i}: {before} -> {after}")
        for i, c in old[s].items():
            if "rank" not in c and c["refused"] != new[s][i]["refused"]:
                print(f"    {i}: refused {c['refused']} -> {new[s][i]['refused']}")
    pooled = [[c for s in both for c in run[s].values()] for run in (old, new)]
    print(f"all  n={len(pooled[0])}  @5/10/15/20/25  {show(pooled[0])}  ->  {show(pooled[1])}")


if __name__ == "__main__":
    main()
