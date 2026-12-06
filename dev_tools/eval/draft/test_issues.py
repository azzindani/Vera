"""Tests for the issue-set leak rules · plain asserts, no test runner needed.

    python dev_tools/eval/draft/test_issues.py

A draft that repeats its source's summary or names the law it is labelled with gives the
answer away, and every Recall number on the set would then measure string matching.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

from issues import _label_title, leak, longest_shared_run, precheck

FAILED: list[str] = []


def check(name, cond, detail=""):
    if cond:
        print(f"  ok   {name}")
    else:
        print(f"  FAIL {name} {detail}")
        FAILED.append(name)


CAND = {
    "key": "issue:1",
    "issue": "Le salarié licencié pour faute grave perd son droit à l'indemnité de préavis",
    "labels": ["Code du travail, art. L1234-1", "Code civil, art. 1240"],
}


def main() -> int:
    check("label title, French code", _label_title("Code civil, art. 1240") == "Code civil")
    check("label title, UK Act", _label_title("Housing Act 1988 s. 21") == "Housing Act 1988")
    check("label title, German norm", _label_title("§ 4 InsO") == "InsO")
    check("label title, Austrian", _label_title("§ 3a Umsatzsteuergesetz 1994")
          == "Umsatzsteuergesetz 1994")

    check("shared run counts words, case and punctuation aside",
          longest_shared_run("Perd-il son droit à l'indemnité ?", CAND["issue"]) >= 4)
    check("a fresh question does not leak",
          leak("Mon employeur peut-il me renvoyer sans payer mon préavis ?", CAND) is None)
    why = leak("Est-ce que le Code civil me protège si on me renvoie ?", CAND)
    check("naming a labelled law leaks", bool(why) and "Code civil" in why, why)
    copied = "salarié licencié pour faute grave perd son droit, est-ce juste ?"
    check("six words copied leak at the check's run", bool(leak(copied, CAND)))
    check("a five-word run passes the check, fails the precheck",
          leak("un salarié licencié pour faute grave a-t-il des droits ?", CAND) is None
          and bool(leak("un salarié licencié pour faute grave a-t-il des droits ?", CAND, 5)))

    with tempfile.TemporaryDirectory() as tmp:
        cands = Path(tmp) / "c.json"
        cands.write_text(json.dumps({"candidates": [CAND]}), encoding="utf-8")
        good = Path(tmp) / "good.json"
        good.write_text(json.dumps({"issue:1": "Puis-je être renvoyé sans préavis ?"}),
                        encoding="utf-8")
        bad = Path(tmp) / "bad.json"
        bad.write_text(json.dumps({"issue:2": "Une question sans candidat ?"}), encoding="utf-8")
        def run(*drafts: Path) -> int:
            return precheck(argparse.Namespace(
                candidates=str(cands), drafts=[str(d) for d in drafts], run=5))

        check("precheck passes clean drafts", run(good) == 0)
        check("precheck fails a draft with no candidate", run(good, bad) == 1)

    print()
    if FAILED:
        print(f"{len(FAILED)} failed: {FAILED}")
        return 1
    print("all passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
