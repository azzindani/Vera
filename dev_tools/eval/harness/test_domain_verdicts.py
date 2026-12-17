"""Tests for `domain_verdicts.py` · plain asserts, no engine, no test runner.

    python -X utf8 dev_tools/eval/harness/test_domain_verdicts.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import domain_verdicts as dv  # noqa: E402

SET = "issues_uk_legislation.json"


def test_own_of_names_the_corpus_a_set_was_drafted_from() -> None:
    assert dv.own_of("queries_at_ris.json") == "at_ris"
    assert dv.own_of("issues_uk_legislation.json") == "uk_legislation"
    assert dv.own_of("queries.json") == "id_reg_markdown"
    assert dv.own_of("queries_fresh.json") == "id_reg_markdown"
    assert dv.own_of("sets/calibration/at_ris.train.json") == "at_ris"
    assert dv.own_of("id_reg_markdown.train.json") == "id_reg_markdown"


def test_simulate_counts_own_corpus_searched_and_skips_off_topic() -> None:
    rows = [
        {"set": "a", "own": "x", "domains": [{"domain": "x"}, {"domain": "y"}]},
        {"set": "a", "own": "y", "domains": [{"domain": "x"}, {"domain": "y"}]},
        {"set": "a", "own": None, "domains": [{"domain": "x"}]},
    ]
    top1 = dv.simulate(rows, lambda ds: [d["domain"] for d in ds[:1]])
    top2 = dv.simulate(rows, lambda ds: [d["domain"] for d in ds[:2]])
    assert top1 == {"a": [1, 2]}
    assert top2 == {"a": [2, 2]}


def test_a_cut_off_run_resumes_without_asking_again() -> None:
    cases = dv.cases(SET)
    asked: list[str] = []

    def stub(query: str) -> list[dict]:
        asked.append(query)
        return [{"domain": "uk_legislation", "serves": True}]

    real = dv.verdicts
    dv.verdicts = stub
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "out.jsonl"
        done = [{"id": c["id"], "set": SET} for c in cases[:-2]]
        out.write_text("".join(json.dumps(r) + "\n" for r in done), encoding="utf-8")
        argv = sys.argv
        sys.argv = ["domain_verdicts.py", str(out), SET, "--clients", "2"]
        try:
            dv.main()
        finally:
            sys.argv, dv.verdicts = argv, real
        rows = [json.loads(line) for line in out.read_text("utf-8").splitlines()]
    assert sorted(asked) == sorted(c["query"] for c in cases[-2:])
    assert len(rows) == len(cases)
    new = rows[-2:]
    assert {r["id"] for r in new} == {c["id"] for c in cases[-2:]}
    assert all("query" not in r and r["own"] == "uk_legislation" for r in new)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok {name}")
