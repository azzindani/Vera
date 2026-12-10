"""Tests for `advisory.py` · plain asserts, no database, no test runner.

    python dev_tools/eval/advisory/test_advisory.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from advisory import SETS, _issues, coverage, pick  # noqa: E402


def test_pick_is_even_deterministic_and_holdout_first() -> None:
    cases = [{"id": f"x{i:03d}", "holdout": i % 4 == 0} for i in range(40)]
    a, b = pick(cases, 6), pick(cases, 6)
    assert a == b and len(a) == 6
    assert a[0]["holdout"] is True
    assert len({c["id"] for c in a}) == 6
    assert pick(cases[:3], 6) == sorted(cases[:3], key=lambda q: (not q["holdout"], q["id"]))


def test_coverage_counts_provisions_with_a_cited_chunk_and_skips_unresolved() -> None:
    labels = [{"a", "b"}, {"c"}, set()]
    assert coverage({"b", "z"}, labels) == (1, 2)
    assert coverage(set(), labels) == (0, 2)
    assert coverage({"a", "c"}, labels) == (2, 2)


def test_the_scenarios_carry_no_label() -> None:
    for name in SETS:
        for q in pick(_issues(name), 12):
            assert q["query"] and q["answer_identifiers"]
    import json

    path = Path(__file__).parent / "scenarios.json"
    for s in json.loads(path.read_text(encoding="utf-8")):
        assert set(s) == {"id", "question"}, s


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok {name}")
