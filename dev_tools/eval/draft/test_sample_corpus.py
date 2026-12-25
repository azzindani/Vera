"""What a sample takes from one document, and the configs it reads · plain asserts.

    python dev_tools/eval/draft/test_sample_corpus.py
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from sample_corpus import take

HERE = Path(__file__).resolve().parent
ROWS = [("c1", "d1", "§ 1"), ("c2", "d1", "§ 2"), ("c3", "d1", "§ 2"), ("c4", "d2", "§ 1")]


def one_clause_a_document_by_default() -> None:
    assert [r[0] for r in take(ROWS, 9, Counter())] == ["c1", "c4"]


def several_of_one_large_document_and_no_citation_twice() -> None:
    seen: Counter[str] = Counter()
    assert [r[0] for r in take(ROWS, 9, seen, 3)] == ["c1", "c2", "c4"]
    # The count holds over the whole set: a later type takes no more than what is left.
    more = [("c5", "d1", "§ 3"), ("c6", "d1", "§ 4")]
    assert [r[0] for r in take(more, 9, seen, 3)] == ["c5"]


def every_config_names_its_corpus_and_its_markers_are_regular_expressions() -> None:
    for path in sorted(HERE.glob("corpus_*.json")):
        cfg = json.loads(path.read_text(encoding="utf-8"))
        assert path.stem == f"corpus_{cfg['corpus']}", path.name
        for name, t in cfg["types"].items():
            # Postgres writes a word's edges \m and \M where Python writes \b.
            re.compile(t["marker"].replace("\\m", "\\b").replace("\\M", "\\b"))
            assert t["n"] > 0, (path.name, name)


if __name__ == "__main__":
    for test in (one_clause_a_document_by_default,
                 several_of_one_large_document_and_no_citation_twice,
                 every_config_names_its_corpus_and_its_markers_are_regular_expressions):
        test()
        print(f"  ok   {test.__name__}")
    print("all passed")
