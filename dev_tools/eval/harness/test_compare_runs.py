"""`compare_runs`: which questions count as moved."""

from __future__ import annotations

from compare_runs import moved, recall


def test_a_rank_that_stays_within_its_cut_off_has_not_moved() -> None:
    old = {"a": {"rank": 1}, "b": {"rank": 5}, "c": {"rank": 25}, "d": {"rank": 40}, "off": {"refused": True}}
    new = {"a": {"rank": 4}, "b": {"rank": 6}, "c": {"rank": None}, "d": {"rank": None}, "off": {"refused": False}}
    assert moved(old, new) == [("b", 5, 6), ("c", 25, None)]


def test_recall_counts_every_question() -> None:
    assert recall([1, 10, None, 25]) == [25.0, 50.0, 50.0, 50.0, 75.0]


def test_runs_of_other_questions_are_not_compared() -> None:
    try:
        moved({"a": {"rank": 1}}, {"b": {"rank": 1}})
    except SystemExit:
        return
    raise AssertionError("two question sets compared as one")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok {name}")
