"""A set written question first: what is refused, and what a row holds · plain asserts.

    python -X utf8 dev_tools/eval/draft/test_by_label.py
"""

from __future__ import annotations

from by_label import build, faults, parse

TEXT = """# a comment
May someone born abroad become President?|art. II
I rent a flat in Umeå.|12 kap. 4 §;Lag 2, 1 §|3

How do I prune an apple tree?|-
"""


def a_line_is_a_question_its_answers_and_a_level() -> None:
    cases = parse(TEXT)
    assert [c["answers"] for c in cases] == [["art. II"], ["12 kap. 4 §", "Lag 2, 1 §"], []]
    assert [c["level"] for c in cases] == [1, 3, 1]


def a_line_without_an_answer_is_refused() -> None:
    try:
        parse("A question alone")
    except SystemExit as e:
        assert "line 1" in str(e)
    else:
        raise AssertionError("accepted")


def a_missing_label_and_copied_words_are_faults() -> None:
    case = {"query": "shall any person be eligible to that office at all?", "answers": ["art. II", "art. IX"]}
    got = faults(case, {"art. II": ["neither shall any person be eligible to that Office who"]})
    assert len(got) == 2 and "no such citation: art. IX" in got and any(g.startswith("copies 8") for g in got), got
    assert faults({"query": "Who may become President?", "answers": ["art. II"]}, {"art. II": ["No person except"]}) == []


def a_human_row_says_when_its_answer_rests_on_two_laws() -> None:
    rows = build(parse(TEXT), "x", "c", True, {"art. II": "C", "12 kap. 4 §": "A", "Lag 2, 1 §": "B"})
    assert [r["id"] for r in rows] == ["x01", "x02", "xo01"]
    assert [r.get("overlap") for r in rows] == [False, True, None]
    assert rows[2]["type"] == "out_of_domain"


if __name__ == "__main__":
    for test in (a_line_is_a_question_its_answers_and_a_level, a_line_without_an_answer_is_refused,
                 a_missing_label_and_copied_words_are_faults, a_human_row_says_when_its_answer_rests_on_two_laws):
        test()
        print(f"  ok   {test.__name__}")
    print("all passed")
