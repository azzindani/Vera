"""The merge rules `merge_sim.py` replays · plain asserts.

    python -X utf8 dev_tools/eval/studies/test_merge_sim.py
"""

from __future__ import annotations

from merge_sim import grouped, merge, rank


def lst(domain: str, *results: tuple) -> list[dict]:
    return [{"id": i, "domain": domain, "dense": d, "true": t} for i, d, t in results]


# The minutes hold a keyword match (never measured) before two near results.
MINUTES = lst("jp_kokkai", ("k1", 0.0, 0.50), ("k2", 0.75, 0.0), ("k3", 0.74, 0.0))
STATUTES = lst("jp_egov", ("e1", 0.62, 0.0), ("e2", 0.45, 0.0))


def ids(rule: str) -> list[str]:
    return [r["id"] for r in merge([MINUTES, STATUTES], rule)]


def an_unmeasured_result_read_as_zero_holds_back_its_list() -> None:
    assert ids("zero") == ["e1", "e2", "k1", "k2", "k3"]


def each_rule_places_it_by_what_it_takes_it_for() -> None:
    assert ids("next") == ["k1", "k2", "k3", "e1", "e2"]
    assert ids("true") == ["e1", "k1", "k2", "k3", "e2"]
    assert ids("aside") == ["k2", "k3", "e1", "e2", "k1"]
    assert ids("named") == ids("next")


def guidance_is_set_back_and_the_law_is_not() -> None:
    manual = lst("uk_hmrc", ("g1", 0.70, 0.0), ("g2", 0.66, 0.0))
    act = lst("uk_legislation", ("a1", 0.67, 0.0), ("a2", 0.60, 0.0))
    order = lambda rule: [r["id"] for r in merge([manual, act], rule)]  # noqa: E731
    assert order("zero") == ["g1", "a1", "g2", "a2"]
    assert order("back:0.04") == ["a1", "g1", "g2", "a2"]
    assert order("near:0.04") == order("back:0.04")
    far = lst("uk_legislation", ("a1", 0.64, 0.0))
    assert [r["id"] for r in merge([manual, far], "near:0.06")] == ["g1", "g2", "a1"], "the manual alone answers"
    more = lst("uk_hmrc", ("g1", 0.9, 0.0), ("g2", 0.8, 0.0), ("g3", 0.7, 0.0), ("g4", 0.7, 0.0))
    assert [r["id"] for r in merge([more, act], "row:2")] == ["g1", "g2", "a1", "g3", "g4", "a2"]
    assert [r["id"] for r in merge([more], "row:1")] == ["g1", "g2", "g3", "g4"]


def a_grouped_reply_is_one_list_a_collection() -> None:
    assert [len(x) for x in grouped(MINUTES + STATUTES)] == [3, 2]
    assert rank(MINUTES, {"k2"}) == 2 and rank(MINUTES, {"zz"}) == 999


if __name__ == "__main__":
    for test in (an_unmeasured_result_read_as_zero_holds_back_its_list, each_rule_places_it_by_what_it_takes_it_for,
                 guidance_is_set_back_and_the_law_is_not, a_grouped_reply_is_one_list_a_collection):
        test()
        print(f"  ok   {test.__name__}")
    print("all passed")
