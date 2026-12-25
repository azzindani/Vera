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


def a_grouped_reply_is_one_list_a_collection() -> None:
    assert [len(x) for x in grouped(MINUTES + STATUTES)] == [3, 2]
    assert rank(MINUTES, {"k2"}) == 2 and rank(MINUTES, {"zz"}) == 999


if __name__ == "__main__":
    for test in (an_unmeasured_result_read_as_zero_holds_back_its_list, each_rule_places_it_by_what_it_takes_it_for,
                 a_grouped_reply_is_one_list_a_collection):
        test()
        print(f"  ok   {test.__name__}")
    print("all passed")
