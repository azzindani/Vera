"""`ab_engines`: what counts as identical, found and refused, and how the blocks of a speed run add up."""

from __future__ import annotations

from ab_engines import summary, tally


def row(old: list[str], new: list[str], targets: list[str], kind: str = "human") -> dict:
    return {"kind": kind, "old": old, "new": new, "targets": targets}


def test_an_order_changed_is_not_identical_and_moves_the_cut_offs_it_crosses() -> None:
    ids = [f"c{i}" for i in range(25)]
    moved = [*ids[1:7], ids[0], *ids[7:]]
    t = tally([row(ids, moved, ["c0"]), row(ids, ids, ["c24"])])["human"]
    assert (t["n"], t["same"]) == (2, 1)
    assert t["hits"] == [[1, 1, 1, 1, 2], [0, 1, 1, 1, 2]]


def test_a_refusal_finds_nothing_and_kinds_are_apart() -> None:
    t = tally([row(["a"], [], ["a"]), row([], [], [], "off-topic")])
    assert t["human"]["refused"] == [0, 1] and t["human"]["hits"][1] == [0] * 5
    assert t["off-topic"]["same"] == 1 and t["off-topic"]["refused"] == [1, 1]


def test_blocks_of_one_engine_are_pooled_and_a_refusal_has_no_latency() -> None:
    def block(engine: str, search: list, read: list, mb: float) -> dict:
        return {"engine": engine, "search": search, "read": read, "mb": mb}

    s = summary([
        block("old", [("served", 4.0), ("refused", 15.0)], [], 300.0),
        block("new", [("served", 1.0)], [("served", 0.1)], 50.0),
        block("old", [("served", 2.0), ("served", 3.0)], [], 100.0),
    ])
    assert s["old", "search"] == {"calls": {"refused": 1, "served": 3}, "p50": 3.0, "p95": 4.0, "max": 4.0, "mb": 100.0}
    assert s["new", "read"]["max"] == 0.1 and ("old", "read") not in s


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok {name}")
