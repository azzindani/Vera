"""`ab_engines.tally`: what counts as identical, found and refused."""

from __future__ import annotations

from ab_engines import tally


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


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok {name}")
