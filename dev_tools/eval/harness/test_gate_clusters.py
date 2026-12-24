"""The replayed selection of `gate_clusters.py`: which domains, and what each gate reads."""

from __future__ import annotations

from gate_clusters import MB_A_VECTOR, names, nearest, pick, read_mb, rules


def dom(name: str, sims: list[float], **k) -> dict:
    clusters = [[i, 0.6 - i / 100, s, 300] for i, s in enumerate(sims)]
    d = {"domain": name, "serves": True, "holds": True, "lexical": 0.4, "same_language": False, "baseline": 0.7}
    return d | {"named": False, "when_named": False, "clusters": clusters} | k


def near(rows: list[dict], width: int = 12) -> dict[str, float]:
    return {r["domain"]: nearest(r, width) for r in rows}


def test_a_narrower_gate_sees_only_the_nearest_centroids_clusters() -> None:
    a = dom("a", [0.60, 0.61, 0.75])
    assert nearest(a, 1) == 0.60 and nearest(a, 2) == 0.61 and nearest(a, 12) == 0.75


def test_the_holding_domains_come_first_then_the_named_then_the_close() -> None:
    rows = [dom("far", [0.50]), dom("best", [0.70]), dom("close", [0.67]), dom("named", [0.40], named=True)]
    assert pick(rows, near(rows)) == ["best", "named", "close"]
    rows.append(dom("empty", [0.90], holds=False))
    assert pick(rows, near(rows))[0] == "best"


def test_the_language_and_the_baseline_move_a_domain() -> None:
    rows = [dom("big", [0.70], baseline=0.82), dom("own", [0.66], baseline=0.66, same_language=True)]
    assert pick(rows, near(rows)) == ["own"]


def test_a_question_no_gate_serves_is_searched_nowhere() -> None:
    rows = [dom("a", [0.7], serves=False)]
    assert pick(rows, near(rows)) == []


def test_a_gate_ranked_too_low_to_be_read_in_full_may_still_find_the_question_legal() -> None:
    rows = [dom("best", [0.7], serves=False), dom("low", [0.4])]
    assert pick(rows, {"best": 0.7}) == ["best"]


def test_two_steps_read_a_named_domain_in_full_wherever_it_ranks() -> None:
    rows = [dom(f"d{i}", [0.7 - i / 100] * 12) for i in range(9)] + [dom("named", [0.1] * 12, named=True, holds=False)]
    near_, width = rules(rows)["1 clusters, then 12 in the best 6"]
    assert width["named"] == 12 and width["d5"] == 12 and width["d6"] == 1 and "d6" not in near_


def test_a_domain_searched_only_when_named_is_read_by_the_served_gate_alone() -> None:
    rows = [dom("a", [0.7] * 12), dom("case_law", [0.9] * 12, when_named=True)]
    all_ = rules(rows)
    served, width = all_["served: 12 clusters, all domains"]
    assert "case_law" not in served and width["case_law"] == 12
    assert "case_law" not in all_["12 clusters"][1]


def test_a_searched_domain_is_read_at_full_width_once() -> None:
    rows = [dom("a", [0.7] * 12), dom("b", [0.5] * 12)]
    assert round(read_mb(rows, {"a": 2, "b": 2}, ["a"]) / MB_A_VECTOR) == 300 * (12 + 2)


def test_a_latin_name_is_a_whole_word_and_any_other_a_substring() -> None:
    assert names("in Japan?", "Japan") and not names("Japanese law", "Japan") and names("日本の法律", "日本")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok {name}")
