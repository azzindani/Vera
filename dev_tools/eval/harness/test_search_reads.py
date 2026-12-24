"""`search_reads.spent`: what is counted between two snapshots."""

from __future__ import annotations

from search_reads import spent


def test_domains_are_summed_and_unchanged_parts_left_out() -> None:
    before = {("a", "chunk_vectors", "table"): 10, ("b", "chunk_vectors", "table"): 5, ("a", "chunks", "table"): 7}
    after = {("a", "chunk_vectors", "table"): 14, ("b", "chunk_vectors", "table"): 11, ("a", "chunks", "table"): 7}
    parts, domains = spent(before, after)
    assert parts == {("chunk_vectors", "table"): 10} and domains == {"a": 4, "b": 6}


def test_a_table_new_since_the_first_snapshot_counts_from_zero_and_a_reset_is_no_reading() -> None:
    parts, _ = spent({("a", "t", "table"): 9}, {("a", "t", "table"): 1, ("a", "u", "table"): 3})
    assert parts == {("u", "table"): 3}


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok {name}")
