"""Tests for `advisory.py` · plain asserts, no database, no test runner.

    python dev_tools/eval/advisory/test_advisory.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from advisory import LEVELS, SETS, _issues, coverage, harvest, pick, provisions, tagged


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


def test_the_levelled_set_names_each_label_corpus_and_climbs_one_to_five() -> None:
    qs = _issues(LEVELS)
    assert sorted({q["level"] for q in qs}) == [1, 2, 3, 4, 5]
    assert len({q["id"] for q in qs}) == len(qs)
    for q in qs:
        got = provisions(q, None)
        assert got and all(c and i for c, i in got), q["id"]
        assert q["corpora"] == sorted({c for c, _ in got}) and q["label_provisions"] == len(got)
        # ! L1-L3 stay in one corpus and a comparison spans two; a choice of law may be
        # answered by EU law alone (social security across two Member States).
        if q["level"] <= 3:
            assert len(q["corpora"]) == 1, q["id"]
        if q["level"] == 4:
            assert len(q["corpora"]) > 1, q["id"]
    assert provisions({"answer_identifiers": ["s. 1"]}, "uk") == [("uk", "s. 1")]


def test_harvest_pairs_one_question_per_turn_and_refuses_to_guess_two() -> None:
    import json
    import tempfile

    a, b, c = "a" * 32, "b" * 32, "c" * 32

    def user(text):
        return {"type": "user", "message": {"content": text}}

    def tool(name):
        return {"type": "assistant", "message": {"content": [{"type": "tool_use", "name": f"mcp__vera__{name}"}]}}

    def says(text):
        return {"type": "assistant", "message": {"content": [{"type": "text", "text": text}]}}

    queued = {"attachment": {"type": "queued_command", "prompt": "Q3 footer"}}
    lines = [user("Q1 footer"), tool("search_knowledge"), tool("read_chunk"), tool("search_knowledge"),
             says(f"one\nCITED: {a}"), user("Q2 footer"), queued, tool("search_knowledge"),
             says(f"two\nCITED: {b}, {c}")]  # fmt: skip
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "t.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
        (d / "s.json").write_text(json.dumps([{"id": f"q{i}", "question": f"Q{i}"} for i in (1, 2, 3)]))
        harvest(d / "t.jsonl", d / "s.json", d / "run.jsonl")
        rows = [json.loads(x) for x in (d / "run.jsonl").read_text(encoding="utf-8").splitlines()]
        assert rows == [{"id": "q1", "answer": "one", "cited": [a], "searches": 2, "reads": 1}]
        harvest(d / "t.jsonl", d / "s.json", d / "run.jsonl")  # appends only what the run lacks
        assert len((d / "run.jsonl").read_text(encoding="utf-8").splitlines()) == 1


def test_tagged_answers_split_by_their_tag_and_need_a_cited_line() -> None:
    a, b = "a" * 32, "b" * 32
    text = f"intro\n**ANSWER q1**\nFirst.\nCITED: {a}\n\nANSWER q2\nSecond, no ids yet.\nANSWER q3\nThird.\nCITED: {b}, {a}"
    assert tagged(text) == [("q1", "First.", [a]), ("q3", "Third.", [b, a])]


def test_harvest_reads_an_answer_by_its_linked_citations() -> None:
    import json
    import tempfile

    a, b = "a" * 32, "b" * 32
    result = {"results": [{"id": a, "source": {"citation": "Employment Rights Act 1996 s. 111"},
                           "refers_to": [{"id": b, "citation": "Employment Rights Act 1996 s. 207B"}]}]}  # fmt: skip
    lines = [
        {"type": "user", "message": {"content": "You are an advisor."}},
        {"type": "user", "message": {"content": "Q1"}},
        {"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "mcp__vera__search_knowledge"}]}},
        {"type": "user", "message": {"content": [{"type": "tool_result", "content": [{"type": "text", "text": json.dumps(result)}]}]}},
        {"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "mcp__vera__read_chunk", "input": {"id": b}}]}},
        {"type": "assistant", "message": {"content": [{"type": "text", "text": "Rule: six months ([Employment Rights Act 1996 s. 111](https://x/18)), clock stopped by ACAS ([Employment Rights Act 1996 s. 207B](https://x/18))." + " Applied to you." * 30}]}},
        {"type": "assistant", "message": {"content": [{"type": "text", "text": "Search 2 found [Housing Act 2004 s. 214](https://x/34)."}]}},
        {"type": "user", "message": {"content": "Q2"}},
    ]  # fmt: skip
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "t.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
        (d / "s.json").write_text(json.dumps([{"id": f"q{i}", "question": f"Q{i}"} for i in (1, 2)]))
        harvest(d / "t.jsonl", d / "s.json", d / "run.jsonl")
        rows = [json.loads(x) for x in (d / "run.jsonl").read_text(encoding="utf-8").splitlines()]
        assert rows == [{"id": "q1", "answer": rows[0]["answer"], "cited": [a, b],
                         "searches": 1, "reads": 1, "refers_to_reads": 1}]  # fmt: skip

def test_a_session_asked_in_turns_survives_a_recap_a_refusal_and_any_link_form() -> None:
    """One question per turn in a long session: a compaction recap quotes earlier questions
    and must not end the live turn; a refusal is an answer citing nothing, ✗ a turn that
    swallows the next question; `hf://` and `[text][ref]` links are links."""
    import json
    import tempfile

    a, b = "a" * 32, "b" * 32
    result = {"results": [{"id": a, "source": {"citation": "UU 1/1974 Pasal 7", "url": "hf://d/UU_1_1974.md"}},
                          {"id": b, "source": {"citation": "Code civil, art. 9", "url": "https://legi/cc"}}]}  # fmt: skip
    pad = " Applied." * 60
    lines = [
        {"type": "user", "message": {"content": "Q1"}},
        {"type": "assistant", "message": {"content": [{"type": "text", "text": "I cannot answer this from Vera." + pad}]}},
        {"type": "user", "message": {"content": "Q2"}},
        {"type": "user", "message": {"content": [{"type": "tool_result", "content": [{"type": "text", "text": json.dumps(result)}]}]}},
        {"type": "user", "isCompactSummary": True, "message": {"content": "Earlier: Q1, then Q2."}},
        {"type": "assistant", "message": {"content": [{"type": "text", "text": "Age 16 ([UU 1/1974 Pasal 7](hf://d/UU_1_1974.md))." + pad}]}},
        {"type": "user", "message": {"content": "Q3"}},
        {"type": "assistant", "message": {"content": [{"type": "text", "text": "Privacy ([Code civil, art. 9][legi])." + pad + "\n\n[legi]: https://legi/cc"}]}},
    ]  # fmt: skip
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "t.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
        (d / "s.json").write_text(json.dumps([{"id": f"q{i}", "question": f"Q{i}"} for i in (1, 2, 3)]))
        harvest(d / "t.jsonl", d / "s.json", d / "run.jsonl")
        rows = {r["id"]: r["cited"] for r in map(json.loads, (d / "run.jsonl").read_text(encoding="utf-8").splitlines())}
        assert rows == {"q1": [], "q2": [a], "q3": [b]}


def test_a_kept_result_printed_in_cp1252_is_read_and_utf8_stays_utf8() -> None:
    import tempfile

    from advisory import _read

    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "r.txt"
        f.write_bytes("Artículo 94 · § 13".encode("cp1252"))
        assert _read(f) == "Artículo 94 · § 13"
        f.write_bytes("所得税法 Artículo".encode())
        assert _read(f) == "所得税法 Artículo"


def test_a_section_reads_the_same_across_languages() -> None:
    from advisory import section

    pairs = [("地方税法第三十七条の二", "第37条の2"), ("土地法第73-1條", "土地法第 73-1 條"), ("§ 850c ZPO", "ZPO § 850c Abs. 3"),
             ("Art. 1 § 20 Angestelltengesetz", "Angestelltengesetz Art. 1 § 20 Abs. 2"),
             ("LOV-1997-02-28-19 § 8-34", "folketrygdloven § 8-34"), ("Ley 49/1960, Artículo diecisiete", "art. 17"),
             ("Code du travail, art. L1237-11", "art. L1237-11"), ("E-15, s. 240", "E-15, s. 240(2.1)")]  # fmt: skip
    for cite, link in pairs:
        assert section(cite) == section(link) is not None, (cite, link)
    assert section("地方税法附則第七条") != section("地方税法第七条")
    assert section("art. 438.5 LEC") == "438.5"  # on_page falls back to 438 when only it is on the page


def test_a_supplementary_article_does_not_hide_the_laws_own() -> None:
    from advisory import linked, section

    law, own, extra = "https://laws.e-gov.go.jp/law/1", "a" * 32, "b" * 32
    assert section("育児休業法附則（令和三年六月九日法律第五八号）第五条") == "附則5"
    cites = {"育児休業法第五条": own, "育児休業法附則（令和三年六月九日法律第五八号）第五条": extra}
    pages = {c: {law} for c in cites}
    assert linked(f"[育介法第5条]({law})", cites, pages) == [own]


def test_a_law_linked_over_a_list_and_a_link_naming_two_articles_cite_each() -> None:
    from advisory import linked

    toys, reach, tax = "https://eu/toys", "https://eu/reach", "https://jp/tax"
    cites = {"Directive 2009/48/EC, Article 4": "a" * 32, "Directive 2009/48/EC, Article 10": "b" * 32,
             "Regulation (EC) No 1907/2006, Article 6": "c" * 32, "Regulation (EC) No 1907/2006, Article 10": "d" * 32,
             "地方税法第三十七条の二": "e" * 32, "地方税法第三百十四条の七": "f" * 32}  # fmt: skip
    pages = {c: {toys if "2009" in c else reach if "1907" in c else tax} for c in cites}
    listed = f"**Duties** ([Directive 2009/48/EC]({toys}))\n- Keep files (Art. 4).\n- Be safe (Art. 10).\n" \
             f"**Chemicals** ([REACH, Regulation 1907/2006]({reach}))\n- Register (Art. 6)."
    assert linked(listed, cites, pages) == ["a" * 32, "b" * 32, "c" * 32]  # ✗ REACH's own Article 10
    assert set(linked(f"[地方税法第37条の2、第314条の7]({tax})", cites, pages)) == {"e" * 32, "f" * 32}


def test_an_annex_is_not_the_article_of_its_number_and_both_saved_wordings_are_known() -> None:
    from advisory import PERSISTED, section

    assert section("Regulation (EC) No 1907/2006, Annex XVII, Appendix 6") == "annex 6"
    assert section("Regulation (EC) No 1907/2006, Article 6") == "6"
    for said in ("Full output saved to: C:\\\\x\\\\a.txt\nPreview", "Output has been saved to C:\\\\x\\\\a.txt.\nFormat"):
        assert PERSISTED.search(said).group(1) == "C:\\\\x\\\\a.txt"


def test_a_schedule_section_is_told_from_the_laws_own() -> None:
    from advisory import linked

    url = "https://www.elegislation.gov.hk/hk/cap112"
    cites = {"Cap. 112 s. 2": "own", "Cap. 112 Sch. 8B s. 2": "sch"}
    pages = {c: url for c in cites}
    assert linked(f"[Sch. 8B s. 2]({url})", cites, pages) == ["sch"]
    assert linked(f"[s. 2]({url})", cites, pages) == []  # both end so: ✗ a guess


def test_the_audit_finds_outside_sources_leaks_and_refusals() -> None:
    from advisory import audit_entries

    def use(i, name, **inp):
        return {"type": "assistant", "message": {"content": [{"type": "tool_use", "id": i, "name": name, "input": inp}]}}

    def reply(i, text):
        return {"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": i, "content": text}]}}

    def ask(text):
        return {"type": "user", "message": {"content": text}}

    search = "mcp__vera__search_knowledge"
    got = audit_entries([
        ask("Is A allowed?"), use("1", search), reply("1", "at capacity"),
        use("2", search), reply("2", "this corpus does not appear to cover the question"),
        ask("Is B allowed?"), use("3", search), reply("3", "{}"), use("4", "WebSearch", query="B"),
        use("5", "Read", file_path="C:/Github/Vera/dev_tools/eval/sets/human/human_x.json"),
    ], {"Is A allowed?": "a", "Is B allowed?": "b"})  # fmt: skip
    assert got["asked"] == ["a", "b"] and got["refused"] == ["a"]
    assert (got["searches"], got["capacity"]) == (3, 1)
    assert got["outside"] == {"b": ["WebSearch"]} and got["leaks"] == [("b", "Read")]


def test_a_plural_link_cites_each_article() -> None:
    from advisory import linked, named

    url = "https://www.boe.es/buscar/act.php?id=BOE-A-1889-4763"
    cites = {f"Real Decreto de 24 de julio de 1889, Artículo {n}": str(n) for n in (848, 849)}
    pages = {c: url for c in cites}
    assert set(linked(f"[Código Civil, Artículos 848 y 849]({url})", cites, pages)) == {"848", "849"}
    assert named("§ 131 AktG, Abs. 1") == []
    assert named("Artículo 5, 2") == []  # one article and its paragraph, ✗ two


def test_an_exact_match_gives_its_citation() -> None:
    import json

    from advisory import _seen

    reply = json.dumps({"exact_matches": [{"id": "a" * 32, "matched_on": "article Localism Act 2011 s. 88"}], "results": []})
    entry = {"message": {"content": [{"type": "tool_result", "content": [{"type": "text", "text": reply}]}]}}
    assert _seen(entry)[0] == {"Localism Act 2011 s. 88": "a" * 32}


def test_a_result_the_agent_reprinted_is_an_exact_fallback_only() -> None:
    from advisory import linked

    printed = {"Ley 35/2006, Art?culo 38": "a", "§ 1": "b"}
    assert linked("[Ley 35/2006, Artículo 38](https://boe/x)", {}, {}, printed) == ["a"]
    assert linked("[§ 1 Abs. 2 BGB](https://g/bgb)", {}, {}, printed) == []  # ✗ contained in a longer link


def test_a_shortened_link_resolves_by_its_page_and_section() -> None:
    from advisory import linked

    cites = {"Trade Union and Labour Relations (Consolidation) Act 1992 s. 188": "a",
             "Trade Union and Labour Relations (Consolidation) Act 1992 s. 188A": "b",
             "Employment Rights Act 1996 s. 23": "c", "Renters\u2019 Rights Act 2025 s. 2": "d"}  # fmt: skip
    pages = {"Trade Union and Labour Relations (Consolidation) Act 1992 s. 188": "https://l/1992/52",
             "Trade Union and Labour Relations (Consolidation) Act 1992 s. 188A": "https://l/1992/52",
             "Employment Rights Act 1996 s. 23": "https://l/1996/18"}  # fmt: skip
    text = ("[TULRCA 1992 s. 188](https://l/1992/52), [s. 188A](https://l/1992/52), "
            "[s. 23(3A)](https://l/1996/18), [Renters' Rights Act 2025 s. 2](https://l/2025/26), "
            "[s. 99](https://l/1996/18)")  # fmt: skip
    assert linked(text, cites, pages) == ["a", "b", "c", "d"]
    cfr = {"29 CFR 531.50": "e", "29 CFR 531.54": "f"}
    on = {c: "https://g/cfr" for c in cfr}
    assert linked("[531.50](https://g/cfr), [531.54(b)](https://g/cfr)", cfr, on) == ["e", "f"]


def test_a_section_after_two_laws_is_the_one_that_has_it() -> None:
    from advisory import linked

    cites = {"SOR/2019-150, s. 19": "a", "C-10.4, s. 85.04": "b", "SOR/2019-150, s. 1": "c", "C-10.4, s. 1": "d"}
    pages = {c: "https://l/reg" if c.startswith("SOR") else "https://l/act" for c in cites}
    text = "The regulations are [SOR/2019-150](https://l/reg) and the Act is [C-10.4](https://l/act): $700 (s. 19), complain (s. 85.04), see s. 99."
    assert linked(text, cites, pages) == ["a", "b"]
    assert linked(text + " Also s. 1.", cites, pages) == ["a", "b", "d"]  # both have it: the nearer law


def test_a_read_without_a_citation_gives_its_page_to_the_provision_it_is() -> None:
    import json

    from advisory import _seen, linked

    chunk = "a" * 32
    read = {"id": chunk, "body": "§ 39. (1) …", "source": {"title": "2022-09-21", "url": "https://ris/39.xml"}}
    _, _, pages = _seen({"message": {"content": [{"type": "tool_result", "content": json.dumps(read)}]}})
    cites = {"§ 39 Gewerbeordnung 1994": chunk, "§ 16 Gewerbeordnung 1994": "b" * 32}
    text = "[Gewerbeordnung 1994, § 39 Abs. 1](https://ris/39.xml), [§ 16 Abs. 1](https://ris/39.xml)"
    assert linked(text, cites, pages) == [chunk]  # ✗ § 16, which that page is not


def test_a_quoted_link_resolves_by_the_section_written_after_it() -> None:
    from advisory import linked

    cites = {"Housing Act 2004 s. 213": "a", "Housing Act 2004 s. 214": "b", "29 CFR 531.56": "c"}
    pages = {"Housing Act 2004 s. 213": "https://l/2004/34", "Housing Act 2004 s. 214": "https://l/2004/34",
             "29 CFR 531.56": "https://g/cfr"}  # fmt: skip
    text = ("- A deposit must be [dealt with by a scheme](https://l/2004/34) (s. 213(1)), and see s. 214.\n"
            "- A tenant can [apply to the county court](https://l/2004/34) if not (s. 214(1)(a)).\n"
            "- Only [more than $30 a month](https://g/cfr) (§ 531.56(a)); [no section](https://l/2004/34) here.\n"
            "- [s. 56](https://g/cfr) is not 531.56.")  # fmt: skip
    assert linked(text, cites, pages) == ["a", "b", "c"]


def test_a_case_in_rounds_is_scored_per_round_and_a_request_to_quote_ends_the_turn() -> None:
    import json
    import tempfile

    from advisory import harvest, round_labels

    link = "[Act s. {}](https://l/act) " + "x" * 400
    case = [{"id": "uk_1", "corpus": "uk_legislation", "rounds": [
        {"kind": "question", "text": "May I?", "labels": ["Act s. 1"]},
        {"kind": "followup", "text": "And then?", "labels": ["Act s. 2"]},
        {"kind": "quote", "text": "Quote me the sections.", "labels": ["Act s. 1", "Act s. 2"]}]}]  # fmt: skip

    def user(text: str) -> dict:
        return {"type": "user", "message": {"content": [{"type": "text", "text": text}]}}

    def says(text: str) -> dict:
        return {"type": "assistant", "message": {"content": [{"type": "text", "text": text}]}}

    found = {"results": [{"id": c * 32, "source": {"citation": f"Act s. {n}", "page": "https://l/act"}} for c, n in (("a", 1), ("b", 2), ("c", 3))]}
    result = {"type": "user", "message": {"content": [{"type": "tool_result", "content": [{"type": "text", "text": json.dumps(found)}]}]}}
    turns = [user("May I?"), result, says(link.format(1)), user("And then?"), says(link.format(2)),
             user("Quote me the sections."), says(link.format(3))]  # fmt: skip
    with tempfile.TemporaryDirectory() as d:
        t, f, run = Path(d) / "t.jsonl", Path(d) / "rounds.json", Path(d) / "run.jsonl"
        t.write_text("\n".join(json.dumps(x) for x in turns), encoding="utf-8")
        f.write_text(json.dumps(case), encoding="utf-8")
        harvest(t, f, run)
        rows = {r["id"]: r["cited"] for r in map(json.loads, run.read_text(encoding="utf-8").splitlines())}
        assert rows == {"uk_1.1": ["a" * 32], "uk_1.2": ["b" * 32]}  # ✗ s. 3, quoted after them
        assert round_labels(f)["uk_1.2"] == ("uk_legislation", {"answer_identifiers": ["Act s. 2"], "kind": "followup"})


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok {name}")
