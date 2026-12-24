"""python dev_tools/eval/advisory/test_quotes.py"""

from __future__ import annotations

import json

from quotes import judge, passages, replies

LAW = "(1) Der Widerspruch ist binnen eines Monats, nachdem der Verwaltungsakt bekanntgegeben worden ist, schriftlich einzureichen."
JP = "株主総会等の決議の日から三箇月以内に、訴えをもって当該決議の取消しを請求することができる。"


def test_a_block_quote_is_verbatim_whatever_its_markdown_and_line_breaks() -> None:
    answer = "Hier der Wortlaut:\n\n> **(1)** Der Widerspruch ist binnen eines Monats, nachdem der Verwaltungsakt\n> bekanntgegeben worden ist, schriftlich einzureichen.\n"
    j = judge(answer, {"§ 84 SGG": LAW}, [])
    assert (j["passages"], j["wrong"]) == (2, [])
    assert j["covered"]["§ 84 SGG"] > 0.95


def test_a_paraphrase_in_quotation_marks_is_not_the_text() -> None:
    answer = "§ 84: „Der Widerspruch muss innerhalb von einem Monat schriftlich eingelegt werden.“"
    j = judge(answer, {"§ 84 SGG": LAW}, [])
    assert len(j["wrong"]) == 1 and j["covered"]["§ 84 SGG"] == 0


def test_a_changed_number_is_not_the_text() -> None:
    j = judge(f"> {LAW.replace('eines Monats', 'zweier Monate')}", {"§ 84 SGG": LAW}, [])
    assert len(j["wrong"]) == 1


def test_a_passage_cut_with_an_ellipsis_is_its_parts() -> None:
    answer = "“Der Widerspruch ist binnen eines Monats, […] bekanntgegeben worden ist, schriftlich einzureichen.”"
    j = judge(answer, {"§ 84 SGG": LAW}, [])
    assert (j["passages"], j["wrong"]) == (2, []) and 0 < j["covered"]["§ 84 SGG"] < 0.95


def test_a_provision_the_labels_lack_may_be_quoted_from_what_vera_returned() -> None:
    other = "Die regelmäßige Verjährungsfrist beträgt drei Jahre."
    assert judge(f"> {other}", {"§ 84 SGG": LAW}, [other])["wrong"] == []
    assert judge(f"> {other}", {"§ 84 SGG": LAW}, [])["wrong"] == [other]


def test_short_terms_and_cjk() -> None:
    assert passages('the “general prohibition” applies') == []
    j = judge(f"会社法第八百三十一条「{JP}」", {"会社法第八百三十一条": JP}, [])
    assert (j["passages"], j["wrong"]) == (1, []) and j["covered"]["会社法第八百三十一条"] == 1.0


def test_short_lines_of_a_block_quote_complete_a_provision_but_are_not_judged() -> None:
    law = "The carrier must provide compensation equal to the sum of (a) the fees paid; and (b) the amount due."
    answer = "> The carrier must provide compensation equal to the sum of\n> (a) the fees paid; and\n> (b) the amount due.\n> s. 23"
    j = judge(answer, {"s. 23": law}, [])
    assert (j["passages"], j["wrong"]) == (1, []) and j["covered"]["s. 23"] == 1.0


def test_a_section_number_set_before_a_passage_is_a_label_and_a_changed_word_stays_wrong() -> None:
    assert judge(f"> **84.1** {LAW}", {"§ 84 SGG": LAW}, [])["wrong"] == []
    assert len(judge(f"> **84.1** {LAW.replace('schriftlich', 'formlos')}", {"§ 84 SGG": LAW}, [])["wrong"]) == 1


def test_the_paragraphs_above_a_passage_are_a_label_and_a_changed_word_stays_wrong() -> None:
    law = "(2) Denial. If the director denies the joint petition, he or she shall provide written notice."
    assert judge(f"> (d){law}", {"8 CFR 216.4": law}, [])["wrong"] == []
    assert len(judge(f"> (d){law.replace('shall', 'may')}", {"8 CFR 216.4": law}, [])["wrong"]) == 1
    assert len(judge(f"> (d){law.replace('(2)', '(3)')}", {"8 CFR 216.4": law}, [])["wrong"]) == 1


def test_a_footnote_mark_inside_a_stored_sentence_is_no_word() -> None:
    law = "sent since the commencement date^# of section 430, a reference to the accounts"
    assert judge("> " + law.replace("^#", ""), {"Cap. 622 s. 500": law}, [])["wrong"] == []


def test_only_the_quote_round_is_read_and_for_its_own_case() -> None:
    def case(i, q):
        return {"id": i, "corpus": "x", "rounds": [{"kind": "question", "text": q}, {"kind": "quote", "text": "Quote it."}]}

    def say(role, text):
        return {"type": role, "message": {"content": [{"type": "text", "text": text}]}}

    result = {"type": "user", "message": {"content": [{"type": "tool_result", "content": [{"type": "text", "text": json.dumps({"body": "B"})}]}]}}
    entries = [say("user", "Is A allowed?"), say("assistant", "summary A"), say("user", "Quote it."), result,
               say("assistant", "> text A"), say("user", "Is B allowed?"), say("assistant", "summary B"),
               say("user", "Quote it."), say("assistant", "> text B")]  # fmt: skip
    got, seen = replies(entries, [case("a", "Is A allowed?"), case("b", "Is B allowed?")])
    assert got == {"a": "\n> text A", "b": "\n> text B"} and seen == ["B"]


def test_a_list_dash_and_an_article_with_its_paragraph_are_labels_and_a_changed_word_is_not():
    law = {"a": "(b) give a guarantee or provide security in connection with a loan made by any person to a director."}
    said = "> - (b) give a guarantee or provide security in connection with a loan made by any person to a director."
    assert judge(said, law, [])["wrong"] == []
    assert len(judge(said.replace("give", "grant"), law, [])["wrong"]) == 1
    law = {"a": "(2) In the case of delay, the complaint must be made at the latest within twenty-one days."}
    said = "> **31(2)** In the case of delay, the complaint must be made at the latest within twenty-one days."
    law = {"a": law["a"][4:]}
    assert judge(said, law, [])["wrong"] == []
    assert len(judge(said.replace("twenty-one", "thirty"), law, [])["wrong"]) == 1


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok {name}")
