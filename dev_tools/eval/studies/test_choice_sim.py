"""`choice_sim.choose` against cases worked by hand. python -X utf8 dev_tools/eval/studies/test_choice_sim.py"""

from choice_sim import JOINED, choose, names, texts


def verdict(domain, near, serves=True, holds=True):
    return {"domain": domain, "nearest_chunk": near, "lexical": 0.0, "same_language": False,
            "serves": serves, "holds": holds, "failed": False}


CONFIG = {"us_code": {"jurisdiction": ["Ohio"], "baseline": 0.0, "beside": ["us_cfr"]},
          "us_cfr": {"jurisdiction": ["Ohio"], "baseline": 0.0},
          "uk": {"jurisdiction": ["Leeds"], "baseline": 0.0},
          "court": {"jurisdiction": ["judgment"], "baseline": 0.0, "when_named": True}}
ASKED = [verdict("us_code", 0.50), verdict("us_cfr", 0.55), verdict("uk", 0.70), verdict("court", 0.90)]
REWORDED = [verdict("us_code", 0.80), verdict("us_cfr", 0.60), verdict("uk", 0.60), verdict("court", 0.90)]

# The nearest wins alone when nothing is within the margin; a court is not searched unnamed.
assert choose("my boss", ASKED, REWORDED, CONFIG) == ["uk"]
assert choose("my boss", ASKED, REWORDED, CONFIG, "rewording") == ["us_code"]
# A place is read in the question, and brings its collections in after the winner.
assert choose("my boss in Ohio", ASKED, REWORDED, CONFIG) == ["uk", "us_cfr", "us_code"]
assert choose("a judgment", ASKED, REWORDED, CONFIG)[0] == "court"
# ! A question no gate serves is refused, whatever its rewording reads like.
OFF = [dict(v, serves=False) for v in ASKED]
assert choose("a recipe", OFF, REWORDED, CONFIG, "rewording") == []
# Without a rewording every rule is the question's.
assert choose("my boss", ASKED, None, CONFIG, "rewording") == ["uk"]
# The two as one text choose as the rewording does, on the verdicts of that text.
assert choose("my boss", ASKED, REWORDED, CONFIG, "both") == ["us_code"]
assert texts("q", ["a", "b"]) == [(0, "q"), (1, "a"), (2, "b"), (JOINED, "q\na")] and texts("q", []) == [(0, "q")]
# Statutes beside the regulations, once.
CFR = [verdict("us_cfr", 0.8), verdict("us_code", 0.5), verdict("uk", 0.1), verdict("court", 0.1)]
assert choose("my boss", CFR, None, CONFIG) == ["us_cfr"]
assert choose("my boss", CFR, None, CONFIG, beside=True) == ["us_cfr", "us_code"]
assert names("in Ohio, I", "Ohio") and not names("Ohioan", "Ohio") and names("東京都の条例", "東京")
print("choice_sim: ok")
