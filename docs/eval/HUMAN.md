# HUMAN — questions as people ask them, from a citizen to an enterprise

**Status: designed; sampling built, questions being drafted.** The sets in `EVAL.md` §2 mostly ask
for one article in the words a lawyer would use. People ask differently: a worker in their
own words, a lawyer naming the statute, a company comparing countries. This is the eval
for that range, in every language Vera serves, scored so that Vera's part and the
agent's part can be told apart.

## 1. The ladder

| level | who asks | example | what a good reply holds | scored on |
|---|---|---|---|---|
| **1 · citizen** | a person, in their own words, one country | "My employer won't let me go home until I hit the target and pays no overtime. Can I report them?" | the provisions a lawyer would rest the answer on | Recall and coverage of the labelled provisions (`EVAL.md` §4) |
| **2 · professional** | names the law or the term | "Overtime limits under UU 13/2003 as amended by Cipta Kerja" | that provision | Recall (the existing article sets) |
| **3 · expert** | a situation several provisions decide together | a dismissal touching contract, severance and procedure | all of them | coverage: share of labelled provisions found |
| **4 · enterprise** | compares countries on several facets | "Where should we set up local manufacturing among Indonesia, Germany and Japan: corporate tax, foreign ownership, labour cost and severance, incentives?" | per country and facet, the provision that decides it; and *nothing* for what law does not hold | cell coverage, country coverage, abstention (§3) |

Levels 2 and 3 exist today (the article sets; the issue sets: `EVAL.md` §3). Levels 1 and
4 are what this adds.

## 2. Where the questions come from

**Drafted from law Vera holds, in every language it serves; ✗ copied from a Q&A dataset.**
A real consultation is answered from whatever law applies, and a corpus may not hold it:
`id_reg_markdown` has no UU or PP after 2017 (`max(year)`, 2026-12-13), so a lawyer's
answer citing Cipta Kerja could never be found, and the miss would be the corpus's, ✗
Vera's. Real consultations are the **example**: they show how people ask and what an
expert's answer rests on. The questions are written in that manner from a clause, or
clauses, of a corpus, so every label is in the database by construction.

| what the example shows | how the set follows it |
|---|---|
| people describe a situation, ✗ name a law ("my employer won't let me go home until I hit the target") | a question per clause, written as the person living it would ask, in the corpus's language, without the law's name or terms |
| they ask: may I, what happens if, how do I, what can I claim, who decides, how long | kinds sampled by each corpus's own markers (`draft/corpus_<c>.json`): obligation, exception, procedural, sanction, numeric, authority, definitional |
| an expert's answer often rests on more than one instrument: a law and its implementing rule, an amendment and what it amends | `overlap`: two clauses of different instruments on the same matter (`sample_corpus.py --human`); the question needs both, scored on coverage |
| a company compares countries on several facets | level 4 (§3) |

Example consulted: `Azzindani/Indonesian_Legal_QA` (hukumonline Klinik, 8,078 questions
and answers), read for its manner only; no row of it is in a set.

Sampling: `sample_corpus.py --human dev_tools/eval/human/plan.json` per corpus; drafting and
`check.py` as every set (`EVAL.md` §2).

## 3. Level 4, the enterprise question

One question, several countries, several facets. Its label is a grid:

```
question: "Local manufacturing: Indonesia, Germany or Japan? Tax, ownership, labour, incentives."
cells:
  (id_reg_markdown, corporate tax rate)       -> [chunk ids]
  (id_reg_markdown, foreign ownership limits) -> [chunk ids]
  (de_gii,          severance on dismissal)   -> [chunk ids]
  ...
  (any,             skilled-labour supply)    -> out_of_scope
```

- **cell coverage**: the share of answerable cells with a labelled provision returned (or,
  through the agent, cited);
- **country coverage**: the share of named countries with at least one cell found; a
  reply that answers for one country and silently drops the other two fails here;
- **abstention**: for `out_of_scope` cells (labour supply, infrastructure, market size: not
  law, so in no corpus), the reply returns or cites nothing as if it answered them. A
  correct "the law does not say" is a pass.

**Two measurements, ✗ one.** One query cannot answer level 4: Vera searches at most
`DOMAINS_PER_QUERY` domains, and splitting a comparison into countries and facets is the
agent's job (`TOOL_SURFACE.md`). So a level-4 set carries a **reference decomposition**,
one query per cell in the asker's language, and is scored twice:

1. **Vera alone** on the reference decomposition: retrieval, with planning held fixed;
2. **the agent through Vera** (`advisory/`, its brief extended to level 4): planning,
   searching, reading and citing together.

A gap between them is the agent's; a low first score is Vera's.

Labels for level 4 are drafted under `dev_tools/eval/draft` rules: the drafter names the
cell, and the provision is read back from the corpus, never typed (`check.py`). They are
marked ✗ reviewed by a domain expert until one has.

## 4. Building it, in order

1. Level 1 and overlap, every corpus in `std_all`: 12 situation questions and 6 overlap
   questions each, from `sample_corpus.py --human`.
2. Level 4, first grid: countries Vera holds with tax, investment and labour law;
   20 to 30 questions, three countries and four facets each.

Each corpus's set enters `std_all`'s report as its own row, with its level, and the five
Recall cut-offs (@5 … @25) as every set.
