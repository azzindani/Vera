# HUMAN — questions as people ask them, from a citizen to an enterprise

**Status: designed; one source read, nothing built.** The sets in `EVAL.md` §2 mostly ask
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

Each set's questions are written by people for people, and its labels are the provisions
an expert or a court rested the answer on: a floor of what a good reply cites, ✗ all that
is relevant.

| language | level 1 source | labels from | state |
|---|---|---|---|
| Indonesian | `Azzindani/Indonesian_Legal_QA`: 8,078 questions from hukumonline's Klinik, each answered by a lawyer | the answer's *Dasar Hukum* list and the articles it cites | read 2026-12-13 (below) |
| French, German, English | the court-derived issue sets (`EVAL.md` §2), and `advisory/scenarios.json` (36) | the provisions the court applied | built |
| the others (Japanese, Spanish, Norwegian, Chinese (Taiwan, Hong Kong), Swedish) | public Q&A of each government or bar, where it cites its law | the same rule | to find |

**`Indonesian_Legal_QA`, as read on 2026-12-13** (pandas over its one parquet file):
8,078 rows of `Title, Link, Question, Answer`; median question 38 words, median answer
1,034. 93.5% of the answers carry a *Dasar Hukum* section, 91.7% cite a *Pasal*, 70.2% name
at least one regulation by number and year in running text (median 2). The articles cited
resolve against `id_reg_markdown` by type, number, year and article, as the issue sets'
labels resolve (`dev_tools/eval/draft/check_citation.py`).

! **The text stays where it is.** The questions and answers are hukumonline's, and Vera's
repository is public. A set stores each question's row id, link and labels, and reads the
question at eval time from the dataset at a pinned revision. The measurement is still
reproduced from git (`CLAUDE.md` §5.11): git holds the revision, not the text.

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

1. Indonesian level 1 and 3: from `Indonesian_Legal_QA`, the rows whose *Dasar Hukum*
   articles resolve in `id_reg_markdown`; held-out split by id, as every set (`EVAL.md` §2).
2. Level 4, first grid: countries Vera holds with tax, investment and labour law in its
   corpora; 20 to 30 questions, three countries and four facets each.
3. The other languages' level 1, source by source.

Each set enters `std_all`'s report as its own row, with its level, and the five Recall
cut-offs (@5 … @25) as every set.
