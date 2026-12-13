# HUMAN — questions as people ask them, from a citizen to an enterprise

**Status: 175 questions in 13 corpora, 355 provisions; first measured 2026-12-13 (§6): 51.4% Recall@25, 18.6% of answers whole.** The sets in `EVAL.md` §2 mostly ask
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

**Question first, ✗ clause first.** A question drafted to fit a sampled clause is one more
article set (`EVAL.md` §2): it measures finding that clause, ✗ answering a person. Here
the question is written first, as a person in that situation asks it: a long situation,
several issues mixed, the law unnamed. The answer is then found by reading the corpus
directly (✗ through Vera, which is what is measured): every provision an expert would rest
the answer on, often across instruments (a law and its implementing rule, an amendment,
two regimes that overlap) or across countries (§3).

**Only what the database holds.** A question whose answer rests on law no corpus holds is
rewritten or dropped (`id_reg_markdown` has no UU or PP after 2017, `max(year)`,
2026-12-13): a miss must be Vera's, ✗ the corpus's.

Real consultations are the example of manner, ✗ the questions: `Azzindani/Indonesian_Legal_QA`
(hukumonline Klinik) was read for how people ask and what an answer rests on; no row of it
is in a set. Every language Vera serves gets its own questions.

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

## 4. What is built

`dev_tools/eval/sets/human/human_<corpus>.json`, one per corpus of `std_all`, pooled as `std_human`
(`eval_corpus.py std_human`). Each case is `{query, answer_identifiers, level, overlap}`;
`overlap` marks an answer resting on two instruments or more (Taiwan's severance in the
Labour Standards Act and the Labour Pension Act; a German pregnancy dismissal in the
MuSchG, TzBfG and BEEG).

| | questions | of them overlap | level 4 |
|---|---|---|---|
| batch 1 (de, fr, es, uk, jp, id) | 24 | 4 | 0 |
| batch 2 (no, tw, hk, ca, us, eu, at) and level 4 | 20 | 5 | 6 |
| batch 3: the situations 140 example questions bring, in every corpus that holds their law | 131 | 15 | 0 |
| **all** | **175** | **24** | **6** |

Batch 3's situations, each written in every jurisdiction that holds the law: wages months
late, demotion with a pay cut, location tracking and phone bans, sexual harassment by a
superior, dismissal without notice, redundancy, pregnancy dismissal, holidays refused; a
child kept by grandparents, an investment split on divorce, a minor's loan, intestate
inheritance; a fall on a wet shop floor, a fake product bought online, a lost bag, a
cancelled or overbooked flight, a traffic accident; someone reading one's e-mail, a bike
that turns out stolen, a trade secret taken to a rival; a foundation founding a company
(Indonesia's 2001 law and its 2004 amendment).

Level 4, as built: one question in each named country's set, labelled with that country's
provisions, so a country the reply leaves out scores 0 in its own set. Two questions: a
factory's labour rules in Germany, Japan and Taiwan; a data breach's notification in the
EU, Japan and Taiwan.

Out for lack of law in the corpus: the UK's Occupiers' Liability Act 1957, the EU Working Time Directive; Indonesia after 2017 (§2).

Next: more overlap and comparison questions per corpus, more level 4, and a second reader for the labels.

## 5. How it is measured

A person needs the whole answer, so Recall (any labelled provision in the top k) is the
floor, ✗ the measure. Every number at @5 @10 @15 @20 @25, per set and pooled
(`eval_corpus.py std_human`):

| measure | question it answers | where |
|---|---|---|
| Recall@k | did any provision of the answer surface? | `e2e.py`, every set |
| coverage@k | what share of the answer's provisions surfaced? | cases with two provisions or more |
| every provision@k | was the WHOLE answer there? | the same cases |
| instruments@k | for an answer resting on two instruments or more, what share of the instruments was reached? | `overlap` cases |
| by level | Recall at each level (1 citizen, 3 expert, 4 enterprise) | cases with `level` |
| right domain | did the country the question is about answer it? | every set |
| level 4, per country | did each named country's provisions surface for the one question? | the question in each country's set |

**The bench**, on the same questions: a situation is several times longer than an article
query, and its latency is what a person waits.

```bash
LOAD_QUERIES='human_*.json' python dev_tools/eval/harness/load_test.py human 1 <n>   # one at a time
LOAD_QUERIES='human_*.json' python dev_tools/eval/harness/load_test.py human 4 <n>   # under load
```

with the embedder's `QUERY_CACHE=0` for a new question's cost (`load_test.py`).

## 6. Results · `std`, 2026-12-13

```bash
EVAL_DB_PASSWORD=... python -X utf8 dev_tools/eval/eval_corpus.py std_human --label h2   --set DOMAINS_PER_QUERY=3 --set DOMAIN_MARGIN=0.05 --set DOMAIN_CONCURRENCY=3   --set DOMAIN_LEXICAL_WEIGHT=0.05
```

The settings `vera-std` serves; 17 domains, 8.14M chunks.

| set | n | @5 | @10 | @15 | @20 | @25 | right domain |
|---|---|---|---|---|---|---|---|
| Indonesia | 17 | 64.7 | 70.6 | 70.6 | 76.5 | 76.5 | 17/17 |
| Japan | 19 | 47.4 | 57.9 | 63.2 | 63.2 | 73.7 | 16/19 |
| Taiwan | 17 | 35.3 | 52.9 | 58.8 | 58.8 | 64.7 | 10/13 |
| Austria | 12 | 33.3 | 41.7 | 58.3 | 58.3 | 58.3 | 7/10 |
| Canada | 9 | 22.2 | 22.2 | 33.3 | 44.4 | 55.6 | 4/9 |
| Norway | 12 | 25.0 | 50.0 | 50.0 | 50.0 | 50.0 | 10/11 |
| EU | 11 | 9.1 | 18.2 | 36.4 | 45.5 | 45.5 | 5/10 |
| Spain | 10 | 30.0 | 30.0 | 30.0 | 40.0 | 40.0 | 6/7 |
| Hong Kong | 10 | 30.0 | 40.0 | 40.0 | 40.0 | 40.0 | 3/7 |
| Germany | 18 | 22.2 | 27.8 | 33.3 | 38.9 | 38.9 | 4/18 |
| UK | 13 | 23.1 | 30.8 | 30.8 | 30.8 | 38.5 | 4/10 |
| France | 17 | 17.6 | 23.5 | 29.4 | 29.4 | 35.3 | 8/17 |
| US | 10 | 10.0 | 20.0 | 20.0 | 20.0 | 30.0 | 6/10 |
| **all** | **175** | **30.3** | **39.4** | **44.6** | **47.4** | **51.4** | **100/158** |

| the whole answer, pooled | n | @5 | @10 | @15 | @20 | @25 |
|---|---|---|---|---|---|---|
| coverage (share of provisions) | 113 | 18.1 | 26.3 | 31.9 | 33.9 | 35.1 |
| every provision | 113 | 6.2 | 13.3 | 17.7 | 18.6 | 18.6 |
| instruments reached (overlap) | 23 | 23.9 | 36.2 | 40.6 | 42.0 | 42.0 |
| level 1 (citizen) | 65 | 27.7 | 38.5 | 44.6 | 46.2 | 49.2 |
| level 3 (expert) | 104 | 33.7 | 42.3 | 47.1 | 51.0 | 53.8 |
| level 4 (enterprise, per country) | 6 | 0.0 | 0.0 | 0.0 | 0.0 | 33.3 |

**What it says.** On the article sets the same engine finds 86.6% at @25 (`EVAL.md` §3); on
questions as people ask them, 51.4%, and the whole answer for fewer than one in five. The
largest single loss is the country: the right domain answered 100 of 158 answered
questions (`.test/eval/std_human_h2.*.cases.json`). Germany's situations went to Austria
(10 of 18) and Spain (3); France's to the collective agreements `fr_kali` (4) and the gazette
`fr_jorf` (5); English ones from the EU set to Spain (3). Two corpora take questions in
languages not theirs: `es_boe` (Germany 3, EU 3, Japan, Hong Kong, Austria) and `fr_kali`
(France 4, Canada, Hong Kong, UK). 17 of 175 were refused outright.
An answer resting on two instruments reaches 42% of them at @25. Level 4 finds one country's
provisions for two of six cells. These are the numbers to raise; the article sets no longer
say how Vera serves a person.

