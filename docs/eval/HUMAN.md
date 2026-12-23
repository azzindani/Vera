# HUMAN — questions as people ask them, from a citizen to an enterprise

**Status: 181 questions in 13 corpora, 260 provisions, one situation each (§4); 50.3% Recall@25 as `vera-std` serves, 16.4% of answers whole, p50 0.70 s (§6, 2026-12-17).** The sets in `EVAL.md` §2 mostly ask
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

Real consultations are the example of manner, ✗ the questions: a collection of lawyers'
answers to the public (kept locally, ✗ in the repository) was read for how people ask and
what an answer rests on; no question of it is in a set. Every language Vera serves gets its
own questions, and **no situation is repeated across countries**: a set written as one
template translated thirteen times measures thirteen phrasings of one need.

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
`overlap` marks an answer resting on two instruments or more.

**181 questions, 284 provisions (260 as first written, completed 2026-12-15, §6), every label read back from the corpus** (rewritten
2026-12-13; the first 175 repeated a handful of templates across countries and are replaced).
Each corpus's set is drawn from what it holds, one situation per area, with the areas spread
over the legal life of a person and a company:

| area | for example |
|---|---|
| social security, pensions, care | a mother who needs care after a fall (DE); a mason's early invalidity pension (AT); deferring the pension to 70 (JP); Medicare's enrolment window (US) |
| tax | an inherited house from an aunt (DE); a lodger's rent (UK); hometown donations (JP); parents in the household (TW); tuition for a master's (HK) |
| housing and land | a barn conversion outside the village (DE); squatters in an inherited flat (ES); a roof leak the owners' corporation denies (HK); right to buy a council flat (UK) |
| family and inheritance | disinheriting a child abroad (ES); a cohabitant's inheritance (NO); a 16-year-old's marriage (ID); a student daughter's maintenance (FR) |
| work | quitting over a shouting boss (DE); a two-year agency posting (DE); a crane with a faulty brake (CA); tipped minimum wage (US) |
| companies and insolvency | a managing director paying suppliers while insolvent (DE); a minority shareholder never paid a dividend (ES); a loan to a director (HK); wrongful trading (UK) |
| crime and procedure | a penal order for an insult (DE); self-defence outside a bar (NO); a son's detention before charge (JP, TW); drink driving (HK) |
| consumers, IP, platforms | a hotel using a hobby photographer's picture (DE); a café playing a composer's songs (ID); an account removed by a platform (EU); a disputed credit report (US) |
| public law and the state | a village head's third term (ID); public-information requests (ID); a citizen audit of a city contract (JP); a municipal school roof without tender (FR) |
| environment, transport, drones | a tofu factory's effluent (ID); a diesel spill (CA); drones over a village, an airport, a house sale (AT, TW, CA, US) |

Level 4, eleven enterprise questions, each a different business: an Indian IT firm founding a
GmbH (DE), a Slovenian window maker (AT), a French software start-up (ES), a Swedish data
centre financed by group loans (NO), a Vietnamese garment maker's Japanese subsidiary (JP), a
Japanese semiconductor plant (TW), a Singapore regional hub (HK), a US furniture maker (UK), a
German parts plant compared with Mexico (CA), a Chinese toy maker (EU), a Korean electronics
plant compared with Vietnam (ID). Each is scored in its country's set.

| set | n | overlap | level 1 | level 3 | level 4 |
|---|---|---|---|---|---|
| `at_ris` | 13 | 1 | 6 | 6 | 1 |
| `ca_laws` | 13 | 1 | 11 | 1 | 1 |
| `de_gii` | 17 | 2 | 3 | 13 | 1 |
| `es_boe` | 14 | 2 | 7 | 6 | 1 |
| `eu_lex` | 11 | 2 | 6 | 4 | 1 |
| `fr_legi` | 12 | 0 | 4 | 8 | 0 |
| `hk_elegislation` | 12 | 1 | 10 | 1 | 1 |
| `id_reg_markdown` | 16 | 1 | 5 | 10 | 1 |
| `jp_egov` | 17 | 2 | 12 | 4 | 1 |
| `no_lovdata` | 13 | 1 | 11 | 1 | 1 |
| `tw_law` | 16 | 2 | 12 | 3 | 1 |
| `uk_legislation` | 13 | 1 | 6 | 6 | 1 |
| `us_cfr` | 14 | 0 | 13 | 1 | 0 |
| **all** | **181** | **16** | **106** | **64** | **11** |

Out for lack of law in the corpus: the UK's Occupiers' Liability Act 1957, the EU Working
Time Directive; Indonesia after 2017 (§2); France's tax code articles on VAT thresholds and
corporate tax (`Code général des impôts` 293 B, 219 are not in `fr_legi`).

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
LOAD_QUERIES='sets/human/*.json' python dev_tools/eval/harness/load_test.py human 1 <n>   # one at a time
LOAD_QUERIES='sets/human/*.json' python dev_tools/eval/harness/load_test.py human 4 <n>   # under load
```

with the embedder's `QUERY_CACHE=0` for a new question's cost (`load_test.py`).

## 6. Results · `std`, 2026-12-14

```bash
EVAL_DB_PASSWORD=... python -X utf8 dev_tools/eval/eval_corpus.py std_human --label h3 --set DOMAINS_PER_QUERY=3 --set DOMAIN_MARGIN=0.05 --set DOMAIN_CONCURRENCY=3 --set DOMAIN_LEXICAL_WEIGHT=0.05
```

The settings `vera-std` serves; 17 domains. The 181 questions of §4.

| set | n | @5 | @10 | @15 | @20 | @25 | right domain |
|---|---|---|---|---|---|---|---|
| Taiwan | 16 | 43.8 | 50.0 | 56.2 | 62.5 | 68.8 | 14/16 |
| Japan | 17 | 35.3 | 41.2 | 47.1 | 52.9 | 58.8 | 16/17 |
| Indonesia | 16 | 43.8 | 43.8 | 56.2 | 56.2 | 56.2 | 16/16 |
| Norway | 13 | 23.1 | 46.2 | 46.2 | 53.8 | 53.8 | 11/13 |
| Austria | 13 | 15.4 | 23.1 | 38.5 | 46.2 | 53.8 | 5/12 |
| Germany | 17 | 29.4 | 41.2 | 52.9 | 52.9 | 52.9 | 5/17 |
| US | 14 | 21.4 | 42.9 | 42.9 | 42.9 | 42.9 | 8/14 |
| UK | 13 | 7.7 | 23.1 | 23.1 | 38.5 | 38.5 | 7/13 |
| EU | 11 | 27.3 | 27.3 | 36.4 | 36.4 | 36.4 | 6/8 |
| France | 12 | 25.0 | 25.0 | 25.0 | 25.0 | 33.3 | 5/12 |
| Canada | 13 | 15.4 | 30.8 | 30.8 | 30.8 | 30.8 | 4/12 |
| Spain | 14 | 14.3 | 21.4 | 28.6 | 28.6 | 28.6 | 10/13 |
| Hong Kong | 12 | 16.7 | 16.7 | 16.7 | 16.7 | 16.7 | 7/11 |
| **all** | **181** | **25.4** | **34.3** | **39.8** | **43.1** | **45.3** | **114/174** |

| the whole answer, pooled | n | @5 | @10 | @15 | @20 | @25 |
|---|---|---|---|---|---|---|
| coverage (share of provisions) | 67 | 15.4 | 19.9 | 25.4 | 26.9 | 29.6 |
| every provision | 67 | 3.0 | 6.0 | 9.0 | 9.0 | 13.4 |
| instruments reached (overlap) | 13 | 7.7 | 14.1 | 17.9 | 17.9 | 17.9 |
| level 1 (citizen) | 106 | 22.6 | 34.0 | 37.7 | 40.6 | 42.5 |
| level 3 (expert) | 64 | 31.2 | 35.9 | 43.8 | 48.4 | 51.6 |
| level 4 (enterprise, per country) | 11 | 18.2 | 27.3 | 36.4 | 36.4 | 36.4 |

**The bench** on the same questions, `vera-std` on 8082, while `fr_juri` embedded on the same
GPU (`LOAD_QUERIES='sets/human/*.json' VERA_HTTP=http://127.0.0.1:8082 load_test.py human-c<n> <n> 60`;
the embedder's cache was warm from the eval, so this is search cost, ✗ a new question's):

| clients | served | p50 ms | p90 | p95 | max | queries/s | peak `vera-db` CPU |
|---|---|---|---|---|---|---|---|
| 1 | 60/60 | 951 | 1248 | 1286 | 1417 | 1.06 | 356% |
| 4 | 60/60 | 1072 | 1263 | 1327 | 1444 | 3.66 | 1200% |

**What it says.** Wider situations score lower than the first, template-like 175 (51.4% at
@25, `--label h2`): 45.3%, and the whole answer for 13.4% of multi-provision questions. **The
country is the largest loss.** When the question's own domain ranks first, 57.9% are found at
@25 (66/114); when another does, 26.7% (16/60); 7 were refused. The domains that take
others' questions are the two gazettes, `fr_jorf` (12: France 5, Spain 3, Austria) and `us_fr`
(11: the US 3, Canada 2, the EU 2), then `es_boe` (7), `hk_elegislation` (7, German questions
among them) and `at_ris` (6 of Germany's). A question in German routed to Hong Kong or Spain
is a gate that does not weigh the question's language. These are the numbers to raise
(`.test/eval/std_human_h3.*.cases.json`).

**With `DOMAIN_RANK=evidence`** (`--label h3ev`, the settings `vera-std` serves since
2026-12-14; `EVAL.md` §3): 26.5 / 35.9 / 42.0 / 44.2 / **46.4**, the right domain 117/174.
Norway 61.5, Taiwan 75.0, the US 50.0 at @25 gain; the UK loses one (30.8). The
whole answer is unchanged (13.4% at @25): the country was the first loss, ✗ the only one.
Bench on it, warm cache: 1 client p50 664 ms, p95 842; 4 clients p50 962 ms, 4.06
queries/s; the first pass after a restart, cold, p50 2.4 s.

**The 7 refusals, examined and left** (2026-12-15, from the recorded verdicts
`.test/eval/verdicts_{human,articles}_h3.jsonl`). Six lie under the gate's centroid floor
(0.52) with strong evidence elsewhere (`hk_w08`: nearest chunk 0.805; `es_w05`: 63% of the
question's IDF mass in `es_boe`). A rescue, serve when a domain's nearest chunk and lexical
evidence both clear a bar, was replayed over 2,661 in-domain and 263 off-topic questions:
every bar that rescues ~8 refused questions also serves 7 to 63 off-topic ones, and
refusals are 17 of 2,661 (0.6%). The seventh, `eu_w07` (an Italian moving to the
Netherlands), names countries Vera does not serve; EU law answers it, but the same rule
refuses some 20 off-topic questions (drink-driving in Italy, parental leave in Sweden) that
EU law would answer wrongly. Neither change pays; the loss to raise is the whole answer.

**With `DOMAIN_LANGUAGE_BONUS=0.05`** (`--label h3lang`, `vera-std` since 2026-12-15, `EVAL.md`
§3): 28.7 / 38.1 / 42.5 / 45.9 / **47.0**; the right domain 125/174; coverage 31.8, every
provision 14.9 at @25. Bench on it, warm: 1 client p50 617 ms, p95 771; 4 clients p50 1006 ms,
3.86 queries/s.

**Where the rest of the whole answer is lost** (`studies/provision_map.py`, 146 provisions of
the 67 multi-provision questions, top 60 over a 200-deep pool, `DOMAIN_RANK=evidence` before
the bonus): 28.8% returned in the first 25, 4.1% at 26-60, 36.3% absent while another
provision of the same instrument is returned, 19.9% absent though their corpus was searched,
11.0% absent because their corpus was not searched. Depth is not the loss. Part of the
36.3% is the labels: for a father disinheriting a child (`es_w03`) Vera returned the
Civil Code's disinheritance articles 848-857, which an answer rests on and the label (the
forced share, 806-808) left out. The labels are to be completed by reading each
instrument's section in the corpus, ✗ from what Vera returned.

**The labels completed** (2026-12-15, `--label h4`, the settings `vera-std` serves). For the
questions whose law was returned without the labelled provision, each instrument's section
around the label was read in the corpus (✗ in Vera's results) and the provisions an answer
rests on were added: 24 to 15 questions, among them the Civil Code's disinheritance
articles (`es_w03`), early retirement (`es_w01`), the eviction procedure for unpaid rent
(`es_w07`), § 72 UrhG for a hobby photographer's pictures (`de_w09`), the eviction indemnity
of a commercial lease (`fr_w05`), rehabilitation by a judge's order (`id_w12`), the police's
48 hours before the prosecutor (`jp_w13`), the posted-worker rule of Regulation 883/2004
Art. 12 (`eu_w10`). One label was wrong and is replaced: for a group loan's interest
(`no_w13`) the tax act's § 10-2 (group contributions) gives way to §§ 6-40, 6-41. Now 181
questions, 284 provisions.

| | @5 | @10 | @15 | @20 | @25 |
|---|---|---|---|---|---|
| Recall | 29.3 | 39.2 | 44.2 | 47.5 | **48.6** |
| coverage (n=67) | 17.4 | 24.2 | 30.1 | 31.6 | 33.5 |
| every provision | 3.0 | 7.5 | 11.9 | 11.9 | 14.9 |
| instruments (n=13) | 11.5 | 17.9 | 21.8 | 21.8 | 21.8 |
| level 1 (106) | 25.5 | 37.7 | 40.6 | 42.5 | 43.4 |
| level 3 (64) | 35.9 | 42.2 | 50.0 | 56.2 | 57.8 |
| level 4 (11) | 27.3 | 36.4 | 45.5 | 45.5 | 45.5 |

These are the human sets' numbers from here; `h3` and `h3lang` were measured on the
incomplete labels. Level 1, the citizen in their own words, is now the lowest: 43.4% at @25.

**With `DOMAIN_BASELINE_WEIGHT=0.75`** (`--label h4base`, `vera-std` since 2026-12-17,
`EVAL.md` §3): a big corpus no longer outranks the right one on size alone.

| | @5 | @10 | @15 | @20 | @25 |
|---|---|---|---|---|---|
| Recall | 29.8 | 39.2 | 44.2 | 48.1 | **50.3** |
| coverage (n=67) | 16.6 | 24.9 | 30.8 | 33.1 | 35.0 |
| every provision | 3.0 | 9.0 | 13.4 | 13.4 | 16.4 |
| level 1 (106) | 27.4 | 37.7 | 40.6 | 42.5 | 45.3 |
| level 3 (64) | 34.4 | 42.2 | 50.0 | 57.8 | 59.4 |
| level 4 (11) | 27.3 | 36.4 | 45.5 | 45.5 | 45.5 |

The right domain 137/174 (125). Bench, warm: 1 client p50 696 ms, 4 clients p50 980 ms.
Of the 61 citizen questions still missed at @25 before this change, 30 had the right domain
and no labelled provision in the pool at all: the citizen's words are not the law's.

**The agent through Vera, pilot** (2026-12-17, run `advisory/runs/human-1217-pilot.jsonl`, 13
questions, one per corpus, `advisory.py scenarios --human --per-set 1`). An agent session in
this repository, Vera its only tool, got each person's question as written, with one fixed
line: research with the vera tools only, search and read as often as needed, end with the
chunk ids relied on. Scored with `advisory.py score`, against Vera alone on the same questions
(`h4base`, one search, top 25):

| | provisions | whole answers |
|---|---|---|
| Vera alone, @25 | 12 / 28 (42.9%) | 2 / 13 |
| the agent, cited | **25 / 28 (89.3%)** | **11 / 13** |

It searched about 10 times and read about 13 chunks per question (counted from its
transcript for the first three), rewording the person's question into the statute's terms
and following one provision to the next. Of the three provisions it did not cite, two are a
label gap: for parents sponsored to Canada (`ca_w01`) it cited the Regulations that decide
it (IRPR ss. 117, 130), the label the Act's general sections (IRPA ss. 12, 13).
! One session ran all 13, told each was a new client: what it learned on one could carry to
the next. Thirteen questions, one run; the full 181 is to follow.

What the agent found wrong with Vera, each to be measured before it is changed:

- `read_chunk` stops at ~4k characters with no way to page on (§ 105 ArbVG Abs. 4, IRPR
  s. 2, Cap. 112 s. 12, s. 64, Schedule 13): the deciding sentence is often past the cut.
- Repealed or superseded text ranks beside the current one (LGSS 1994 beside 2015; gazette
  copies of codified French articles beside LEGI; UU 1/1974 art. 7 at its 1974 wording).
- A section the hybrid search does not return is found by `mode=keyword` first (DPA 2018
  s. 196, 20 CFR 404.933).
- A query naming a provision can be refused by the gate (listing 1.15, 0.383 and 0.490 < 0.52)
  or return 41 results of which one is relevant.
- `expand: siblings` reports more results than candidates ("returning 200 of 39").
- Some German-law questions reach Austria first; some French procedural questions reach the
  collective agreements (`fr_kali`) until worded as the statute.
- Absent from the corpora: the UK GDPR and Trade Secrets Regulations, Indonesia's KHI and
  PP 9/1975.

## 7. The advisory set, by complexity

The human sets climb by **who** asks (citizen to enterprise). The advisory set climbs by
**what the answer takes**, for the agent through Vera, where one search is never the whole
work. `dev_tools/eval/sets/advisory/advisory_levels.json`, 100 questions written 2026-12-18
question first, 20 per level, 207 labelled provisions, each read in the `std` corpus, ✗
reviewed by a domain expert. 25 are in the asker's language; 75 are in English, as a client
asks a consultant about any country's law, so most of them also cross a language:

| level | what the answer takes | example |
|---|---|---|
| L1 | one fact, one provision | paid leave after six months in Japan (労働基準法第三十九条) |
| L2 | a rule with its condition or exception | a French executive's trial period and its renewal (L1221-19, L1221-21) |
| L3 | several provisions applied to the facts | a 60-driver closure, federal Canada: group notice, joint committee, individual notice |
| L4 | one question in two jurisdictions, compared | minimum capital for an AG, Germany or Austria (§ 7 AktG, § 7 Aktiengesetz) |
| L5 | cross-border: which law applies, then what it says | a German national dying in France intestate: Regulation 650/2012, then the Code civil |

Labels name their corpus (`answer_provisions`), since L4 and L5 span several. Drawn by
`advisory.py scenarios --levels`, scored by `advisory.py score`, per level. Left out for
want of the law in `std`: the UK's statutory instruments (Working Time Regulations, TUPE),
Indonesia's PP 35/2021, and Taiwan's Minimum Wage Act (its 勞基法 §21 text predates it).

**Vera alone, the baseline** (2026-12-18, served `vera-std`, `advisory.py vera
scenarios_levels.json runs/levels-1218-vera.jsonl`: each question searched once, as written,
its ranked ids as the run, then `score`; the cut-offs truncate the same lists):

| provisions | @5 | @10 | @15 | @20 | @25 |
|---|---|---|---|---|---|
| L1 (22) | 54.5 | 54.5 | 63.6 | 63.6 | 63.6 |
| L2 (36) | 22.2 | 33.3 | 36.1 | 41.7 | 50.0 |
| L3 (51) | 17.6 | 21.6 | 27.5 | 27.5 | 31.4 |
| L4 (49) | 30.6 | 40.8 | 42.9 | 44.9 | 51.0 |
| L5 (46) | 13.0 | 19.6 | 26.1 | 30.4 | 32.6 |
| **all (204)** | 24.5 | 31.4 | 36.3 | 38.7 | **43.1** |

Whole answers at @25: 36 of 100; a provision of any kind for 61. (Labels as corrected below.) Four questions are refused
by the gate outright (`adv_l1_20`, `adv_l2_05`, `adv_l5_03`, `adv_l5_18`): one search cannot
answer them at all. L1 at 63.6 is low for one fact because an English question about German,
Japanese or Norwegian law must cross a language to reach it. That is the agent's work to
measure: rewording, following one provision to the next, and the second jurisdiction.

**Two labels corrected** (2026-12-19, `label_corrected` on each, both runs rescored): the agent's
citations showed the labels wrong, ✗ the agent. `adv_l2_20`, a laptop bought in Germany, was
labelled with Directive 2019/771; a purchase in Germany is decided by the BGB that transposes
it (§ 477, the burden of proof reversed for a year, and § 437). `adv_l2_10`, a French CDD, was
labelled L1242-8 and L1243-13, which let a branch agreement set the limits; the default limits
(18 months, two renewals) are L1242-8-1 and L1243-13-1. The baseline above is after the fix.

Three more corrected after the full run, one mistake three times: a choice-of-law article was
labelled where the facts exclude a choice (`adv_l5_01` Regulation 650/2012 Art. 22, no will;
`adv_l5_06` Rome I Art. 3 and `adv_l5_20` 通則法 第七条, no clause). 207 provisions became 204.

**The agent through Vera, the full set** (2026-12-18/19, run `advisory/runs/levels-1218-agent.jsonl`,
harvested by `advisory.py harvest` from the agent session's transcript, scored by `score`).
One session, Vera its only tool. Questions 1-47 went one per turn with a fixed footer;
48-100 in tagged batches of 10-12 (`ANSWER <id>` … `CITED:`), since one per 15-minute check
left the session idle two thirds of the time. Searches and reads are counted for the first.

| provisions cited | Vera alone, @25 | the agent |
|---|---|---|
| L1 (22) | 63.6 | **100.0** |
| L2 (36) | 50.0 | **91.7** |
| L3 (51) | 31.4 | **76.5** |
| L4 (49) | 51.0 | **93.9** |
| L5 (46) | 32.6 | **78.3** |
| **all (204)** | 43.1 | **86.3** |
| whole answers | 36 / 100 | **77 / 100** |

1.7 searches and 2.1 reads per question (unbatched), max 4 and 5. It answers what one search
refuses: all four questions the gate refuses outright got an answer with cited provisions.
The 28 provisions it did not cite are mostly the general rule beside the specific one it
cited (§ 19 InsO for § 17, Art. 13 of Regulation 883/2004 without Art. 11, ERA s. 23 without
s. 13). Two are Vera's to fix, both the superseded-text finding of the pilot:

- `adv_l2_04`: the Workers' Statute of **1995** (RDL 1/1995 art. 51), repealed, cited beside
  the 2015 text: a repealed act still ranks.
- `adv_l5_14`: Directive **2008/8/EC** Art. 2, the act that inserted Art. 44 into the VAT
  Directive, cited ✗ Art. 44 of the consolidated 2006/112/EC: an amending act ranks beside
  the text it amends.

! L3 and L5 are where it loses: applying several provisions, and following a choice-of-law
rule to the national rule it points to. ! One session for all 100, and 53 of them seen in
batches: what it read for one could carry to the next.

**Repealed law in the results, measured** (2026-12-19, `studies/spent_in_results.py`, the BOE
open-data listing's `vigencia_agotada = S` as the list of laws no longer in force). No corpus in
`std` records currency: `doc_status` and `doc_relations` are empty in all 17, because Ravel
builds them only in `tools/build_relations.py`, an Indonesian one-off, ✗ a stage of `build`;
the engine's revoked-below-revoker ordering (`currency.rs`) has had nothing to order since
`unified` was dropped. For Spain, 2,415 of 12,498 es_boe laws (19.3%, 85.6k of 526k chunks)
are no longer in force:

| es_boe set | top-10 results from a spent law | questions with one in the top 10 | one above the first labelled provision |
|---|---|---|---|
| human (13 served) | 13 (10.0%) | 8 | 3 |
| articles (88 served) | 120 (13.6%) | 46 | **19 (22%)** |

**Would the engine's lift rule fix it, given the data?** Simulated before building anything
(2026-12-19). The BOE records each repeal itself (`/legislacion-consolidada/id/<id>/analisis`,
`SE DEROGA … por <law>` with both ids). Over the 162 spent laws in these results, 107 name a
whole-law repealer. `lift_revokers` applied to each question's top 25 (`--dump`; the engine
lifts from the whole pool, so this is a floor):

| es_boe set | reordered | first hit up / down | spent above the first hit | hit@5 | hit@10 |
|---|---|---|---|---|---|
| human (13) | 5 | 2 / 0 | 3 → 2 | 3 → 4 | 4 → 5 |
| articles (88) | 32 | 3 / 9 | 19 → 16 | 53 → 53 | 65 → 65 |

! In 10 article questions the labelled provision is itself in a repealed law (the set was drawn
from the corpus text, which keeps repealed laws), so lifting the repealer moves those down, as
the rule intends. The ordering is a small gain. The larger one is the **label**: a result marked
`revoked by RDL 2/2015` is what would have kept the agent from citing RDL 1/1995 (`adv_l2_04`).
Building it is a Ravel stage that reads the publisher's repeal records into `doc_status` and
`doc_relations`, ✗ the verb parser, then a reload of those two tables only.

**Loaded, measured, and taken out again** (2026-12-19). `ravel currency es_boe` read all
12,498 BOE records: 1,676 laws repealed whole, 2,246 in part, 3,254 amended; 13,413 edges
resolve inside the corpus. `ravel db currency` loaded them; es_boe before → after, the
`vera-std` settings (`cur0` → `cur1`): Recall@5/10/15/20/25 60.9/74.7/81.6/81.6/87.4 →
**identical**, MRR 0.421 → 0.421; spent law above the first labelled provision 19/88 → 19/88.
! The ordering never ran: every `std` domain ranks with `algorithms.no_prior.json`, whose
zeroed factor weights switch the currency rule off with the rest (`SCORING.md` §11). In `std`
currency can only **label**, and the labels were wrong twice, so the rows were deleted the
same hour: a repealer is titled by `chunks.source_title`, which for es_boe is the edition
timestamp (`20261126T094539Z`), and a partly repealed law listed up to 41 amenders on every
result. To do before a reload: title from the law's own citation, and cap the lists.

**Gate: EU member states without a corpus of their own** (2026-12-19). Belgium and the
Netherlands were `foreign` (no national corpus), so a question naming one was refused unless
the retrieved text named it, though EU law applies there and `eu_lex` holds it. Their names
(every name group `jurisdictions.json` holds for an EU member state no domain serves) are now
`eu_lex`'s in `config/domains.std.json`, which also routes such a question to it first.

| | before | after |
|---|---|---|
| advisory, Vera alone, refused | 4 / 100 | **2 / 100** (`adv_l2_05`, `adv_l5_03`: below the centroid floor) |
| advisory @5/10/15/20/25 | 24.5/31.4/36.3/38.7/43.1 | **25.0/31.9/37.7/40.2/44.6** |
| advisory whole answers | 36 | **38** |
| eu_lex @5/10/15/20/25 (`gate0` → `gate1`) | 58.0/73.9/80.7/81.8/84.1 | identical |
| eu_lex out-of-domain refused | 16/16 | 16/16 |

Run `advisory/runs/levels-1219-vera.jsonl`.

**Reloaded with the label fixed** (2026-12-19, Vera 2841a3a, `vera-std` recreated on the new
image). A repealer is titled by its citation when `source_title` holds no word, and each list
keeps 3 names and its total: the 1995 Workers' Statute now reads `revoked`, `revoked_by:
["Real Decreto Legislativo 2/2015"]`, `amended_total: 41`. es_boe `cur2`: 60.9/74.7/81.6/81.6/
87.4, identical (ranking untouched under `no_prior`). The bench, human sets, 60 requests:

| clients | p50 ms | p90 | p95 | max | queries/s |
|---|---|---|---|---|---|
| 1 | 1232 | 1589 | 1724 | 7391 | 0.77 |
| 4 | 1119 | 1351 | 1370 | 1544 | 3.47 |

! The 1-client run embedded cold (`vera-embed` 554% CPU, one request 7.4 s), so it is not the
earlier 951 ms search cost; at 4 clients, warm, 1119 vs 1072 ms is within noise.

**What the label changed for the agent** (2026-12-19). `adv_l2_04` asked again of the same
session (as `adv_l2_04r`, told the corpus had changed). Before: it cited the repealed RDL
1/1995 art. 51 beside the 2015 text and missed art. 52. After: the answer opens on "texto
refundido de 2015" and cites RDL 2/2015 arts. 52, 53, 56, its 11th transitional provision and
Ley 36/2011 arts. 103, 108, 121, 122: nothing repealed, and the missed article found. One
question, one session that had seen it before: an anecdote, ✗ a measurement.

**Where the general rule beside the specific one is lost** (2026-12-19, Vera alone, run
`levels-1219-vera`). Of the 113 labelled provisions not in a question's top 25, **67** are
from a law not in the top 25 at all: one query does not reach every law a several-part
question needs, which the agent's second and third searches do. **46** are from a law that is
there, the wrong article of it; in **22** of those a result from the same law names the
missed article's number (`§ 573 BGB`, `ERA s. 108`, `L-2, s. 240`): an upper bound of about
+10 points @25 for following a result's own cross-references.

`expand: ["siblings"]` (`advisory.py vera --args '{"expand":["siblings"]}'`, run
`levels-1219-siblings`) changes nothing, every number identical: siblings are admitted at
their seed's relevance scaled by their share of the query's terms, so they rank below it
(es_boe: 160 admitted, none in the top 25), and a corpus whose chunks carry no
`regulation_type` (de_gii, id_reg_markdown) walks no regulation at all ("read 0 siblings of 0
regulations"). The lever is a chunk's references to other articles of its own law, which
Ravel can read at build time as it reads Indonesia's citations, ✗ the whole law around it.

**Following a result's references to its own law** (2026-12-19,
`studies/references_sim.py ../sets/advisory/advisory_levels.json
../advisory/runs/levels-1219-vera.jsonl --seeds 5 --gate 0 0.5 0.75 1.0 1.25`). The top 5
results of the 100 questions name 1,553 articles of their own law; 775 resolve to a chunk of
the same document. Inserted into the ranking they are zero-sum at every setting: directly
after their seed or after the seeds' block, blind or gated by the share of the query's terms
they hold against their seed's, @25 gains 1–7 provisions and loses as many (44.6 every time),
whole answers 38 → 39–41. Ten seeds or 25 lose more than they gain (@25 42.2–44.6). A seed
names about three articles of its law and one in a hundred is a missing answer: as ranking,
✗ taken. As a pointer the agent can follow (`read_chunk`), it costs no slot.

**Citations** (2026-12-19). A result carries `source.citation`, the publisher's own (`Real
Decreto Legislativo 2/2015, Artículo 53`, was the edition timestamp `20261126T094539Z`), and
`source.page`, the publisher's page for its document where Ravel verified one (`ravel pages`,
9 corpora; Légifrance, Canada and RIS are behind bot checks). The citation block prints both.
Bench after, `harness/load_test.py` on the human sets, 60 requests, warm: 1 client p50 652 ms,
p95 1,046; 4 clients p50 1,023 ms, 3.89 queries/s (before: 664 / 962 / 4.06).

**`refers_to`, references as pointers** (2026-12-19). Ravel `ravel references` (Ravel
`REFERENCES.md`) resolved the articles each chunk names in its own law for 15 corpora, 2.2M
rows in `chunk_refs`; each result lists up to `REFERS_TO_MAX` (5) as ids with their citation
(`§ 69 Insolvenzordnung → § 66, § 67`). Ranking unchanged: `advisory.py vera` gives the same
100 of 100 top-25 lists (`runs/levels-1219-refs.jsonl`). Bench, warm, 60 requests: 1 client
p50 615 ms, p95 810; 4 clients p50 984 ms, 3.98 queries/s (before: 652 / 1,023 / 3.89). What it
gives the agent is not measured: the next agent run reads it.

**The agent with citations and `refers_to`** (2026-12-19, 10 English advisory questions:
adv_l1_17, l2_03, l2_06, l2_14, l3_04, l3_12, l3_14, l3_15, l3_20, l4_10; `advisory.py score`).

| run | provisions cited | whole answers | searches | reads |
|---|---|---|---|---|
| `levels-1218-agent.10` (before: no page, no `refers_to`) | 18 / 21 (85.7%) | 7 / 10 | 1.8 | 3.0 |
| `levels-1219-agent10b` (session `eval`, blind) | 19 / 21 (90.5%) | 8 / 10 | 1.5 | 2.5 |
| `levels-1219-agent10` (this session: had seen labels; reference only) | 20 / 21 (95.2%) | 9 / 10 | 1.5 | 1.7 |
| `levels-1219-agent10c` (a client-facing advisor: an empty folder, Vera only, one question per message) | **21 / 21 (100%)** | **10 / 10** | 3.8 | 5.9 |
| `levels-1219-plain10` (a **plain** agent: an empty folder, Vera only, no briefing at all, the guide Vera sends as `instructions`) | **20 / 21 (95.2%)** | **9 / 10** | 2.5 | 6.5 |
| `levels-1219-sonnet10` (the same plain agent on **Sonnet**, with `collections` and `source.document`) | 17 / 21 (81.0%) | 8 / 10 | 1.9 | 6.1 |
| `levels-1219-sonnet10b` (Sonnet, plain, the guide tightened: link only what Vera returned, name the document, check a dated edition, nothing from memory) | **21 / 21 (100%)** | **10 / 10** | 2.6 | 5.4 |
| `levels-1219-sonnet10c` (the same, again, after CFR results carry the Federal Register's later rules in `currency`) | 19 / 21 (90.5%) | 8 / 10 | 2.4 | 5.7 |
| `levels-1219-sonnet10d` (the same, with `currency.read`: the later rule's id, and the guide's "read it before you rely on the result") | **21 / 21 (100%)** | **10 / 10** | 2.0 | 4.6 |

The blind agent reached five provisions through `refers_to`, each one its answer needed (ERA
1996 s. 207B and s. 13, Housing Act 2004 s. 213, 29 CFR 541.600 and 541.700). Its misses:
the gas safety rule behind Housing Act 1988 s. 21A is a statutory instrument, which
`uk_legislation` does not hold; the FLSA 40-hour rule (29 CFR 778.101) was not reached by
any wording, only by naming it. Ten questions: a direction, ✗ a measurement.

The advisor (`agent10c`, `BRIEF.md`) is the setup that counts: it saw no repository, scenario
file or label, got each question as a client's message, and answered each under Rule (linked
to the publisher's page), Applied to you and Not covered, harvested from its transcript by
its links. It searched twice as often and read twice as much as the batch runs, and both of
the blind run's misses closed: 29 CFR 778.101 by a second search on the federal half, and
Housing Act 1988 s. 21A by reading on from s. 21. 30 of its 59 reads were of a provision a
result's `refers_to` named (an upper bound: a result may also have been found by search). It
said what Vera did not hold: the Renters' Rights Act 2025 commencement date, the s. 21A
regulations, Texas law, common-law notice.

The plain agent (`plain10`, 2026-12-19) is the test that matters for an MCP server: a
Claude Code session in an empty folder holding only Vera's `.mcp.json`, sent the clients'
questions and nothing else. All it knew of how to work came from Vera: the guide it sends on
connect (`GUIDE_FILE`, `config/guide.md`, written for any domain) and its tool descriptions.
It worked as the briefed advisor did (issues, a line per search and read, the sources' rule
linked to the publisher's page, the rule applied, what is not covered), and scored one
provision less: for the US 40-hour rule it cited 29 CFR 778.100, 778.602 and 10.24, which
state it, ✗ the labelled 778.101. 26 of its 65 reads were of a `refers_to` target (an upper
bound). `harvest` now also resolves a shortened link (`[TULRCA 1992 s. 188]`, `[s. 23(3A)]`)
by its page and section, which raised the advisor run nothing and the plain run 18 → 20.

On Sonnet (`sonnet10`) every provision missed was Canada's, and the agent had cited them: it
linked `L-2, s. 230` to laws-lois.justice.gc.ca as "Canada Labour Code s. 230", a page Vera
never returned (ca_laws has none: the page check met a bot wall) under a name the citation does
not give. It also applied 29 CFR 531.56(f) as in force, though a Federal Register notice in Vera
(89 FR 101884) records its removal, and once added a figure "from my own recollection". The
guide now says: link only what Vera returned, put the document's title before a citation that
does not name it, search once for a later change to a dated edition's rule the answer turns on,
and add nothing from memory, even marked. `harvest` also resolves a bare section number
(a link reading only `531.50`), which raised this run 16 → 17.

With the guide tightened (`sonnet10b`) the same Sonnet agent cited all 21: Canada's
provisions linked to the URL Vera returned under "Canada Labour Code, L-2, s. 230", and it
added nothing from memory, saying instead what it could not confirm. What the score does not
see, and is still wrong: it again applied 29 CFR 531.56(f) as in force (the guide's "search
for a later change" did not fire for it), so the CFR passage should carry the Federal
Register's removal as `currency`; it again left Cap. 57 Sch. 11 (the end of MPF offsetting)
unread; and one search for English contract variation went to Hong Kong.

A second Sonnet run (`sonnet10c`) after the CFR results carry the Federal Register's later
rules in `currency`: the agent saw the label on 29 CFR 531.56 ("a later technical amendment
exists") but did not read 89 FR 101884, and again applied the removed 20%/30-minute limits.
The label names the rule but gives no id to read it by. It linked the words it quoted
("before the end of six months") and wrote the section after the link, where the last run
linked the citation: the
harvest now also reads the section written after a link, and a result's `url` as well as its
`page` (Canada's has no page); the last run re-harvested still scores 21 / 21. Its two misses
are real: 29 CFR 531.50, the credit itself, not cited, and one provision of the overtime
comparison.

With `currency.read` (`sonnet10d`) the agent read 89 FR 101884 from 29 CFR 531.56's label,
said the amendment "restores the dual jobs regulation", and no longer applied the removed
20%/30-minute limits; it cited 29 CFR 531.50, the credit, which the run before missed. Still
open: ERA 1996 s. 111 as at 30 October 2026 already reads six months, and the agent found no
commencement for the 2025 Act's change; and the Canada Labour Code's results carry no date.

Two faults seen in the batch run: the agent fired all ten questions' searches at once (three refused
"at capacity") and wrote its answers from a script, so its reasoning could not be followed;
`BRIEF.md` now asks for one client at a time, in the open (issues, research, rule with linked
citations, applied to the facts, what is not covered). And `refers_to` pointed amending acts
at their own sections (Localism Act 2011 s. 184 → its own s. 213, for the Housing Act 2004's):
fixed in Ravel (`amending`, `instrument`, `this_law`, `REFERENCES.md`).


## 8. The plain agent on the 181 human questions

2026-12-19, `vera-std` as served. Five plain Sonnet sessions (`claude-sonnet-5-5`), each in an empty
folder whose only tool is Vera (`.mcp.json`, the guide Vera sends as `instructions`, no briefing).
Each session was sent 36-37 of the 181 questions verbatim, one per message, in turn.
Run `advisory/runs/human181-sonnet.jsonl`, harvested from the five transcripts with
`scenarios_human181.json` and scored by `advisory.py score`. The baseline is
`runs/human181-vera.jsonl` (`advisory.py vera`, each question searched once as written, its
top 25 truncated for each cut-off), scored the same way, on the same day:

| Vera alone | @5 | @10 | @15 | @20 | @25 | the agent |
|---|---|---|---|---|---|---|
| provisions cited (283) | 20.8 | 29.7 | 35.0 | 37.5 | 39.6 | **75.6** |
| questions with one or more | 55 | 72 | 81 | 88 | 92 | **155** |
| whole answers | 35 | 50 | 57 | 61 | 66 | **131** |

| corpus | Vera @25 | the agent | corpus | Vera @25 | the agent |
|---|---|---|---|---|---|
| jp_egov (23) | 47.8 | **100.0** | de_gii (35) | 42.9 | **77.1** |
| no_lovdata (17) | 58.8 | **94.1** | fr_legi (23) | 21.7 | **73.9** |
| id_reg_markdown (29) | 34.5 | **89.7** | at_ris (22) | 50.0 | **72.7** |
| tw_law (19) | 68.4 | **89.5** | es_boe (29) | 37.9 | **65.5** |
| us_cfr (15) | 46.7 | **80.0** | eu_lex (20) | 40.0 | **65.0** |
| ca_laws (15) | 26.7 | **60.0** | uk_legislation (22) | 22.7 | **54.5** |
| hk_elegislation (14) | 14.3 | **50.0** | | | |

The agent made 2.3 searches and 4.8 reads per question (max 6 and 13). Vera alone refuses 6 of the
181 at the gate. The agent answered all but one of those 181 with a linked citation.

**Where it loses: the wrong jurisdiction.** Only Hong Kong, the UK and Canada are below 60%.
- **Hong Kong:** a question with no place named reaches other law. Minimum prices for a
  driving school (`hk_w03`) got EU and UK competition law. A bankruptcy question (`hk_w09`)
  got the UK Insolvency Act. Insider dealing (`hk_w08`) was refused until the agent named
  the EU.
- **UK:** crypto tips (`uk_w10`) got only EU MiCA, and capital gains (`uk_w02`) got US rules first.
- **Canada:** the cannabis question (`ca_w11`) was refused even with Canada named. It is the
  one question answered with no citation at all. Several other Canadian questions came
  back with US results.

The gate and the router are Vera's to fix; the agent cannot reach law that no search returns.

**Findings on the corpus, ✗ the ranking:**
- **`id_reg_markdown` holds no statute newer than 2017** (UU per year 2007-2017, none after;
  checked in `std`). UU 6/2023, UU 7/2021, UU 1/2022 and UU 16/2019 are absent. On `id_w13` the
  agent told a 16-year-old she could marry, citing the 1974 age that UU 16/2019 raised to 19.
  It did caveat that the text may be stale. **Done:** a domain in `domains.std.json` may declare a
  `coverage`, which is served in `list_domains` and in every reply's `collections`. Indonesia's
  reads "laws and regulations enacted to 2017 (a few in 2018), none later". The guide tells the
  agent to say so first when its answer rests on such a collection. Checked in `std`: every
  document type's latest `Tahun` is 2017 or 2018. Eval `h1219cov` with the served settings:
  30.4/39.8/44.8/48.6/50.8 (`h4base` 29.8/39.2/44.2/48.1/50.3). Bench, 60 requests:
  1 client p50 833 ms, p95 999; 4 clients p50 1213, p95 1425. The change ranks nothing, and
  ranking work landed since 12-17 accounts for the difference.
  Not yet measured: whether the agent now warns.
- **Norway's editions look old:** a Criminal Code dated 2015-10-01, the Companies Act last
  changed in 2014. This is to check against Lovdata.
- **Links that are not pages:** French results link the DILA bulk `.tar.gz`, and Indonesian
  results link `hf://` dataset paths. The agent cited them because it had nothing else.

**Caveats.** Each session answered 36-37 questions in a row, and context carried over between them:
- `uk_w01` was answered with Canadian law after a run of Canadian questions.
- The US emotional-support-dog question (`us_w08`) was answered with UK law.
- Answers switched language mid-session.

A run that measures the agent alone opens a fresh session per question. On Sonnet this run
used a large share of the user's rate limit. The next 181 run is on Haiku, at most 4 sessions,
and is not comparable to this one.

**The harvest, made to read this run** (`test_advisory.py`, 12 tests):
- **One question per turn:** a turn with no linked answer no longer swallows the next question.
- **Session recaps:** a compaction recap is skipped.
- **Refusals:** a refusal is an answer that cites nothing.
- **Link forms:** `hf://` links and `[text][ref]` reference links are read.
- **Sections in any language** (`section()`):
  - kanji article numbers;
  - `第73-1條`;
  - Norwegian `§ 8-34`;
  - the last `§` before `Abs.`;
  - Spanish article numbers written as words;
  - `art. 438.5` read as `Artículo 438` when only that is on the page.
- **Reprinted results:** a result the agent reprinted through a shell (`<id> <citation> | …`,
  `í` printed as `?`) is used as an exact-match fallback only.

Before these fixes the same transcripts scored 47.0%: most of the gap was the harvest, ✗ the agent.

**Harvested again on 2026-12-23**, after the fixes of §10, the same transcripts score 223/283 (**78.8%**),
159 questions with one or more and 136 whole answers; `runs/human181-sonnet.jsonl` is that harvest. The
tables above are the first one.

## 9. Questions that name a place, not a country (2026-12-21)

People say where they live, not which country they are in. At the user's request the 181
questions were rewritten (Vera e629e8b): 169 now name a region, city or village in the right
jurisdiction (Wels, Brampton, Bad Kreuznach, Jaén, Ghent, Rennes, Kwun Tong, Bekasi, 札幌, Bodø,
新竹, Birmingham, Dayton, ...), 12 already named one, and no question names its country (an
investor's home country stays, as a fact of the case). The old text is kept as `query_country`;
the labels are unchanged, and no place was chosen whose regional law would displace the
labelled national law.

**The agent test on 20 of them** (`advisory/scenarios_place20.json`: one rewritten question from
each of the 13 sets, a second from the seven largest). Four Claude Haiku advisors, five questions
each, Vera as their only source, told that the client names a place and that they must work
out the jurisdiction (runs `agent-place20.jsonl`, `vera-place20.jsonl`):

| | provisions cited | questions with one or more | whole answer |
|---|---|---|---|
| Vera alone, top 25, the old country wording | 14/35 (40.0%) | 11/20 | 7/20 |
| Vera alone, top 25, the place wording | 11/35 (31.4%) | 9/20 | 6/20 |
| **Haiku advisor with Vera, the place wording** | **23/35 (65.7%)** | **16/20** | **14/20** |

The advisors named the right country for all 20 questions, at 3.0 searches and 2.5 reads a
question. Vera alone refused two of them: `eu_w01` (Ghent, Instagram removed an account: refused
in both wordings) and `tw_w08` (彰化, a utility-model patent: refused only with the place).
Where the advisor missed:

- `de_w09` (Rügen, a hotel uses a hobbyist's photo, 0/4): Vera returned Austrian law and the
  Berne Convention for the German copyright question; the advisor declined rather than cite them.
- `id_w01` (Bekasi, progressive car tax, 0/1): the place sent the advisor after West Java's own
  rules, which Vera does not hold, and it settled on Yogyakarta's governor regulation; the label
  is the national UU 28/2009 Pasal 6. A regional place pulls toward regional law.
- `fr_w01` (Rennes, parental leave, 0/1): Vera surfaced a sector collective agreement, never
  Code du travail L1225-47.
- `ca_w01` (Brampton, sponsoring parents, 0/2): a sound answer from the Regulations
  (SOR/2002-227 ss. 117, 130, 133), not the Act's ss. 12-13 the labels name.

Twenty questions are a first read, ✗ a measurement: the full 181 is the next run.

! **The country result is not evidence** (found 2026-12-23). Each advisor's prompt listed its
questions with their ids, and an id names the corpus (`jp_w01`, `hk_w01`), so the advisors could
read the country off the id. That they named the right country 20 of 20 times says nothing about
place names. The provisions cited may be flattered too, since a search that names the country
routes better. The 181 run sends the bare question, no id, in an order shuffled over the corpora
(`scenarios_human181_place.json`).

**Routing on the place wording** (`harness/domain_verdicts.py` through `vera-std`,
`.test/eval/verdicts_human_place.jsonl`, 2026-12-21; ROADMAP lever 3). The question's own
corpus is the engine's first domain for 131 of 181 questions, among the three it searches for
173 (95.6%), and its gate serves it for 166. On the country wording (verdicts of 2026-12-20,
before the ranking layer and the article lookup): 126, 167 and 164. Places route as well as
countries did, and routing is not where the human set's 50.8% @25 is lost: in 173 questions the
right corpus is searched, and the provision is still missed in about half of them.

## 10. The plain agent on the 181 place-name questions (2026-12-23)

Four plain sessions (`claude-sonnet-5-6`, high effort), each in the same empty folder with Vera as
its MCP server and no briefing, were sent the 181 questions of §9 verbatim, one per message, with no
id, in an order shuffled over the corpora. `vera-std` as served. Run
`advisory/runs/human181-place-sonnet56.jsonl`; the baseline is `runs/human181-place-vera.jsonl`,
each question searched once as written:

| Vera alone | @5 | @10 | @15 | @20 | @25 | the agent |
|---|---|---|---|---|---|---|
| provisions cited (283) | 18.4 | 26.9 | 34.6 | 36.7 | 38.2 | **85.2** |
| questions with one or more | 50 | 70 | 84 | 87 | 89 | **166** |
| whole answers | 32 | 48 | 58 | 61 | 62 | **147** |

| corpus | Vera @25 | the agent | corpus | Vera @25 | the agent |
|---|---|---|---|---|---|
| fr_legi (23) | 13.0 | **100.0** | eu_lex (20) | 40.0 | **80.0** |
| tw_law (19) | 68.4 | **94.7** | hk_elegislation (14) | 28.6 | **78.6** |
| no_lovdata (17) | 52.9 | **94.1** | uk_legislation (22) | 27.3 | **77.3** |
| id_reg_markdown (29) | 34.5 | **93.1** | es_boe (29) | 34.5 | **75.9** |
| jp_egov (23) | 43.5 | **91.3** | at_ris (22) | 54.5 | **72.7** |
| de_gii (35) | 34.3 | **88.6** | ca_laws (15) | 26.7 | **66.7** |
| us_cfr (15) | 46.7 | **86.7** | | | |

**The jurisdiction is worked out from the place.** Every one of the 181 answers cites mostly the
question's own corpus (`score` prints the exceptions; there are none). In the run of 2026-12-19, on
the wording that often named no place at all, 16 answers did not, and 8 of those cited nothing from it.

**Against the run of §8**, whose transcripts were harvested again with the harvest as fixed below:
78.8% there (✗ the 75.6% first recorded), 85.2% here; better on 26 questions, worse on 13. ! This is
✗ a like-for-like comparison: the model, its effort, the wording, the question order and the guide
Vera sends all differ. The agent also works harder: 7.2 searches and 9.7 reads per question (max 19
and 20), against 2.3 and 4.8.

**Outside sources** (`advisory.py audit`). No session opened this repository or the labels. Eight
answers, all in one session, also used the web: `id_w13`, `jp_w15`, `es_w07`, `es_w03`, `at_w09`,
`de_w16`, `tw_w05`, `tw_w03`. Only links Vera returned count as cited. Without those eight:
228/262 (87.0%).

**Labels found wrong**, checked in the law's text after the run. The table keeps the original labels:

| question | label | the provision that answers |
|---|---|---|
| `hk_w06` failed breath test | Cap. 374 s. 39 | s. 39A |
| `us_w09` cancel a home equity line | 12 CFR 1026.23 (closed-end) | 1026.15 (open-end) |
| `uk_w03` rent from a lodger | ITTOIA 2005 s. 783A (trading allowance) | s. 791 (rent-a-room) |
| `at_w06` a dentist's advertising | § 53 Ärztegesetz (doctors) | § 35 Zahnärztegesetz |
| `es_w07` eviction for unpaid rent | LEC art. 440 | art. 438, where the steps now stand |
| `id_w13` marriage at 16 | UU 1/1974 Pasal 7, its pre-2019 text | UU 16/2019 (19 years), not in the corpus |

With the first five corrected and `id_w13` left out the agent scores 246/282 (87.2%), the 2026-12-19
run 80.1%, Vera alone 37.9%. ! Only the questions this run missed were checked, so the corrected
figure flatters it; 85.2% is the result.
The five are corrected in the sets since, so `score` now prints 246/283 for this run (`id_w13` keeps its
label). The place in `us_w12`'s bakery question, Burlington (in Vermont and in Ontario), is now Boise.

**What Vera has to fix, from the 181:**
- **Refusals.** The gate refused the first search for 7 of 181: `tw_w08`, `ca_w11`, `eu_w01`, `hk_w08`,
  `eu_w05`, `eu_w09`, `at_w06`, their nearest cluster at 0.439-0.518 under the floor of 0.52. The agent
  recovered by naming the law or the country. A weaker one may stop there.
- **One slot too few.** 41 of 1,757 searches (2.3%) were answered "at capacity" with four agents at once.
- **Neighbours sharing a language.** German questions brought Austrian law first, and Austrian ones
  German (`de_w09`, `de_w13`, `at_w09`); the agent searched again.
- **Old law.** Indonesia's collection ends in 2017-2018. The agent said so in the Indonesian answers
  read during the run, which answers the open point of §8; on `id_w13` it went to the web for the law in force.
- **A mislabelled citation:** PP 43/2014 Pasal 47 was served as `UU 6/2014`. Checked 2026-12-23: all 205 chunks of
  the document carry the type and number of the law it implements. Of the 6,184 Indonesian documents
  whose file name is only their own number (`PP_Nomor_43_Tahun_2014`), **186 (3.0%, 2,823 chunks) carry
  another number or year**, mostly mayors' and regents' regulations; 21 are national. Some may be a wrong
  file name rather than a wrong label. ✗ Vera's: the label is written when Ravel parses the document, so
  the fix belongs there, and a stored label is not edited in place.

**Where the agent loses:** mostly the right law with one supporting provision left out
(`de_w03`, `es_w01`, `de_w13`, `id_w06`), or the regulation cited where the label names the act
(`ca_w01`, `ca_w06`).

**The harvest, fixed during the run** (each fix has a test; none removed a citation from either run):
transcripts printed through a cp1252 console; a Japanese supplementary article beside the law's own;
results saved to a file under a second wording; a law linked over a list; two articles in one link,
singular or plural; annex and schedule numbers; and provisions returned in `exact_matches`.

## 11. Rounds: a person asks again (2026-12-24)

One question with one summarised answer is not how a case goes: people ask a follow-up, and often want the
articles themselves, not a summary. `dev_tools/eval/advisory/rounds_human20.json` holds 20 of the 181 cases,
one or more from each of the 13 corpora, with three rounds in the person's own language:

1. **question**: the case's question, with its labels.
2. **followup**: what that person asks next, leaning on the first answer and naming neither law nor place
   ("Und wenn ich dagegen vorgehen will, wie lange habe ich dafür Zeit?"). Written first; the 29 provisions
   that answer them were then found and read in the database, ✗ through Vera.
3. **quote**: the wording of the articles relied on, "not a summary". Its labels are those of rounds 1 and 2,
   and `dev_tools/eval/advisory/quotes.py` compares every passage the agent presents as a quotation with
   the stored text, word for word: a paraphrase inside quotation marks counts as wrong. It also says how
   many of the articles were quoted, and how many from end to end.

Before any agent run, what the third round needs of Vera was measured: each of the 279 provisions that label
the 181 questions, asked for by the citation Vera prints. **59 were not found** (Hong Kong 3 of 14 found,
Canada 4 of 14), some refused. The word-for-word lookup built for it is in `EVAL.md` (`CITED_CHUNKS`).

**The run.** Four plain sessions (`claude-sonnet-5-5`, high effort) in the empty folder of §10, five cases
each, 60 messages sent verbatim, each after the answer to the one before; no session was told it is a
test. `vera-std` as served, one embedding job running beside it. Run `advisory/runs/rounds20-sonnet55.jsonl`
(`advisory.py harvest` and `score --rounds rounds_human20.json`); Vera alone is each message searched once
as written (`advisory.py vera`, first k):

| provisions cited | @5 | @10 | @15 | @20 | @25 | the agent | answers citing one or more |
|---|---|---|---|---|---|---|---|
| question (33) | 24.2 | 36.4 | 42.4 | 42.4 | 48.5 | **93.9** (31) | 20 of 20 |
| follow-up (29) | 3.4 | 6.9 | 6.9 | 6.9 | 6.9 | **96.6** (28) | 20 of 20 |

- **A follow-up means nothing alone** ("What if we are divorced by then?"): Vera finds 2 of its 29 provisions
  from the words as written. The agent carries the case into its own query, and finds 28.
- **The missing three** are one supporting provision each beside the main one: ET art. 53 (`es_w08`), and one
  each in the first answers of `de_w09` and `at_w02`.
- **Less work than §10:** 1.8 searches and 3.3 reads per answer. ! ✗ like for like: another model, and
  follow-ups that lean on what is already read. On the same 20 first questions the run of §10 cited 32 of 33.
- **Audit:** 74 searches, none refused, none at capacity, no source outside Vera, no label seen.

**The quotations** (`quotes.py`): **628 of 634 passages are the stored text word for word**; 59 of the 61
provisions were quoted, 35 from end to end. The others were quoted in part, the cuts mostly marked `[…]`.
! `quoted` flatters a little: ET art. 53 counts through a sentence it shares with art. 55. The six:

| passage | what it is |
|---|---|
| 会社法第八百三十一条 | one comma left out |
| SOR/2019-150 s. 11 | one word added: "provide *them* the standard of treatment" |
| ErbStG § 19 | the table's header, shortened |
| three more | no quotation of a law: a heading, the agent's own words between two terms, its own earlier answer |

- **The agent quotes from what it has read:** one search and no read in 20 quote rounds. So the lookup of a
  cited provision (`CITED_CHUNKS`) was hardly exercised here.
- **Asking again corrects.** Going back to the text, the agent withdrew a claim of its own in `at_w02` and
  `id_w07`; the follow-up of `hk_w05` found the home-loan exception (Cap. 622 s. 509) its first answer lacked.

**What Vera has to fix, from the rounds:**
- **`read_chunk` named no citation** (fixed the same day): 133 of 133 reads returned a title and a link only. The harvest missed a
  provision for it (fixed, with a test; the 181 run of §10 scores the same), and an agent must remember which id was which.
- **A read stopped at 4,000 characters** (8,000 since, `MCP_ENGINE.md`): 19 of 133 were cut and not all were
  continued. `us_w04` answered on half of 8 CFR 216.5 and said so.
- **Canada has no page to open:** its results link a raw XML file, and the agent gave the publisher's home page.
  The page rule exists, but the site answers every check with a bot test, so it stays unbuilt (Ravel `PAGES.md` §3).

! 20 cases, all from the 181, by one model: 39 of 40 and 40 of 40 are not told apart here. Five people's cases
shared a session, and two sessions answered some later cases in the language of the first; that is the test's
doing, ✗ Vera's.
