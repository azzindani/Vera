# EVAL.md

The harness that turns "should work" into "measured to work". Every recall number in the
docs comes from here. The scripts live in `dev_tools/eval/` and never run on the query path.

---

## 1. Run it

One measurement, one command, from what git holds:

```bash
python -X utf8 dev_tools/eval/eval_corpus.py std_all --label calibrated     # every set, one engine
python -X utf8 dev_tools/eval/eval_corpus.py std_ca_laws                    # one set
python -X utf8 dev_tools/eval/eval_corpus.py std_all --label blind13 \
  --set DOMAINS_PER_QUERY=13 --set DOMAIN_MARGIN=1                           # a knob, for this run only
```

`dev_tools/eval/corpora.json` says, per entry, which database and volume serve it, which
`DOMAINS_FILE` and algorithms the engine loads, its engine settings, and which question sets
score it (with `split`). `dev_tools/eval/eval.env` holds the rest; the operator's `.env` is
never read (principle 11). The database password is passed as `EVAL_DB_PASSWORD` in the
environment and never printed (§7.14).

What a run does: starts the database container from its volume if it is down (never over a
volume another container holds), recreates the eval engine (`vera-mcp`, port 8081) against
it, waits for its canary, then scores every set through the engine over HTTP with `e2e.py`.
It writes a summary and per-case results to `.test/eval/<entry>_<label>.*`.

Options: `--set KEY=VAL` (an engine setting for this run), `--label` (names the output),
`--split fresh|holdout`, `EVAL_REWRITES=<file>` (rewordings sent with each question),
`EVAL_ARGS='{"expand":["siblings"]}'` (per-request arguments), `EVAL_CLIENTS=<n>` (questions in
flight at once; the engine's `MAX_CONCURRENCY` by default, 1 for one at a time). Replies are
scored in the set's order, so Recall is the same at any number (`test_e2e.py`); latency read
off such a run is latency under load (`load_test.py`).

! `e2e.py` scores **through the shipped binary**. A harness that reimplements routing and
fusion measures itself: the first one reported 50.0% for an engine that delivered 38.6%.

---

## 2. The question sets

| set | corpus | in-domain | off-topic | held out | notes |
|---|---|---|---|---|---|
| `queries.json` | Indonesia | 606 | 106 | 168 | the training set: every fit, sweep and simulation reads it |
| `queries_fresh.json` | Indonesia | 468 | 55 | | drafted after the engine's levers were chosen; read only by `--split fresh` |
| `queries_ca_laws.json` | Canada | 114 | 16 | 50 | |
| `queries_us_cfr.json` | US CFR | 115 | 16 | 45 | |
| `queries_jp_egov.json` | Japan | 135 | 16 | 45 | Japanese |
| `queries_de_gii.json` | Germany | 121 | 16 | 44 | German |
| `queries_fr_legi.json` | France | 125 | 16 | 43 | French |
| `queries_no_lovdata.json` | Norway | 123 | 16 | 50 | Norwegian |
| `queries_es_boe.json` | Spain | 87 | 16 | 41 | Spanish |
| `queries_us_fr.json` | US Federal Register | 98 | 16 | 28 | ✗ yet in `std_all` |
| `queries_eu_lex.json` | EU | 88 | 16 | 35 | ✗ yet in `std_all` |
| `queries_hk_elegislation.json` | Hong Kong | 131 | 16 | 51 | ✗ yet in `std_all` |
| `queries_tw_law.json` | Taiwan | 143 | 16 | 57 | Traditional Chinese; ✗ yet in `std_all` |
| `queries_uk_legislation.json` | UK | 117 | 16 | 49 | ✗ yet in `std_all` |
| `queries_at_ris.json` | Austria | 130 | 16 | 52 | German; ✗ yet in `std_all` |

**How a set is made** (`dev_tools/eval/draft/`):

1. **Sample**: `sample_corpus.py --config draft/corpus_<corpus>.json` takes one clause per
   document, stratified by instrument type, with markers in the corpus's language.
2. **Draft**: the drafter writes only the question, keyed by the sampled clause, under
   fixed rules: answered by this clause alone; phrased the way a citizen or official asks;
   no run of 4+ words copied from the clause; never the instrument's number unless the
   type is `exact_ref`. Boilerplate (entry into force, delegation, purpose, definitions
   shared by many instruments) is skipped.
3. **Check**: `check_citation.py` (and `check.py` for Indonesia) reads every label back from
   `chunks`. It rejects 6+ copied words (a CJK character counts as half a word), an
   instrument number outside `exact_ref`, and a label that does not resolve to its own
   clause. Holdout is chosen by md5 of the id.
4. **Off-topic**: 8 general questions and 8 about other jurisdictions per set.

**Labels are article-level**, ✗ chunk-level: any chunk of the labelled article (or, for
`exact_ref`, of the named instrument) is a hit, so a re-chunk does not invalidate a set.
`near_duplicates` lists twins (another document holding a near-identical clause, cosine
distance < 0.03); `underspecified` cases score a twin as a hit.

**Calibration** reads only the training split: `dev_tools/eval/sets/calibration/<corpus>.train.json`
(`holdout: false`, plus general off-topic questions where a set has fewer than 10).

**The fresh set is used once per lever.** A lever is chosen on `queries.json` and then
scored on `queries_fresh.json`. A lever tuned against the fresh set makes it a second
training set.

**Issue sets** (`draft/issues.py`, in progress). The sets above have one right provision
per question; a person brings an issue that several provisions answer, across several laws,
and usually knows none of their numbers. Nobody here can say which provisions answer an
issue, so the labels come from where the answer is already stated: a court decision names
the provisions it applied. The question is drafted from the court's own statement of the
issue, rewritten as a person would ask it, never naming a labelled law. Built so far:

| corpus | from | candidates | drafted | labels |
|---|---|---|---|---|
| `at_ris` | VfGH headnotes (`Leitsatz`) and norms (`Normen`) in RIS's Judikatur listing | 2,764 decisions with 2+ substantive provisions in force | 138 | 138 kept, every label resolves (`issues_at_ris.json`) |
| `fr_legi` | Cour de cassation / Conseil d'État abstracts (`ANA`) since 2017 and the articles their `LIENS` name, procedure codes dropped (`sample-fr`) | 899 of 400,000 decisions scanned; 300 sampled over 187 areas | 265 | 265 kept, every label resolves (`issues_fr_legi.json`) |
| `uk_legislation` | GOV.UK detailed guides and the sections of Acts each links or names (`sample-uk`): a guide is the government's own account of what applies | 167 of 10,540 guides cite 2+ sections the corpus holds; 29 areas | 82 (guides a person or business would ask about; glossaries, privacy notices and tax-form pages left out) | 82 kept, every label resolves (`issues_uk_legislation.json`) |

One engine over the domains of `std` (`eval_corpus.py std_<corpus>_issues --label issues1`;
France 2026-12-05 with 13 domains, Austria and the UK 2026-12-06 with 14):

| set | n | | @5 | @10 | @15 | @20 | @25 | MRR |
|---|---|---|---|---|---|---|---|---|
| `fr_legi` | 265 | Recall (any labelled provision) | 30.6 | 38.5 | 41.1 | 43.4 | 48.3 | 0.208 |
| | | coverage (share of labelled provisions) | 15.6 | 20.6 | 23.1 | 25.2 | 27.8 | |
| `at_ris` | 138 | Recall | 21.7 | 25.4 | 25.4 | 27.5 | 29.0 | 0.175 |
| | | coverage | 8.6 | 12.0 | 12.0 | 13.0 | 13.3 | |
| `uk_legislation` | 82 | Recall | 22.0 | 34.1 | 39.0 | 43.9 | 43.9 | 0.155 |
| | | coverage | 7.6 | 15.0 | 17.3 | 21.1 | 22.5 | |

France ±5.9 points on Recall@5, Austria ±8.2, the UK ±10.6. The single-provision French set is 53.6 / 72.0 @5 / @25
in the same engine (`std_all --label calibrated`): a question in a person's words, with no
article number and no law named, loses another 24 points @25, and the engine finds under a
third of what the court applied. Austria is lower again, likely (✗ measured) because a VfGH
headnote states a constitutional question, and its norms are the statute under review and the guarantee it is
measured against, often in different laws. The gate refused none of the 265, 138 or 82.

In progress: German federal decisions (`sample-de`: `titelzeile`/headnote + `<norm>`, the
same "§ 4 InsO" form `de_gii` uses; 85,294 decisions on rechtsprechung-im-internet.de),
CJEU judgments (the articles the Cellar records each one interprets,
`cdm:case-law_interpretes_resource_legal` with its location, in `eu_lex`). A court applies
what its case needed, ✗ everything relevant to the issue: these labels are a floor, and
coverage against them is never completeness.

! **No set has been reviewed by a domain expert.** The checks catch a label that does not
resolve and a question that leaks; they cannot catch a clause that only seems to answer.
`draft/review.py export` writes a review sheet (`review/review-001.csv`, 120 cases, 0
reviewed); `EVAL_REVIEWED=1` scores only labels a reviewer confirmed.

---

## 3. Current results · `std`

### 2026-12-21 · the named-article cap: kept at 20,000

fr009 ("l'article 3 du décret n°2013-987") misses although its decree is in `fr_legi`: 64,786
chunks there carry "article 3" (184,046 in `fr_jorf`), the title scoring reads the first 20,000,
and two other decrees of a November are promoted. Scoring every match, simulated
(`named_article_sim.py all1220rd1 --cap 10000000 --pool 30 --k 2`): Recall@5 1,065 → 1,068,
@25 1,302 → 1,303 of 1,429. Three and one questions do not pay for an index carrying the title
in every schema (a title filter without one: 4.7 s on `fr_legi`). Left at 20,000.

### 2026-12-21 · `PER_ARM_K=40` re-measured under the tail order: rejected again

Of the 37 human questions whose own corpus answered but whose provision missed the top 25
(`studies/citizen_miss.py h1220art3`), 26 are *dense-deep*: the vector places the provision
around rank 75 of its corpus (median), past the 20 candidates an arm returns. Rejected on
12-17 at 50 and 100; re-measured at 40 because the tail below rank 10 is now ordered by dense
distance (`DENSE_TAIL_FROM=10`), which could place the deeper candidates. It does not: human
29.8/39.8/45.9/48.6/51.4 (from 31.5/40.9/45.3/48.6/50.8), and the first four of the thirteen
sets lose, Canada 77.2 → 72.8 @5, Japan 80.0 → 73.3 @10, US 88.7 → 86.1 @25
(`h1221pk40`, `all1221pk40`, stopped after four sets). The deeper candidates crowd out the
fused ones; more of them is not the way to the dense-deep provisions.

### 2026-12-21 · a named article looked up in every language (`CITATIONS_FILE`), served

The exact arm read Indonesian citations only (`identifier.rs`), so "l'article D615-28 du
code rural" or "§ 55 Druckgerätegesetz" was ranked on meaning, as one candidate among sixty.
`config/citations.json` gives, per language a domain declares, how a question names an
article (`l'article D615-28`, `§ 55`, `section 522.34`, `artículo veinte`, `第四十三条`,
`第43條`, `43 §`) and one normalisation for both sides; the database computes the stored side
with `public.vera_article_key` and an index on it (`migrations/0008_article_key.sql`, applied
to all 20 `std` schemas). The chunks carrying the designation (at most `NAMED_ARTICLE_CAP`,
20,000) are scored on how many of the question's words their law's title holds (whole words of
5+ letters, abbreviations such as `InsO`, numbers such as `7/2020`; for CJK, character pairs of
the run before 第), the best `NAMED_ARTICLE_POOL` (30) are ranked by meaning, and
`NAMED_ARTICLE_CHUNKS` (2) are put first (`crates/mcp/src/articles.rs`).

Simulated first, offline over the 1,429 questions outside Indonesia
(`dev_tools/eval/studies/named_article_sim.py all1220rd1 --cap 20000 --pool 30 --k 2`):
Recall@5 1,050 → 1,065, @25 1,295 → 1,302. What the simulation and the runs rejected:

| variant | @5 | @25 | why not |
|---|---|---|---|
| every match ranked by meaning | +18 | +9 | "section 7" is 2,161 chunks in `ca_laws`: 11.8 s cold, the search timed out |
| … capped at 300 matches | +4 | +3 | the common designations were the gain |
| title words of 3+ letters | +11 | +7 | "der", "die" outvoted `InsO` (11 questions pushed out) |
| CJK run suffixes | (run `all1220art2`) | | 附則 第三条 is in hundreds of laws: Japan @10 −1.5 |
| five chunks put first | (run `all1220art2`) | | Norway @25 −0.8 (no107, 22 → 27) |

The run (`all1220art3`, `h1220art3`; the served flags plus `CITATIONS_FILE=/cfg/citations.json`):
thirteen sets **73.5/82.1/86.8/88.6/90.4** (from 72.9/81.8/86.5/88.4/90.1), human
**31.5/40.9/45.3/48.6/50.8** (unchanged: its questions seldom name an article). Off-topic
refused 182/236, right domain 1803/1890.

| set | before @5/10/15/20/25 | after |
|---|---|---|
| Canada | 75.4/84.2/90.4/93.0/93.0 | 77.2/85.1/91.2/93.0/93.0 |
| Germany | 83.5/90.9/92.6/94.2/95.9 | 85.1/91.7/93.4/95.0/96.7 |
| Spain | 62.1/73.6/81.6/83.9/89.7 | 63.2/74.7/82.8/85.1/90.8 |
| France | 52.0/58.4/62.4/64.0/68.8 | 53.6/60.0/64.8/66.4/71.2 |
| Japan | 65.2/79.3/87.4/91.1/91.9 | 66.7/80.0/87.4/91.1/91.9 |
| Norway | 76.4/85.4/91.9/91.9/94.3 | 78.0/86.2/91.9/91.9/94.3 |
| Taiwan | 93.0/97.2/97.9/99.3/99.3 | 93.7/96.5/97.9/99.3/99.3 |

The other six sets are unchanged. ! Taiwan's @10 is one question, tw143, which names no
article and is not touched by the lookup: an engine with and one without `CITATIONS_FILE` return
the same top 25 for it (2026-12-20); it ranks 10 in the runs before and 13 in both runs after,
a difference between runs, ✗ this change. Bench, human questions, 60 requests: 1 client p50/p95
**1467 / 1850 ms** (1417 / 1885 before), 4 clients **1959 / 2914 ms** (2015 / 2902).

Served (`vera-std` recreated with `CITATIONS_FILE=/cfg/citations.json`). ! Off in the engine's
default: a database without migration 0008 would refuse to start with it set.

### 2026-12-24 · a provision asked for by its own citation, and the wait for a slot

A follow-up asks for the article itself (`HUMAN.md` §11). Each of the 279 provisions that label the human
set, sent as a query in the words Vera prints (`Cap. 571 s. 270`):

| | found | first |
|---|---|---|
| before | 220 | 161 |
| **with `CITED_CHUNKS`** (`vera-std`) | 277 | **277** |

Hong Kong had 3 of 14, Canada 4 of 14, and some were refused: the named-article lookup needs a word of the
law's title, and these citations have none. A citation is now looked up whole on an index
(`migrations/0009_citation_index.sql`, 308 MB and two minutes for the 20 corpora); its corpus is searched
first, it is never refused, and all its parts come back. Asked as a sentence in the person's language it does
the same (275 and 275, before the last fix). Left: a schedule (`Cap. 112 Sch. 8`, stored with no article, as a
law's own title is) and `UU 25/2007 Pasal 12`, which the Indonesian lookup misses.

- ! **First built around every number**, it cost each question holding one 75 random index pages in each of
  20 corpora. It now runs only around an article the question names.
- **Recall:** human set identical (65.7/78.5/84.0/85.6/86.7, `h1224cite`, on the first build); thirteen sets
  with the blind rewordings 73.9/83.0/87.9/89.9/91.6 → **74.0/83.1/87.9/89.9/91.6** (`all1224cite`), twelve of
  them unchanged at every cut-off, the US CFR 79.1/86.1/89.6/90.4/90.4 → 81.7/87.8/90.4/91.3/91.3, where the CFR pattern
  also cut `54.4980B-7` short. Off-topic refused 182/236 as before.
- **Speed:** as the engine before it, side by side: 3.9 s against 4.0 at 1 client, 6.8 against 7.2 at 4, on a
  machine short of memory (`HARDWARE.md` §3).

**`QUEUE_WAIT_MS` 2000 → 15000 on `vera-std`.** In the 181 agent test 66 of 3,070 calls were answered "at
capacity": agents send 2-8 calls at once, there are 6 slots, and a search took 4.4 s at the median, so
a 2 s wait seldom met a free slot. Twelve clients asking without pause, with rewordings, 60 requests:
**52 refused at 2 s, 16 at 15 s**. The compose default stays 2000, sized for searches of about a second.

### 2026-12-23 · a refused question, and the rewording beside it

In the 181 agent test (`HUMAN.md` §10) the gate refused the first search of 7 questions (`tw_w08`,
`ca_w11`, `eu_w01`, `hk_w08`, `eu_w05`, `eu_w09`, `at_w06`): a person's words lie at 0.44-0.52 from the
nearest cluster, under the floor of 0.52. All 7 carried rewordings, which the gate does not read.

- **A rewording sent as the `query`, the question as a rewording:** all 7 served, the labelled
  provision at rank 1, 2, 6, 2, 3, 1 and 1 with the better of them. (For `hk_w08` and `eu_w05` the first of the two is
  refused as well, the second served.) Question and rewording joined in one query: 3 of the 7
  refused still.
- **Letting a rewording pass the gate by itself: measured, ✗ built.** Of the 182 off-topic questions
  refused, 56 name a foreign jurisdiction and would stay refused; for the other 126 a hypothetical
  answer was written blind (`sets/rewrites/offtopic_answers.json`) and **47 were served** through it
  ("oil is changed every 10,000 km" lies near a vehicle regulation). A higher floor for rewordings does
  not separate them: the 7 real questions reach 0.54-0.72, the 47 reach 0.52-0.65.
- **Built instead:** the refusal's `hint` and rule 7 of the guide say to ask once more with a rewording
  as the `query`. Ranking and refusals are unchanged. ! Whether agents follow it is not yet measured.

### 2026-12-23 · the human set as an agent asks it: 85.1% @25 in one search

In the 181 agent test 180 of the 181 first searches carried rewordings (two each, mostly), written by
Sonnet 5.6 from the question alone, before Vera had returned anything for it. They are kept as
`sets/rewrites/human_agent_first.json`. The human set, served flags, the question verbatim with those
rewordings (`h1223agent`, `EVAL_REWRITES`) against the question alone (`h1223fix`):

| human (181) | @5 | @10 | @15 | @20 | @25 |
|---|---|---|---|---|---|
| the question alone | 27.6 | 38.7 | 46.4 | 48.1 | 49.2 |
| **with the agent's rewordings** | **60.2** | **76.2** | **82.3** | **84.0** | **85.1** |

@5 gains 60 questions and loses 1, @25 gains 65 and loses none. Every provision of a question that
needs several: 14.9 → 52.2 @25. Lowest @25: the EU 54.5, Hong Kong 66.7, the UK 69.2, Canada 76.9;
Japan and Spain reach 100.

- **This is the figure for Vera in use.** The question alone stays the control for ranking work, since
  it needs no model.
- ! The rewordings are the agent's knowledge of the law, ✗ Vera's: a weaker model writes worse ones, and
  the single blind sentence of `unified_all_blind_hyde.json` was worth 2.0 points on the regulation sets,
  whose questions already speak the law's language.

**`REWORDING_WEIGHT` on the same questions** (`h1223agent_w05`, `h1223agent_w20`, image `vera-engine:rw`):

| weight | @5 | @10 | @15 | @20 | @25 | every provision @25 (67) |
|---|---|---|---|---|---|---|
| 0.5 | 48.6 | 56.9 | 62.4 | 68.0 | 69.6 | 40.3 |
| **1.0 (served)** | 60.2 | 76.2 | 82.3 | 84.0 | 85.1 | **52.2** |
| 2.0 | **64.1** | **77.3** | 81.8 | **84.5** | **85.6** | 49.3 |

2.0 gains 10 questions @5 and loses 3; @25 it gains 3 and loses 2, which is no difference, and whole
answers fall. **✗ Taken:** on the thirteen sets (`all1223rw20`) it loses what 1.0 won and more, the six sets
with a rewording 71.2/80.1/85.5/88.2/90.3 → 65.3/73.0/75.9/77.3/**78.0**, Indonesia 90.4 → 72.9 @25. With
RRF's k of 60 a rewording's 25th result (2/85) outvotes the question's first (1/61), so whatever only the
question found leaves the top 25. The human questions hide it: there the question alone finds little.
1.0 stays, between the two.

**The 27 missed @25** (weight 1.0), by the first result: **7 refused** (six under the centroid floor, which
the new `hint` addresses; `hk_w12` because "a Singapore software company" names a country not served,
though the question is about Hong Kong), **10 answered first from another corpus** (`ca_w05`, `ca_w06`,
`hk_w02`, `hk_w07`, `no_w03`, `uk_w01`, `uk_w09`, `uk_w10`, `us_w02`, `us_w03`), **10 from their own
corpus** with the labelled provision deeper (27, 28, 39, 45, 58) or not in the pool.

**Which corpora are searched is the question's choice alone**, whatever the rewordings say. Asked of all 181
on `vera-std`, each rewording also sent as a query of its own: of the 174 questions served, the question
selects its own corpus for 171 and a rewording for the other 3 (`ca_w05`, `uk_w01`, `us_w02`, all three
missed). At most 1.7 points for one more gate per rewording: ✗ built. In the other 7 answered first by
another corpus, their own was searched and lost in the merge.

**The merge across corpora, with rewordings** (image `vera-engine:merge`). `DOMAIN_MERGE=dense` takes the
next result from the corpus whose next result lies nearest, but a result the question and a rewording
both found kept the question's cosine, and one only a rewording found carried the rewording's.

| human (181), the agents' rewordings | @5 | @10 | @15 | @20 | @25 | @5 +/− | @25 +/− |
|---|---|---|---|---|---|---|---|
| today (`h1223agent`) | 60.2 | 76.2 | 82.3 | 84.0 | 85.1 | | |
| **`REWORDING_COSINE=best`** (`h1223agent_cos`) | **65.7** | **78.5** | **84.0** | **85.6** | **86.7** | 11/1 | 4/1 |
| `DOMAIN_MERGE=ranks`, turns (`h1223agent_ranks`) | 62.4 | 76.8 | 81.8 | 85.1 | 86.2 | 9/5 | 3/1 |

`best` compares every result by the highest cosine any wording gave it. Won @25: `de_w13` (58 → 2),
`eu_w02` (28 → 8), `no_w03` (none → 3), `us_w03` (none → 12); lost: `hk_w01` (24 → 58). It changes no order
inside a corpus, and nothing at all for a search without rewordings. Turns give less and lose more: ✗ taken.

**Served: `REWORDING_COSINE=best`.** The thirteen sets with the blind rewordings (`all1223rwcos` against
`all1223rw`): 73.7/82.7/87.6/89.6/91.5 → **73.9/83.0/87.9/89.9/91.6**, the six sets that send one
71.2/80.1/85.5/88.2/90.3 → 71.5/80.7/86.0/88.8/90.4 (France 78.4 → 80.0 @25; Canada @5 gains 1 and
loses 3). The seven that send none are identical, off-topic refused 182/236 and right domain 1803 as
before.

### 2026-12-23 · what an agent's rewording is worth on `std`

The thirteen sets with the served flags and `EVAL_REWRITES=dev_tools/eval/sets/rewrites/unified_all_blind_hyde.json`
(`all1223rw`): one hypothetical answer per question, written from the question alone, for the
1,078 questions of six sets; the other seven sets send none and are the control. Over all 1,897:
73.5/82.1/86.8/88.6/90.4 → **73.7/82.7/87.6/89.6/91.5**, off-topic refused 182/236 and right
domain 1803 as before (the question alone decides the gate). The control moved by nothing but
one Taiwanese question at @10.

| set | without | with one rewording | @5 +/− | @25 +/− |
|---|---|---|---|---|
| Canada (114) | 77.2/85.1/91.2/93.0/93.0 | 81.6/88.6/91.2/92.1/93.0 | 11/6 | 2/2 |
| Germany (121) | 85.1/91.7/93.4/95.0/96.7 | 90.9/94.2/95.9/96.7/96.7 | 10/3 | 1/1 |
| France (125) | 53.6/60.0/64.8/66.4/71.2 | 58.4/64.8/71.2/74.4/78.4 | 14/8 | 11/2 |
| Indonesia (468) | 70.9/79.1/84.2/86.8/88.5 | **65.2**/76.9/84.8/88.0/90.4 | 35/62 | 20/11 |
| Japan (135) | 66.7/80.0/87.4/91.1/91.9 | 72.6/80.7/84.4/88.9/92.6 | 16/8 | 2/1 |
| US CFR (115) | 73.0/81.7/84.3/87.0/88.7 | 77.4/86.1/88.7/90.4/90.4 | 10/5 | 2/0 |
| **the six (1,078)** | 70.9/79.3/84.1/86.5/88.3 | **71.2/80.1/85.5/88.2/90.3** | 96/92 | 38/17 |

Smaller than the +3.3 @25 of the old six-corpus database (87.7 → 91.0), and uneven: France
gains 7.2 points @25, while Indonesia loses 5.7 @5. The question and its rewording vote as
equals in the fusion, so a passage only the rewording found outranks a good result of the
question. `REWORDING_WEIGHT` (default 1.0, today's behaviour) makes that vote a setting.

**Half weight, measured and not taken** (`all1223rw05`, image `vera-engine:rw`, the same flags and
rewordings with `--set REWORDING_WEIGHT=0.5`; the control sets do not move):

| | the six sets (1,078) | all (1,897) | Indonesia (468) | France (125) |
|---|---|---|---|---|
| no rewording | 70.9/79.3/84.1/86.5/88.3 | 73.5/82.1/86.8/88.6/90.4 | 70.9/79.1/84.2/86.8/88.5 | 53.6/60.0/64.8/66.4/71.2 |
| weight 1.0 | 71.2/80.1/85.5/88.2/**90.3** | 73.7/82.7/87.6/89.6/**91.5** | 65.2/76.9/84.8/88.0/90.4 | 58.4/64.8/71.2/74.4/78.4 |
| weight 0.5 | **72.4/81.3**/85.4/88.5/89.2 | **74.3/83.3**/87.6/89.7/90.9 | 67.9/79.3/84.4/88.2/88.9 | 55.2/64.8/68.8/73.6/74.4 |

It gives 1.2 points more @5 and takes 1.1 of the 2.0 won @25, and Indonesia still loses 3.0 @5. The
target is @25, so the default stays 1.0. This is no corner case: in the 181 agent test
(`HUMAN.md` §10) the agents sent rewordings with 1,082 of their 1,757 searches (62%).

### 2026-12-22 · `CLUSTERS_PROBED=24` on the thirteen sets: more recall, 2.4× the latency, not served

The thirteen sets with the served flags and 24 probed clusters instead of 12 (`all1222p24`):
**74.7/83.6/87.3/89.0/90.8** against 73.5/82.1/86.8/88.6/90.4, off-topic refused 182/236 as
before, right domain 1805. @25 gains 12 questions and loses 4, at most one a set (France +3,
Austria +2/−1, Indonesia +1/−1, Japan −1, US −1). Human (place wording) 27.6/38.7/46.4/48.1/49.2
→ 28.2/39.2/45.9/48.1/49.7.

The bench, human questions, 60 requests, `vera-std` recreated for it and then restored to 12,
both runs taken the same evening with the embed running:

| | 1 client p50/p95 ms | 4 clients p50/p95 ms |
|---|---|---|
| **12 clusters (served)** | **1851 / 3020** | **3283 / 4751** |
| 24 clusters | 4440 / 6680 | 6773 / 10438 |

Twice the clusters cost 2.4× the latency at one client and 2.1× at four, for +0.4 @25: the cost
`HARDWARE.md` §5 predicted (a stream of questions no longer fits the cache), on a laptop whose
SSD is shared with the embed. Not served. A recall-first deployment with spare I/O may set it:
`CLUSTERS_PROBED` stays configuration (`CLAUDE.md` §5.7).

### 2026-12-22 · inside the law found, and wider probing: the human set

Three dials on the place-wording human set against `h1222place` (27.6/38.7/46.4/48.1/49.2),
each alone on the served flags:

| | @5 | @10 | @15 | @20 | @25 | questions that moved |
|---|---|---|---|---|---|---|
| `ROUND_SCAN=60` (`h1222scan60`) | 27.6 | 38.7 | 46.4 | 48.1 | 49.2 | none |
| `ROUND_PER_DOCUMENT=4` (`h1222rpd4`) | 27.6 | 38.7 | 45.9 | 48.1 | 49.7 | es_w09 missed → 25; jp_w08 14 → 16 |
| `CLUSTERS_PROBED=24` (`h1222p24`) | 28.2 | 39.2 | 45.9 | 48.1 | 49.7 | es_w06 missed → 4; five ±1 rank, at_w10 14 → 21 |

A deeper scan of the law found returns the same chunks: where the law is found and its labelled
article is not, that article is not near the question by either signal inside its own law, so
more rows of the same signals cannot surface it. Wider probing reaches one of the seven questions
`cluster_rank.py` put beyond 12; it runs on the thirteen sets next (`all1222p24`), and its cost
is latency (`HARDWARE.md` §5), so the bench decides with it. Neither round dial is served.

### 2026-12-22 · the human set in place wording, and `DOMAIN_NAMED=legal` with its floor: kept off

**The served baseline on the place wording** (`h1222place`, served flags; the questions name a
town or region, never the country, `HUMAN.md` §9): **27.6/38.7/46.4/48.1/49.2**, right domain
140/174, against the country wording 31.5/40.9/45.3/48.6/50.8 (`h1220art3`). This is the human
baseline from now on. With the five labels corrected on 2026-12-23 it is the same at every cut-off
(`h1223fix`).

**`DOMAIN_NAMED=legal DOMAIN_NAMED_FLOOR=0.62`** (`all1222floor`, `h1222floor`): human identical;
thirteen sets 73.5/82.2/86.9/88.7/90.4, Hong Kong one question better at every cut-off
(77.9/87.8/88.5/90.8/91.6 → 78.6/88.5/89.3/91.6/92.4), every other set identical, but **one more
Indonesian off-topic question served** (refused 35/49 → 34/49; all 182 → 181/236). Kept off: a
refusal lost for one question gained.

**Where the human misses are** (`studies/citizen_miss.py h1222place`; a probe through `vera-std`,
`.test/eval/miss_samedoc_h1222place.json`): of 92 questions missed @25, 29 are dense-deep
(the labelled chunk in cluster 1-3, median dense rank 81), 7 far, 3 vocabulary, 2 routing. **47
of the 92 have the labelled law itself in the top 25, 29 of them in the top 5**: the law is
found and another of its articles is returned. `studies/cluster_rank.py`: 82 of 89 misses have
a labelled provision inside the 12 probed clusters. The lever is inside the law found, ✗ more
clusters: `ROUND_PER_DOCUMENT` and `ROUND_SCAN` are measured next, with `CLUSTERS_PROBED=24`.

### 2026-12-20 · a second round inside the first law (`ROUND_DOCUMENTS=1`), served

The later round of the table below, searching inside the first regulation of the ranking
instead of the first three (`DENSE_TAIL_FROM=10 ROUNDS=2 ROUND_DOCUMENTS=1`; `all1220rd1`,
`h1220rd1`). It finds what three did: thirteen sets **72.9/81.8/86.5/88.4/90.1** (three laws
72.9/81.8/86.5/88.4/90.1), human **31.5/40.9/45.3/48.6/50.8** (the same). Against the layer
alone: Japan @20 85.2 → 91.1, Norway @15 87.0 → 91.9, France @25 66.4 → 68.8, Spain @25 87.4 →
89.7; one question fewer in Austria and Germany @20 and in the EU @25, three of 468 in Indonesia
@25 (89.1 → 88.5). Off-topic refused 182/236, right domain 1802, as before. The bench, human
questions, 60 requests:

| | 1 client p50/p95 ms | 4 clients p50/p95 ms |
|---|---|---|
| layer on, no round | 1105 / 1521 | 1667 / 2584 |
| **round in the first law** | **1417 / 1885** | **2015 / 2902** |
| round in the first three | 4362 / 7547 | 3315 / 5310 |

Served (`vera-std` recreated with the three settings). ! A deployment choice, ✗ the engine's
default: `ROUNDS` stays 1 in `.env.example`, so a deployment opts in.

### 2026-12-20 · the ranking layer on in `std` (`algorithms.rules.json`), served

Every `std` domain ranked with `algorithms.no_prior.json`, whose all-zero weights make the
composition inert (`Composition::is_inert`), and `Pipeline::ranking_on` then switches off the
whole ranking layer, ✗ only the metadata priors: the revoked-below-revoker order (`SCORING.md`
§11, so Spain's loaded repeal records never reordered anything), the in-document order (an
article above its own explanation, operative text before definitions) and the later rounds.
`config/algorithms.rules.json` is `no_prior` with `relevance_floor` 0.01: every metadata weight
still 0, the layer on. The settings of 2026-12-17 otherwise (`all1220rules`, `h1220rules`;
`all1220rounds`, `h1220rounds` add `DENSE_TAIL_FROM=10 ROUNDS=2`):

| set @5/10/15/20/25 | served before (`all1220off`) | layer on | + rounds |
|---|---|---|---|
| Austria | 84.6/87.7/88.5/90.0/93.1 | 84.6/87.7/90.0/91.5/93.8 | 84.6/87.7/90.8/90.8/93.8 |
| Canada | 75.4/83.3/88.6/90.4/92.1 | 75.4/84.2/89.5/92.1/92.1 | 75.4/84.2/90.4/93.0/93.0 |
| Germany | 80.2/89.3/91.7/93.4/95.0 | 83.5/90.9/92.6/95.0/95.0 | 83.5/90.9/92.6/94.2/95.9 |
| Spain | 60.9/74.7/81.6/81.6/87.4 | 62.1/**73.6**/81.6/82.8/87.4 | 62.1/**72.4**/81.6/83.9/88.5 |
| EU | 58.0/73.9/80.7/81.8/84.1 | 58.0/73.9/80.7/83.0/85.2 | 58.0/73.9/81.8/83.0/84.1 |
| France | 52.0/59.2/60.8/62.4/66.4 | 52.0/**58.4/60.0**/62.4/66.4 | 52.0/**58.4**/62.4/64.0/68.8 |
| Hong Kong | 77.1/87.8/88.5/90.1/91.6 | 77.9/87.8/88.5/90.8/91.6 | 77.9/87.8/88.5/90.8/91.6 |
| Indonesia | 69.4/77.1/82.1/84.2/88.5 | 70.7/78.6/83.5/86.3/89.1 | 70.9/79.1/84.2/86.8/88.7 |
| Japan | 65.9/79.3/83.0/85.2/90.4 | **65.2**/79.3/**82.2**/85.2/90.4 | **65.2**/79.3/87.4/91.1/91.9 |
| Norway | 76.4/87.8/89.4/89.4/93.5 | 76.4/**85.4/87.0**/89.4/93.5 | 76.4/**85.4**/91.9/91.9/94.3 |
| Taiwan | 93.0/97.2/97.9/99.3/99.3 | 93.0/97.2/97.9/99.3/99.3 | 93.0/97.2/97.9/99.3/100.0 |
| UK | 69.2/85.5/91.5/91.5/92.3 | 70.1/85.5/91.5/92.3/92.3 | 70.1/85.5/93.2/93.2/93.2 |
| US CFR | 73.0/81.7/84.3/86.1/87.8 | 73.0/81.7/84.3/86.1/88.7 | 73.0/81.7/84.3/87.0/88.7 |
| **thirteen sets** | 72.2/81.4/84.9/86.4/89.4 | **72.8/81.7/85.2/87.5/89.7** | **72.9/81.8/86.5/88.4/90.1** |
| **human, 181** | 30.4/39.8/44.8/48.6/50.8 | **31.5/40.9**/44.8/48.6/50.8 | **31.5/40.9/45.3**/48.6/50.8 |

Off-topic refused 182/236 and right domain 1802 in all three. No set loses @25 either way; the
dips (bold) are 1-3 questions at @5-@15, and Norway churns both ways (no086 2 → 24, no110 26 →
8). The bench, human questions, 60 requests (`harness/load_test.py`):

| | 1 client p50/p95 ms | 4 clients p50/p95 ms |
|---|---|---|
| layer on | 1105 / 1521 | 1667 / 2584 |
| + rounds | 4362 / 7547 | 3315 / 5310 |

**Served: the layer on** (`vera-std` recreated, `config/domains.std.json` names
`algorithms.rules.json` for every domain). Rounds are +0.4-1.3 more for four times the latency,
and `CLAUDE.md` §5.10 escalates effort on measured disagreement, ✗ by default: they stay off
until they cost less.

### 2026-12-20 · case law as domains, and `DOMAIN_NAMED_BONUS`: measured

**French and EU case law** (`fr_juri` 1,444,545 passages, `eu_curia` 210,871), loaded and
given domains with fitted baselines (0.7759, 0.7226; `harness/domain_verdicts.py` on the 1,640
calibration questions, then `studies/domain_baselines.py`). Served like any domain, judgments
take statute questions from the statutes (`all1220case`, `h1220case`):

| | @5/10/15/20/25 | right domain |
|---|---|---|
| thirteen sets, served (`all1220off`) | 72.2/81.4/84.9/86.4/89.4 | 1802/1897 |
| thirteen sets, case law served | 71.9/81.2/84.6/86.0/89.2 (EU 84.1 → **80.7**, France 66.4 → **65.6**) | 1794/1890 |
| human, served (`h1219cov`) | 30.4/39.8/44.8/48.6/50.8 | 138/175 |
| human, case law served | 27.1/37.6/42.5/45.9/49.7 | 126/175 |

Not served that way. A domain may now declare `when_named` (`Entry::when_named`): it is left
out of selection unless the query names it. The case-law domains name only words that ask for
judgments (`jurisprudence`, `Cour de cassation`, `case law`, `CJEU`, `preliminary ruling`, …),
✗ a court as an institution: three statute questions in the sets name the Conseil
constitutionnel, a cour d'appel or the Court of Justice, and French statutes say "décret en
Conseil d'État" throughout. With it the human set is exactly the served one (`h1220pl0`), and
`vera-std` serves both collections so.

**`DOMAIN_NAMED_BONUS`** (added to a named domain's cosines in the dense merge), with each
domain's jurisdiction extended by its subdivisions, capitals and largest cities (Wien, Linz,
Calgary, 台南, …; names that are common words or other countries' places left out):

| | bonus 0 | 0.05 | 0.1 |
|---|---|---|---|
| human @5/10/15/20/25 | 30.4/39.8/44.8/48.6/50.8 | 30.9/39.8/44.2/48.6/51.4 | 30.4/39.8/44.8/48.6/51.4 |
| thirteen sets | (served) | | 72.1/81.2/84.8/86.2/89.4 (`all1220plb01`) |

At 0.1, Austria @5/10/15/20 84.6/87.7/88.5/90.0 → **83.1/85.4/86.2/86.9**: seven Austrian
questions that cite "die EU-Richtlinie" or "den USA" had EU or US law lifted above Austria's
own (at005, at012, at096: 1 → 21). One human question gained (at_w02 32 → 15, ca_w08 9 → 2,
eu_w06 1 → 9). Not served: a query names other jurisdictions as references more often than
as the place it is about. The knob stays, 0 by default; the place names stay in the file.

### 2026-12-20 · `DOMAIN_NAMED=only`, measured and NOT served

Found by the plain agent on the 181 human questions (`HUMAN.md` §8). "Under Canadian law, how
many cannabis plants may an adult grow at home?" was refused, though Canada's Cannabis Act
(C-24.5) holds the answer, because no gate served it. "…I live in Canada" was answered from
Germany's KCanG. `DOMAIN_NAMED=only` (`domains::named_alone`) searches only the jurisdictions a
query names, and makes the query legal when one of them holds it. It is the settings of
2026-12-17 plus that one knob:

| set | @25 off | @25 only | right domain off → only |
|---|---|---|---|
| Austria | 93.1 | **86.2** | 117 → 108 |
| UK | 92.3 | 90.6 | 105 → 103 |
| Germany | 95.0 | 94.2 | 115 → 114 |
| Canada | 92.1 | 91.2 | 105 → 104 |
| Norway | 93.5 | 92.7 | 120 → 119 |
| EU | 84.1 | 83.0 | 82 → 81 |
| Hong Kong | 91.6 | **92.4** | 114 → 116 |
| US CFR | 87.8 | **88.7** | 97 → 98 |
| **thirteen sets** (`all1220off`, `all1220named`) | 72.2/81.4/84.9/86.4/**89.4** | 71.6/80.8/84.2/85.7/**88.7** | 1802 → 1790 |

Off-topic refused 182 → 179 of 236. On the human set it was 30.4/39.2/44.2/48.1/50.3 (`h1220named`),
against 30.4/39.8/44.8/48.6/50.8 off (`h1219cov`). It loses because a question often names a
place whose law it does not ask about: an Austrian question that mentions the EU or Germany is
then searched there alone. The knob stays, off by default. Still open: a named domain ranked
first while the others are still searched, and a gate that serves a named domain that holds
the question.

### 2026-12-17 · `DOMAIN_BASELINE_WEIGHT=0.75`

The settings of 2026-12-15 plus one. A domain's standing was its nearest chunk, a maximum,
and a maximum over 2.6M chunks lies higher than one over 47k for the same unrelated
question: a Norwegian question on hiring a welder (`no_w04`) lay 0.661 from the French
gazette and 0.575 from Norway's own law, a gap no language bonus closes. Each domain now
declares `baseline`, the 99th percentile of its nearest chunk on questions drafted from the
other corpora, and 0.75 × it comes off its standing (`domains::gates`). `vera-std` serves it
since 2026-12-17.

The baselines are fitted on the calibration train sets (1,640 questions, none of them in a
scored set; `harness/domain_verdicts.py`, then `studies/domain_baselines.py --write
config/domains.std.json`): fr_jorf 0.826 highest, fi_finlex 0.583 lowest. Replayed on the
recorded verdicts first, the right domain answered first in 2,257 of 2,480 article questions
(2,097) and 142 of 181 human ones (129); the weight was flat from 0.5 to 1.0, 0.75 the middle.

```bash
EVAL_DB_PASSWORD=... python -X utf8 dev_tools/eval/eval_corpus.py std_all --label base1217   --set DOMAINS_PER_QUERY=3 --set DOMAIN_MARGIN=0.05 --set DOMAIN_CONCURRENCY=3   --set DOMAIN_LEXICAL_WEIGHT=0.05 --set DOMAIN_RANK=evidence --set DOMAIN_LANGUAGE_BONUS=0.05   --set DOMAIN_BASELINE_WEIGHT=0.75
```

| set | n | @5 | @10 | @15 | @20 | @25 | @25 on 2026-12-15 |
|---|---|---|---|---|---|---|---|
| Taiwan | 143 | 93.0 | 97.2 | 97.9 | 99.3 | 99.3 | 99.3 |
| Germany | 121 | 80.2 | 89.3 | 91.7 | 93.4 | 95.0 | 95.0 |
| Norway | 123 | 76.4 | 87.8 | 89.4 | 89.4 | 93.5 | 92.7 |
| Austria | 130 | 84.6 | 87.7 | 88.5 | 90.0 | 93.1 | 93.1 |
| UK | 117 | 69.2 | 85.5 | 91.5 | 91.5 | 92.3 | 92.3 |
| Canada | 114 | 75.4 | 83.3 | 88.6 | 90.4 | 92.1 | 92.1 |
| Hong Kong | 131 | 77.1 | 87.8 | 88.5 | 90.1 | 91.6 | 91.6 |
| Japan | 135 | 65.9 | 79.3 | 83.0 | 85.2 | 90.4 | 90.4 |
| Indonesia (fresh) | 468 | 69.4 | 77.1 | 82.1 | 84.2 | 88.5 | 88.5 |
| US CFR | 115 | 73.0 | 81.7 | 84.3 | 86.1 | 87.8 | 87.0 |
| Spain | 87 | 60.9 | 74.7 | 81.6 | 81.6 | 87.4 | 87.4 |
| EU | 88 | 58.0 | 73.9 | 80.7 | 81.8 | 84.1 | 85.2 |
| France (`fr_legi`) | 125 | 52.0 | 59.2 | 60.8 | 62.4 | 67.2 | 57.6 |
| **thirteen sets, pooled** | **1,897** | **72.2** | **81.4** | **84.9** | **86.4** | **89.5** | **88.8** |

The right domain answered 1,804 of 1,889 (1,735); France's codes 118 of 125 (57), which the
gazette had taken. Off-topic refusals the same in every set. One loss: EU at @25, one
question (`eu018`) now routed to the right domain first and ranked 27 instead of 25. The
human sets: 29.8 / 39.2 / 44.2 / 48.1 / 50.3 (48.6), the right domain 137/174 (125), the whole
answer 16.4% (14.9) (`HUMAN.md` §6). Bench, warm, human sets: 1 client p50 696 ms, 4 clients
p50 980 ms, 3.95 queries/s, all served (with the fr_juri embed and a backup running).

### 2026-12-15 · `DOMAIN_LANGUAGE_BONUS=0.05`

The settings of 2026-12-14 plus one: a domain that declares the question's language
(`config/languages.json`, each domain's `languages` in `config/domains.std.json`) gains 0.05
on its standing (`domains::Languages`). `vera-std` serves it since 2026-12-15.

```bash
EVAL_DB_PASSWORD=... python -X utf8 dev_tools/eval/eval_corpus.py std_all --label lang1215   --set DOMAINS_PER_QUERY=3 --set DOMAIN_MARGIN=0.05 --set DOMAIN_CONCURRENCY=3   --set DOMAIN_LEXICAL_WEIGHT=0.05 --set DOMAIN_RANK=evidence --set DOMAIN_LANGUAGE_BONUS=0.05
```

| set | n | @5 | @10 | @15 | @20 | @25 | @25 on 2026-12-14 |
|---|---|---|---|---|---|---|---|
| Taiwan | 143 | 93.0 | 97.2 | 97.9 | 99.3 | 99.3 | 99.3 |
| Germany | 121 | 80.2 | 89.3 | 91.7 | 93.4 | 95.0 | 93.4 |
| Austria | 130 | 84.6 | 87.7 | 88.5 | 90.0 | 93.1 | 92.3 |
| Norway | 123 | 75.6 | 87.8 | 89.4 | 89.4 | 92.7 | 92.7 |
| UK | 117 | 67.5 | 83.8 | 90.6 | 91.5 | 92.3 | 91.5 |
| Canada | 114 | 75.4 | 83.3 | 88.6 | 90.4 | 92.1 | 92.1 |
| Hong Kong | 131 | 77.1 | 87.8 | 88.5 | 90.1 | 91.6 | 91.6 |
| Japan | 135 | 65.9 | 79.3 | 83.0 | 85.2 | 90.4 | 89.6 |
| Indonesia (fresh) | 468 | 69.4 | 77.1 | 82.1 | 84.2 | 88.5 | 88.5 |
| Spain | 87 | 60.9 | 74.7 | 81.6 | 81.6 | 87.4 | 86.2 |
| US CFR | 115 | 72.2 | 80.9 | 83.5 | 84.3 | 87.0 | 85.2 |
| EU | 88 | 58.0 | 73.9 | 80.7 | 81.8 | 85.2 | 84.1 |
| France (`fr_legi`) | 125 | 40.0 | 44.8 | 47.2 | 50.4 | 57.6 | 56.8 |
| **thirteen sets, pooled** | **1,897** | **71.2** | **80.3** | **83.9** | **85.5** | **88.8** | **88.2** |

No set loses at any cut-off; the right domain answered 1,735 of 1,889 (1,726); off-topic
refusals the same in every set. The human sets: 28.7 / 38.1 / 42.5 / 45.9 / 47.0 (46.4), the
right domain 125/174 (117), the whole answer 14.9% (13.4) (`HUMAN.md` §6).

### 2026-12-14 · `DOMAIN_RANK=evidence`

The same 17 domains and thirteen sets, the same settings plus one: domains ranked by their
evidence (the documents hold the question, then nearest chunk + lexical weight), a domain's
own gate deciding only whether the query is legal at all (`domains::pick_by_evidence`).
`vera-std` serves it since 2026-12-14.

```bash
EVAL_DB_PASSWORD=... python -X utf8 dev_tools/eval/eval_corpus.py std_all --label ev1214   --set DOMAINS_PER_QUERY=3 --set DOMAIN_MARGIN=0.05 --set DOMAIN_CONCURRENCY=3   --set DOMAIN_LEXICAL_WEIGHT=0.05 --set DOMAIN_RANK=evidence
```

| set | n | @5 | @10 | @15 | @20 | @25 | @25 on 2026-12-13 |
|---|---|---|---|---|---|---|---|
| Taiwan | 143 | 93.0 | 97.2 | 97.9 | 99.3 | 99.3 | 100.0 |
| Germany | 121 | 79.3 | 87.6 | 90.9 | 92.6 | 93.4 | 90.1 |
| Norway | 123 | 74.8 | 87.0 | 88.6 | 88.6 | 92.7 | 91.9 |
| Austria | 130 | 83.1 | 87.7 | 88.5 | 89.2 | 92.3 | 90.8 |
| Canada | 114 | 75.4 | 83.3 | 88.6 | 90.4 | 92.1 | 83.3 |
| Hong Kong | 131 | 77.1 | 87.8 | 88.5 | 90.1 | 91.6 | 82.4 |
| UK | 117 | 66.7 | 82.9 | 89.7 | 90.6 | 91.5 | 88.9 |
| Japan | 135 | 65.9 | 79.3 | 83.0 | 85.2 | 89.6 | 89.6 |
| Indonesia (fresh) | 468 | 69.4 | 77.1 | 82.1 | 84.2 | 88.5 | 88.5 |
| Spain | 87 | 59.8 | 73.6 | 81.6 | 81.6 | 86.2 | 86.2 |
| US CFR | 115 | 70.4 | 79.1 | 81.7 | 82.6 | 85.2 | 86.1 |
| EU | 88 | 56.8 | 73.9 | 76.1 | 81.8 | 84.1 | 83.0 |
| France (`fr_legi`) | 125 | 39.2 | 44.8 | 47.2 | 50.4 | 56.8 | 56.8 |
| **thirteen sets, pooled** | **1,897** | **70.6** | **80.0** | **83.4** | **85.2** | **88.2** | **86.6** |

Pooled +1.2 to +1.6 at every cut-off; the right domain answered 1,726 of 1,889. Canada
(+8.8) and Hong Kong (+9.2) gain most: their questions had gone to a corpus whose gate
served while their own refused. Two sets lose at @25: Taiwan one question (tw057, rank 21 →
41, a second domain's results merged above it) and the US CFR one net (us002, us005 to the
Federal Register `us_fr`; us059 back from `fr_jorf`). Off-topic refusals are the same in
every set (the gates still decide them). On the human sets (`HUMAN.md` §6), 45.3 → 46.4.

**Chosen from recorded verdicts before it was built.** Every domain's gate on every question
(`harness/domain_verdicts.py`, 2,480 article and issue questions, 181 human ones), replayed
under each rule: the right country among the domains searched 2,357 → 2,397 and 146 → 157,
ranked first 2,064 → 2,086. A heavier lexical weight lost on both (0.3: 2,290 and 139), so
`DOMAIN_LEXICAL_WEIGHT` stays 0.05.

### 2026-12-13 · 17 domains, twelve sets

Database `std`, 17 domains, 8,144,135 chunks (`fr_jorf`, `fr_kali`, `fi_finlex`, `us_fr`
and the rest since 2026-12-05); twelve sets, 1,429 in-domain questions, on the settings
`vera-std` serves:

```bash
EVAL_DB_PASSWORD=... python -X utf8 dev_tools/eval/eval_corpus.py std_all --label base1213 \
  --set DOMAINS_PER_QUERY=3 --set DOMAIN_MARGIN=0.05 --set DOMAIN_CONCURRENCY=3 \
  --set DOMAIN_LEXICAL_WEIGHT=0.05
```

`std_all` now names all thirteen sets. Indonesia's (fresh split) did not finish in that
run: one question passed the harness's 120 s timeout at the start, cold and with the
machine's RAM full, and the set aborted. It was rerun on its own the same evening
(`eval_corpus.py std_id_reg_markdown --split fresh --label base1213`, same flags); it
exits 1 because 18 of its 55 off-topic questions were answered (37 refused).

| set | n | @5 | @10 | @15 | @20 | @25 | same text @25 |
|---|---|---|---|---|---|---|---|
| Taiwan | 143 | 93.0 | 97.2 | 97.9 | 99.3 | 100.0 | 100.0 |
| Norway | 123 | 74.8 | 87.0 | 88.6 | 88.6 | 91.9 | 91.9 |
| Austria | 130 | 82.3 | 86.2 | 86.9 | 87.7 | 90.8 | 90.8 |
| Germany | 121 | 76.0 | 84.3 | 87.6 | 89.3 | 90.1 | 90.1 |
| Japan | 135 | 65.9 | 79.3 | 83.0 | 85.2 | 89.6 | 90.4 |
| UK | 117 | 65.0 | 80.3 | 87.2 | 88.0 | 88.9 | 88.9 |
| Spain | 87 | 59.8 | 73.6 | 81.6 | 81.6 | 86.2 | 86.2 |
| US CFR | 115 | 71.3 | 80.0 | 82.6 | 83.5 | 86.1 | 87.8 |
| Canada | 114 | 69.3 | 76.3 | 81.6 | 82.5 | 83.3 | 83.3 |
| EU | 88 | 56.8 | 73.9 | 77.3 | 81.8 | 83.0 | 84.1 |
| Hong Kong | 131 | 68.7 | 78.6 | 79.4 | 80.9 | 82.4 | 83.2 |
| France (`fr_legi`) | 125 | 39.2 | 44.8 | 47.2 | 50.4 | 56.8 | 63.2 |
| Indonesia (fresh, rerun) | 468 | 69.4 | 77.1 | 82.1 | 84.2 | 88.5 | 89.3 |
| twelve sets, pooled | 1,429 | 69.3 | 78.9 | 82.0 | 83.5 | 86.0 | 86.9 |
| **thirteen sets, pooled** | **1,897** | **69.4** | **78.5** | **82.0** | **83.7** | **86.6** | **87.5** |

Same text, thirteen sets pooled: 70.7 / 79.8 / 83.1 / 84.7 / 87.5 (§4; `CITATIONS.md` §2).
The miss analysis below is over the twelve sets of the first run.

**Why the 187 misses at @25 miss** (read from `.test/eval/std_all_base1213.*.cases.json`;
a miss counts when neither the labelled chunk nor a same-text copy is in the top 25):

| cause | misses | of them |
|---|---|---|
| another domain answered | 95 (51%) | in 85 the answer never entered the candidate pool: its corpus was not reached |
| right domain, not retrieved | 57 | |
| retrieved, ranked 26 or lower | 27 | |
| refused by the gate | 8 | |

The domains that took them: `fr_legi` → `fr_jorf` 31; `us_fr` (the US gazette) → 16 English
questions (Canada 6, US CFR 5, Hong Kong 3, UK 2); Hong Kong → UK 6; Canada → US CFR 4,
→ Hong Kong 3; Austria → Germany 3. Two gazettes, `fr_jorf` and `us_fr`, are the largest
single cause: a gazette holds text on every subject, so its nearest chunk is near for any
question in its language. Domain selection, ✗ ranking, is where the 9 points to 95% lie
first.

**The issue sets, same settings and day** (`eval_corpus.py std_<c>_issues --label base1213`
with the flags above): plain-language situations from court decisions, labelled with the
provisions the court applied (§2).

| set | n | @5 | @10 | @15 | @20 | @25 | same text @25 | earlier @25 |
|---|---|---|---|---|---|---|---|---|
| France (`fr_legi_issues`) | 265 | 16.2 | 21.9 | 25.3 | 30.6 | 35.8 | 43.0 | 48.3, 2026-12-08, before `fr_jorf` |
| Austria (`at_ris_issues`) | 138 | 24.6 | 28.3 | 31.9 | 34.8 | 38.4 | 38.4 | 38.4, 2026-12-12 |
| UK (`uk_legislation_issues`) | 82 | 23.2 | 34.1 | 41.5 | 46.3 | 47.6 | 47.6 | 47.6, 2026-12-12 |

Austria and the UK reproduce to the decimal. France lost 12.5 points at @25 when the gazette
arrived, as its article set did; same text recovers 7.2 of them. The UK run exits 1 because
one real question was refused (uki049), which the harness flags.

**Searching more domains does not recover them** (`--label wide5m10`: `DOMAINS_PER_QUERY=5
DOMAIN_MARGIN=0.10`, the rest as above): thirteen sets pooled 68.8 / 77.7 / 81.2 / 83.3 /
86.0, against 69.4 / 78.5 / 82.0 / 83.7 / 86.6 on the baseline. Eight sets lose at @25
(Spain 86.2 → 82.8, Germany 90.1 → 87.6, EU 83.0 → 80.7, Hong Kong 82.4 → 80.2, Austria
90.8 → 89.2, Canada 83.3 → 82.5, Taiwan 100 → 99.3, Indonesia 88.5 → 88.0); the US gains
1.7, France 1.6, the UK 0.8; Japan and Norway are unchanged. More domains admit more chunks that outrank the
answer, so the right corpus reached is not the answer found. `vera-std` keeps 3 and 0.05.

### 2026-12-05 · 13 domains, eight sets

Database `std`, 13 domains, 5,127,705 chunks; eight sets, 1,288 in-domain questions and 156
off-topic; Indonesia on its fresh split; every gate calibrated on its training split. Recall
at @5 / @10 / @15 / @20 / @25:

| run | @5 | @10 | @15 | @20 | @25 | MRR | off-topic refused |
|---|---|---|---|---|---|---|---|
| routed, one domain per query (`calibrated`) | 68.9 | 78.3 | 81.7 | 83.2 | **87.3** | 0.549 | 74/156 |
| blind, all 13 domains per query (`blind13`) | 66.8 | 75.5 | 79.1 | 80.7 | **81.4** | 0.532 | 74/156 |

Per set and per question: `SCALING.md` §4 (routed) and §5 (blind). In short: Germany and
Norway reach 94-95% at @25 routed, France is weakest (72.0), US CFR loses 21 questions to US
FR's gate, and the blind search's 5.9-point loss is the cross-domain merge, ✗ retrieval.

**The five sets added since, 2026-12-09** (`eval_corpus.py std_<c> --label sets_2612_juris`;
16 domains, routed, `JURISDICTIONS_FILE` on). The foreign-jurisdiction rule
(`FAILURE_MODES.md` §4) moved no recall figure; it took the off-topic refusals from the
"before" column (the same run without it, label `sets_2612`) to the "after" one:

| set | n | @5 | @10 | @15 | @20 | @25 | real refused | off-topic refused, before → after |
|---|---|---|---|---|---|---|---|---|
| EU (`std_eu_lex`) | 88 | 53.4 | 67.0 | 75.0 | 77.3 | 80.7 | 0 | 9 → 16 of 16 |
| Hong Kong (`std_hk_elegislation`) | 131 | 64.1 | 74.0 | 74.8 | 74.8 | 76.3 | 1 (hk014, centroid 0.519 < 0.52) | 10 → 15 of 16 |
| Taiwan (`std_tw_law`) | 143 | 92.3 | 96.5 | 97.2 | 98.6 | 99.3 | 0 | 8 → 14 of 16 |
| UK (`std_uk_legislation`) | 117 | 65.8 | 76.9 | 82.9 | 82.9 | 82.9 | 0 | 10 → 15 of 16 |
| Austria (`std_at_ris`) | 130 | 78.5 | 82.3 | 83.1 | 83.8 | 85.4 | 0 | 8 → 13 of 16 |

The foreign-law questions still answered name a country the corpus's own nearest text
names: Taiwan's rules for Thai workers, Canada's social-security agreement with New Zealand.
That is the exception the rule keeps for treaties, ✗ a leak.

**Latency, the same day** (`load_test.py std16-2612 4 48`, `VERA_HTTP` at `vera-std`, 16
domains, a Ravel embed and fetches sharing the machine): 48 served of 48, p50 6.6 s, p90
9.4 s, 0.57 queries/s. The CPU embedder was the busy container (494% CPU); the engine held
8% and 85 MiB.

**Searching the near ties, 2026-12-10** (`eval_corpus.py <set> --label tie_m3 --set
DOMAINS_PER_QUERY=3 --set DOMAIN_MARGIN=0.05`, against `--label tie_base`; 16 domains). Of
the Austrian issues, 66 of 138 had been answered from the wrong domain (48 `de_gii`, 10
`es_boe`), and none of them recovered. Searching the domains whose nearest chunk is within 0.05
of the winner's, up to 3, merged by dense cosine:

| set | | @5 | @10 | @15 | @20 | @25 |
|---|---|---|---|---|---|---|
| `at_ris` issues (138) | routed | 21.7 | 25.4 | 25.4 | 27.5 | 29.0 |
| | near ties | 23.9 | 28.3 | 29.7 | 33.3 | 36.2 |
| `uk_legislation` issues (82) | routed | 22.0 | 34.1 | 39.0 | 43.9 | 43.9 |
| | near ties | 24.4 | 35.4 | 41.5 | 46.3 | 48.8 |
| `de_gii` (121) | routed | 75.2 | 84.3 | 86.0 | 87.6 | 88.4 |
| | near ties | 80.2 | 88.4 | 90.1 | 91.7 | 92.6 |
| `uk_legislation` (117) | routed | 65.8 | 76.9 | 82.9 | 82.9 | 82.9 |
| | near ties | 66.7 | 80.3 | 86.3 | 88.0 | 88.0 |
| `at_ris` (130) | routed | 78.5 | 82.3 | 83.1 | 83.8 | 85.4 |
| | near ties | 77.7 | 80.8 | 82.3 | 83.8 | 86.2 |

No set lost recall at @25. The UK and Austrian rows were measured 2026-12-11 (`--label dense_m3`, routed
rows from `sets_2612_juris` above) while the disk was saturated: 59 statements hit the
15 s timeout, and the Austrian run refused 6 real questions whose gates timed out, so its
near-tie row is a floor. Latency (`load_test.py <label> 4 48`):
routed p50 20.4 s / p90 24.9 s; near ties p50 21.3 s / p90 28.7 s; near ties with
`DOMAIN_CONCURRENCY=3` p50 20.0 s / p90 22.1 s. All three ran on the same afternoon, with a
Ravel embed (vLLM at 150-180% CPU) and two fetches sharing the machine, which is why the
routed p50 is three times the 6.6 s above. The 16 gate probes, not the extra searches, are
what each query pays. `vera-std` serves with these three settings.

**The lexical evidence in the ranking, 2026-12-12.** Every domain's gate verdict on 2,305
questions of 17 sets (`domain_verdicts.py`), replayed: ranking domains on `nearest chunk +
0.05 × lexical evidence` put the right domain first for 90.0% against 89.4%, and, with near
ties searched (3, margin 0.05), among those searched for 96.1% against 95.8%, searching 1.28
domains a query against 1.33; only US CFR lost one. Then measured end to end
(`eval_corpus.py <set> --label lexw05 --set DOMAIN_LEXICAL_WEIGHT=0.05`, near ties on, against
`dense_m3`):

| set | weight | @5 | @10 | @15 | @20 | @25 |
|---|---|---|---|---|---|---|
| `at_ris` issues (138) | 0 | 23.9 | 28.3 | 29.7 | 33.3 | 36.2 |
| | 0.05 | 24.6 | 28.3 | 31.9 | 36.2 | 38.4 |
| `uk_legislation` issues (82) | 0 | 24.4 | 35.4 | 41.5 | 46.3 | 48.8 |
| | 0.05 | 23.2 | 34.1 | 41.5 | 46.3 | 47.6 |
| `de_gii` (121) | 0 | 80.2 | 88.4 | 90.1 | 91.7 | 92.6 |
| | 0.05 | 79.3 | 87.6 | 90.1 | 91.7 | 93.4 |
| `uk_legislation` (117) | 0 | 66.7 | 80.3 | 86.3 | 88.0 | 88.0 |
| | 0.05 | 65.8 | 81.2 | 88.0 | 88.9 | 88.9 |
| `fr_legi` (125) | 0 | 52.0 | 60.0 | 61.6 | 63.2 | 68.8 |
| | 0.05 | 52.8 | 61.6 | 62.4 | 64.0 | 69.6 |
| `at_ris` (130) | 0.05 | 82.3 | 86.2 | 86.9 | 87.7 | 90.8 |

The `at_ris` run at 0 refused 6 real questions to statement timeouts (above), so it has no
row to compare. `vera-std` serves at 0.05.

**The gates at once, 2026-12-11** (`load_test.py <label> <clients> <requests>`, same 16
domains and near-tie settings, the embedder's query cache warm in both, a Ravel embed sharing
the machine). The first gate runs alone and the other 15 `DOMAIN_CONCURRENCY` at a time:

| `DOMAIN_CONCURRENCY` | 1 client p50 / p90 | 4 clients p50 / p90 |
|---|---|---|
| 1 (gates one after another) | 2.7 s / 3.3 s | 6.5 s / 21.2 s |
| 3 | 1.9 s / 2.1 s | 5.6 s / 6.9 s |

Recall cannot move: the verdicts and their order are the same at any number.

**The target is 95% at @25 on the fresh questions, on the newest corpus** (`ROADMAP.md`).

---

## 4. Metrics

| metric | why |
|---|---|
| **Recall@5 / @10 / @15 / @20 / @25** | is the right article in the top k? All five are reported, every run |
| **coverage @5 … @25** | for a question several provisions answer (`issue`): the share of them with a chunk in the top k |
| **same text in any corpus @5 … @25** | Recall, counting a returned chunk that carries a labelled chunk's text in any corpus (`e2e.same_text`). A person searching French law finds each law twice, as published (fr_jorf) and as in force (fr_legi), and either copy answers when the article was never amended; the labels name one corpus's chunks, so strict Recall counts the other copy a miss. An amended article's two texts differ, and the outdated copy stays a miss |
| MRR | ranking among what was retrieved |
| right domain | did the gate pick the corpus the question is about? |
| off-topic refused | the gate refuses what no corpus holds, without refusing real questions |
| served elsewhere | an off-topic question another loaded corpus holds, answered by that domain |
| pool recall | `TOP_K` = `CANDIDATE_POOL`: was the answer anywhere in the pool? Separates retrieval from ranking |
| routing recall | was the answer in a probed cluster? (`routing_levels.py`) |
| latency p50 / p95 | so a dial that helps recall and wrecks latency is visible (`HARDWARE.md`) |

`pool_loss.py` takes a run's per-case file and names, per miss, where the answer was lost:
routing, dense or sparse depth, fusion, or no arm within 100.

---

## 5. What the eval decides, and what it rejected

| decision | signal |
|---|---|
| a domain's gate floor | `ravel db calibrate` on the training split: refuse no real question, as many off-topic as possible |
| fusion and arm weights | Recall and MRR per setting, refitted after a re-chunk |
| factor weights, relevance floor | `fit_pool.py` on the engine's own pool (`SCORING.md` §9) |
| `CLUSTERS_PROBED`, `CANDIDATE_POOL` | recall at @5-@25 against latency (`HARDWARE.md` §5) |
| `DOMAINS_PER_QUERY`, `DOMAIN_MARGIN`, `DOMAIN_MERGE` | blind against routed, case by case (`SCALING.md` §5) |

`CLUSTER_BATCH` is deliberately absent: it must not move recall at all, so a change across
its settings is a bug.

Rejected, each measured:

| tried | result |
|---|---|
| dropping low-IDF terms from the text query | 14× faster, Recall@5 40.9% → 22.7% |
| `temporal` factor (recency) | nothing at any weight: a 1999 statute governs unless repealed |
| `completeness` factor | +2.5 before a relevance floor existed, 0.0 after: it was a relevance proxy |
| an unbounded metadata prior | best Recall@5 measured and the worst ranking: metadata decides the order (`SCORING.md` §3) |
| selecting a domain by nearest centroid | 1,259 of 1,297 right against 1,291 by nearest chunk (`SCALING.md` §4) |
| `expand: siblings` with blind rewordings | +0.6 at @5, −0.4 at @25: siblings crowd the pool |
| widening the probe 5 → 20 for one corpus | +5.1 points @20 for 6.5× the latency (`HARDWARE.md` §5) |
| merging near-tie domains by turn (`rank`), ✗ by dense cosine | 2026-12-11, 3 domains, margin 0.05, @25: Austrian issues 36.2 → 38.4, UK issues 48.8 → 43.9, `de_gii` 92.6 → 91.7, UK 88.0 → 85.5: a near tie's own first results crowd out the winner's |
| engine-wide dense : sparse other than 2 : 1 | 2026-12-13, `std_fr_legi` / `std_de_gii` with the served near-tie flags, label `w<dense>_<sparse>`, strict @5/@10/@15/@20/@25. `fr_legi` 2 : 1 39.2/44.8/47.2/50.4/56.8; 1 : 1 40.8/48.8/53.6/56.0/56.8; 4 : 1 40.0/46.4/48.8/49.6/56.8; 1 : 2 32.0/37.6/41.6/42.4/52.8. `de_gii` 1 : 1 72.7/81.0/86.8/89.3/89.3 against 76.0/84.3/87.6/89.3/90.1. No balance wins both; a per-domain weight fitted on one 125-question set is inside its ±8.6 |
| a deeper arm cut (`PER_ARM_K` 20 → 50, 100), `fr_legi` alone | 2026-12-13, label `legi_alone_arm<k>`, `DOMAINS_FILE` naming `fr_legi` only: 54.4/62.4/63.2/64.8/72.8 → 56.8/64.0/68.0/68.8/70.4 (50), 56.8/64.0/67.2/71.2/72.0 (100). Of the 34 misses @25, 8 had the answer's cluster unprobed, 15 ranked 21-100 by exact dense cosine inside the probed clusters, 11 past 100 |
| a deeper arm cut for citizen questions (`PER_ARM_K` 20 → 50, 100), all domains | 2026-12-17, the served settings, labels `h4arm<k>`, `arm100`. `studies/citizen_miss.py`: of 38 level-1 human misses with their own corpus answering, 27 had the provision at dense rank 23-335 of that corpus, its cluster probed. Human sets 29.8/39.2/44.2/48.1/50.3 → 29.3/38.1/43.6/47.5/51.4 (50), 31.5/39.2/42.0/48.6/51.9 (100); thirteen article sets at 100: 72.2/81.4/84.9/86.4/89.5 → 71.1/79.8/84.1/86.5/87.8, Japan 90.4 → 85.9, Norway 93.5 → 89.4. The deeper pool lets in noise faster than answers: ranking first |
| probing 24 clusters, ✗ 12, `fr_legi` | 2026-12-12, label `probe24`: 39.2/44.8/47.2/50.4/56.8 → 40.8/46.4/49.6/52.8/59.2, inside the noise, for twice the dense work |
| a named article ranked first when a found document holds it (all languages) | 2026-12-13, simulated on `vera-std`'s replies over 12 sets (884 questions): 36 questions named an article, the right chunk promoted for 28 of 33, but most were in the top 5 already: +4 questions @5 net (`fr_legi` +2.4, `ca_laws` +1.6, `de_gii` +1.3, `jp_egov` +1.1, `es_boe` −2.1). Not built |

---

## 6. What keeps the numbers honest

- **The same query ranks the same twice.** `ORDER BY distance LIMIT k` returns an arbitrary
  member of a tie group, which once made 7 of 44 queries vary across runs of one process.
  Each arm over-reads `OVERFETCH × k` and settles ties on id (`store::search::settle`).
- **A fitting harness mirrors the engine, and a test pins the mirror.** `fit_pool.py`
  reproduces the engine's top 10 on 196 of 196 questions; the hierarchy table is asserted
  across Python and Rust (`factors::tests::hierarchy_matches_the_engine`).
- **Nothing that knows an answer reaches the engine.** The harness sends the question, its
  rewordings and arguments only. A rewording written by someone who saw the labelled
  clause is a leak: a run that used one is labelled as such, and its blind counterpart is
  the headline.
- **One case is the noise.** On 114 questions a case is 0.9 points. A comparison names its
  per-case wins and losses, ✗ only the difference of two means.
- **Everything is in git** (principle 11): the sets, `corpora.json`, `eval.env`, the
  calibration splits, the rewordings a run used.

### 2026-12-19 · `fr_cnil` served (18 domains)

The CNIL's deliberations (14,675 chunks) loaded into `std` and declared in
`config/domains.std.json`, its names `CNIL` and the Commission's own: ✗ `France`, which would
send every question naming France to a fourth French domain. Baselines refit on the
calibration train sets (`harness/domain_verdicts.py` 1,640 questions, then
`studies/domain_baselines.py --write`): the 17 others unchanged, fr_cnil 0.660.

At 0.660 it took French questions on evidence: `std_all --label cnil1219` pooled
72.2/81.4/84.9/86.4/**89.4** (89.5), right domain 1,796 (1,804), every loss in France
(`fr_legi` 67.2 → 65.6 @25, 9 of its questions answered first by fr_cnil); human sets
30.4/39.8/44.8/48.6/50.8 (50.3). The cause is the baseline's sample: 0.660 is the 99th
percentile over questions in every language, and a French corpus lies far nearer French
questions that are not its own (p99 **0.749** over them). Replayed on the recorded verdicts,
fr_cnil took 6 questions at 0.660, 1 at 0.749. The same rule for every domain was a wash
(1,313 → 1,316 own first, fr_legi +9 but de_gii −5), so only fr_cnil, which has no question
set of its own, takes it. At 0.749 (`cnil1219c`): `fr_legi` 52.0/59.2/60.8/62.4/**66.4**,
2 questions to fr_cnil first; its human set unchanged (33.3 @25).
! One fr_legi question is still the cost of serving fr_cnil, whose own gain is unmeasured:
no set asks it anything.

**The gate, a lexical "or" rule, measured and not taken.** The two advisory questions still
refused (`adv_l2_05` German, `adv_l5_03` US/GDPR) lie under the centroid floor (0.49, 0.45 <
0.52) with lexical evidence 0.70 and 0.39; the gate needs both halves, and its lexical floor
is 0. Replayed on the 1,640 verdicts, serving a domain on high lexical evidence too does not
separate: off-topic questions reach lexical 1.0 in domains under the floor, and the best
variant (lexical ≥ 0.7 and nearest chunk ≥ 0.65) serves 3 of the 7 refused real questions
by serving 3 more off-topic ones (108 → 111 of 248). The gate stays; the agent answers both by
searching again.

### 2026-12-19 · `eu_curia` loaded, measured, ✗ served

The EU courts' judgments in English (210,871 chunks) loaded into `std` (schema `eu_curia`) and
declared with their own names only (`CJEU`, `Court of Justice`, ...), baseline by the fr_cnil
rule: the larger of its noise over all off-topic questions (0.722) and over English ones
(**0.742**); replayed, it then answered first none of the 1,392 calibration questions (518 at
0). Measured (`curia1219`, against `cnil1219` with fr_cnil at 0.749):

| | without | with eu_curia |
|---|---|---|
| 13 sets pooled @5/10/15/20/25 | 72.2/81.4/84.9/86.4/89.4 | 72.1/81.4/84.8/86.2/89.4 |
| EU (`eu_lex`) | 58.0/73.9/80.7/81.8/84.1 | **55.7/72.7/77.3/78.4/83.0** |
| human sets | 30.4/39.8/44.8/48.6/50.8 | **28.7/39.2/44.2/47.0/49.7** |
| human, right domain | 137/175 | 132/175 |

It rarely answers first, but as one of `DOMAINS_PER_QUERY=3` its judgments, which quote the
acts they interpret, are merged beside the legislation and push articles down. No set asks a
case-law question, so its gain is unmeasured and its cost is not: it is out of
`config/domains.std.json`, still loaded, until a set of questions a judgment answers exists.

