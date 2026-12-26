# EVAL.md

The harness that turns "should work" into "measured to work". Every recall number in the
docs comes from here. The scripts live in `dev_tools/eval/` and never run on the query path.

---

## 1. Run it

One measurement, one command, from what git holds:

```bash
python -X utf8 dev_tools/eval/eval_corpus.py std_all --label mine           # the thirteen article sets, one engine
python -X utf8 dev_tools/eval/eval_corpus.py std_human --label mine         # the 181 human questions
python -X utf8 dev_tools/eval/eval_corpus.py std_ca_laws                    # one set
python -X utf8 dev_tools/eval/eval_corpus.py std_all --label mine --resume  # after a stop: the sets it has scored are kept
python -X utf8 dev_tools/eval/eval_corpus.py std_all --label wide \
  --set DOMAINS_PER_QUERY=5 --set DOMAIN_MARGIN=0.10                         # a knob, for this run only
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

Options: `--engine <url>` (score an engine already running, as it was started: the 2 vCPU / 8 GB
stack, whose database holds the volume), `--set KEY=VAL` (an engine setting for this run), `--label` (names the output),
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
| `queries_eu_lex.json` | EU | 88 | 16 | 35 | |
| `queries_hk_elegislation.json` | Hong Kong | 131 | 16 | 51 | |
| `queries_tw_law.json` | Taiwan | 143 | 16 | 57 | Traditional Chinese |
| `queries_uk_legislation.json` | UK | 117 | 16 | 49 | |
| `queries_at_ris.json` | Austria | 130 | 16 | 52 | German |
| `queries_us_fr.json` | US Federal Register | 98 | 16 | 28 | ✗ in `std_all` |
| `queries_us_code.json` | United States Code | 53 | 12 | 20 | up to four clauses of one title; `std_new` |
| `queries_se_sfs.json` | Sweden | 50 | 12 | 21 | Swedish; `std_new` |
| `queries_fr_bofip.json` | France, tax commentary | 53 | 12 | 23 | French; `std_new` |
| `queries_uk_hmrc.json` | UK, HMRC's manuals | 55 | 12 | 20 | `std_new` |
| `queries_fi_statutes.json` | Finland | 47 | 12 | | Finnish; `std_new` |
| `queries_us_constitution.json` | US Constitution | 50 | 12 | 13 | written question first (`draft/by_label.py`); `std_new` |
| `queries_eu_treaties.json` | EU treaties and Charter | 50 | 12 | 15 | written question first; `std_new` |

`std_all` is the thirteen without `queries.json` and `queries_us_fr.json`: 1,897 questions, 236 off-topic. The 181
**human questions** (`sets/human/`, `std_human`) are a person's situation in their own words: `HUMAN.md`. 97 more, of the US Code, Sweden, the French tax
commentary, HMRC's manuals and Finland, are `std_new_human` (2026-12-26). Four off-topic questions about Swedish law ask about Denmark since Sweden is served.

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

**Issue sets** (`draft/issues.py`). The sets above have one right provision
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

A court applies what its case needed, ✗ everything relevant to the issue: these labels are a floor, and coverage
against them is never completeness. Results: §3.

! **No set has been reviewed by a domain expert.** The checks catch a label that does not
resolve and a question that leaks; they cannot catch a clause that only seems to answer.
`draft/review.py export` writes a review sheet (`review/review-001.csv`, 120 cases, 0
reviewed); `EVAL_REVIEWED=1` scores only labels a reviewer confirmed.

---

## 3. Current results · `std`

33 domains (`config/domains.std.json`), 11.1M chunks, on the settings served on `std`, 2026-12-27. Recall is of
the labelled article. **The target is 95% @25 on the fresh questions, on the newest corpus** (`ROADMAP.md`).

| | n | @5 | @10 | @15 | @20 | @25 |
|---|---|---|---|---|---|---|
| **thirteen article sets, as an agent asks** (`six3`, two sets and the CFR repeated as `six4`; 2 vCPU / 8 GB) | 1,897 | 74.9 | 83.8 | 88.4 | 90.6 | **92.3** |
| … the question alone (`all1220art3`) | 1,897 | 73.5 | 82.1 | 86.8 | 88.6 | 90.4 |
| **human questions, as an agent asks** (`six3`, 2 vCPU / 8 GB) | 181 | 70.2 | 82.9 | 87.8 | 90.6 | **91.2** |
| … the question alone (`h1223fix`) | 181 | 27.6 | 38.7 | 46.4 | 48.1 | 49.2 |

**Five new collections, and who chooses among them** (2026-12-26): the US Code and Constitution, the EU treaties, Sweden's statutes and
France's tax commentary. Added on the settings before, the right corpus came first for 1 of the 19 US Code questions a gate serves:
four collections of one country shared three places, and a person's words lay nearer other law. What was tried, against 21 domains:

| the corpora are chosen by | thirteen article sets | human, 181 |
|---|---|---|
| the question, 21 domains (`real`) | 74.2/83.3/88.3/90.5/92.1 | 68.0/80.7/86.2/88.4/89.5 |
| the first rewording alone (`choice`) | 74.0/83.0/87.7/90.0/91.7 | 70.2/84.0/88.4/91.2/91.7 |
| **question and first rewording as one text, partners searched beside** (`beside`) | **74.5/83.4/88.3/90.6/92.3** | **70.2/82.9/87.8/90.6/91.2** |

The rewording alone is best for people and lost Canada and the US CFR, whose rewordings leave out what the question names; it was
not served. Off-topic refused 177 of 236 in all three. The new collections themselves, `beside`:

| | article set (no rewording) @5/10/15/20/25 | off-topic refused | human @5/10/15/20/25 | n |
|---|---|---|---|---|
| United States Code | 56.6/62.3/67.9/67.9/75.5 | 11/12 | 70.0/70.0/70.0/70.0/70.0 | 20 |
| Sweden | 44.0/62.0/72.0/72.0/74.0 | 8/12 | 70.0/80.0/100/100/100 | 20 |
| France, tax commentary | 47.2/54.7/62.3/67.9/71.7 | 4/12 | 62.5/68.8/75.0/75.0/75.0 | 16 |
| EU treaties | 46.0/54.0/56.0/56.0/70.0 | 7/12 | | |
| US Constitution (`guide`: its nearest chunk may serve, below) | 60.0/64.0/68.0/68.0/70.0 | 11/12 | | |
| UK, HMRC's manuals (`guide`, below) | 38.2/47.3/49.1/52.7/61.8 | 10/12 | 57.1/71.4/76.2/81.0/81.0 | 21 |
| Finland, every statute in force (`fi`, below) | 44.7/48.9/66.0/70.2/70.2 | 2/12 | 85.0/95.0/95.0/100/100 | 20 |

! Their question sets are days old and sent without a rewording: they say where to work, ✗ how the older sets compare.

**Six small collections** (2026-12-27), their own human questions as an agent asks. ! Few, and the settings were chosen with them in view:

| | n | @5/10/15/20/25 | off-topic refused |
|---|---|---|---|
| UK, Immigration Rules | 15 | 86.7/93.3/93.3/93.3/93.3 | 2/4 |
| UK, tax treaties | 10 | 80.0/90.0/90.0/90.0/90.0 | 2/3 |
| US, Internal Revenue Manual | 15 | 60.0/66.7/80.0/86.7/86.7 | 3/3 |
| Basel Framework | 7 | 42.9/57.1/85.7/85.7/85.7 | 1/2 |
| Hague Conventions | 13 | 61.5/76.9/84.6/84.6/84.6 | 2/2 |
| WTO agreements (`own`) | 12 | 41.7/83.3/83.3/91.7/91.7 | 2/2 |

**HMRC's manuals beside the Acts** (2026-12-26). The manuals answer a tax question in plainer words than the Act they explain, and lie
nearer: added like any collection they took the first places from the law. Three runs, against `beside`:

| | thirteen article sets | off-topic refused | HMRC's own article set |
|---|---|---|---|
| without them (`beside`) | 74.5/83.4/88.3/90.6/92.3 | 177/236 | |
| like any collection (`tiny`) | 74.4/83.2/88.2/90.5/92.1 | 176/236 | 47.3/58.2/63.6/69.1/72.7 |
| **0.06 farther where the law lies within 0.05 of them** (`guide`, `set_back`) | **74.5/83.4/88.4/90.6/92.3** | **177/236** | 38.2/47.3/49.1/52.7/61.8 |

Replayed on 493 questions of the UK, the EU, Canada and France and 76 on UK tax (`studies/merge_sim.py`): set back always, the manuals lost 11
of 58 tax questions @25 for the same gain, ✗ 7; the law at every second to fifth place at the least gave the Acts too little back.
! The rule and its 0.06 were chosen on these questions, so `guide` confirms the engine does what the replay said, ✗ that it holds on others.
! A manual page often answers what the Act is asked, and is no hit: part of the loss is the label's.

**Finland's statutes, all of them** (`fi`, 2026-12-26). The 47,244 chunks served before held only the statutes never amended; the
102,148 that replace them (`fi_statutes`) are every consolidated statute in force. Against `guide`: human 181 and the six sets of the
other new collections the same question by question; the thirteen sets 74.4/83.4/88.4/90.6/92.3, ✗ 74.5 @5, refused 177 of 236 as before.
The one question that moved, `s842` (Indonesia, 1st → 6th), is not Finland's doing: asked again, the engine without the new collection
gives 1st or 6th by turns, because equal BM25 scores come back in any order. ! Of its own 12 off-topic questions it refuses 2: Finnish
puts its prepositions on the end of a name, so "Intiassa" names no country, and anything asked in Finnish lies near the one corpus in it.
A name in the file may now end in `*` (`Intia*`), which refuses one more, `fio09` (`stable`); Brazil, Switzerland and
Denmark are still answered, since Finnish law names them. No floor parts them: at 0.55 three of 67 real questions are lost and 8 of 12 off-topic ones still served (`harness/domain_verdicts.py`).

**A tiny collection's gate** (`chunk_floor`). Verdicts on 407 questions: the 50 on the EU treaties have a chunk at 0.549 or nearer; of 307
off-topic ones five reach the treaties' floor of 0.54 and four the Constitution's of 0.50, each either served by another corpus already or
naming India, Kenya or Brazil, which the foreign-name rule refuses. `uc034`, refused before, is answered first; no older set changed.

**The gate's floor, 0.52 → 0.51** (2026-12-25). At 0.52 it refused 7 of the 181 human questions. The verdict of every gate for them, 252
off-topic questions and 104 of the article sets (`explain_routing`), replayed at each floor:

| `DOMAIN_FLOOR` | off-topic refused, of 252 | human refused, of 181 |
|---|---|---|
| 0.52 | 197 | 7 |
| **0.51** | 187 | 3 |
| 0.50 | 181 | 2 |
| 0.48 | 155 | 2 |

The nearest chunk, instead of the centroid or beside it, separates worse. Evaluated at 0.51 with rewordings: the four come back at 1st, 1st, 3rd and
5th, `hk014` and `no029` too, nothing else falls below a cut-off, and off-topic refused goes from 182 to 177 of 236: a piano, coconut
water, a camera lens, a ski race and learning Japanese are now answered with law. The replay counts the centroid alone: four of its ten,
on Singapore's and Australia's law, are still refused for the jurisdiction they name. ! Chosen on these questions: it wants fresh ones.

**On 2 vCPU / 8 GB** (`cap100k`, 2026-12-24 night; the shortlists served since, `dense60`, give the same at every cut-off: the two-step gate, the titles in an index and
`NAMED_ARTICLE_CAP=100000`), as an agent asks. The thirteen sets went from 73.9 / 83.0 / 87.9 / 89.9 / 91.6 (`gate3`, the evening's
run) to **74.1 / 83.1 / 88.0 / 90.0 / 91.6**, off-topic refused 182 of 236 both times. Seven of 1,897 crossed a cut-off
(`compare_runs.py`): `fr009` 15th → 1st, `jp007` 19th → 3rd, `jp002` 19th → 4th, which name an article; `jp132`, `s595` up and `s765`,
`tw143` down stand at the same rank on the older engine too, asked again: the database was vacuumed between the runs, ✗ the engine.
The human questions gave 65.2 / 77.9 / 84.0 / 85.6 / 86.7 in that run, ✗ 65.7 / 78.5 / 84.0 / 85.6 / 86.7: `ca_w09` fell from 1st to 11th
and is 1st on both engines when asked again. Two statements of the later round inside documents had run past 15 s while other programs
used every core, the likely cause. `us113`, 7th here and 3rd on the workstation, is unexplained.

*As an agent asks* is the question with rewordings beside it, as 180 of 181 first searches of the agent test had
(`HUMAN.md` §10). On the human set they are the agents' own, written before Vera had answered
(`rewrites/human_agent_first.json`); on six article sets one blind sentence (`unified_all_blind_hyde.json`), the
other seven send none. The question alone is the control for ranking work, since it needs no model. ! The
rewordings are the agent's knowledge of the law, ✗ Vera's: a weaker model writes worse ones.

```bash
EVAL_DB_PASSWORD=... EVAL_REWRITES=dev_tools/eval/sets/rewrites/human_agent_first.json \
  python -X utf8 dev_tools/eval/eval_corpus.py std_human --label mine \
  --set DOMAINS_PER_QUERY=3 --set DOMAIN_MARGIN=0.05 --set DOMAIN_CONCURRENCY=3 --set DOMAIN_LEXICAL_WEIGHT=0.05 \
  --set DOMAIN_RANK=evidence --set DOMAIN_LANGUAGE_BONUS=0.05 --set DOMAIN_BASELINE_WEIGHT=0.75 \
  --set DENSE_TAIL_FROM=10 --set ROUNDS=2 --set ROUND_DOCUMENTS=1 --set CITATIONS_FILE=/cfg/citations.json \
  --set GATE_CLUSTERS=1 --set DOMAIN_CHOICE=both
```

**Per corpus**, both as an agent asks. Right domain 1,809 of 1,894 and 172 of 179; off-topic refused 177 of 236.

| | article set @5/10/15/20/25 | off-topic refused | human @5/10/15/20/25 | n |
|---|---|---|---|---|
| Taiwan | 93.7/96.5/97.9/100/100 | 13/16 | 75.0/87.5/87.5/93.8/93.8 | 16 |
| Germany † | 91.7/95.0/95.9/97.5/97.5 | 8/16 | 82.4/94.1/94.1/100/100 | 17 |
| Norway | 78.9/87.0/92.7/92.7/95.1 | 9/16 | 76.9/92.3/92.3/100/100 | 13 |
| Austria | 84.6/87.7/90.8/90.8/93.8 | 12/16 | 92.3/100/100/100/100 | 13 |
| UK | 70.9/84.6/93.2/93.2/93.2 | 14/16 | 61.5/61.5/76.9/76.9/76.9 | 13 |
| Canada † | 82.5/92.1/94.7/96.5/96.5 | 9/11 | 76.9/92.3/92.3/92.3/92.3 | 13 |
| Japan † | 73.3/81.5/85.9/88.9/92.6 | 13/16 | 70.6/88.2/100/100/100 | 17 |
| Hong Kong | 79.4/89.3/90.1/93.1/93.9 | 15/16 | 50.0/58.3/58.3/66.7/66.7 | 12 |
| US CFR † | 82.6/87.8/90.4/92.2/92.2 | 15/16 | 57.1/71.4/85.7/92.9/92.9 | 14 |
| Spain | 63.2/74.7/82.8/85.1/90.8 | 14/16 | 50.0/85.7/100/100/100 | 14 |
| Indonesia (fresh) † | 65.2/76.9/84.6/88.2/90.4 | 33/49 | 75.0/81.2/87.5/87.5/93.8 | 16 |
| EU | 58.0/73.9/81.8/83.0/85.2 | 16/16 | 63.6/72.7/72.7/72.7/72.7 | 11 |
| France (`fr_legi`) † | 60.0/69.6/74.4/79.2/80.8 | 6/16 | 75.0/83.3/83.3/83.3/83.3 | 12 |

† sent with a blind rewording. ! Indonesia pays for it at @5 (70.9 without) and gains at @25 (88.5 without).

**A provision asked for by its own citation** (`Cap. 571 s. 270`), each of the 279 that label the human set: **277
found, all 277 first**. Left: a schedule stored without an article (`Cap. 112 Sch. 8`) and `UU 25/2007 Pasal 12`,
which the Indonesian lookup misses.

**Speed and work** (`harness/load_test.py`, human questions, 60 requests, 2026-12-24, 21 domains), the question alone on 2 vCPU / 8 GB about
145 MB read a search, p50 / p95 **1.5 / 1.9 s** at 1 client and 3.6 / 5.8 s at 4 on a quiet machine (`ab_engines.py speed`, 2026-12-25), none refused
(`HARDWARE.md` §2; beside programs on every core, the day before, 8.1 / 13.0 s at 1). On the whole workstation,
warm: **919 / 1,140 ms** at 1 client, **1,536 / 2,156 ms** at 4, none refused. When the machine is short of memory
the same engine took 4 s (`HARDWARE.md` §3). With an agent's rewordings and the 26 domains served since 2026-12-26, beside an embedding
on every core: 414 MB and 6.2 / 10.7 s at 1 client, 323 MB and 4.8 / 8.9 s before (`HARDWARE.md` §2). Twelve clients asking without pause: 16 of 60 refused at the served
wait of 15 s, 52 at 2 s.

**The issue sets** (§2; the question alone, 2026-12-13, `base1213`, before the later settings below):

| set | n | @5 | @10 | @15 | @20 | @25 |
|---|---|---|---|---|---|---|
| France | 265 | 16.2 | 21.9 | 25.3 | 30.6 | 35.8 |
| Austria | 138 | 24.6 | 28.3 | 31.9 | 34.8 | 38.4 |
| UK | 82 | 23.2 | 34.1 | 41.5 | 46.3 | 47.6 |

### Where the human misses are

The 16 questions missed @25 as an agent asks (`guide`, the same as `beside`):

- **2 refused at the gate**: `eu_w01`, `eu_w05`. The floor reads the question alone, and a person's words can lie as far as 0.44
  from the nearest cluster. They are served when a rewording is sent as the query; the refusal's `hint` and rule 7 of the guide say so.
- **1 answered first from another corpus**: `fr_w01`, from the collective agreements (8 before `DOMAIN_CHOICE=both`).
- **13 answered from their own**, the labelled provision deeper (`uk_w09` 27, `uk_w10` 29, `hk_w02` 36, `tw_w03` 39, `hk_w01` 43, `id_w01` 45)
  or not in the pool (`ca_w06`, `eu_w04`, `fr_w08`, `hk_w07`, `hk_w11`, `uk_w13`, `us_w02`): what is left is finding the article, ✗ the country.

### What each served setting was worth

The engine's defaults stay neutral; `std` opts in. @25 on the thirteen sets unless said, each measured alone on
the settings of its day.

| setting | since | gain |
|---|---|---|
| `DOMAINS_PER_QUERY=3`, `DOMAIN_MARGIN=0.05` | 12-10 | near ties searched too: UK 82.9 → 88.0, Germany 88.4 → 92.6, no set loses |
| `DOMAIN_CONCURRENCY=3` | 12-11 | 1 client p50 2.7 → 1.9 s; recall cannot move |
| `DOMAIN_LEXICAL_WEIGHT=0.05` | 12-12 | right domain first 89.4 → 90.0% of 2,305 questions; 0.3 loses |
| `DOMAIN_RANK=evidence` | 12-14 | 86.6 → 88.2, Canada and Hong Kong +9 |
| `DOMAIN_LANGUAGE_BONUS=0.05` | 12-15 | 88.2 → 88.8, no set loses |
| `DOMAIN_BASELINE_WEIGHT=0.75` | 12-17 | 88.8 → 89.5, France 57.6 → 67.2: a gazette's nearest chunk is near everything |
| `algorithms.rules.json` | 12-20 | 89.4 → 89.7: currency and in-document order run, every metadata weight still 0 |
| `DENSE_TAIL_FROM=10`, `ROUNDS=2`, `ROUND_DOCUMENTS=1` | 12-20 | 89.7 → 90.1; the first three laws, ✗ one, find the same for three times the latency |
| `CITATIONS_FILE` | 12-21 | 90.1 → 90.4: an article named in any language is looked up |
| case law `when_named` (`fr_juri`, `eu_curia`) | 12-20 | nothing lost; served like any domain, the human set fell 50.8 → 49.7 |
| `REWORDING_COSINE=best` | 12-23 | human as an agent asks 85.1 → 86.7, thirteen sets 91.5 → 91.6 |
| `CITED_CHUNKS=10` | 12-24 | a citation found 220 → 277 of 279, first 161 → 277 |
| `QUEUE_WAIT_MS=15000` | 12-24 | refused 52 → 16 of 60 at twelve clients |
| `REFERRED_BY_MAX=12`, `next_part` | 12-24 | no search changed (36 of 36 queries); an agent reads the exceptions and the rest of a provision (`HUMAN.md` §12) |
| case-law gates asked only when named | 12-24 | 18 gates a search, ✗ 20; the same domains |
| `READ_CONCURRENCY=4` | 12-24 | recall cannot move; `read_chunk` beside six clients 7.9 → 0.3 s, and 1 of 477 calls of two agents refused, ✗ 21 of 460 |
| `NAMED_ARTICLE_CAP=100000`, with `migrations/0011_article_titles.sql` | 12-24 | 31 questions naming an article number past 20,000 passages, asked alone: 87.1/93.5/96.8/96.8/96.8 → 96.8/96.8/100/100/100, none lower (measured at 130,000) |
| `GATE_CLUSTERS=1`, `GATE_FULL_DOMAINS=6` | 12-24 | recall the same on 2,078 questions, for half the disk reads (1,311 → 635 MB a search). ! Without the domains of the question's language read in full it lost `de_w03`, `fr_w11` and `fr_h01` |
| `GATE_SHORTLIST=20` | 12-25 | recall the same at every cut-off on 2,078 questions (`bits20`; one crossed one, `uk040` 6th → 2nd), off-topic refused 182 of 236 as before, for 613 → 272 MB a search |
| `DENSE_SHORTLIST=60` | 12-25 | recall the same at every cut-off on 2,078 questions (`dense60`; none crossed one, six changed rank), refused 182 of 236 as before, for 255 → 145 MB a search |
| `jp_kokkai`, the Diet's minutes, when named | 12-25 | every one of the 2,078 questions as before at every cut-off, refused 177 of 236 (`kokkai`). ✗ No question set of its own |
| `DOMAIN_FLOOR=0.51`, ✗ 0.52 | 12-25 | human 86.7 → 89.0, thirteen sets 91.6 → 91.8, off-topic refused 182 → 177 of 236 |
| a result only the words found keeps its real cosine, ✗ 0 (`pipeline::measured`) | 12-25 | thirteen sets 83.2/88.1/90.1/91.8 → 83.3/88.3/90.5/92.1 @10-25, human 87.8/89.0 → 88.4/89.5 @20/25, none lower, refused 177 of 236 as before. Eight questions gained, France lost two (`fr092` 6th → 46th, `fr001`) |
| `DOMAIN_CHOICE=both`, and partners searched `beside` each other, with five new collections | 12-26 | thirteen sets 92.1 → 92.3, human 89.5 → 91.2, none lower at any cut-off, refused 177 of 236 as before; the right corpus first for 172 of 179 human questions, ✗ 143. `uk002` and `uk106` lost, `hk_w03` 3rd → 16th |
| `chunk_floor` for `us_constitution` and `eu_treaties`; `uk_hmrc` with `set_back=0.06` and `names_countries` | 12-26 | nothing lower at any cut-off, human the same, thirteen sets 88.3 → 88.4 @15 (`uk002` back at 11th); the Constitution's set +2 at every cut-off; 21 human questions on UK tax 81.0 @25, none answered before |
| four small collections beside the 27 (`uk_immigration`, `uk_tax_treaties`, `hcch`, `basel`; 12,983 chunks), chosen like any domain | 12-26 | ✗ served: thirteen sets 74.9/83.7/88.4/90.6/92.3 → 74.6/83.5/88.2/90.3/92.0; eight questions of all sets lost their answer, their law outside `DOMAIN_MARGIN` |
| **six small collections: the four, `wto` (579 chunks) and `us_irm` (41,552)**; five `aside`, `us_irm` brought in by nothing but its own gate and always with the US Code (`beside`) | 12-27 | nothing lower at any cut-off: thirteen sets 83.7 → 83.8 @10, human 181 and 97 newer human questions the same, 358 newer article questions the same; refused 177 of 236 and 54 of 84 as before |
| … tried on the way | 12-27 | one country's collection searched for another's question (`no_w04` 20th → 27th): `"country"`. `us_irm` like any domain: US Code 70.0 → 60.0; `aside`: its own 93.3 → 66.7 @25; with the US Code and `set_back` 0.1: 70.0 and 86.7. `basel`, `hcch` and `wto` with no `set_back`: 74.7 @5, `hk023` 2nd → 20th |
| `own_names` and `lead` 0.1 for `wto`, `hcch`, `basel`: a question that says the collection's name is searched there, and it leads | 12-27 | WTO 33.3/66.7/66.7/75.0/75.0 → 41.7/83.3/83.3/91.7/91.7 (`wto01` found at 1st, `wto07` 43rd → 7th; `wto08` still lost); without `lead` 83.3 @25. ! Three of the 6,209 questions in all sets say such a name, so the other sets cannot show what it costs; 50 older human questions (UK, US, EU, Hong Kong): none moved |
| an article the question names stays first after its rewordings (`named_first`); equal scores ordered by id in SQL; names ending in `*` | 12-26 | thirteen sets 74.4/83.4 → 74.9/83.7 @5/@10, the same from @15; eight Indonesian questions that name an article from 6th to 16th to 1st, `s595` 19th → 21st; human the same; refused 177 of 236 as before, new sets 53 → 54 of 84. ! For answers on several provisions (n 43) every one found @25 65.1 → 62.8: the named article takes a place its fellows had. One query gave five sets in five runs before, one in six now |
| Finland complete, `fi_statutes`, in place of the statutes never amended | 12-26 | human the same, thirteen sets the same but `s842` (a tie, above); 20 human questions on Finland 100 @20 |

### Measured and not served

| tried | why not |
|---|---|
| guidance merged like law, or set back always, or never more than 1 to 4 in a row | "HMRC's manuals beside the Acts", above |
| such a result taken as near as the next one of its list | human 80.7/86.2 → 80.1/85.6 @10/15: a wrong-language corpus is full of keyword matches, and they came first (`at_w11` 8th → 29th, `de_w02` 6th → 27th) |
| such a result put after every measured one | on 285 questions (`studies/merge_sim.py`) human 89.0 → 90.6 @25, but articles 89.4 → 85.6 |
| `REWORDING_WEIGHT` 0.5 / 2.0 | 0.5: human 85.1 → 69.6. 2.0: the six sets with a rewording 90.3 → 78.0 |
| `DOMAIN_MERGE=ranks` (turns) | 86.2 against 86.7, and loses more questions |
| a gate that a rewording may pass | 47 of 126 refused off-topic questions served; no floor separates them from the real ones |
| corpora chosen by the first rewording alone, `DOMAIN_CHOICE=rewording` | human 89.5 → 91.7, but thirteen sets 92.1 → 91.7: US CFR 92.2 → 88.7, Canada 95.6 → 93.0 |
| corpora chosen by the rewordings too, a gate each (12-23) | helped 3 of 174 questions for one more gate each |
| fewer clusters in every gate, 8, 6 or 4 | another choice of domains for 3, 3 and 5 of 91 questions (`harness/gate_clusters.py`) |
| a two-step gate without the question's language | `de_w03`, `fr_w11` and `fr_h01` lose their own country's law; reading eight domains in full, ✗ six, still loses one of them |
| `CLUSTERS_PROBED=24` | 90.4 → 90.8 for 2.1-2.4× the latency; for a deployment with spare I/O |
| `PER_ARM_K` 40, 50, 100 | noise enters faster than answers: 89.5 → 87.8 at 100; at 40 the first four sets lose |
| `ROUND_SCAN=60`, `ROUND_PER_DOCUMENT=4` | no question moved; one gained |
| `DOMAIN_NAMED=only` | 89.4 → 88.7: a question often names a place whose law it does not ask about |
| `DOMAIN_NAMED=legal`, floor 0.62 | one question gained, one off-topic question served |
| `DOMAIN_NAMED_BONUS` 0.1 | Austria @20 90.0 → 86.9: "die EU-Richtlinie" lifts EU law above Austria's |
| `DOMAINS_PER_QUERY=5`, margin 0.10 | 86.6 → 86.0: more domains admit more that outranks the answer |
| a gate that lexical evidence alone may pass | serves 3 refused real questions and 3 more off-topic ones |

! `hmo09`, inheritance tax in South Africa, is answered from Hong Kong's tax treaty with it: `names_countries` is `uk_hmrc`'s alone so far.

`fr_cnil` is served and no set asks it anything: its cost is one French question, its gain unmeasured.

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
| merging near-tie domains by turn, ✗ by dense cosine | UK issues 48.8 → 43.9 @25, UK 88.0 → 85.5: a near tie's own first results crowd out the winner's |
| dense : sparse 1 : 1, 4 : 1, 1 : 2 | France @25 56.8, 56.8, 52.8 against 56.8 at 2 : 1; Germany 89.3 against 90.1 at 1 : 1. No balance wins both |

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
