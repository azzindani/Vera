# HUMAN — questions as people ask them, from a citizen to an enterprise

**Status, 2026-12-26: 181 questions in 13 corpora, 283 provisions. One search as an agent asks it finds a
labelled provision for 91.2% @25, the question alone for 49.2% (§6). An agent working through Vera cites 86.9%
of the provisions (§10), and in rounds, on 2 vCPU / 8 GB as served, 95.2%, every quotation word for word (§11); of
those 40 answers read against the law, none concluded wrongly and 37 left nothing to add (§12).**

The sets in `EVAL.md` §2 mostly ask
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

Level 2 is the article sets, level 3 also the issue sets (`EVAL.md` §3); levels 1, 3 and 4 are the human sets.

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

**181 questions, 283 provisions, every label read back from the corpus.** Each question names a town or region,
never the country (§9). Each corpus's set is drawn from what it holds, one situation per area, with the areas spread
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

## 6. Results · Vera alone, one search

Served settings, 26 domains, 2026-12-26 (`eval_corpus.py std_human`, the command in `EVAL.md` §3). *As an agent asks*
sends the question with the rewordings an agent wrote for it before Vera had answered (`beside`); *the
question alone* sends the person's words (`h1223fix`).

| | n | as an agent asks @5/10/15/20/25 | the question alone |
|---|---|---|---|
| **Recall** | 181 | **70.2/82.9/87.8/90.6/91.2** | 27.6/38.7/46.4/48.1/49.2 |
| coverage (share of provisions) | 67 | 52.2/66.1/72.0/74.1/76.3 | 14.2/20.5/30.0/32.8/34.2 |
| every provision | 67 | 25.4/43.3/50.7/52.2/55.2 | 3.0/6.0/11.9/14.9/14.9 |
| instruments (`overlap`) | 13 | 53.8/71.8/79.5/79.5/83.3 | 11.5/17.9/25.6/29.5/29.5 |
| level 1, citizen | 106 | 64.2/79.2/85.8/89.6/90.6 | 26.4/38.7/41.5/42.5/43.4 |
| level 3, expert | 64 | 78.1/87.5/90.6/92.2/92.2 | 29.7/39.1/54.7/57.8/59.4 |
| level 4, enterprise | 11 | 81.8/90.9/90.9/90.9/90.9 | 27.3/36.4/45.5/45.5/45.5 |

The right domain answers first for 172 of 179 (`DOMAIN_CHOICE=both`). ! The question alone was measured at the floor of 0.52. Per corpus, the 16 misses and the bench: `EVAL.md` §3.

**What these sets decided:**

- **The question's language** (`DOMAIN_LANGUAGE_BONUS`): German questions were answered from Hong Kong or Spain. A bonus
  of 0.05 puts the right country first in 129 of 181, ✗ 120; one that decides alone loses the article sets.
- **Evidence before gates** (`DOMAIN_RANK=evidence`): for 10 of 64 questions another country answered, the right corpus
  held the nearest chunk of all and its own gate refused.
- **Paging in `read_chunk`:** the deciding sentence often lay past the cut (§ 105 ArbVG, IRPR s. 2, Cap. 112 s. 12).
- **The refused questions:** a floor of 0.51, ✗ 0.52, brings 4 of 7 back for 5 of 236 off-topic ones (`EVAL.md` §3).
- **The law found, the article not:** of the questions missed when asked alone, half have the labelled law in the top 25
  and another of its articles returned. A deeper scan of that law returns the same chunks: the person's words are not
  the law's, which is what a rewording repairs.

## 7. The advisory set, by complexity

The human sets climb by **who** asks. The advisory set climbs by **what the answer takes**.
`dev_tools/eval/sets/advisory/advisory_levels.json`: 100 questions, 20 per level, 204 labelled provisions, each read in
the `std` corpus, ✗ reviewed by a domain expert. 25 are in the asker's language, 75 in English, as a client asks a
consultant about any country's law, so most also cross a language.

| level | what the answer takes | example |
|---|---|---|
| L1 | one fact, one provision | paid leave after six months in Japan (労働基準法第三十九条) |
| L2 | a rule with its condition or exception | a French executive's trial period and its renewal (L1221-19, L1221-21) |
| L3 | several provisions applied to the facts | a 60-driver closure, federal Canada: group notice, joint committee, individual notice |
| L4 | one question in two jurisdictions, compared | minimum capital for an AG, Germany or Austria (§ 7 AktG, § 7 Aktiengesetz) |
| L5 | cross-border: which law applies, then what it says | a German national dying in France intestate: Regulation 650/2012, then the Code civil |

Labels name their corpus (`answer_provisions`), since L4 and L5 span several. Drawn by `advisory.py scenarios
--levels`, scored by `advisory.py score`. Left out for want of the law in `std`: the UK's statutory instruments,
Indonesia's PP 35/2021, Taiwan's Minimum Wage Act.

Provisions found by Vera alone, each question searched once as written (2026-12-24, `advisory.py vera`, run
`levels-1224-vera.jsonl`), and cited by an agent (Vera its only tool, one session, `levels-1218-agent.jsonl`):

| | @5 | @10 | @15 | @20 | @25 | the agent, 2026-12-18 |
|---|---|---|---|---|---|---|
| L1 (22) | 54.5 | 54.5 | 59.1 | 59.1 | 59.1 | 100.0 |
| L2 (36) | 19.4 | 27.8 | 30.6 | 30.6 | 36.1 | 91.7 |
| L3 (51) | 11.8 | 21.6 | 25.5 | 25.5 | 31.4 | 76.5 |
| L4 (49) | 22.4 | 34.7 | 34.7 | 34.7 | 38.8 | 93.9 |
| L5 (46) | 17.4 | 28.3 | 47.8 | 54.3 | 54.3 | 78.3 |
| **all (204)** | 21.6 | 30.9 | 37.3 | 38.7 | **42.2** | **86.3** |
| whole answers, of 100 | 16 | 25 | 30 | 30 | 33 | 77 |

! **Vera alone is not better here than on 2026-12-19** (44.6 @25): L5 gained 22 points, L2 and L4 lost 12-14, 25 questions
moved. Which of the settings since then does it is ✗ yet known. The agent has not been run on the set since.

**What this set decided:**

- **References are pointers, ✗ results** (`refers_to`, `studies/references_sim.py`): ranked in, they gain and lose the same
  number of provisions at every setting. A result names about three articles and one in a hundred is a missing answer.
- **A repealed law is labelled** (`currency`, Ravel `ravel currency`). 19.3% of Spain's laws are no longer in force, and one
  stood above the labelled provision in 19 of 88 article questions (`studies/spent_in_results.py`). An agent that had
  cited the 1995 Workers' Statute beside the 2015 one stopped once the result said `revoked`.
- **A later rule carries its id** (`currency.read`): told only that an amendment exists, the agent did not read it and applied
  limits that had been removed; given the id, it read it.
- **The guide** (`config/guide.md`): link only what Vera returned, name the document, add nothing from memory, check a dated
  edition for later changes. Before these lines the agent linked pages Vera had never given it.
- **EU member states without a corpus** belong to `eu_lex`: a question naming Belgium had been refused.

## 8. What the agent runs found wrong with Vera

| found | done |
|---|---|
| "Under Canadian law, how many cannabis plants…" refused, though the Cannabis Act is held | the refusal's `hint` asks for a second search with a rewording as the query; `DOMAIN_NAMED` was built for it and costs more than it gives (`EVAL.md` §3) |
| the first search refused for 7 of 181 (§10) | the same |
| a passage cut before the deciding sentence, a read that names no provision | paging; 8,000 characters; `citation` in every read |
| a provision asked for by its citation not found (59 of 279) | `CITED_CHUNKS`: 277 of 279 found, all first |
| "at capacity" with four agents at once | `QUEUE_WAIT_MS=15000` on `vera-std` |
| Indonesia's collection ends in 2017-2018, and a 16-year-old was told she could marry | the domain declares its `coverage`, shown in every reply; the agent now says so |

**Open:** German and Austrian questions bring each other's law first (`de_w09`, `de_w13`, `at_w09`) · 186 Indonesian
documents (2,823 chunks) carry another number or year than their file name, `PP 43/2014` served as `UU 6/2014` among
them: the label is written when Ravel parses, so the fix belongs there · Norway's editions look old (a Criminal
Code dated 2015-10-01) · French results link the DILA bulk archive and Indonesian ones `hf://` paths, which are
no pages · Canada has none to give (Ravel `PAGES.md` §3) and its Labour Code no date.

## 9. Questions that name a place, not a country

People say where they live, not which country they are in. So 169 of the 181 questions name a region, city or
village in the right jurisdiction (Wels, Brampton, Jaén, Rennes, Kwun Tong, Bekasi, 札幌, Bodø, 新竹, Dayton, ...), 12
already named one, and none names its country (an investor's home country stays, as a fact of the case). The old
text is kept as `query_country`. No place was chosen whose regional law would displace the labelled national law.

Places route as well as countries did (`harness/domain_verdicts.py`, 2026-12-21): the question's own corpus is among
the three searched for 173 of 181, ✗ 167 on the country wording. A place can still pull toward regional law:
Bekasi's car tax (`id_w01`) sends an agent after West Java's own rules, which Vera does not hold.

! An agent is sent the bare question, no id, in an order shuffled over the corpora
(`scenarios_human181_place.json`): an id such as `jp_w01` gives the country away.

## 10. A plain agent on the 181 questions (2026-12-23)

Four plain sessions (`claude-sonnet-5-6`, high effort), each in the same empty folder with Vera as its MCP server and
no briefing: all they knew of how to work came from the guide Vera sends and its tool descriptions. Each question
sent verbatim, one per message. Run `advisory/runs/human181-place-sonnet56.jsonl`; the baseline is
`human181-place-vera.jsonl`, each question searched once as written:

| | Vera alone @5 | @10 | @15 | @20 | @25 | the agent |
|---|---|---|---|---|---|---|
| provisions cited (283) | 18.4 | 26.9 | 34.6 | 36.7 | 38.2 | **86.9** |
| questions with one or more, of 181 | 50 | 70 | 84 | 87 | 89 | **170** |
| whole answers, of 181 | 32 | 48 | 58 | 61 | 62 | **151** |

| corpus | Vera @25 | the agent | corpus | Vera @25 | the agent |
|---|---|---|---|---|---|
| fr_legi (23) | 13.0 | **100.0** | hk_elegislation (14) | 28.6 | **85.7** |
| tw_law (19) | 68.4 | **94.7** | uk_legislation (22) | 27.3 | **81.8** |
| no_lovdata (17) | 52.9 | **94.1** | eu_lex (20) | 40.0 | **80.0** |
| us_cfr (15) | 46.7 | **93.3** | es_boe (29) | 34.5 | **79.3** |
| id_reg_markdown (29) | 34.5 | **93.1** | at_ris (22) | 54.5 | **77.3** |
| jp_egov (23) | 43.5 | **91.3** | ca_laws (15) | 26.7 | **66.7** |
| de_gii (35) | 34.3 | **88.6** | | | |

- **The jurisdiction is worked out from the place:** no answer cites mostly another corpus than its question's own.
- **It works hard:** 7.2 searches and 9.7 reads per question (max 19 and 20).
- **Outside sources** (`advisory.py audit`): no session opened this repository or the labels. Eight answers, all in one
  session, also used the web; only links Vera returned count. Without those eight: 232 of 262 (88.5%).
- **Where it loses:** mostly the right law with one supporting provision left out (`de_w03`, `es_w01`, `de_w13`, `id_w06`), or
  the regulation cited where the label names the act (`ca_w01`, `ca_w06`).
- ! **Five labels were corrected after the run**, against the law's text, and only questions it had missed were checked, so
  86.9% flatters it; on the labels as they stood it was 85.2%. `id_w13` (marriage at 16) keeps a label whose law was replaced by
  UU 16/2019, which the corpus does not hold.

The next 181 run is on Haiku, at most four sessions; Sonnet is for sets of about 20 (§11).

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

**The runs.** Four plain sessions in the empty folder of §10, five cases each, 60 messages sent verbatim, each
after the answer to the one before; no session was told it is a test. Both at high effort, on 2026-12-24, one
embedding job running beside them: `claude-sonnet-5-5`, then `claude-sonnet-5-6` after two changes to Vera (a read
names its citation, and gives 8,000 characters, ✗ 4,000). Then 5.6 again with Vera on **2 vCPU / 8 GB**
(`docker-compose.std-2cpu.yml`): the same Vera and messages, two sessions of ten cases, the workstation compiling
beside it. Runs `advisory/runs/rounds20-sonnet55.jsonl`, `-sonnet56.jsonl` and `rounds20-2cpu-sonnet56.jsonl`
(`advisory.py harvest`, `score --rounds rounds_human20.json`). Vera alone is each message searched
once as written (`advisory.py vera`, first k):

| provisions cited | Vera @5 | @10 | @15 | @20 | @25 | Sonnet 5.5 | Sonnet 5.6 | 5.6, 2 vCPU, mis-set † | **5.6, 2 vCPU / 8 GB** |
|---|---|---|---|---|---|---|---|---|---|
| question (33) | 24.2 | 36.4 | 42.4 | 42.4 | 48.5 | 93.9 (31) | 90.9 (30) | 90.9 (30) | 93.9 (31) |
| follow-up (29) | 3.4 | 6.9 | 6.9 | 6.9 | 6.9 | 96.6 (28) | 93.1 (27) | 96.6 (28) | 96.6 (28) |
| both (62) | 14.5 | 22.6 | 25.8 | 25.8 | 29.0 | **95.2** (59) | **91.9** (57) | 93.5 (58) | **95.2** (59) |

| | Sonnet 5.5 | Sonnet 5.6 | 5.6, 2 vCPU, mis-set † | **5.6, 2 vCPU / 8 GB** |
|---|---|---|---|---|
| answers citing one or more, of 40 | 40 | 39 | 40 | 40 |
| quoted passages word for word (`quotes.py`) | 628 of 634 | 602 of 604 | 758 of 758 | **513 of 513** |
| the 61 provisions, quoted / from end to end | **59 / 35** | 52 / 21 | 55 / 28 | 48 / 18 |
| searches, reads per answer | 1.8, 3.3 | 4.7, 6.0 | 5.6, 5.8 | 4.7, 7.1 |
| a search as the agent waits for it, p50 / p95 | | 4.9 / 8.9 s | 13.5 / 35.7 s | 14.8 / 36.1 s |
| calls refused, at capacity | none | none | 21 of 460 | **1 of 477** |
| sources outside Vera | none | none | none | none |

† Its Vera ranked without its dense arm, by a setting the 2 vCPU file left out (`HARDWARE.md` §2). The last column is the
run after that was put right, the same evening and the same 60 messages, on the two-step gate, with reads in a lane of their
own and `referred_to_by` (`rounds20-gate3-sonnet56.jsonl`).

- **The small box costs waiting, ✗ answers.** 59 of 62, as the best run on the whole workstation. The three misses are the same
  as in the morning: art. L1234-9 (`fr_w02.2`, quoted a message later), § 94 GewO (`at_w02.1`), Pasal 60 (`id_w07.1`). With a
  ranking that lacked its dense arm the agent still cited 58: it searched more, 5.6 times an answer, ✗ 4.7.
- **One call in 477 was refused, ✗ 21 in 460**, and no read. A search still took 14.8 s at p50 as the agent waits for it: two
  agents send up to four at once to two cores, beside Unreal and Blender. A faster gate did not shorten that.
- **The third message was answered more narrowly**: 48 of the 61 provisions quoted, ✗ 55, since this agent more often quoted
  only what its last answer rests on, and offered the rest. Every passage it did quote is the law's, word for word.

- **The two find the law alike.** 57 and 59 of 62 are not told apart by 20 cases, and one of 5.6's five is the
  scorer's: `ca_w08` writes "(s. 19)" after naming two laws that each have one, and only the reader sees that the
  $700 is the regulation's. ! Model and Vera both changed between the runs, so no difference is put down to either.
- **A follow-up means nothing alone** ("What if we are divorced by then?"): Vera finds 2 of 29 from the words as
  written. The agent carries the case into its own query.
- **Quotations can be relied on.** 5.5 left out a comma (会社法第八百三十一条), added a "them" (SOR/2019-150 s. 11) and
  shortened a table's header; three more were no quotation of a law. 5.6's two are one Indonesian provision whose
  paragraph numbers a scan moved to the end of the line, and it said that it had put them back.
- **"The sections you are relying on" is read two ways:** 5.5 went back over the whole case, 5.6 mostly quoted those of
  its last answer (`uk_w06`, `jp_w09`, `es_w08`), which is why it covers fewer.
- **5.6 reads more and answers more:** the home-loan exception of `hk_w05`, art. 53 of `es_w08` and Sumedang's own
  regulation in `id_w07` came unasked, where 5.5 needed the follow-up or missed them.

**What it changed in Vera:** reads name the citation (133 of 133 did not); of the 235 passages 5.6 opened, 14 were
longer than the new cap, ✗ 35. **Still open:** Canada's results have no page to open (Ravel `PAGES.md` §3), and
`UU 19/2016 Pasal 45` is stored with its paragraph numbers misplaced.

! 20 cases, all from the 181. Five people's cases shared a session; two of 5.5's sessions answered some later
cases in the language of the first, 5.6's did not.

## 12. Is the advice right? The conclusions of the 20 cases (2026-12-24)

Everything above counts whether the right law was *found*. A person acts on the *conclusion*. So the 40 answers of each
2 vCPU / 8 GB run (§11, rounds 1 and 2) were read whole, and the provisions their figures and deadlines rest on looked up
in Vera where they were in doubt. Every verdict, with its reason and the full answer: `advisory/runs/rounds20-2cpu-conclusions.jsonl`
(morning, the ranking without its dense arm) and `rounds20-gate3-conclusions.jsonl` (evening, as served).

| verdict | morning, of 40 | **evening, as served** |
|---|---|---|
| the main conclusion holds against the stored law | 40 | **40** |
| … and nothing to add (`right`) | 34 | **37** |
| … but a rule that matters is left out (`incomplete`): `hk_w05.1`, `ca_w08.2` | 2 | **0** |
| … but a side remark is wrong (`slip`): `es_w08.1`, `es_w08.2` | 2 | 1 (`es_w08.1`) |
| … and the law has changed since the corpus ends, as the answer warns (`dated`): `id_w07.1`, `id_w07.2` | 2 | 2 |

- **A missed article did not make a wrong answer.** The four answers that cite one provision less than labelled (§11)
  all conclude rightly.
- **Both omissions are gone in the evening run**: s. 509 with all its conditions, and the Convention's cap and deadlines (the three
  gaps closed below). What is left is one side remark on how a deadline is counted, and law newer than the corpus.
- **What failed in the morning was completeness.** Asked for a company loan to buy a flat, the agent gave the 5% exception and not the
  one for a director's home (Cap. 622 s. 509). Asked about a lost suitcase, it did not find the Convention's cap and
  deadlines. Vera holds both, and the run of the same morning found both: it depends on which searches an agent makes.
- **It says what it does not know.** Both omissions are named in the answer's own list of what was not checked.

! **Read this as a first pass, ✗ as 100%.** The reader is a language model of the same family as the agent, ✗ a lawyer,
and shares its blind spots; no case law was read. With none wrong in 40, up to about 7% wrong is still consistent; the evening's 40 are the same
questions, ✗ 40 more. An
expert's review of the same files is what would settle it (`ROADMAP.md`).

### The two omissions, traced and closed (2026-12-24)

Neither was the agent's to find. Three gaps in what Vera returns, each closed for every corpus:

| the agent missed | because | now |
|---|---|---|
| the home-loan exception, s. 509 | an exception names its rule, ✗ the rule its exceptions. Ten searches of a later run never returned s. 509; s. 500, which it read, said nothing of it | `read_chunk` lists `referred_to_by`, what points back to a passage, by heading: "509. Exception for home loan" |
| the Convention, asked for as "C-26, Carriage by Air Act, Schedule VI" | the citation lookup knew sections and articles, ✗ schedules, nor a title between number and article | both are looked up (`config/citations.json`, `annexes`) |
| its deadlines, arts. 31 and 35 | the schedule is three passages; the first ended with no word that it goes on | `read_chunk` names the `next_part` |

- **Worth more than two cases.** Of the 169 provisions that belong with another in one answer (67 of the 181 questions),
  32 are reached by references as served before, **60 with both directions**. Half the labelled provisions are referred to
  by three or fewer passages, nine in ten by twelve or fewer. Provisions stored as several passages: 2-5% in Canada,
  Germany, Hong Kong, the UK and the US, 19% in the EU.
- **Asked again**, two new sessions, as §11 (`advisory/runs/reask-1224.jsonl`): s. 509 with all its conditions **2 of 2**,
  found through s. 500's list; the cap 2 of 2; the deadlines missed before `next_part` existed and found with it, 1 of 1.
  ! The morning's run found all three without any of this, so four answers show how it works, ✗ how often it helps.
- **No search changed:** the old and new engine return the same 25 results on 36 of 36 queries: the 2 of 3,636 set
  questions the lookup could touch, 20 drawn at random, 12 citations, 2 on case law.
