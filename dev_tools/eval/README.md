# dev_tools/eval — index

How Vera is measured. Four files at the top; everything else in a folder by what it is.
`dev_tools/check_docs.py` fails CI on a top-level entry not listed here.

```
eval_corpus.py  corpora.json  eval.env    the one command, its registry, its settings
harness/        what scores: e2e.py and what it shares (run.py), the bench, their tests
sets/           the questions: articles/ issues/ human/ advisory/ rewrites/ calibration/
studies/        one-off experiments: diagnostics, simulations, sweeps, fits, scale
draft/          drafting and checking a set
advisory/       an agent answers lay questions through the MCP tools
review/         the legal reviewers' sheets
beir/           public benchmarks
```

## The measurement: one command

| | |
|---|---|
| `eval_corpus.py` | serve one corpus through the engine and score it (`EVAL.md` §1) |
| `corpora.json` | how each corpus is served for an eval: bundle, database, port, question set |
| `eval.env` | the engine settings an eval runs with, ✗ the operator's `.env` |

## `harness/`: what scores

| | |
|---|---|
| `harness/e2e.py` | the gate: score a question set through the real MCP server, stdio or HTTP; Recall, coverage, every provision, instruments, by level |
| `harness/run.py` | label resolution shared by everything (`resolve_targets`), and the arms scored with fusion reimplemented in Python |
| `harness/load_test.py` | the bench: concurrency and latency through the deployed HTTP server, on any sets (`LOAD_QUERIES`) |
| `harness/search_reads.py` | the work of one search: MB read from the database, by table, index and domain |
| `harness/gate_clusters.py` | which domains a gate of fewer clusters would choose, and what it would read, replayed from one scan |
| `harness/ab_engines.py` | two engines on the same questions: how many return the same, both recalls, and their speed and disk reads in blocks taking turns |
| `harness/compare_runs.py` | two runs of `eval_corpus.py`: both recalls per set, and every question whose answer crossed a cut-off |
| `harness/hardware_profile.py` | cold start to steady state, the whole stack |
| `harness/e2e_sweep.py` | several factor configurations through one server process |
| `harness/domain_verdicts.py` | every domain's `explain_routing` verdict per question; `simulate` replays a domain-selection rule over them |
| `harness/test_e2e.py`, `harness/test_domain_verdicts.py` | their tests (CI) |

## `sets/`: the questions

**`sets/articles/`**: one question for one provision, the original sets.

| | |
|---|---|
| `sets/articles/queries.json` | the Indonesian set, 604 cases with out-of-domain ones (its `_README`) |
| `sets/articles/queries_fresh.json` | the Indonesian fresh set, drafted after the levers were chosen; nothing is tuned on it (`EVAL.md` §2) |
| `sets/articles/queries_ca_laws.json` | Canada, citation-labelled |
| `sets/articles/queries_us_cfr.json` | the US CFR, citation-labelled; 115 + 16. |
| `sets/articles/queries_de_gii.json` | Germany (gesetze-im-internet), citation-labelled; 121 + 16. |
| `sets/articles/queries_jp_egov.json` | Japan (e-Gov), citation-labelled, drafted in Japanese; 135 + 16. The leakage check reads Japanese since 2026-11-28 (a CJK character counts as half a word): it found 21 drafts copying their clause, reworded under the same ids |
| `sets/articles/queries_fr_legi.json` | France (Légifrance LEGI), citation-labelled, drafted in French; 125 + 16. |
| `sets/articles/queries_no_lovdata.json` | Norway (Lovdata), citation-labelled, drafted in Norwegian; 123 + 16, of which 9 hard negatives and 6 underspecified. |
| `sets/articles/queries_es_boe.json` | Spain (BOE consolidated law), citation-labelled, drafted in Spanish; 87 + 16. A citation names no region (`Ley 7/2002, Artículo 12`), so regional laws sharing a number share a label (6-18 chunks). |
| `sets/articles/queries_us_fr.json` | the US Federal Register, citation-labelled; 98 + 16; ✗ in `std_all` |
| `sets/articles/queries_eu_lex.json` | the EU (EUR-Lex), citation-labelled; 88 + 16, of which 4 hard negatives and 4 underspecified. Training split in `calibration/` |
| `sets/articles/queries_hk_elegislation.json` | Hong Kong (e-Legislation), citation-labelled; 131 + 16, of which 10 hard negatives and 6 underspecified. A tax treaty is cited as one schedule section, so its labels span 16-46 chunks. Training split in `calibration/` |
| `sets/articles/queries_tw_law.json` | Taiwan (National Laws Database), citation-labelled, drafted in Traditional Chinese; 143 + 16, of which 10 hard negatives and 6 underspecified. Training split in `calibration/` |
| `sets/articles/queries_uk_legislation.json` | the UK (legislation.gov.uk Acts), citation-labelled; 117 + 16, no hard negatives or underspecified (none sampled). Training split in `calibration/` |
| `sets/articles/queries_at_ris.json` | Austria (RIS federal law and treaties), citation-labelled, drafted in German; 130 + 16, of which 10 hard negatives and 2 underspecified (Patientencharta articles, 8-9 chunks). Training split in `calibration/` |

**`sets/issues/`**: lay questions drawn from court decisions and guides, labelled with the provisions applied.

| | |
|---|---|
| `sets/issues/issues_fr_legi.json` | France, issue questions (`draft/issues.py sample-fr`): 265 lay questions from Cour de cassation / Conseil d'État abstracts since 2017, labelled with the articles each decision applied; scored with coverage (`EVAL.md` §2) |
| `sets/issues/issues_at_ris.json` | Austria, issue questions (`draft/issues.py sample-at`): 138 German lay questions from VfGH headnotes, labelled with the norms each decision applied |
| `sets/issues/issues_uk_legislation.json` | the UK, issue questions (`draft/issues.py sample-uk`): 82 lay questions from GOV.UK detailed guides, labelled with the sections of Acts each guide cites |

**`sets/human/`**: `human_<corpus>.json`, questions as people ask them, written first and labelled with
every provision an expert answer rests on (`HUMAN.md`); pooled as `std_human`.

**`sets/rewrites/`**: texts an agent wrote per question, kept so a simulation reruns unchanged:
`hyde_train100.json`, `hyde_holdout.json`, `hyde2_holdout.json`, `hyde_fresh.json`,
`hyde_fresh_blind.json` (HyDE drafts), `loop_train100.json`, `loop_holdout.json` (round-2 drafts),
`rewrites_holdout.json` (rewordings), and `unified_all_blind_hyde.json`: one HyDE-style rewording per
real question of six sets (1078/1078), written from the question alone, for `EVAL_REWRITES`;
`human_agent_first.json`: the rewordings an agent sent with its first search for each of the 181 human questions;
`offtopic_answers.json`: a blind answer per refused off-topic question, for testing the gate (`EVAL.md` §3).

**`sets/calibration/`**: each set's training split (`holdout: false`), read by `ravel db calibrate <corpus>` and by
`studies/domain_baselines.py`. Norway's holds 9 off-topic questions and the calibration needs 10: 6 general off-topic
training questions of other sets are added to it, off-topic for every domain.

## `studies/`: one-off experiments

Each answers one question about the engine; `ROADMAP.md` and `EVAL.md` give the results. They import
the harness (`harness/run.py`) and read `sets/articles/queries.json` unless told otherwise.

**Fitting the factors**

| | |
|---|---|
| `studies/fit_factors.py` | the `SCORING.md` weights, offline, against the shipped pool |
| `studies/fit_pool.py` | the weights against the pool the engine builds |
| `studies/merge_sim.py` | how several collections' lists become one: merge rules replayed over recorded lists |
| `studies/fit_engine.py` | the `balanced` weights through the live engine |
| `studies/pipeline_mirror.py` | a read-only Python mirror of the query path, sparse arm switchable |

**Diagnostics: where an answer is lost**

| | |
|---|---|
| `studies/citizen_miss.py` | why a human question misses its provision though its own corpus answered: routing, too deep for the arm, vocabulary, or far |
| `studies/miss_diag.py` | where a missed answer ranks against the whole corpus, per signal |
| `studies/miss_map.py` | where the top-5 misses are, through the deployed engine |
| `studies/spent_in_results.py` | how often a law no longer in force ranks in the results, and above the first labelled provision (`HUMAN.md` §7) |
| `studies/domain_baselines.py` | each domain's off-topic nearest chunk (99th percentile), fitted from recorded verdicts and written into a `DOMAINS_FILE` |
| `studies/provision_map.py` | where each provision of a whole answer lands: top 25, ranked too low, its law returned without it, its country searched without it, or its country not searched |
| `studies/article_diag.py` | right law, wrong article: what outranks the right one |
| `studies/twins_diag.py` | what regional twins cost |
| `studies/pool_depth.py` | was the answer retrieved at all (text arm, database only) |
| `studies/pool_loss.py` | where a labelled answer is lost before ranking |
| `studies/scoped_oracle.py` | oracle: would searching only the named region find it |
| `studies/gate_signals.py` | every signal the domain gate could use, per query |
| `studies/arm_overlap.py` | the sparse arm's overlap and marginal recall |
| `studies/routing_levels.py` | two-level routing against one level, in routing recall |

**Simulations (`studies/*_sim.py`): would a rule help, before it is built**

`article_sim.py` (ordering inside a regulation), `definition_sim.py` (definitions
articles), `doc_rescore_sim.py` and `doc_support_sim.py` (regulation-level evidence),
`phrase_sim.py` (adjacency), `bridge_sim.py` (a declared vocabulary bridge),
`header_sim.py` (a richer embedded header), `dense_variants_sim.py` (the query side),
`hyde_sim.py`, `loop_sim.py`, `rounds_sim.py` (agent rounds), `swarm_sim.py`,
`query_swarm_sim.py` (many small searches), `tail_sim.py` (deeper arms).

**Arms, knobs and other indexes**

| | |
|---|---|
| `studies/arm_latency.py` | each arm timed separately |
| `studies/probe_sweep.py` | what `CLUSTERS_PROBED` buys, at every width |
| `studies/cluster_batch_sweep.py` | what `CLUSTER_BATCH` costs in memory and buys in latency |
| `studies/cluster_layout.py` | does row order decide the cold cost of the dense arm |
| `studies/lexical_prune.py` | the global lexical arms with fewer query terms |
| `studies/mrl_recall.py` | Matryoshka truncation: 1024 vs 512 vs 256 |
| `studies/short_vectors.py` | does a short copy (512, 256, 128 dimensions, or one bit each) shortlist the passages the full vector finds |
| `studies/bm25_compare.py`, `studies/fused_bm25.py` | ParadeDB `pg_search` BM25 against the lexical arms |
| `studies/pdb_vector_compare.py` | ParadeDB's IVF index against Vera's routing |
| `studies/recall_at_k.py` | recall at the width a caller is handed, not just k=5 |
| `studies/depth_recall.py` | recall at every cut-off, 5 through the whole pool |
| `studies/algorithm_scenarios.py` | scenario tests for algorithm selection and the scoring vocabulary |

**Scale**

| | |
|---|---|
| `studies/scale_clone.py` | an N-times copy of a Ravel-prepared corpus, in the engine's layout |
| `studies/scale_probe.py` | a synthetic corpus N times the real one |
| `studies/scale_validate.py` | the scoring layer at 355K and 5.1M |

## The rest

| | |
|---|---|
| `draft/` | drafting a set: `sample.py` / `sample_corpus.py` (+ `corpus_*.json`, one per corpus) sample clauses and write `_view.txt` to draft from (`--view` rebuilds it alone), `check.py` / `check_citation.py` label and merge, `review.py` and `alternatives.py` export and import domain review; `issues.py` samples and checks issue sets (`issues_<corpus>.json` candidates, `.drafts*.json` drafts; `precheck` flags leaking drafts without a database, `test_issues.py` tests the rules) |
| `advisory/` | the advisory test: agent sessions answer people's questions through the MCP tools, and `advisory.py score` counts the labelled provisions it cited; `scenarios --human` draws the human sets, `scenarios --levels` the levelled set `sets/advisory/advisory_levels.json` (100 questions, 20 per level, L1 one fact to L5 cross-border, 75 in English, labels naming their corpus; `HUMAN.md` §7) |
| `review/` | the legal reviewers' sheets and their instructions (`review/README.md`) |
| `beir/` | `sources.py` turns a BEIR corpus into Ravel's input, `bench.py` runs Vera, pgvector and Qdrant on it with `algorithms.json`, and `results/` holds what they scored (`BEIR.md`) |
