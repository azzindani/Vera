# dev_tools/eval — index

Every file here, by what it is for. The files stay flat because the scripts import each
other by name (`from run import ...`) and every number in `docs/` names its command by
path; this page is the grouping instead. `dev_tools/check_docs.py` fails CI on a file
that is not listed.

## The measurement: one command

| | |
|---|---|
| `eval_corpus.py` | serve one corpus through the engine and score it (`EVAL.md` §1) |
| `corpora.json` | how each corpus is served for an eval: bundle, database, port |
| `eval.env` | the engine settings an eval runs with, ✗ the operator's `.env` |
| `e2e.py` | the gate: score a question set through the real MCP server, stdio or HTTP |
| `test_e2e.py` | tests that questions sent several at once (`EVAL_CLIENTS`) score what one at a time scores, in order, with refusals retried |
| `test_domain_verdicts.py` | tests that `domain_verdicts.py` resumes a cut-off run without asking again and that `simulate` counts a rule right |
| `e2e_sweep.py` | several factor configurations through one server process |
| `recall_at_k.py` | recall at the width a caller is handed, not just k=5 |
| `depth_recall.py` | recall at every cut-off, 5 through the whole pool |
| `algorithm_scenarios.py` | scenario tests for algorithm selection and the scoring vocabulary |
| `advisory/` | the advisory test: an agent session answers 36 lay questions through the MCP tools (`BRIEF.md`), and `advisory.py score` counts the labelled provisions it cited |

## Question sets

| | |
|---|---|
| `queries.json` | the Indonesian set, 604 cases with out-of-domain ones (its `_README`) |
| `queries_fresh.json` | the Indonesian fresh set, drafted after the levers were chosen; nothing is tuned on it (`EVAL.md` §2) |
| `queries_ca_laws.json` | Canada, citation-labelled |
| `queries_us_cfr.json` | the US CFR, citation-labelled; 115 + 16, gate calibrated on its training split (floor 0.48) |
| `queries_de_gii.json` | Germany (gesetze-im-internet), citation-labelled; 121 + 16, gate calibrated on its training split (floor 0.45) |
| `queries_jp_egov.json` | Japan (e-Gov), citation-labelled, drafted in Japanese; 135 + 16, gate calibrated on its training split (floor 0.60). The leakage check reads Japanese since 2026-11-28 (a CJK character counts as half a word): it found 21 drafts copying their clause, reworded under the same ids |
| `queries_fr_legi.json` | France (Légifrance LEGI), citation-labelled, drafted in French; 125 + 16, gate calibrated on its training split (floor 0.54) |
| `queries_no_lovdata.json` | Norway (Lovdata), citation-labelled, drafted in Norwegian; 123 + 16, of which 9 hard negatives and 6 underspecified. Gate calibrated in `std` (floor 0.48, `calibration/`) |
| `queries_es_boe.json` | Spain (BOE consolidated law), citation-labelled, drafted in Spanish; 87 + 16. A citation names no region (`Ley 7/2002, Artículo 12`), so regional laws sharing a number share a label (6-18 chunks). Gate calibrated in `std` (floor 0.51) |
| `queries_us_fr.json` | the US Federal Register, citation-labelled; 98 + 16. Gate calibrated in `std` (floor 0.47, `calibration/`); ✗ yet in `std_all` |
| `queries_eu_lex.json` | the EU (EUR-Lex), citation-labelled; 88 + 16, of which 4 hard negatives and 4 underspecified. Training split in `calibration/`; ✗ yet in `std_all` |
| `queries_hk_elegislation.json` | Hong Kong (e-Legislation), citation-labelled; 131 + 16, of which 10 hard negatives and 6 underspecified. A tax treaty is cited as one schedule section, so its labels span 16-46 chunks. Training split in `calibration/`; ✗ yet in `std_all` |
| `queries_tw_law.json` | Taiwan (National Laws Database), citation-labelled, drafted in Traditional Chinese; 143 + 16, of which 10 hard negatives and 6 underspecified. Training split in `calibration/`; ✗ yet in `std_all` |
| `queries_uk_legislation.json` | the UK (legislation.gov.uk Acts), citation-labelled; 117 + 16, no hard negatives or underspecified (none sampled). Training split in `calibration/`; ✗ yet in `std_all` |
| `queries_at_ris.json` | Austria (RIS federal law and treaties), citation-labelled, drafted in German; 130 + 16, of which 10 hard negatives and 2 underspecified (Patientencharta articles, 8-9 chunks). Training split in `calibration/`; ✗ yet in `std_all` |
| `issues_fr_legi.json` | France, issue questions (`draft/issues.py sample-fr`): 265 lay questions from Cour de cassation / Conseil d'État abstracts since 2017, labelled with the articles each decision applied; scored with coverage (`EVAL.md` §2) |
| `issues_at_ris.json` | Austria, issue questions (`draft/issues.py sample-at`): 138 German lay questions from VfGH headnotes, labelled with the norms each decision applied |
| `issues_uk_legislation.json` | the UK, issue questions (`draft/issues.py sample-uk`): 82 lay questions from GOV.UK detailed guides, labelled with the sections of Acts each guide cites |
| `human_at_ris.json` | Austria, human questions (`HUMAN.md`): 12 situations written first, labelled with every provision an expert answer rests on |
| `human_ca_laws.json` | Canada, human questions (`HUMAN.md`): 9 situations written first, labelled with every provision an expert answer rests on |
| `human_de_gii.json` | Germany, human questions (`HUMAN.md`): 18 situations written first, labelled with every provision an expert answer rests on |
| `human_es_boe.json` | Spain, human questions (`HUMAN.md`): 10 situations written first, labelled with every provision an expert answer rests on |
| `human_eu_lex.json` | the EU, human questions (`HUMAN.md`): 11 situations written first, labelled with every provision an expert answer rests on |
| `human_fr_legi.json` | France, human questions (`HUMAN.md`): 17 situations written first, labelled with every provision an expert answer rests on |
| `human_hk_elegislation.json` | Hong Kong, human questions (`HUMAN.md`): 10 situations written first, labelled with every provision an expert answer rests on |
| `human_id_reg_markdown.json` | Indonesia, human questions (`HUMAN.md`): 17 situations written first, labelled with every provision an expert answer rests on |
| `human_jp_egov.json` | Japan, human questions (`HUMAN.md`): 19 situations written first, labelled with every provision an expert answer rests on |
| `human_no_lovdata.json` | Norway, human questions (`HUMAN.md`): 12 situations written first, labelled with every provision an expert answer rests on |
| `human_tw_law.json` | Taiwan, human questions (`HUMAN.md`): 17 situations written first, labelled with every provision an expert answer rests on |
| `human_uk_legislation.json` | the UK, human questions (`HUMAN.md`): 13 situations written first, labelled with every provision an expert answer rests on |
| `human_us_cfr.json` | the US, human questions (`HUMAN.md`): 10 situations written first, labelled with every provision an expert answer rests on |
| `calibration/` | each set's training split (`holdout: false`), as `ravel db calibrate <corpus> --queries calibration/<corpus>.train.json` read it for database `std` on 2026-12-05 (`SCALING.md` §4). Norway's holds 9 off-topic questions and the calibration needs 10: 6 general off-topic training questions of the Canadian, German and Spanish sets are added to it, off-topic for every domain |
| `review/` | the legal reviewers' sheets and their instructions (`review/README.md`) |
| `draft/` | drafting a set: `sample.py` / `sample_corpus.py` (+ `corpus_*.json`, one per corpus) sample clauses and write `_view.txt` to draft from (`--view` rebuilds it alone), `check.py` / `check_citation.py` label and merge, `review.py` and `alternatives.py` export and import domain review; `issues.py` samples and checks issue sets (`issues_<corpus>.json` candidates, `.drafts*.json` drafts; `precheck` flags leaking drafts without a database, `test_issues.py` tests the rules) |

## Agent-side inputs to the simulations

Texts an agent wrote per question, kept so a simulation can be rerun unchanged:
`hyde_train100.json`, `hyde_holdout.json`, `hyde2_holdout.json`, `hyde_fresh.json`,
`hyde_fresh_blind.json` (HyDE drafts), `loop_train100.json`, `loop_holdout.json` (round-2
drafts), `rewrites_holdout.json` (rewordings). Each states its own provenance in
`_README` where it has one; `ROADMAP.md` gives the results.

## Fitting the factors

| | |
|---|---|
| `fit_factors.py` | the `SCORING.md` weights, offline, against the shipped pool |
| `fit_pool.py` | the weights against the pool the engine builds |
| `fit_engine.py` | the `balanced` weights through the live engine |
| `run.py` | the arms scored with fusion reimplemented in Python: arm experiments, ✗ the gate |
| `pipeline_mirror.py` | a read-only Python mirror of the query path, sparse arm switchable |

## Diagnostics: where an answer is lost

| | |
|---|---|
| `miss_diag.py` | where a missed answer ranks against the whole corpus, per signal |
| `miss_map.py` | where the top-5 misses are, through the deployed engine |
| `article_diag.py` | right law, wrong article: what outranks the right one |
| `twins_diag.py` | what regional twins cost |
| `pool_depth.py` | was the answer retrieved at all (text arm, database only) |
| `pool_loss.py` | where a labelled answer is lost before ranking |
| `scoped_oracle.py` | oracle: would searching only the named region find it |
| `gate_signals.py` | every signal the domain gate could use, per query |
| `domain_verdicts.py` | every domain's `explain_routing` verdict per question, through a running multi-domain engine; `simulate` replays a domain-selection rule over them; resumes a cut-off run |
| `arm_overlap.py` | the sparse arm's overlap and marginal recall |
| `routing_levels.py` | two-level routing against one level, in routing recall |

## Offline simulations (`*_sim.py`): would a rule help, before it is built

`article_sim.py` (ordering inside a regulation), `definition_sim.py` (definitions
articles), `doc_rescore_sim.py` and `doc_support_sim.py` (regulation-level evidence),
`phrase_sim.py` (adjacency), `bridge_sim.py` (a declared vocabulary bridge),
`header_sim.py` (a richer embedded header), `dense_variants_sim.py` (the query side),
`hyde_sim.py`, `loop_sim.py`, `rounds_sim.py` (agent rounds), `swarm_sim.py`,
`query_swarm_sim.py` (many small searches), `tail_sim.py` (deeper arms).

## Arms, knobs and other indexes

| | |
|---|---|
| `arm_latency.py` | each arm timed separately |
| `probe_sweep.py` | what `CLUSTERS_PROBED` buys, at every width |
| `cluster_batch_sweep.py` | what `CLUSTER_BATCH` costs in memory and buys in latency |
| `cluster_layout.py` | does row order decide the cold cost of the dense arm |
| `lexical_prune.py` | the global lexical arms with fewer query terms |
| `mrl_recall.py` | Matryoshka truncation: 1024 vs 512 vs 256 |
| `bm25_compare.py`, `fused_bm25.py` | ParadeDB `pg_search` BM25 against the lexical arms |
| `pdb_vector_compare.py` | ParadeDB's IVF index against Vera's routing |

## Scale and load

| | |
|---|---|
| `scale_clone.py` | an N-times copy of a Ravel-prepared corpus, in the engine's layout |
| `scale_probe.py` | a synthetic corpus N times the real one |
| `scale_validate.py` | the scoring layer at 355K and 5.1M |
| `load_test.py` | concurrency and latency through the deployed HTTP server |
| `hardware_profile.py` | cold start to steady state, the whole stack |

## Public benchmarks

`beir/`: `sources.py` turns a BEIR corpus into Ravel's input, `bench.py` runs Vera,
pgvector and Qdrant on it with `algorithms.json`, and `results/` holds what they scored
(`BEIR.md`).

`rewrites/unified_all_blind_hyde.json`: one HyDE-style rewording per real question of
six sets (Indonesia fresh, Canada, US CFR, Japan, Germany, France; 1078/1078), written from
the question text alone, never the clause, for `EVAL_REWRITES`. With six corpora loaded
it lifted @25 from 87.7 to 91.0 (2026-11-28); ✗ yet re-measured on `std`.
