# SCALING.md — past one corpus, past one box

> **Status (2026-12-05).** Built and measured: two-level routing (§2), several corpora served
> as domains by one engine (§4), one query searched in several domains (§5). Designed, ✗
> built: the lexical arm past the cache (§3). Every number names its command or is labelled
> an estimate.

---

## 1. What scales, and what will not

One corpus, 1.7M → 20.6M rows, same box, same engine (`HARDWARE.md` §4):

| term | 1.7M | 20.6M | growth | at 100M (estimate) |
|---|---|---|---|---|
| dense arm, cold, 5 clusters | 54 ms | flat | **none**: rows per cluster are constant | flat |
| BM25 arm, warm p50 | 35-52 ms | 123 ms | ~linear in posting length | ~0.6 s, index ~31 GB |
| engine RSS, one level | 30 MB | 184 MB | linear in `k` | ~0.9 GB at 50K clusters |
| engine RSS, two levels | | 15 MB | √k | flat in practice |
| `chunk_vectors` on disk | 4.6 GB | 54 GB | linear | ~270 GB |
| page working set per query | ~1.8 GB | ~3.5 GB | sub-linear | unknown |

Several corpora, one box: `std` serves 13 domains and 5,127,705 chunks from one Postgres
(64 GB) through one 74 MB engine (`HARDWARE.md` §2).

What breaks first, in order:

1. **Per-query gate cost in the number of domains.** Every domain's gate reads its nearest
   chunk for every query (§4). 13 domains are part of why `std` answers in 2.4 s p50 against
   0.43 s for one corpus. How much of it the gates are is not yet measured, and past a few
   dozen domains the gate wants the two-level treatment of §2.
2. **BM25's index** leaves the page cache on an 8 GB box somewhere past ~30M rows (6.3 GB
   at 20.6M). Then every lexical query pays disk (§3).
3. **Disk.** 12.5 KB a chunk all in on `std`: 10M chunks is ~125 GB, 100M ~1.25 TB. A
   provisioning question, but it decides whether one box can hold it.

---

## 2. Two-level routing · the engine holds the top level only

```
query ─► top level:  ~√k parents, held hot in the engine          (k=50K → ~224)
            │        pick PARENTS_PROBED nearest (default 8)
            ▼
         leaf level:  those parents' leaves, read from Postgres, `clusters` sorted by parent
            │        rank them exactly, take CLUSTERS_PROBED
            ▼
         chunk_vectors scan of the probed leaves                       (unchanged)
```

Ravel's `db prepare` fits the parents (`src/db/routing.py`, √k, seeded). The engine uses
them when the domain has them, `PARENTS_PROBED > 0`, and it has at least `TWO_LEVEL_FROM`
leaves (8,192, ~16M rows). Below that, one level holds every leaf in a few tens of MB and
loses nothing. No `std` domain reaches it (the largest has 643 leaves).

**Routing recall**, 191 questions on Indonesia's 1.7M corpus, 5 leaves probed
(`dev_tools/eval/studies/routing_levels.py`): one level 86.4%; 29 parents with 8 probed 83.8%; 58
parents with 16 probed 85.3%. The loss follows the **share of leaves the probed parents
cover** (~28% costs 1-2.6 points, ~14% costs 4-6), so the default must grow with the corpus.
End to end, two levels forced: Recall@5 56.6% against 57.1%, the global BM25 arm recovering
most of what routing gives up.

**Memory and latency** on the 20.6M replica (10,152 leaves, 101 parents, 8 probed): engine
RSS 184 → **15 MB**; cold p50 676 → 708 ms; 4 clients 2.41 → 2.29 q/s. The leaf ranking
costs ~20-30 ms in Postgres.

Rejected: an HNSW index over the centroids. It puts an approximate structure and its own
recall loss in front of the exact leaf ranking. Two exact levels are deterministic and
`explain_routing` shows both.

---

## 3. The lexical arm past the cache · designed, ✗ built

BM25 is the one global arm left. Two options, in order:

1. **Partition the BM25 index by parent cluster** and search the probed partitions plus a
   small global head of short, high-authority documents. The guarantee becomes "global
   over the head, routed over the tail", its loss measurable with `routing_recall.py`.
2. **Keep it global and give it the memory**: ~31 GB of index at 100M, a bigger-box
   decision.

Decision rule: build option 1 only when a real corpus past ~30M rows shows BM25's cold p95
above 1 s.

---

## 4. Domains · several corpora, one engine

A domain is a corpus Ravel built, in a Postgres schema (or a database) of its own, with
everything it needs: `chunks`, `chunk_vectors`, `clusters`, `corpus_meta`, canary, BM25
index, scoring vocabulary, calibrated gate (`ARCHITECTURE.md` §2). `DOMAINS_FILE` lists them.
One list configures every deployment: a schema each in one database (`std` today), a
database each on separate machines, or a mix. Each entry names the environment variable
holding its DSN, never the DSN.

**A new corpus is a new schema.** Ravel writes it beside the live ones (`ravel db prepare
<bundle> --dsn "…dbname=std options=-csearch_path=<corpus>,public"`), then calibrates its
gate on its own training questions:

```
ravel db calibrate <corpus> --queries dev_tools/eval/sets/calibration/<corpus>.train.json \
  --dsn "host=127.0.0.1 port=25432 dbname=std user=vera options=-csearch_path=<corpus>,public"
```

A new edition is a schema built beside the live one and swapped by rename (§7.9).

**Gates calibrated in `std`** (2026-12-05, training splits in `dev_tools/eval/sets/calibration/`):

| domain | floor | real refused | off-topic refused | AUC |
|---|---|---|---|---|
| id_reg_markdown | 0.48 | 0/393 | 47/86 | 0.975 |
| ca_laws | 0.48 | 0/56 | 12/12 | 1.000 |
| us_cfr | 0.48 | 0/63 | 8/11 | 0.968 |
| jp_egov | 0.60 | 0/84 | 10/12 | 0.994 |
| de_gii | 0.46 | 0/70 | 6/11 | 0.909 |
| fr_legi | 0.52 | 0/76 | 8/15 | 0.957 |
| es_boe | 0.51 | 0/42 | 7/12 | 0.974 |
| us_fr | 0.47 | 0/61 | 9/11 | 1.000 |
| no_lovdata | 0.48 | 0/67 | 11/15 | 0.901 |

eu_lex, uk_legislation, tw_law and hk_elegislation have no question set yet and keep the
default floor 0.52. ! An uncalibrated domain is not harmless: before calibration every
`std` domain used 0.52, Indonesia refused 259 of its 468 questions, and all sets read 58.6%
at @25.

**Selection by nearest chunk, ✗ nearest centroid.** A centroid is an average whose height
depends on how its corpus was clustered. The nearest chunk in the probed clusters is a
passage that could answer. On the training questions of six corpora (1,297), centroid
selection was right 1,259 times and nearest chunk 1,291. Lexical evidence breaks the
remaining confusions (`DOMAIN_SELECT_LEXICAL`, `ARCHITECTURE.md` §2).

**Measured on `std`, one domain per query** (2026-12-05, 12 domains loaded, engine
`TOP_K` 60, `CANDIDATE_POOL` 200, `CLUSTERS_PROBED` 12):

```
EVAL_DB_PASSWORD=… python -X utf8 dev_tools/eval/eval_corpus.py std_all --label calibrated
```

| set | n | @5 | @10 | @15 | @20 | @25 | MRR | right domain |
|---|---|---|---|---|---|---|---|---|
| Indonesia (fresh) | 468 | 69.4 | 77.1 | 82.1 | 84.2 | 88.5 | 0.569 | 468/468 |
| Canada | 114 | 73.7 | 83.3 | 86.0 | 86.8 | 88.6 | 0.578 | 104/114 |
| US CFR | 115 | 66.1 | 73.9 | 74.8 | 75.7 | 79.1 | 0.562 | 94/115 |
| Japan | 135 | 65.9 | 79.3 | 83.0 | 85.2 | 90.4 | 0.540 | 135/135 |
| Germany | 121 | 81.0 | 90.1 | 91.7 | 93.4 | 94.2 | 0.646 | 118/121 |
| France | 125 | 53.6 | 61.6 | 62.4 | 64.0 | 72.0 | 0.427 | 123/125 |
| Norway | 123 | 78.9 | 90.2 | 91.9 | 91.9 | 95.1 | 0.567 | 122/123 |
| Spain | 87 | 59.8 | 73.6 | 80.5 | 80.5 | 86.2 | 0.418 | 85/87 |
| **all** | **1288** | **68.9** | **78.3** | **81.7** | **83.2** | **87.3** | 0.549 | 1249/1288 |

Off-topic refused 74/156.

- **US CFR's loss is selection.** All 21 of its questions answered elsewhere go to US FR: a
  Federal Register rule prints the CFR text it amends, so its nearest chunk can be as near
  as the CFR's own. Of the 94 US CFR selects itself, 91 hit at @25 (96.8%). The question set
  labels the CFR section only.
- **France is retrieval, ✗ selection**: the right domain 123/125, 72.0 at @25.
- Per case: `.test/eval/std_all_calibrated.std_<set>.cases.json`.

**What one database costs.** Its shared buffers and page cache serve every domain. The
engine's per-request cost stays flat (principle 4). Its fixed cost is the sum of the
domains' centroids: 2,564 in `std`, 10.5 MB as f32.

---

## 5. One query, several domains

`DOMAINS_PER_QUERY` > 1 searches more than the winner: the domains the query names (their
`jurisdiction`), then those within `DOMAIN_MARGIN` of the winner's nearest chunk, merged by
`DOMAIN_MERGE` (`ARCHITECTURE.md` §2). Each is a full search of its corpus, at most
`DOMAIN_CONCURRENCY` at once. Two uses:

- **Comparison** ("data protection in Japan and Germany"): name the jurisdictions, merge
  `grouped`, and every country's list comes back whole.
- **The blind search**: `DOMAIN_MARGIN=1`, every serving domain, the whole 5.1M behind one
  question. It measures what unified search costs against routing.

**Blind search over all 13 domains** (2026-12-05, same 1,288 questions and gates as §4):

```
python -X utf8 dev_tools/eval/eval_corpus.py std_all --label blind13 \
  --set DOMAINS_PER_QUERY=13 --set DOMAIN_MARGIN=1 --set DOMAIN_MERGE=dense --set DOMAIN_CONCURRENCY=4
```

| set | n | @5 | @10 | @15 | @20 | @25 | routed @25 | lost | gained |
|---|---|---|---|---|---|---|---|---|---|
| Indonesia | 468 | 64.7 | 70.5 | 74.4 | 75.9 | 76.5 | 88.5 | 56 | 0 |
| Canada | 114 | 72.8 | 78.9 | 83.3 | 86.8 | 87.7 | 88.6 | 6 | 5 |
| US CFR | 115 | 72.2 | 80.0 | 83.5 | 84.3 | 87.0 | 79.1 | 6 | 15 |
| Japan | 135 | 65.9 | 79.3 | 83.0 | 85.2 | 85.2 | 90.4 | 7 | 0 |
| Germany | 121 | 77.7 | 86.0 | 87.6 | 90.1 | 90.9 | 94.2 | 6 | 2 |
| France | 125 | 53.6 | 61.6 | 63.2 | 64.8 | 64.8 | 72.0 | 10 | 1 |
| Norway | 123 | 73.2 | 87.8 | 91.1 | 91.1 | 91.9 | 95.1 | 4 | 0 |
| Spain | 87 | 58.6 | 74.7 | 81.6 | 81.6 | 81.6 | 86.2 | 6 | 2 |
| **all** | 1288 | **66.8** | **75.5** | **79.1** | **80.7** | **81.4** | **87.3** | 101 | 25 |

**The blind search costs 5.9 points at @25** and 2.1 at @5. Off-topic refused is unchanged,
74/156, because the winner's gate still decides. Per question (`std_all_blind13.*` against
`std_all_calibrated.*`):

- 101 hits lost, 25 gained. 84 of the lost left the returned list entirely, and 62 had sat
  at routed rank 11-25. The answer was found by its own domain and **displaced by other
  domains' chunks in the merge**, ✗ missed by the search.
- Indonesia takes 56 of the 101: short Indonesian questions whose cosine to their answer is
  beaten by near chunks of other corpora.
- US CFR gains 15, the questions US FR answers (§4), the one set the blind search improves.

So the degradation of one 5.1M search against routing is the **merge**. The lever is a
better cross-domain order: a calibrated per-domain cosine offset, or the fused order
instead of raw cosine. `grouped` sidesteps it for comparisons.

! The run used an engine image older than `190df9e`, so a named domain whose gate refused
returned nothing. With `DOMAIN_MARGIN=1` every serving domain is searched anyway, so only
refused domains were affected. It took 95 min for 1,444 questions; per-query latency is ✗
measured by the harness. Cross-language questions (English about Japanese law) rest on the
dense arm alone, since the lexical arms do not cross languages.

---

## 6. Order of work

| step | proves |
|---|---|
| 1 | the merge: a cross-domain order that brings blind within 2 points of routed at @25 (§5) |
| 2 | `std` latency pinned to 2 vCPU, and the gates' share of it (§1) |
| 3 | question sets and calibrated gates for eu_lex, uk_legislation, tw_law, hk_elegislation; the US FR set in `std_all` |
| 4 | 10M chunks in `std` (Ravel's queue: Austria, French case law, Finland, JORF, KALI, CNIL), then routing recall and BM25 at a real 10M |
| 5 | §3 option 1, only if step 4 shows BM25 over budget |
