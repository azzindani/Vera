# SCALING.md — past one corpus, past one box

> **Status (2026-12-24).** Built and measured: two-level routing (§2), several corpora served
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

Several corpora, one box: `std` serves 27 domains and 11.0M chunks from one Postgres
(159 GB) through one 120 MB engine (`HARDWARE.md` §2).

What breaks first, in order:

1. **Memory for the vectors.** The 20 domains' `chunk_vectors` are 26.8 GB, and a search reads
   4,000-9,000 pages in each corpus it gates: when they do not fit the cache, a search takes 4 s,
   ✗ 1 s (`HARDWARE.md` §3). Every domain's gate reads for every query, so the cost grows with the number of
   domains. The two-step gate halved it on `std`, 1,311 → 635 MB a search, and
   a shortlist on one bit a dimension took 600 to about 145, the searched domains' own arm included (`GATE_CLUSTERS`, `GATE_SHORTLIST`, `DENSE_SHORTLIST`,
   `HARDWARE.md` §2): what still grows is one cluster a domain, and the domains that share the question's language, at a fifth of
   the pages.
2. **BM25's index** leaves the page cache on an 8 GB box somewhere past ~30M rows (6.3 GB
   at 20.6M). Then every lexical query pays disk (§3).
3. **Disk.** 13.3 KB a chunk all in on `std`: 100M chunks is ~1.3 TB. A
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
loses nothing. No `std` domain reaches it (the largest has 1,289 leaves).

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

**The gates on `std` are not calibrated today.** The floors fitted on 2026-12-05 (0.46-0.60 by corpus) lived in the
database that was rebuilt on 2026-12-12 and were not carried over: `corpus_meta.gate` is empty in all 20 schemas,
the engine logs `domain gate · configuration`, and every domain uses `DOMAIN_FLOOR`: 0.52 until 2026-12-25, 0.51 since
(`EVAL.md` §3).

**Selection by nearest chunk, ✗ nearest centroid.** A centroid is an average whose height
depends on how its corpus was clustered. The nearest chunk in the probed clusters is a
passage that could answer. On the training questions of six corpora (1,297), centroid
selection was right 1,259 times and nearest chunk 1,291. Lexical evidence breaks the
remaining confusions (`DOMAIN_SELECT_LEXICAL`, `ARCHITECTURE.md` §2).

**What one database costs.** Its shared buffers and page cache serve every domain. The
engine's per-request cost stays flat (principle 4). Its fixed cost is the sum of the
domains' centroids: 4,906 in `std`, 20 MB as f32.

---

## 5. One query, several domains

`DOMAINS_PER_QUERY` > 1 searches more than the winner: the domains the query names (their
`jurisdiction`), then those within `DOMAIN_MARGIN` of the winner's nearest chunk, merged by
`DOMAIN_MERGE` (`ARCHITECTURE.md` §2). Each is a full search of its corpus, at most
`DOMAIN_CONCURRENCY` at once. Two uses:

- **Comparison** ("data protection in Japan and Germany"): name the jurisdictions, merge
  `grouped`, and every country's list comes back whole.
- **Near ties**, what `std` serves: at most 3 domains within 0.05 of the first. What it is worth, and why 5 domains within
  0.10 lose: `EVAL.md` §3.
- **The blind search**: `DOMAIN_MARGIN=1`, every serving domain. On 13 domains (2026-12-05) it lost 5.9 points @25
  against one domain per query: 84 of the 101 answers lost had been found by their own domain and were pushed out by
  other corpora's chunks in the merge. The loss is the **merge**, ✗ the search. `grouped` sidesteps it for comparisons.

---

## 6. Order of work

| step | proves |
|---|---|
| 1 | calibrated gates back in `std` (§4) |
| 2 | the merge: the right corpus answers first more often (`EVAL.md` §3) |
| 3 | done 2026-12-24: `std` pinned to 2 vCPU / 8 GB, the same recall; the gates' share of its reads halved (`HARDWARE.md` §2) |
| 4 | routing recall and BM25 at the real 10M `std` now holds |
| 5 | §3 option 1, only if step 4 shows BM25 over budget |
