# ARCHITECTURE.md

How Vera is built, as it runs today (2026-12-05). The tool contract is in `MCP_ENGINE.md`,
the response schema in `OUTPUT_CONTRACT.md`, ranking in `SCORING.md`, the measured costs in
`HARDWARE.md`, and the road past one box in `SCALING.md`.

---

## 0. In one screen

```
                              query (text)
                                  │
                     embed once   (the space every domain declares)
                                  │
DOMAINS      every domain's gate (the first alone, then DOMAIN_CONCURRENCY at once):
             nearest chunk in its probed clusters + lexical
             evidence, against its own calibrated floor → serve or refuse
             select: the winner, + domains the query names, + domains within
             DOMAIN_MARGIN, at most DOMAINS_PER_QUERY (default 1)       [built]
                                  │  per selected domain, concurrently (DOMAIN_CONCURRENCY)
CLUSTERS     the domain's k-means centroids, held hot → CLUSTERS_PROBED nearest
             (two levels past TWO_LEVEL_FROM leaves)                    [built]
                                  │
ARMS         dense   chunk_vectors, cluster-ordered halfvec, probed clusters only
             sparse  BM25 (pg_search), global
             exact   a named identifier, global, routing bypassed
             region  BM25 inside the region a question names (Indonesia)
             text    tsvector/RUM, global, OFF (TEXT_WEIGHT=0: not run)
                                  │
FUSION       RRF over ranks → candidate pool (CANDIDATE_POOL)
SCORING      relevance floor, then the named algorithm's factors   (SCORING.md)
EXPAND       siblings, opt-in, admitted by the same floor
                                  │
MERGE        several domains → one reply: `dense` (by cosine) or `grouped`  [built]
                                  │
             top-k results, each with snippet, scores, domain and provenance
```

**What it serves today:** database `std`, 13 domains, **5,127,705 chunks**, 2,564 clusters,
64 GB (§6). One engine, one Postgres, one embedder.

---

## 1. The problem

Retrieval over a large corpus is usually accurate and heavy (a global ANN index that must
stay resident) or light and shallow. Vera replaces the global index with **routing**: the
work is in knowing where *not* to look. The engine holds 74 MB while serving 5.1M chunks in
13 corpora (`HARDWARE.md` §2).

Retrieval alone does not rank legal text. Similarity can say a passage addresses the
question. It cannot say whether the instrument binds, is in force, or is an operative
clause or an annex. **Routing decides what to look at; factors decide what matters.**

Vera is an MCP server, so an agent calls retrieval as a capability and composes the prose
itself.

---

## 2. Domains · one corpus each, judged per query

A **domain** is one corpus Ravel built: a Postgres schema (`ca_laws`, `fr_legi` …) holding
its `chunks`, `chunk_vectors`, `clusters`, `corpus_meta` (vector space, gate floor, scoring
vocabulary), canary and BM25 index. `DOMAINS_FILE` lists them (`config/domains.std.json`):
schema, BM25 vocabulary, algorithms file, the names of its `jurisdiction`, and the name of
the environment variable holding its DSN. Names only: a DSN carries a password (§7.14).

- **One pool per domain**, its connections pinned to the schema by `search_path`. The SQL
  is unqualified, so every domain reads its own rows through its own indexes. Several
  databases (one per corpus) or one database with a schema each are the same configuration.
- **Every domain has a startup canary.** A domain whose canary fails, or that declares
  another vector space, refuses the start (§7.3). All 13 declare Qwen3-Embedding-0.6B, so a
  query is embedded once.
- **Every domain's gate judges every query.** Two signals, both load-bearing: the
  **nearest chunk** in the domain's probed clusters (a passage that could answer; a
  centroid is an average whose height depends on how the corpus was clustered) and
  **lexical evidence** (the share of the question the domain's top documents hold). Each
  floor is calibrated on the domain's own training questions by `ravel db calibrate` and
  stored in its `corpus_meta`. A domain with no question set keeps `DOMAIN_FLOOR` (0.52).
- **Selection** (`domains::select`): the winner is the serving domain with the nearest
  chunk. A domain whose lexical evidence is below `DOMAIN_SELECT_LEXICAL` (0.2) wins only if
  none reaches it. If nothing serves, the reply is empty with `detected_domain: null`.
  Nothing is guessed.
- **One query, several domains** (`DOMAINS_PER_QUERY` > 1). After the winner come the
  domains the query **names** (`"jurisdiction": ["Japan", "Japanese", "日本"]`), searched
  even when their own gate refuses, then the domains within `DOMAIN_MARGIN` of the winner's
  nearest chunk. `DOMAIN_MARGIN=1` searches every serving domain: the **blind** search.
- **Merge** (`domains::merge`). `dense` keeps each domain's own order and takes the next
  result from the domain whose next result is nearest by dense cosine, the one score that
  compares across corpora. `grouped` returns each domain's list whole, winner first, for
  comparing jurisdictions. Every result carries its `domain`.

The agent never passes a domain (§7.13). It can name a jurisdiction in its question, and
the engine reads that.

---

## 3. Clusters · routing inside a domain

Each domain is clustered by k-means at about 2,000 rows a cluster (`k ∝ n`). Its centroids
are held hot in the engine, and a query takes the `CLUSTERS_PROBED` nearest (default 5;
the `std` eval runs 12, `SCALING.md` §4). It is IVF with the index in the engine, where
`explain_routing` can show it and the probe width is a request-time dial.

- **The dense arm scans only the probed clusters**, from `chunk_vectors (cluster_id, id,
  dense)`: written by Ravel's `db prepare`, sorted by cluster, `dense` stored PLAIN. A
  cluster's rows are then contiguous pages. Without that layout a cold 5-cluster probe read
  114K buffers in 7.6 s; with it, 2K buffers in 54 ms (`HARDWARE.md` §4).
- **Two levels** past `TWO_LEVEL_FROM` leaves (8,192, about 16M rows): the engine holds
  √k parents, reads the leaves of the `PARENTS_PROBED` nearest from Postgres, and ranks
  them exactly. The engine's memory then grows with √k (`SCALING.md` §2). No `std` domain
  is that large (the largest has 643 clusters), so all run one level.

**Why no global ANN index.** Routing already prunes. An HNSW graph is one structure over
all `n` rows and must be resident in Postgres to beat a scan. That memory competes with the
page cache every arm depends on. Vera trades an index it cannot bound for a scan it can.

---

## 4. Arms, fused over ranks

| arm | mechanism | scope | finds |
|---|---|---|---|
| dense | `halfvec` cosine, flat scan of `chunk_vectors` | probed clusters | paraphrase, concept |
| sparse | BM25 from a `pg_search` index (fallback: `sparsevec` scan) | global | term overlap weighted by IDF |
| exact | identifier match | global, routing bypassed | a named regulation or article (§7.4) |
| region | BM25 restricted to the region a question names | global | regional instruments (Indonesia, migration 0007) |
| text | `tsvector` ordered by RUM | global | exact wording · **off**: `TEXT_WEIGHT=0` and a weight-0 arm is not run |

- **Global arms are the guarantee.** Routing may miss, so sparse and exact scan the whole
  domain (principle 3). They are also what does not scale (`HARDWARE.md` §4).
- **Fusion is Reciprocal Rank Fusion over ranks**, never scores (`crates/engine/src/fusion.rs`).
  A cosine and a BM25 score share no unit. Fusion yields a **candidate pool**, ✗ a final
  order.
- **Ties are broken on id** (`settle`, reading `OVERFETCH × k`), so the same query returns
  the same ranking every time.
- **No model reranker.** It would put a model on the query path (principle 1).
- **Rewordings.** A caller may send up to `MAX_REWORDINGS` rewordings of its question. Each
  is searched and fused with the question (`TOOL_SURFACE.md`). Later rounds (`ROUNDS`) are
  built and off by default.

---

## 5. Scoring

The pool is ordered by the multi-factor model in `SCORING.md`: a **relevance floor**
first, then the factors of the **named algorithm** the caller picks (`config/algorithms.json`).
The tables a factor reads are the corpus's, declared in `corpus_meta.scoring_vocabulary`.
A corpus that declares no authority or structural table is ranked by
`config/algorithms.no_prior.json`. In `std` every domain is ranked that way today, because
the Ravel 1.0 bundles do not yet declare those tables.

---

## 6. What `std` holds · 2026-12-05

| domain | jurisdiction | chunks | clusters | size |
|---|---|---|---|---|
| id_reg_markdown | Indonesia | 1,286,238 | 643 | 12 GB |
| fr_legi | France | 787,485 | 394 | 7.8 GB |
| us_fr | US Federal Register | 532,017 | 266 | 16 GB |
| es_boe | Spain | 525,866 | 263 | 6.7 GB |
| jp_egov | Japan | 519,066 | 260 | 5.5 GB |
| eu_lex | European Union | 290,367 | 145 | 4.2 GB |
| us_cfr | US CFR | 275,628 | 138 | 4.0 GB |
| uk_legislation | United Kingdom | 250,244 | 125 | 2.4 GB |
| tw_law | Taiwan | 170,329 | 85 | 1.5 GB |
| ca_laws | Canada | 154,094 | 77 | 1.4 GB |
| de_gii | Germany | 126,041 | 63 | 1.4 GB |
| no_lovdata | Norway | 116,807 | 58 | 1.2 GB |
| hk_elegislation | Hong Kong | 93,523 | 47 | 0.9 GB |
| **13 domains** | | **5,127,705** | **2,564** | **64 GB** |

Counted from each schema's `chunks` and `clusters`; sizes are `pg_total_relation_size` of
each schema's tables, and the database total is `pg_database_size('std')`.

---

## 7. Three containers

```
┌────────────────────┐     ┌──────────────────────┐     ┌────────────────────┐
│  vera-mcp          │     │  vera-db             │     │  vera-embed        │
│  Rust, stateless   │────▶│  Postgres 16         │     │  one model, /embed │
│  MCP: stdio / http │ SQL │  pgvector · RUM ·    │     │  transformers, CPU │
│  centroids HOT     │     │  pg_search (BM25)    │     │  float32           │
│  gates, RRF, merge │     │  a schema per domain │◀────│  no completions    │
│  74 MB at 5.1M     │     │  read-only at query  │     │  2.9 GB            │
│  read-only rootfs  │     │                      │     │                    │
└────────────────────┘     └──────────────────────┘     └────────────────────┘
   replicate for QPS          cores + disk for size        shared by replicas
```

The engine holds only centroids, identical on every replica, so throughput scales by
running more of it. The database holds all state. One box and several are the same
architecture at two sizes (`SCALING.md`).

---

## 8. The query path is read-only

No writes while serving. The engine runs on a read-only root filesystem with every
capability dropped. Corpora are built offline by Ravel and swapped in as a new schema, never
mutated in place (§7.9).

---

## 9. End-to-end trace

```
 1. agent  → search_knowledge(query [, rewordings, algorithm, expand])   no domain argument
 2. engine → embed(query)                          the declared model and instruction
 3. engine → every domain's gate                   nearest chunk + lexical evidence
 4. engine → select domains                        winner [+ named, + margin], or refuse
 5. engine → per domain, at most DOMAIN_CONCURRENCY at once:
               routing → dense ⊕ sparse ⊕ exact ⊕ region → RRF → floor → factors
 6. engine → merge the domains' lists              dense | grouped
 7. engine → attach provenance captured at ingest  never synthesized (§7.8)
 8. agent  → writes prose, appends the citation block
```

Measured on `std` (13 domains, 5.1M chunks, unpinned): p50 2,381 ms and p95 3,518 ms for one
client; p50 4,773 ms and 0.83 q/s for four (`HARDWARE.md` §2). Asking all 13 gates is part of
every query, so latency grows with the number of domains (`SCALING.md` §4).
