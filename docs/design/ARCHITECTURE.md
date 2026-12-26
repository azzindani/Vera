# ARCHITECTURE.md

How Vera is built, as it runs today (2026-12-24). The tool contract is in `MCP_ENGINE.md`,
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
             evidence, against its floor → serve or refuse
             select: the winner, + domains the query names, + domains within
             DOMAIN_MARGIN, at most DOMAINS_PER_QUERY (default 1, `std` 3)
                                  │  per selected domain, concurrently (DOMAIN_CONCURRENCY)
CLUSTERS     the domain's k-means centroids, held hot → CLUSTERS_PROBED nearest
             (two levels past TWO_LEVEL_FROM leaves)
                                  │
ARMS         dense   chunk_vectors, cluster-ordered halfvec, probed clusters only
             sparse  BM25 (pg_search), global
             exact   a named regulation, a named article (CITATIONS_FILE), a citation as
                     Vera prints it (CITED_CHUNKS): global, routing bypassed
             region  BM25 inside the region a question names (Indonesia)
             text    tsvector, global, OFF (TEXT_WEIGHT=0: not run)
                                  │
FUSION       RRF over ranks → candidate pool (CANDIDATE_POOL)
SCORING      relevance floor, then the named algorithm's factors   (SCORING.md)
ROUNDS       a second search inside the first law found (ROUNDS, on in `std`)
EXPAND       siblings, opt-in, admitted by the same floor
                                  │
MERGE        several domains → one reply: `dense` (by cosine), `ranks` or `grouped`
                                  │
             top-k results, each with snippet, scores, domain and provenance
```

**What it serves today:** database `std`, 33 domains, **11,056,615 chunks**, 5,530 clusters,
159 GB (§6). One engine, one Postgres, one embedder.

---

## 1. The problem

Retrieval over a large corpus is usually accurate and heavy (a global ANN index that must
stay resident) or light and shallow. Vera replaces the global index with **routing**: the
work is in knowing where *not* to look. The engine holds 120 MB while serving 9.8M chunks in
20 corpora (`HARDWARE.md` §2).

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
  another vector space, refuses the start (§7.3). All 20 declare Qwen3-Embedding-0.6B, so a
  query is embedded once.
- **Every domain's gate judges every query.** Two signals, both load-bearing: the
  **nearest chunk** in the domain's probed clusters (a passage that could answer; a
  centroid is an average whose height depends on how the corpus was clustered) and
  **lexical evidence** (the share of the question the domain's top documents hold). The floor
  is the domain's own when its `corpus_meta.gate` holds one (`ravel db calibrate`), else
  `DOMAIN_FLOOR`. ! No `std` domain holds one since the rebuild of 2026-12-12, so all use one, 0.51
  (`SCALING.md` §4).
- **Selection** (`domains::select`). If no domain serves, the reply is empty with
  `detected_domain: null`; nothing is guessed. On `std` (`DOMAIN_RANK=evidence`) the gates decide only
  that, and the domains are ranked by their evidence: nearest chunk, plus lexical evidence × 0.05,
  plus 0.05 for the question's language, minus 0.75 × the domain's `baseline`, how near it lies to
  questions that are not its own (`EVAL.md` §3).
- **A tiny collection is asked for its nearest chunk too** (`chunk_floor` in `DOMAINS_FILE`). A corpus of a few hundred chunks has one
  cluster, whose centroid is the average of all it holds and lies near no question: the poll tax lay 0.377 from the US Constitution's and
  0.621 from the amendment that forbids it. Where a domain states a `chunk_floor`, a chunk that near serves the question as well
  (`us_constitution` 0.50, `eu_treaties` 0.54). ✗ For a big corpus: there the nearest chunk separates worse than the centroid.
- **An agent's rewording helps to choose** (`DOMAIN_CHOICE`; `std` serves `both`). A person tells of a day at work; the agent's first
  rewording is worded as the law is, and lies nearer it. The domains are compared on the question and that rewording as one text, ✗ the
  rewording alone: it leaves out what the question names (`Canada`, `HHS`). Two things stay the question's own: whether to answer at all,
  read from the centroids in memory, since a rewording of an off-topic question reads like law, and which places it names. Without a
  rewording the question chooses (`EVAL.md` §3).
- **Partners are searched together** (`beside` in `DOMAINS_FILE`). A country's statutes and regulations can be two domains, and whichever
  lay nearer left the other unsearched: `us_code` and `us_cfr` bring each other, `us_fr` and `eu_treaties` bring the law they belong to,
  `fr_bofip` the French codes, `uk_hmrc` the UK Acts. A partner comes past `DOMAINS_PER_QUERY`.
- **A small collection is searched aside** (`aside` in `DOMAINS_FILE`). One of a few thousand chunks on one subject has a low `baseline`, so it ranked first and left the law outside `DOMAIN_MARGIN`. Marked `aside` it takes no place of `DOMAINS_PER_QUERY` and sets no bar: the nearest one whose own gate serves is searched too. `"country"` marks one country's collection, left out where the question names another country served and not its own (the UK's visa rules beside Norway's law on a welder hired in Stavanger); `"world"` one that any country's question may need. Five are served so (`EVAL.md` §3, 2026-12-27).
- **A collection called by its name leads** (`own_names`, `lead` in `DOMAINS_FILE`). A treaty's words lie farther from a person's than a statute's: a question on "the WTO" was answered from the EU's law and the US's. One that says a collection's own name is searched there beside the law, though its gate refuses, and a merge takes its results 0.1 nearer. Its country's name does neither.
- **Guidance gives way to the law it explains** (`set_back` in `DOMAINS_FILE`). A tax authority's manual answers in plainer words than the
  Act, lies nearer, and filled the first places. Where the law's best result lies within `DOMAIN_MARGIN` of the manual's, the merge takes
  the manual's results 0.06 farther than they lie; where the manual is clearly nearer it alone holds the answer, and keeps its place.
  Its treaty pages name every country, so naming the country a question asks about does not make it an answer (`names_countries`).
- **Case law answers when asked for.** A domain with `when_named` (`fr_juri`, `eu_curia`) is left out
  unless the query names it ("jurisprudence", "Court of Justice"): judgments quote the statutes and
  would outrank them. Its gate is
  not even asked then: a gate reads vectors (`HARDWARE.md` §2).
- **A gate may look twice** (`GATE_CLUSTERS`; `std` serves 1). The nearest cluster of every domain first, then all twelve in the
  best `GATE_FULL_DOMAINS` and in those the query names or whose language it is in: half the disk reads for the same recall on
  2,078 questions (`EVAL.md` §3). ! The language is no nicety: after one cluster the asker's own country ranked 8th and 13th, and was lost.
- **A gate reads few full vectors** (`GATE_SHORTLIST`; `std` serves 20 a cluster). It ranks its clusters' chunks on one bit a dimension
  (`chunk_bits`) and takes the full vectors of the nearest alone, so its score stays the exact cosine (`EMBEDDING.md` §6). The dense
  arm of a domain that is searched does the same with a longer list (`DENSE_SHORTLIST`, 60 a cluster).
- **One query, several domains** (`DOMAINS_PER_QUERY` > 1). After the winner come the
  domains the query **names** (`"jurisdiction": ["Japan", "Japanese", "日本"]`), searched
  even when their own gate refuses, then the domains within `DOMAIN_MARGIN` of the winner's
  nearest chunk. `DOMAIN_MARGIN=1` searches every serving domain: the **blind** search.
- **Merge** (`domains::merge`). `dense` keeps each domain's own order and takes the next
  result from the domain whose next result is nearest by dense cosine, the one score that
  compares across corpora. A result only the words found carries its real cosine too, from the
  distances the later rounds read: as 0 it held back everything behind it in its list. `grouped` returns each domain's list whole, winner first, for
  comparing jurisdictions. Every result carries its `domain`.

The agent never passes a domain (§7.13). It can name a jurisdiction in its question, and
the engine reads that.

---

## 3. Clusters · routing inside a domain

Each domain is clustered by k-means at about 2,000 rows a cluster (`k ∝ n`). Its centroids
are held hot in the engine, and a query takes the `CLUSTERS_PROBED` nearest (default 5;
`std` runs 12, `HARDWARE.md` §5). It is IVF with the index in the engine, where
`explain_routing` can show it and the probe width is a request-time dial.

- **The dense arm scans only the probed clusters**, from `chunk_vectors (cluster_id, id,
  dense)`: written by Ravel's `db prepare`, sorted by cluster, `dense` stored PLAIN. A
  cluster's rows are then contiguous pages. Without that layout a cold 5-cluster probe read
  114K buffers in 7.6 s; with it, 2K buffers in 54 ms (`HARDWARE.md` §4).
- **Two levels** past `TWO_LEVEL_FROM` leaves (8,192, about 16M rows): the engine holds
  √k parents, reads the leaves of the `PARENTS_PROBED` nearest from Postgres, and ranks
  them exactly. The engine's memory then grows with √k (`SCALING.md` §2). No `std` domain
  is that large (the largest has 1,289 clusters), so all run one level.

**Why no global ANN index.** Routing already prunes. An HNSW graph is one structure over
all `n` rows and must be resident in Postgres to beat a scan. That memory competes with the
page cache every arm depends on. Vera trades an index it cannot bound for a scan it can.

---

## 4. Arms, fused over ranks

| arm | mechanism | scope | finds |
|---|---|---|---|
| dense | `halfvec` cosine, flat scan of `chunk_vectors` | probed clusters | paraphrase, concept |
| sparse | BM25 from a `pg_search` index (fallback: `sparsevec` scan) | global | term overlap weighted by IDF |
| exact | identifier match; an index on the article's normalised name and on the citation (migrations 0008, 0009; 0011 answers it from the index alone) | global, routing bypassed | a named regulation or article, in any language a domain declares; a citation word for word (§7.4) |
| region | BM25 restricted to the region a question names | global | regional instruments (Indonesia, migration 0007) |
| text | `tsvector` ordered by RUM where that index exists (migration 0003), else by `ts_rank` | global | exact wording · **off**: `TEXT_WEIGHT=0` and a weight-0 arm is not run; `std` holds no RUM index since 2026-12-25 |

- **Global arms are the guarantee.** Routing may miss, so sparse and exact scan the whole
  domain (principle 3). They are also what does not scale (`HARDWARE.md` §4).
- **Fusion is Reciprocal Rank Fusion over ranks**, never scores (`crates/engine/src/fusion.rs`).
  A cosine and a BM25 score share no unit. Fusion yields a **candidate pool**, ✗ a final
  order.
- **Ties are broken on id** (in the SQL of the BM25 and dense arms, and by `settle` over `OVERFETCH × k`), so the same query returns
  the same ranking every time.
- **No model reranker.** It would put a model on the query path (principle 1).
- **Rewordings.** A caller may send up to `MAX_REWORDINGS` rewordings of its question. Each
  is searched and fused with the question (`TOOL_SURFACE.md`). A later round (`ROUNDS`) searches
  inside the first laws found: on in `std`, off by default.

---

## 5. Scoring

The pool is ordered by the multi-factor model in `SCORING.md`: a **relevance floor**
first, then the factors of the **named algorithm** the caller picks (`config/algorithms.json`).
The tables a factor reads are the corpus's, declared in `corpus_meta.scoring_vocabulary`.
A corpus that declares no authority or structural table is ranked without them. In `std` every
domain runs `config/algorithms.rules.json`: every metadata weight 0, the structure rules on
(a revoked law below its revoker, an article above its own explanation).

---

## 6. What `std` holds · 2026-12-26

| domain | holds | chunks | clusters | size |
|---|---|---|---|---|
| fr_jorf | France · official journal | 2,578,614 | 1,289 | 26 GB |
| fr_juri | France · case law, when named | 1,444,545 | 722 | 32 GB |
| id_reg_markdown | Indonesia | 1,286,238 | 643 | 11 GB |
| fr_legi | France · codes and laws | 787,485 | 394 | 7.2 GB |
| jp_kokkai | Japan · the Diet's minutes, when named | 787,121 | 394 | 33 GB |
| us_fr | US Federal Register | 532,017 | 266 | 12 GB |
| es_boe | Spain | 525,866 | 263 | 5.8 GB |
| jp_egov | Japan | 519,066 | 260 | 4.7 GB |
| eu_lex | European Union | 290,367 | 145 | 3.5 GB |
| us_cfr | US CFR | 275,628 | 138 | 3.3 GB |
| uk_legislation | United Kingdom | 250,244 | 125 | 2.4 GB |
| fr_kali | France · collective agreements | 216,697 | 108 | 2.2 GB |
| eu_curia | EU · case law, when named | 210,871 | 105 | 3.0 GB |
| at_ris | Austria | 173,875 | 87 | 1.8 GB |
| tw_law | Taiwan | 170,329 | 85 | 1.3 GB |
| ca_laws | Canada | 154,094 | 77 | 1.4 GB |
| de_gii | Germany | 126,041 | 63 | 1.3 GB |
| se_sfs | Sweden | 125,171 | 63 | 1.0 GB |
| no_lovdata | Norway | 116,807 | 58 | 1.1 GB |
| fi_statutes | Finland | 102,148 | 51 | 0.9 GB |
| fr_bofip | France · official tax commentary | 95,092 | 48 | 0.9 GB |
| hk_elegislation | Hong Kong | 93,523 | 47 | 0.9 GB |
| uk_hmrc | United Kingdom · HMRC's manuals on tax | 70,802 | 35 | 0.9 GB |
| us_code | United States Code | 53,274 | 27 | 0.7 GB |
| fr_cnil | France · CNIL decisions | 14,675 | 7 | 0.3 GB |
| eu_treaties | EU · treaties and Charter | 809 | 1 | 11 MB |
| us_irm | United States · the Internal Revenue Manual | 41,552 | 21 | 0.4 GB |
| basel | international · the Basel Framework for banks | 4,742 | 2 | 43 MB |
| uk_tax_treaties | United Kingdom · double taxation treaties | 4,506 | 2 | 54 MB |
| uk_immigration | United Kingdom · the Immigration Rules | 2,414 | 1 | 26 MB |
| hcch | international · the Hague Conventions | 1,321 | 1 | 15 MB |
| wto | international · the WTO agreements | 579 | 1 | 10 MB |
| us_constitution | US Constitution | 102 | 1 | 4 MB |
| **33 domains** | **15 jurisdictions, three international bodies** | **11,056,615** | **5,530** | **159 GB** |

Counted from each schema's `chunks` and `clusters`; sizes are `pg_total_relation_size` of
each schema's tables, and the total is `pg_database_size('std')`.

---

## 7. Three containers

```
┌────────────────────┐     ┌──────────────────────┐     ┌────────────────────┐
│  vera-mcp          │     │  vera-db             │     │  vera-embed        │
│  Rust, stateless   │────▶│  Postgres 16         │     │  one model, /embed │
│  MCP: stdio / http │ SQL │  pgvector · RUM ·    │     │  transformers, CPU │
│  centroids HOT     │     │  pg_search (BM25)    │     │  float32           │
│  gates, RRF, merge │     │  a schema per domain │◀────│  no completions    │
│  120 MB at 9.8M    │     │  read-only at query  │     │  2.9 GB            │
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
 3. engine → every domain's gate                   one cluster, then all 12 in those that may win
 4. engine → select domains                        winner [+ named, + margin], or refuse
 5. engine → per domain, at most DOMAIN_CONCURRENCY at once:
               routing → dense ⊕ sparse ⊕ exact ⊕ region → RRF → floor → factors
 6. engine → merge the domains' lists              dense | grouped
 7. engine → attach provenance captured at ingest  never synthesized (§7.8)
 8. agent  → writes prose, appends the citation block
```

Measured on `std` (20 domains, 9.8M chunks), one client: p50 1.5 s and p95 1.9 s on 2 vCPU / 8 GB on a quiet machine, where a search
reads about 145 MB (about 600 before the shortlists, 1.3 GB with every gate in full); 919 ms and 1,140 ms on the whole workstation (`HARDWARE.md` §2). Asking every gate is part of
every query, so latency grows with the number of domains (`SCALING.md` §4).
