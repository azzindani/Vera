# CONFIGURATION.md

Every tunable Vera has, where it is read, and what moving it costs.

Nothing in this table is compiled into the binary. All of it is resolved once at
startup by `Settings::from_env` (`crates/mcp/src/main.rs`), and a value that is
missing or unparseable stops the process there — never on the first request, where
the orchestrator has already been told the server is healthy.

`.env.example` is a working set. `docker compose` reads it directly.

---

## 1. Required

No defaults, deliberately. Each names something outside the process that only the
operator knows, and each fails *silently* if guessed wrong rather than loudly.

| Variable | What it is | Why there is no default |
|---|---|---|
| `DATABASE_URL` | libpq connection string | a default pointing at localhost is how a container ends up serving an empty corpus and saying nothing |
| `EMBED_ENDPOINT` | embedding server base URL | the corpus's vector space lives behind this URL; the wrong one is caught by the canary, but only if it is a *different* model |
| `BM25_VOCAB` | path to this corpus's vocabulary artifact | sparse vectors are indexed by vocabulary **position**; another run's vocabulary compares unrelated dimensions and returns plausible nonsense |

### Several domains · `DOMAINS_FILE`

| Variable | Default | What it does |
|---|---|---|
| `DOMAINS_FILE` | *(unset)* | A JSON file of domains (`config/domains.std.json`): each its `name`, `schema`, BM25 `vocab`, `algorithms` and `dsn_env`, the variable holding its connection string, and what a person reads: `country` (`source.jurisdiction` on every result; omit it for a collection that belongs to no place) and `collection`, `publisher`, `kind` (once per reply in `collections`, and in `list_domains`). `chunk_floor`, for a collection of a few hundred passages, is the cosine at which its nearest passage serves a question its centroid does not; outside 0..1 stops the start. `set_back`, for official guidance, is how much farther than it lies a merge takes each of its results where the law lies within `DOMAIN_MARGIN` of it; outside 0..1 stops the start. `names_countries: true` says its texts name other countries as a matter of course (tax treaties), so a question about a country no corpus serves is refused there even when they name it. `beside` names the domains whose choice brings this one too, past `DOMAINS_PER_QUERY`: a country's statutes and its regulations; a name not in the file stops the start. `aside` searches a small collection in addition to the domains chosen, ✗ instead of one: `"country"` for one country's, left out where the question names another country served; `"world"` for any country's; another value stops the start. `own_names` lists what the collection itself is called ("WTO"): a question that says one is searched there where the law serves, whatever its own gate says, its `set_back` waived and its results taken `lead` nearer (0..1). Unset serves the one database `DATABASE_URL` names, by the same code as before. Set, each domain's own gate judges a query and the best one that would serve it answers; the reply's first `progress` line says how each domain judged it (`SCALING.md` §4). |
| `JURISDICTIONS_FILE` | *(unset)* | A JSON file of the world's jurisdictions, one group of names each (`config/jurisdictions.json`). A name ending in `*` is a word that begins so (`Intia*`: Intiassa, Intian). A group none of whose names any domain lists under `jurisdiction` is foreign: a query naming one is refused unless the text retrieved for it names it too, and unless it also names a served one (`FAILURE_MODES.md` §4). Unset: only what each corpus declares (`corpus_meta.gate.foreign`). A malformed file or an empty name refuses the start. |
| `GUIDE_FILE` | *(unset)* | How an agent should work with what the engine returns (`config/guide.md`), sent to every client as MCP `instructions` on connect: what a plain agent given nothing but this server reads first. Written for any domain; a deployment words its own. Read once at startup; unreadable or empty refuses the start. |
| `BUNDLES_DIR` | `./config/.bundles` (empty) | Host directory mounted read-only at `/bundles`, where each domain's `vocab` is read: Ravel's `work/`. |
| `GATE_CLUSTERS` | `0` (off) | A gate's first look: the nearest chunk is sought in this many of the clusters it probes, nearest first, ✗ in all `CLUSTERS_PROBED`; `GATE_FULL_DOMAINS` then says which domains are read in full. A gate's reading is nine tenths of a search's (`HARDWARE.md` §2). Needs `DOMAIN_RANK=evidence`; startup refuses it otherwise. **`std` serves 1**: the same recall on 2,078 questions for half the disk reads (`EVAL.md` §3). |
| `GATE_SHORTLIST` | `0` (off) | A gate reads the full vectors of this many chunks a cluster, the nearest by one bit a dimension, ✗ of every chunk in its clusters. Needs `migrations/0012_chunk_bits.sql` in a schema, which otherwise is read in full. At 20 the best chunk's cosine is the same for 463 of 468 gates, within 0.009 for the rest (`EMBEDDING.md` §6) |
| `DENSE_SHORTLIST` | `0` (off) | The same for the dense arm of a domain that is searched, which returns its best `PER_ARM_K` and wants a longer list. At 60 a cluster it holds 99% of the best 30 at under half the pages. `std` serves 60 (`EMBEDDING.md` §6) |
| `GATE_FULL_DOMAINS` | `6` | After that look, the domains read in full: this many, best first, and every one the question names or whose language it is in (`LANGUAGES_FILE`). Only these can be searched; every gate still says whether the question is legal. At least `DOMAINS_PER_QUERY`. |
| `DOMAIN_SELECT_LEXICAL` | `0.2` | Of the domains that would serve, one whose own top documents hold less than this share of the question (lexical evidence) answers only if none holds it; the nearest centroid decides among the rest. Chosen on the training questions: every value from 0.20 to 0.30 selected all 670 correctly, and the lowest a right domain scored was 0.24 (`SCALING.md` §4). 0 to 1, checked at startup. |
| `DOMAINS_PER_QUERY` | `1` | How many domains one query searches (`domains::select`). 1 is the domain that answers, alone. Above 1: the domains the query names (each domain's `jurisdiction` in `DOMAINS_FILE`), then those within `DOMAIN_MARGIN`, never past this cap and only when the winner serves (`SCALING.md` §5). Each is a full search. `std` serves 3 with `DOMAIN_MARGIN` 0.05 (`EVAL.md` §3). Positive, checked at startup. |
| `DOMAIN_LEXICAL_WEIGHT` | `0.0` | Added, times a domain's lexical evidence, to its nearest chunk where domains are ranked and `DOMAIN_MARGIN` is measured (`domains::gates`). 0 is the nearest chunk alone. `std` serves 0.05; 0.3 loses (`EVAL.md` §3). 0 to 1, checked at startup. |
| `DOMAIN_MARGIN` | `0.0` | A domain that serves the query and whose nearest chunk is within this cosine of the winner's is searched too. 1 takes every domain that serves: the "blind" search across all data. 0 to 1, checked at startup. |
| `DOMAIN_CHOICE` | `question` | Whose words choose the domains, when the agent sent a rewording and the question's own centroids admit it to some domain. `rewording`: the first rewording alone. `both`: the question and the first rewording as one text, so what the question names is kept. A place is still read in the question, and whether a query is answered at all rests on the question alone. A question naming a regulation, a citation or a jurisdiction nobody serves, and one without rewordings, choose by the question (`domains::chooser`). `std` serves `both` (`EVAL.md` §3). |
| `DOMAIN_MERGE` | `dense` | `dense`: one list of `top_k`, each domain's own order kept, the next result taken from the domain whose next result is nearest by dense cosine (the one score that compares across corpora). `grouped`: each domain's list whole, winner first, for comparing jurisdictions. `ranks`: one list of `top_k`, the domains taking turns, winner first. |
| `DOMAIN_CONCURRENCY` | `1` | How many of one query's domains are gated and searched at once. The first gate runs alone, so the embedder's query cache answers the rest; the verdicts are the same at any number. 3 took one client's p50 from 2.7 to 1.9 s (`EVAL.md` §3). 1 keeps a request to one search's connections and CPU (2 vCPU); more trades connections for latency. Positive, checked at startup. |

! The file names environment variables, never connection strings: a DSN carries a password
(`CLAUDE.md` §7.14). Every domain must declare the same vector space; one that does not
refuses the start, since one engine has one embedder (§7.7).

---

## 2. Transport

| Variable | Default | Notes |
|---|---|---|
| `TRANSPORT` | `stdio` | `stdio` or `http`. Not case-folded — the documented spelling is the accepted one. |
| `HTTP_ADDR` | `0.0.0.0:8081` | bind address, `http` only |

`stdio` is serial: one line read, handled, answered, then the next. Nothing can
queue, so `QUEUE_WAIT_MS` has no effect there.

---

## 3. Concurrency — the OOM guarantee

```
engine   30 MB @ 1.7M, 120 MB @ 20 domains / 9.8M   the delta is the hot centroid
         table, O(k), and k grows with the corpus. Per-REQUEST it is flat:
         14/12/14 MB at CLUSTER_BATCH 1/2/5, and 39->42 MB under a burst.
postgres bounded by shared_buffers + work_mem + its container limit
```

The engine never materialises the corpus — arms return `(id, score)` under a `LIMIT`
— so nothing here is a memory dial for it. `HARDWARE.md` §3 and §6a.

| Variable | Default | Notes |
|---|---|---|
| `MAX_CONCURRENCY` | `4` | the hard ceiling on in-flight searches (`search_knowledge`, `explain_routing`) |
| `READ_CONCURRENCY` | `4` | the ceiling on every other call in flight (`read_chunk`, `get_provenance`, the lists): a lane of their own, so opening a passage does not wait behind searches (p50 7.9 → 0.3 s beside six clients, `HARDWARE.md` §2). Same `QUEUE_WAIT_MS` |
| `CLUSTER_BATCH` | `1` | clusters per statement. A **latency** dial (−182 ms at 5), ✗ a memory one — see §4 and the note below |
| `QUEUE_WAIT_MS` | `2000` | how long a call may wait for a slot before being refused |
| `STATEMENT_TIMEOUT_MS` | `15000` | how long a query may **run** before Postgres cancels it; `0` disables. Also how long a request waits for a free connection before it fails |
| `DB_POOL_SIZE` | `0` | connections the engine may hold to one database, shared by every domain (schema) it serves there. `0` sizes it as `MAX_CONCURRENCY × min(DOMAIN_CONCURRENCY, domains) × 4 + READ_CONCURRENCY + 2`; a pool larger than the database accepts is refused at startup (`FAILURE_MODES.md` §5b) |

! **Neither `MAX_CONCURRENCY` nor `CLUSTER_BATCH` measurably moves engine RAM.** An
earlier version of this file said they multiplied into a 102 MB budget; that was
arithmetic and the measurement refutes it (`ARCHITECTURE.md` §4). `MAX_CONCURRENCY`
remains a bound on in-flight work and on load reaching Postgres — which is the
process that actually holds the pages.

! Both are still rejected at `0` at startup. They parse fine and would produce a
server that reports healthy and returns nothing.

! `CLUSTERS_PROBED` costs latency and recall, not memory — which is true for a
simpler reason than this file used to give: nothing the engine probes is resident in
the engine at all.

! `QUEUE_WAIT_MS` is the half of invariant 6 that people forget. A bounded queue
alone still lets a caller block indefinitely behind a full one; the bound has to be
on **time** as well as depth.

! `STATEMENT_TIMEOUT_MS` is the third bound, and the one that was missing. The
semaphore caps what runs, `QUEUE_WAIT_MS` caps what waits, and this caps how **long**.
Without it a slow query holds its permit for its whole duration — four of those and
every later caller is refused while `permits_available` sits at zero. It is set as a
connection option, so it costs no round trip and cannot be skipped by a code path that
forgets to issue it; any `options` already in `DATABASE_URL` are appended to.

15 s is ~9× the measured p95 of 1,638 ms. Raise it only alongside the effort tiers in
`SCORING.md` §6, and remember it bounds *each statement*, not the whole request.

A refusal is `-32000` over JSON-RPC and `503` + `Retry-After: 1` over HTTP — never
`500`. The distinction is the point: the request was never attempted, so a retry is
safe.

---

## 4. Retrieval dials

| Variable | Default | Effect |
|---|---|---|
| `CLUSTERS_PROBED` | `5` | layer-2 probe width. Recall vs latency — **not** vs RAM, because clusters load `CLUSTER_BATCH` at a time and this is not that number. |
| `NAMED_CHUNKS` | `5` | a query naming a regulation (and optionally its article, tier and region) gets this many of the named chunks ranked first: the named article's, or the named regulation's best matches to the query. Bypasses routing and the gate. `ROADMAP.md` Stage 1 |
| `PARENTS_PROBED` | `8` | two-level routing: parents searched first when the database carries a parent level (`cluster_parents`, built by Ravel `db prepare` at ≥ 256 clusters); the engine then holds only the ~√k parents, ✗ every leaf. `0` = one level. Recall cost and memory saved: `SCALING.md` §2 |
| `TWO_LEVEL_FROM` | `8192` | leaf clusters from which two-level routing is used; below it every leaf is held and scanned (no routing-recall cost, small memory) · `SCALING.md` §2 |
| `CLUSTER_BATCH` | `1` | How many probed clusters one statement scans. A **latency** knob only (§7.5): engine memory is flat across 1/2/5 (14/12/14 MB), and batch ≥ `CLUSTERS_PROBED` saves 182 ms p50 against 1 on the measured profile (`HARDWARE.md` §5). The useful settings are 1 and ≥ `CLUSTERS_PROBED`. |
| `PER_CLUSTER_K` | `20` | candidates kept per cluster per arm |
| `PER_ARM_K` | `20` | candidates each global arm contributes |
| `TOP_K` | `10` | results returned |
| `EXPAND_SEEDS` | `5` | Top-ranked candidates sibling expansion walks from, de-duplicated by regulation. Only consulted when a caller passes `expand: ["siblings"]`. Seeds, ✗ the whole pool: expanding 60 candidates at up to 1,313 chunks each is a different query. |
| `EXPAND_PER_SEED` | `40` | Sibling rows read per seed, before the relevance gate admits any. p50 is 22 chunks per regulation and p95 is 210, so this takes the common case whole and bounds the tail. Measured cost of the widest possible walk — 10 seeds from the 10 largest regulations — is 11,750 rows in 24 ms. |
| `REFERS_TO_MAX` | `5` | Articles of its own law listed beside each result as `refers_to`, from Ravel's `chunk_refs`; `0` is off. A chunk names about three (`references_sim.py`, 1,553 from 455 results), so five keeps the common case whole. Pointers only: ranked in, references were zero-sum (`HUMAN.md` §7). |
| `REFERRED_BY_MAX` | `12` | Passages that refer to the one `read_chunk` opens, listed with their headings as `referred_to_by`, nearest in the document first; `0` is off. Half the provisions the human set is labelled with have three or fewer, nine in ten twelve or fewer (`HUMAN.md` §12). Read from `chunk_refs_target_idx` (`migrations/0010_refs_target_index.sql`). |
| `DENSE_TAIL_FROM` | `0` | Below this rank, results are ordered by dense distance to the question. `0` is off. The ranking above keeps its regulations slot by slot. `std` serves 10. |
| `ROUNDS` | `1` | Search rounds per question. Each round after the first searches inside the next `ROUND_DOCUMENTS` regulations of the ranking with the same query vector (no second embedding), and the loop stops when a round adds nothing. Needs `DENSE_TAIL_FROM`; startup refuses `ROUNDS` > 1 without it. Simulated to 6 rounds, only the second pays (`dev_tools/eval/studies/loop_sim.py`). |
| `ROUND_DOCUMENTS` | `3` | Regulations one later round searches inside. Chosen on train from 3 / 5 / 8 (`dev_tools/eval/studies/rounds_sim.py`). |
| `ROUND_PER_DOCUMENT` | `2` | Chunks of operative text a later round keeps per regulation, ranked by RRF over their dense and text ranks inside it. Chosen on train from 2 / 3 / 5. |
| `ROUND_SCAN` | `30` | Rows per regulation, per signal, a later round ranks before fusing. A regulation is 21 chunks at the median and 8,028 at most. |
| `MAX_REWORDINGS` | `3` | Rewordings of one question a caller may send with `search_knowledge` (`rewordings`); more are ignored and reported in `progress`. Each is searched to the whole pool and the replies are fused by RRF; the original question keeps its domain gate and exact matches. `0` turns it off. Each costs one more embedding and one more search. `ROADMAP.md`. |
| `REWORDING_WEIGHT` | `1.0` | A rewording's vote in that fusion against the question's own, which is 1. Below 1 the person's words decide the top and the rewordings fill in behind. Positive; to turn rewordings off use `MAX_REWORDINGS=0`. |
| `REWORDING_COSINE` | `best` | The dense cosine a result found by several wordings carries into `DOMAIN_MERGE=dense`: `best`, the highest any wording gave it; `first`, the question's own when the question found it (`EVAL.md` §3). Never changes the order inside one corpus. |
| `CITATIONS_FILE` | none | How a question names an article in each language (`config/citations.json`); the passages of that number whose law's title shares most with the question come first. Needs `migrations/0008_article_key.sql` in every schema. Unset: Indonesian citations only |
| `NAMED_ARTICLE_CAP` | `20000` | Of the passages carrying that number, how many titles are compared; one past it is not seen. `std` serves 100,000, with `migrations/0011_article_titles.sql` in its schemas (`HARDWARE.md` §2); without that index each title is a page read from its row |
| `NAMED_ARTICLE_POOL`, `NAMED_ARTICLE_CHUNKS` | `30`, `2` | The best-titled ranked by meaning, and how many of them come first |
| `CITED_CHUNKS` | `10` | A provision the query cites word for word as Vera prints it (`Cap. 571 s. 270`) comes back first, up to this many of its parts, and is never refused; its corpus is always searched. Needs `chunks_citation_idx` (`migrations/0009_citation_index.sql`); off without it, and at `0`. |
| `CANDIDATE_POOL` | `60` | candidates carried into scoring. **Metadata is fetched for this many, not for `TOP_K`** — a candidate whose metadata was never loaded cannot be reordered. Must be ≥ `TOP_K`; a smaller pool would silently cap the reply. 60 is where the "regulation absent" bucket stops falling (`SCORING.md` §7). |
| `SNIPPET_CHARS` | `280` | preview length per result |

---

## 5. Fusion weights

| Variable | Default | |
|---|---|---|
| `DENSE_WEIGHT` | `2.0` | fitted below |
| `SPARSE_WEIGHT` | `1.0` | |
| `TEXT_WEIGHT` | `0.0` | the tsvector arm · an arm at weight 0 is **not run** · off: 2.1 s of a 3.2 s query at 1.7M rows for one case of 42 in Recall@5 (`HARDWARE.md` §4) · also empties `mode: keyword` down to BM25 alone |
| `RRF_K` | `60` | the `k` of fusion, `weight / (k + rank)` · `k` 2 and `k` 60 rank within a point of each other, so the paper's 60 stands |
| `REGION_WEIGHT` | `2.0` | fusion weight of the region arm: BM25 within the region a question names, region words stripped (`crates/mcp/src/region.rs`) · runs only when the question names a region in `corpus_regions` and `chunks_bm25` carries `enacting_body` (migration 0007), otherwise off whatever the weight · `0` turns it off · fitted on train over 0–6 (peak 2), holdout Recall@5 54.2 → 57.7% (`ROADMAP.md`) |
| `TEXT_MIN_IDF` | `0` (off) | corpus IDF below which a query term is withheld from the `text` arm only · `2.0` took that arm alone from 6.2 s to 1.4 s at 5.0M rows (`HARDWARE.md` §4), but through the whole engine it cost Recall@5 63.6% -> 59.1% at 355K and saved only 3-6% of latency at 5M (§8.5) · leave it off · never prunes a query to nothing |

! These are properties of the **corpus**, not of the engine, and a corpus is
re-chunked far more often than the engine is rebuilt. Refitting must not require a
release — which is exactly what happened once: the defaults were fitted on an
unchunked corpus where the text arm scored 0.0%, chunking took that arm to 40.9% on
its own, and the weights were never refitted. The engine shipped at 38.6% Recall@5
while the offline harness reported 50.0%, because the harness fused with its own
weights. Stale weights are silent: every arm still runs and the results still look
reasonable.

Measured through the deployed server on Indonesia's first corpus, 44 retrievable cases (on `std`, no other
balance won more than one corpus: `EVAL.md` §5):

| dense | sparse | text | Recall@5 | Recall@10 | MRR |
|---|---|---|---|---|---|
| 0 | 1 | 1 | 50.0% | 52.3% | 0.349 |
| 1 | 1 | 1 | 54.5% | 63.6% | 0.411 |
| **2** | **1** | **1** | **56.8%** | **65.9%** | 0.428 |
| 4 | 1 | 1 | 54.5% | 63.6% | 0.450 |
| 8 | 1 | 1 | 59.1% | 63.6% | 0.470 |

! **Fit this on MRR and Recall@10, ✗ on Recall@5.** At n=44 one query is 2.3 points,
so every gap in the Recall@5 column is one or two cases and it moves
non-monotonically. MRR rises monotonically across the whole range and Recall@10
moves +13.6 points, which is 6 cases and clear of the noise.

! **And do not fit it at k=5 at all.** Measured on the same corpus at the
width a caller actually receives, fusion *loses* to dense-alone at k=5 and *wins*
from k=20 up (82.1% at k=20, 94.9% at k=100). A k=5 fit therefore over-weights
dense for the way the engine is used. `2.0` is shipped rather than `8.0` for that
reason.

~~Recall@5 is flat for any text weight in 0.3–1.0~~ — that observation was made when
the dense arm contributed nothing and has not been re-measured.

All three at zero is rejected at startup: it fuses nothing and returns nothing, which
is indistinguishable from a corpus that simply has no match.

---

## 5b. Factor weights

Fusion decides what is *relevant*; these decide what *matters* among the relevant
(`SCORING.md` §2). They are a bounded multiplicative prior on the fused score, so
no weight here can promote a candidate that retrieval did not find.

| Variable | Default | |
|---|---|---|
| `RELEVANCE_FLOOR` | `0.3` | **a floor, ✗ a weight.** Share of the query's content terms a candidate must contain to rank among the rest; below it, it ranks after them (demoted, ✗ removed, since 2026-11-14: Recall@5 within one case, the answer kept inside the top 50 for 7.1% more questions, `SCORING.md` §9b). ! `0.3`, ✗ the `0.4` this table carried: 0.4 was fitted against the **text arm alone**, and on the RRF pool the engine actually ranks it costs 2.5 points while 0.3 costs nothing (`SCORING.md` §3). |
| `FACTOR_AUTHORITY` | `0.5` | how binding the instrument is — the published hierarchy |
| `FACTOR_STRUCTURAL` | `0.25` | operative clause vs annex |
| `FACTOR_TOPICAL` | `0.25` | subject match — earns its weight once the floor exists |
| `FACTOR_COMPLETENESS` | `0.0` | **measured to add nothing** once a real floor exists |
| `FACTOR_TEMPORAL` | `0.0` | recency — **measured to add nothing** |

! **Σw = 1.0, so the prior is bounded at 2.00×, and that ceiling is enforced at
startup.** It is not a style preference: the fused pool's own relevance spans as
little as **1.31×**, so a wider prior can lift the last candidate in the pool to
first on metadata alone (invariant 9). This table previously listed
`1.0 / 0.5 / 0.25` — sum 1.75, bound 2.75× — which is the unconstrained fit this
project measured and rejected for having an MRR *below* factors-off. A registry
declaring that now fails to start, and so does this environment.

### The algorithm registry and the scoring vocabulary

| Variable | Default | |
|---|---|---|
| `ALGORITHMS_PATH` | *(unset)* | Named ways to rank, selectable per request via `profile`. Unset loads exactly one, `balanced`, built from the `FACTOR_*` values above. An entry with no `fitted` block loads as **experimental**: reachable by name, absent from the tool schema — the agent is never *offered* a weight vector nobody measured. `config/algorithms.json` is the shipped set. |
| `VOCABULARY_PATH` | *(unset)* | What this corpus's labels mean: the authority ladder, the structural rules, the stop list. |

! **The corpus wins.** Ravel stamps its profile's `scoring:` block into
`corpus_meta.scoring_vocabulary`, and when that column is populated it is used
outright — the same rule invariant 2 applies to the vector space, applied to the
tables that rank. `VOCABULARY_PATH` is consulted **only** when the corpus declares
nothing, which is the case for every corpus loaded before Ravel wrote the column.
A file that could override a corpus's own declaration would reintroduce the drift
this replaces: the two copies of the Indonesian ladder had already reached 27
entries in Ravel against 10 compiled into the engine.

! Startup names which source it took, on its first two lines, and **refuses to
serve** when any loaded algorithm weights a factor the live vocabulary has no
table for. A weight of 0.5 on an empty table is not a small effect — it is *no*
effect, and it is indistinguishable from a weight that was measured and found not
to help. This project shipped that bug once already.

Both files are mounted read-only at `/cfg` by `docker-compose.yml`, so
`ALGORITHMS_PATH=/cfg/algorithms.json` works with no further setup.

```bash
MSYS_NO_PATHCONV=1 VERA_HTTP=http://localhost:8081   python -X utf8 dev_tools/eval/studies/algorithm_scenarios.py   # 18 scenarios, live
```

Fitted, not chosen: `python dev_tools/eval/studies/fit_factors.py` reranks the text arm over
a 60-candidate pool on the 40 article-labelled cases.

| | Recall@5 |
|---|---|
| text arm, no floor, no factors | 40.0% |
| **floor alone** | **52.5%** |
| best in-sample | 65.0% |
| **leave-one-out** | **57.5%** |

! **+17.5 points, not +25.** Taking the best of 3,125 configurations on 40 cases
overfits; leave-one-out is the number that survives out of sample. The gain is real
rather than a lucky peak on two grounds: 2,939 of the 3,125 configurations (94%) beat
the baseline, and leave-one-out chose exactly this configuration in 37 of 40 folds.

! Floor and weights are fitted **jointly**. Fitting them separately credits a factor
for work the floor was doing — which is what happened the first time: `completeness`
took 0.25 as a crude relevance proxy, and drops to 0.0 once a real floor exists.

Setting all five to `0` is exactly the identity on the fused order — the layer can be
turned off in production without a rebuild, which is the point of it being config.

! These numbers come from reranking **one arm** offline. The engine fuses three, and
only `e2e.py` scores what ships.

---

## 5c. The lexical arm has two backends

| | with `pg_search` | without |
|---|---|---|
| mechanism | Tantivy BM25, indexed | `sparsevec` inner product, **no index** |
| 355K | 86 ms | 170 ms |
| 5.1M | 1,858 ms | 6,282 ms |
| 1.7M → 20.6M, top-k then key join | 35-52 → 123 ms | |
| needs | migration 0004 + the extension | `BM25_VOCAB` |

Chosen at runtime by `SearchOps::has_bm25`, probed once and cached. Nothing is
configured: an engine pointed at a database with the index uses it.

! `BM25_VOCAB` stays **required**. It feeds the fallback, and a deployment that
loses `pg_search` — a stock image, a volume restored elsewhere — must still
answer. This is the same arrangement as GIN backing RUM (`HARDWARE.md` §7).

! The vocabulary must still be the one the corpus was built with. The fallback
compares vocabulary **positions**, so a mismatched file scores unrelated
dimensions and returns plausible nonsense rather than failing.

---

## 6. Gates

| Variable | Default | Effect |
|---|---|---|
| `CANARY_MIN_COSINE` | `0.98` | startup vector-space check |
| `DOMAIN_FLOOR` | `0.52` | nearest-centroid similarity below which the query is refused, for a corpus whose `corpus_meta.gate` holds no calibrated floor; on `std` that is all 20 (`SCALING.md` §4) · a property of the vector space, refit with the corpus `std` serves 0.51 on 2 vCPU (`EVAL.md` §3) |
| `DOMAIN_LEXICAL_FLOOR` | `0.0` (off) | minimum IDF-mass of the query the evidence must account for · off: it separates off-topic questions no better than a coin (AUC 0.52) and caused every false refusal · still reported in `progress` |
| `GATE_SAMPLE` | `5` | how many sparse hits the lexical evidence pools over |

! Loosening the canary is a deliberate, visible act. There is no code path that
quietly skips it. `halfvec` storage puts an exact round-trip near 0.999 rather than
1.0 — that gap is fp16 rounding, not drift, and a genuinely different model scores
far below the floor.

### Vocabulary coverage — measured, and not a problem

The BM25 vocabulary keeps the 20,000 **most frequent** terms, which sounds backwards:
frequency selects for the least discriminative words and drops the rare ones that
identify a document. Measured against the 44 in-domain eval queries it costs almost
nothing — **9 of 422 query terms are out of vocabulary, 2.1%** — and the queries
carrying OOV terms are not the queries that miss: four of the six worst rank in the
top four.

! Worth knowing anyway, because the pattern is systematic. Every OOV term is a
conversational question-word — `bisakah`, `bolehkah`, "can it", "is it allowed" — which
by construction never appears in regulation text. An unknown term is charged
`unknown_idf`, the **maximum IDF in the vocabulary** (9.98 against a median of 8.75),
so a naturally-phrased question puts the largest possible weight in the gate's
denominator on words that could never be matched. On the current set that causes 0/44
false refusals, so it is a sharp edge, ✗ a live bug. It would bite first on a corpus
with a narrower vocabulary or a gate floor raised much above 0.40.

Both halves of the domain gate are load-bearing, measured on the 50-case eval set
with identifier queries exempt (invariant 4): together they reject 6 of 6
out-of-domain queries and 0 of 39 real ones. Centroid similarity alone cannot reject
a plumbing question asked in Indonesian (0.717, above the in-domain mean) because it
tracks language, not subject. Lexical evidence alone cannot reject an English
general-knowledge question (0.789), because English function words do occur in this
corpus. Each covers the other's blind spot.

---

## 7. Response caps

| Variable | Default | |
|---|---|---|
| `READ_CHUNK_CHARS` | `8000` | ceiling on `read_chunk`; a caller's `max_chars` may lower it, never raise it. Why 8,000: `MCP_ENGINE.md` §2 |
| `MAX_PROVENANCE_IDS` | `50` | ids honoured per `get_provenance` call |

! `MAX_PROVENANCE_IDS` is the one place a read-only server can still be made to
allocate without limit. An agent pasting a whole result set back is the normal case.

---

## 8. Database and image settings

Read by `docker-compose.yml`, not by the engine.

| Variable | Default | |
|---|---|---|
| `POSTGRES_USER` / `POSTGRES_PASSWORD` / `POSTGRES_DB` | — | required; no fallback values in the compose file |
| `POSTGRES_PORT` | `5432` | published on `127.0.0.1` only |
| `PG_SHARED_BUFFERS` | `1500MB` | the VPS overlay drops this to 512MB |
| `PG_EFFECTIVE_CACHE_SIZE` | `4GB` | |
| `PG_MAINTENANCE_WORK_MEM` | `512MB` | |
| `PG_WORK_MEM` | `32MB` | |
| `PG_MAX_CONNECTIONS` | `120` | ≥ the pool of every engine on the database (`DB_POOL_SIZE`, 18 at the defaults however many domains it serves), plus Ravel's loads (`FAILURE_MODES.md` §5b) |
| `MODEL_DIR` | — | required; model weights, mounted read-only |
| `VOCAB_DIR` | — | required; directory holding `BM25_VOCAB` |
| `EMBED_DTYPE` | `float32` | the embedder's dtype; narrower is 22× slower on CPU, and quantized moves the space (`HARDWARE.md` §3) |
| `EMBED_PORT` | `8080` | published on `127.0.0.1` only |
| `ENGINE_BIND` / `ENGINE_PORT` | `127.0.0.1` / `8081` | |
| `VPS_CPUSET` | `0,1` | overlay only; db and engine share the same pair on purpose |

! `random_page_cost` is pinned to 1.1 in both profiles. The default 4.0 tells the
planner random reads are expensive and pushes it to sequentially scan a partition the
cluster index should have pruned.

! `locale=C` at initdb. Collation changes `ORDER BY` on text and BM25 tie-breaks, and
a ranking that differs between CI and the deployment box is worse than no ranking
test at all.
