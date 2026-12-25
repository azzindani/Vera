# HARDWARE.md — what Vera costs, measured

> Every number here names the corpus, the profile and the command that produced it.
> Something budgeted rather than measured says so.

---

## 1. The target, and the machine numbers come from

**Target: 2 vCPU / 8 GB, no GPU on the query path.** A limit is read from the environment,
never compiled in (principle 7), so a larger box is used without a rebuild.

Every figure was taken on one machine: i7-12700H (20 threads), Docker Desktop, NVMe. The
**pinned** profile (`docker-compose.vps.yml`) puts the whole stack on host cores `0,1`.
That is one physical P-core's two threads, which is the shape of a 2-vCPU VPS. **Unpinned**
means the containers share all 20 threads. Read the profile with the number: latency moves
several-fold between them, and most of the difference is the cores the embedder gets.

The embedder is `docker/Dockerfile.embed` (transformers on CPU, `DTYPE=float32`,
`TORCH_THREADS=8`, an LRU `QUERY_CACHE` of 1,024 questions). It reproduces the space every
Ravel corpus declares: canary cosine 1.00000.

---

## 2. Today · `std`, 20 domains, 9.8M chunks · 2026-12-24

**On 2 vCPU / 8 GB, the box Vera is for** (`docker-compose.std-2cpu.yml`: the three containers on one pair of cores,
7,680 MB, no swap; every test runs here). Human questions, new to the embedder. The two gates took turns in blocks of
5 and of 12 (`harness/ab_engines.py speed`), because other programs were using the workstation: what slows one slows both.

| | every gate in full | two-step gate (`GATE_CLUSTERS=1`) |
|---|---|---|
| asked for by the database, a search (`harness/search_reads.py`, the same 5 questions) | 1,122-1,502 MB, mean 1,311 | **500-826 MB, mean 635** |
| read from the disk, read-ahead included, 1 / 4 clients | 2,163 / 2,112 MB | **1,038 / 1,147 MB** |
| 1 client, 30 questions each, Unreal and Blender on every core: p50 / p95 | 10.4 / 15.4 s | **8.1 / 13.0 s** |
| 4 clients, 48 each, the same: p50 / p95 | 20.0 / 28.1 s | 14.8 / 41.1 s |
| 1 client, a quieter workstation (14:18): p50 / p95 | 3.8 / 5.1 s | **2.8 / 3.6 s** † |
| 4 clients, the same | 15.2 / 33.6 s | **11.6 / 28.3 s** † |

† The gate before it read the domains of the question's language in full, and a ranking without its dense arm (below).

None refused. Memory at the end: database 3,133, embedder 2,896, engine 109 MiB of 3,584, 3,584, 512. ! **Times belong to
what else the machine does, bytes to Vera**: every block of the new gate read about half of every block of the old, while the
p50 of one gate's own blocks ran from 5 to 10 s and from 11 to 36 s. The long tail at 4 clients is two blocks in a row
that fell in a busy stretch.

! **Everything measured on this stack before 2026-12-24 15:20 ran with `DENSE_WEIGHT` 0, ✗ the 2.0 served.** The compose
file left it out, the engine's built-in default took its place, and the dense arm counted for nothing in the ranking:
the human set as an agent asks fell from 86.7 to 71.8% @25. The multi-round run of the morning came
from that weaker ranking and was run again (`HUMAN.md` §11). `dev_tools/check_compose.py` fails CI on a setting left out. With it stated, the box answers as
the workstation does: `EVAL.md` §3.

**The work is the gates', ✗ the answer's.** The pages are spread almost evenly over the 20 domains (40-103 MB each),
though at most 3 are searched: every gate reads the vectors of 12 clusters to find its nearest chunk. The two-step gate
reads one cluster everywhere and all twelve only in the six domains that may win, and in those the question names or whose language it is in.

**A gate shortlists on one bit a dimension** (`GATE_SHORTLIST=20`, `chunk_bits`, served since 2026-12-25; `EMBEDDING.md` §6). The two-step
gate with and without it, on a quieter workstation with an embedding job on its GPU; the speeds in blocks taking turns, 30 and 48
questions an engine:

| | full vectors | shortlist, then full vectors |
|---|---|---|
| asked for by the database, a search (six new questions in six languages) | 492-842 MB, mean 613 | **128-401 MB, mean 272** |
| read from the disk, 1 / 4 clients | 338 / 334 MB | **197 / 207 MB** |
| 1 client: p50 / p95 | 1.7 / 3.1 s | 1.7 / **2.2 s** |
| 4 clients: p50 / p95 | 4.6 / 6.3 s | 4.1 / 6.0 s |

Half the reading, and hardly a shorter median: with free cores and pages in memory, the reading was not what the median search waited
for.

**So does the dense arm of a domain that is searched** (`DENSE_SHORTLIST=60`, the same morning), against the column above:

| | gates alone shortlist | the dense arm too |
|---|---|---|
| asked for by the database, a search (six other questions in six languages) | 132-396 MB, mean 255 | **77-246 MB, mean 145** |
| read from the disk, 1 / 4 clients | 170 / 113 MB | **86 / 82 MB** |
| 1 client: p50 / p95 | 1.5 / 2.7 s | 1.5 / **1.9 s** |
| 4 clients: p50 / p95 | 3.9 / 5.5 s | 3.6 / 5.8 s |

What is left: the BM25 index 11-93 MB, `chunk_bits` 24-53, the full vectors 16-30.

**What an agent's rewording costs, and the five collections of 2026-12-26** (`ab_engines.py speed --rewordings`: 30 and 48 human questions
an engine, taking turns, with the embedding of another corpus and other programs on every core). A search with rewordings runs once for
the question and once for each wording, so it reads more than the 145 MB above, of the question alone:

| with the agent's rewordings | 21 domains, before | 26 domains, `DOMAIN_CHOICE=both`, `beside` |
|---|---|---|
| read from the disk, 1 / 4 clients | 323 / 259 MB | 414 / 297 MB |
| 1 client: p50 / p95 | 4.8 / 8.9 s | 6.2 / 10.7 s |
| 4 clients: p50 / p95 | 9.9 / 15.0 s | 13.6 / 20.4 s |

! The price of 1.7 points @25 on human questions: 15-28% more reads and 29-37% longer at the median. Not yet timed on a quiet machine.
The part of the five more gates, of the partners and of the choice itself is not measured apart.

**Looking up a common article number** (`migrations/0011_article_titles.sql`, that evening). The lookup scores the title of every
passage with that number, up to `NAMED_ARTICLE_CAP`. Read from an index that holds the titles, ✗ from each row, the same rows
in all 15 domains that have it (pages of 8 kB, one number, at most 20,000 passages):

| | id | EU | fr_jorf | fr_legi | jp | es | uk | at | de | ca |
|---|---|---|---|---|---|---|---|---|---|---|
| from the rows | 19,622 | 18,049 | 15,822 | 14,559 | 14,420 | 9,755 | 8,990 | 6,929 | 4,529 | 4,099 |
| from the index | **458** | **981** | **1,146** | **346** | **458** | **332** | **179** | **198** | **122** | **79** |

The indexes take 1.5 GB, 698 MB of it `fr_jorf`'s. Counting which of the question's 23 pairs of characters a title holds took
1,252 ms over 14,825 titles in memory, 406 since each pair is one `strpos`. The 136 test questions that name an article return the
same as before (`ab_engines.py`). So the cap could go from 20,000 to 100,000 and still read less than before: jp's 一 543 →
2,222 pages, 114 → 388 ms; fr_legi's 2 346 → 1,561, 69 → 268 ms; fr_jorf's 1, 324,084 passages of which it sees 100,000,
1,139 → 5,952, 158 → 827 ms.

**Opening a passage waits for no search** (`READ_CONCURRENCY`). Two agents at work (`HUMAN.md` §11) had 21 of 460 calls
refused at capacity, 8 of them `read_chunk`, which costs little and waited in the searches' queue. With 6 clients searching
and a passage opened every 2 s, 36 searches an engine, taking turns (14:29):

| `read_chunk` | one queue | a lane of its own |
|---|---|---|
| p50 / p95 / max | 7.9 / 8.6 / 8.6 s | **0.3 / 0.6 / 1.0 s** |
| the searches beside it, p50 / p95 | 12.2 / 19.5 s | 13.6 / 18.2 s |

**On the whole workstation**, for tuning: the deployed stack, **unpinned**, with a GPU embedding job on the same box: `vera-std` (engine), `vera-db` (Postgres 16,
`shared_buffers` 4 GB, `docker-compose.std.yml`) and `vera-embed`. The served settings: up to 3 domains a query, 12
clusters each, `TOP_K` 60, `CANDIDATE_POOL` 200, a second round, `MAX_CONCURRENCY` 6. The human questions, 60 requests, warm
(the questions in the embedder's cache too: a new one adds its embedding, `EMBEDDING.md`):

```
VERA_HTTP=http://127.0.0.1:8082 LOAD_QUERIES='sets/human/*.json' \
  python -X utf8 dev_tools/eval/harness/load_test.py <label> <clients> 60
```

| | 1 client | 4 clients |
|---|---|---|
| served | 60 / 60 | 60 / 60 |
| p50 / p90 / p95 | **919 / 1,072 / 1,140 ms** | **1,536 / 2,028 / 2,156 ms** |
| throughput | 1.09 q/s | **2.51 q/s** |

Memory: engine 120 MB (peak 143 MB) with 4,906 centroids hot across 20 domains; embedder peak 4.7 GB; the database
takes what the page cache gives it, 17 GB here.

A single corpus at 1.7M answered in 430 ms warm p50 pinned (§4): its vectors fit in memory, and it has one gate.

---

## 3. Memory

**The engine's per-request cost is flat.** Every arm returns `(id, score)` rows under a
`LIMIT`; Postgres does the scan and no vector enters the engine. Measured at
`CLUSTER_BATCH` 1, 2 and 5: 14 / 12 / 14 MB peak (`cluster_batch_sweep.py`, 355K). On a
5.1M replica it went 39 MB idle → 42 MB under a 12-way burst (`hardware_profile.py`).

**Its fixed cost is O(k).** Centroids are held hot and `k ∝ n`: 4,906 centroids × 1,024 × f32 is 20 MB. Across the
measured sizes the engine is 30 MB at 1.7M (one domain), 120 MB at 9.8M (20 domains), 184 MB at 20.6M with one level,
and **15 MB at 20.6M with two levels** (`SCALING.md` §2).

**The database is the ceiling.** Its page working set is what decides how large a corpus a
box serves: 1.8 GB at 1.7M and 3.5 GB at 20.6M (§4); on `std` 26.8 GB of vectors compete for it (below).
`docker stats` counts reclaimable page cache. Split by `memory.stat`, the db's `anon` is
tens of MB and the rest is cache.

**The embedder is flat in the corpus:** 2.9-3.0 GB at float32, whatever is served, ✗ in its own use: a
thread a connection, each with its own glibc memory pool, took it from 2.7 to 4.1 GB in 900 requests and
to 6.5 GB in a day. With `MALLOC_ARENAS=2` the same load levels off at 3.5 GB, at the same speed
(2026-12-24).

**What it costs when the working set does not fit** (`std`, 20 domains, 9.9M chunks, 2026-12-24, a 23.4 GB
Docker VM shared with a GPU embedding job): the vectors are 26.8 GB, of which 13.2 were cached. One search
reads 4,000-9,000 pages in each corpus it gates. The same 60 human questions, 1 client, took p50
**1.0 s** at 22:20 and **3.7-4.5 s** after 02:20, with the VM's swap full and tasks waiting on memory a
quarter of the time or more. Freeing the embedder's swap did not bring 1.0 s back while the job ran. The cause of the
difference is not settled.

**dtype is a latency decision, ✗ a memory one.** On 2 pinned cores (355K): float32 embeds a
question in 333 ms, bfloat16 in 7,483 ms, because PyTorch upcasts narrow dtypes per operation
on CPU. Quantizing to qint8 (180 ms) is refused by the canary at cosine 0.6356: it changes
the space. float32 is the only setting that is both correct and fast.

---

## 4. One corpus at scale · 1.7M real, 5M / 10M / 20M replicas · 2026-11-14

`id_reg_markdown` (1,716,628 chunks, 846 clusters), prepared by `ravel db prepare`. The
replicas are `dev_tools/eval/studies/scale_clone.py --in-place` on a copy of it, `k` scaled with the
rows. **Pinned**, 2 vCPU / 8 GB, `TEXT_WEIGHT=0`, `CLUSTERS_PROBED=5`, `MAX_CONCURRENCY=4`,
through the HTTP server with `load_test.py`; cold rows drop the page cache and restart
Postgres first.

| rows | clusters | cold p50 / p95 | warm p50 / p95 | 4 clients · q/s | 8 clients · refused | peak db / embed / engine | database |
|---|---|---|---|---|---|---|---|
| **1.7M** real | 846 | 556 / 833 ms | 430 / 569 ms | 1,432 ms · 2.73 | 2.84 q/s · 3/64 | 1.8 GB / 2.0 GB / 30 MB | 16 GB |
| 5.1M | 2,538 | 530 / 751 ms | 430 / 507 ms | 1,410 ms · 2.73 | 2.77 q/s · 3/64 | 2.1 GB / 2.0 GB / 56 MB | 28 GB |
| 10.3M | 5,076 | 604 / 918 ms | 480 / 825 ms | 1,468 ms · 2.67 | 2.69 q/s · 6/64 | 2.6 GB / 2.0 GB / 105 MB | 49 GB |
| 20.6M | 10,152 | 676 / 1,035 ms | 613 / 833 ms | 1,614 ms · 2.41 | 2.49 q/s · 1/64 | 3.5 GB / 1.9 GB / 184 MB | 92 GB |

Nothing was OOM-killed or restarted. The 8-client column is backpressure: refusals, ✗ a
queue. Throughput is set by the CPU embedder (150-199% of the two cores, Postgres at
30-70%), which is why it is flat to 10M.

**What made it hold** (each measured on the 1.7M corpus):

| change | before | after |
|---|---|---|
| dense arm reads `chunk_vectors`, cluster-ordered, `dense` PLAIN | cold 5-cluster probe 114K buffers, 7,622 ms | 2K buffers, **54 ms** |
| BM25 takes `pg_search`'s top-k, then filters `indexable` by key | 343,626 page reads, 940 ms | 303 reads, 35-52 ms |
| an arm at weight 0 is not run (`TEXT_WEIGHT=0`) | text arm 2.1-3.8 s per query | not run, for one case of Recall@5 |
| one row per revoking document for currency titles | 18.5 s for 40 documents at 20M | 0.6 ms |

**What grows with the corpus:**

| | 1.7M | 20.6M | |
|---|---|---|---|
| dense arm, cold, 5 clusters | 54 ms | flat | rows per cluster are constant: routing works |
| BM25 arm, warm | 35-52 ms | p50 123, max 339 ms | posting lists; index 6.3 GB at 20.6M |
| engine RSS | 30 MB | 184 MB | centroids, linear in `k` (two levels: 15 MB) |
| database page working set | 1.8 GB | 3.5 GB | of a 4 GB container limit |
| `chunk_vectors` on disk | 4.6 GB | 54 GB | 2.7 KB a row |

! Replicas are valid for **latency and memory only**. Every answer exists 3-12 times and the
centroids are copies. Recall at a real 9.8M is `std`'s, in `EVAL.md` §3.

---

## 5. The dials, measured

**`CLUSTERS_PROBED`** (`probe_sweep.py` for recall, `arm_latency.py` for latency, 355K):
probe 5 against 20 is +5.1 points @20 for 6.5× the total latency (639 → 4,187 ms). The cost
is cache locality, ✗ rows: on a warm cache over the same clusters 20 costs 3.5× of 5, but
across a stream of different queries the dense arm goes 53 → 3,604 ms, because the union
of probed clusters stops fitting the cache. A benchmark that repeats one query will
recommend widening; a stream will not. `std` runs 12 for recall; 24 adds 0.4 points
@25 for 2.1-2.4× the latency (`EVAL.md` §3).

**`CLUSTER_BATCH`** (`cluster_batch_sweep.py`): one statement over all probed clusters
against one per cluster is −182 ms p50 at batch 5, engine memory unchanged (14 / 12 / 14 MB).
A latency knob only (§7.5). The useful settings are 1 and ≥ `CLUSTERS_PROBED`.

**Routing against a vector index** (`pdb_vector_compare.py`, 355K, 39 questions, both
databases capped alike): Vera routed at probe 5, 49 ms p50, @20 71.8%; a flat scan 948 ms,
82.1%; ParadeDB's IVF index 2,409 ms, 82.1%, 2.6 GB of index. Routing is 49× faster than
that index and gives up 10 points @20 against an exact scan. That is the trade, stated
plainly. The global BM25 arm recovers much of it end to end.

---

## 6. Concurrency

`MAX_CONCURRENCY` searches run, and beside them `READ_CONCURRENCY` reads (§2); the rest wait at most `QUEUE_WAIT_MS` and are then refused
with `503` + `Retry-After`. A refusal says the request was never attempted, so a retry is
safe. Pinned, `MAX_CONCURRENCY=4`, `QUEUE_WAIT_MS=2000`: 12 concurrent requests gave 8
served, 4 refused. Latency degrades and the server does not. The wait ceiling is on time
as well as depth (§7.6): a bounded queue alone can still block a caller indefinitely.

A query that searches several domains holds its slot for all of them; `DOMAIN_CONCURRENCY`
bounds how many of its domains run at once, each taking a connection.

---

## 7. Disk

`std`: 158 GB for the 10.9M chunks it serves, about 15.5 KB a chunk all in (`chunks` with its TOAST, `chunk_vectors`,
`chunk_bits`, the BM25 and GIN indexes, relations). The RUM index of each corpus, 15 GB in all, was dropped on 2026-12-25: only the
text arm reads it, and that is off (`TEXT_WEIGHT=0`); migration 0003 builds it again. Per domain in `ARCHITECTURE.md` §6. The outliers are French case law, 32 GB
for 1.4M chunks, and the minutes of Japan's Diet, 33 GB for 0.8M. The model
weights add 1.2 GB and the engine binary 5 MB.

! A bulk `UPDATE` bloats every index. After one, `VACUUM (FULL, ANALYZE)` is not optional.
Corpora are prepared fresh by Ravel, so a served schema starts compact.

---

## 8. Reproducing

```bash
# the stack under the pinned profile
docker compose -f docker-compose.yml -f docker-compose.vps.yml up -d
# all of std on 2 vCPU / 8 GB, engine on ENGINE_PORT (§2)
STD_DB_PASSWORD=… docker compose -f docker-compose.std-2cpu.yml up -d
# two engines taking turns, and what each reads from the disk; what one search asks of it
python dev_tools/eval/harness/ab_engines.py speed out.jsonl --old <url> --new <url> --clients 4 --per-block 12 --blocks 8
python dev_tools/eval/harness/search_reads.py "<question>" "<question>"
# latency percentiles, served / refused, peak CPU and memory per container
python dev_tools/eval/harness/load_test.py <label> <clients> <requests>
# memory as the kernel sees it
MSYS_NO_PATHCONV=1 docker exec vera-mcp cat /sys/fs/cgroup/memory.peak
# per-arm latency, probe width, batch window
python dev_tools/eval/studies/arm_latency.py
python dev_tools/eval/studies/probe_sweep.py
python dev_tools/eval/studies/cluster_batch_sweep.py
```

! On Windows use `127.0.0.1`, ✗ `localhost`: Python resolving `localhost` costs about 2 s a
request. `load_test.py` defaults to the IP literal.
