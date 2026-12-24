# OPERATIONS.md

Running Vera: bringing it up, reading its health, and what each refusal means.

---

## 1. Bring it up

```bash
cp .env.example .env      # fill in at minimum DATABASE_URL, EMBED_ENDPOINT, BM25_VOCAB
docker compose up -d
```

Under the target hardware profile, 2 vCPU / 8 GB with the whole stack pinned to the
same two cores:

```bash
docker compose -f docker-compose.yml -f docker-compose.vps.yml up -d
```

! The overlay is not decoration. Testing on 14 cores proves nothing about the target
box: the OOM guarantee and every latency number are claims about 2 vCPU / 8 GB, and
they are only under test with it on.

The `std` database on the workstation, which every domain is loaded into, runs under its own
overlay instead (`docker-compose.std.yml`): all cores, a 4 GB buffer pool, and a 16 GB
`max_wal_size` so that a load's WAL never forces a checkpoint. Under the VPS overlay a
2.58M-chunk load took 5.6 h, 350 of 741 checkpoints were forced by the 1 GB default, and the
database ran from a compose file kept outside git. Measure latency under the next one, not this one.

The whole of `std` on the target box, 2 vCPU / 8 GB, is `docker-compose.std-2cpu.yml`: the three containers share one
pair of cores and 7,680 MB, with no swap. **Every test of Vera runs on it**; tuning the engine may use the workstation.
It states every setting `docker-compose.yml` serves (`dev_tools/check_compose.py`, in CI), and the two-step gate is on. A full
evaluation runs against it as it stands: `eval_corpus.py std_human --engine http://127.0.0.1:8083` (`EVAL.md` §1).
It serves the same volume as `vera-db`, so stop that one first:

```bash
docker stop vera-std vera-mcp vera-embed vera-db
STD_DB_PASSWORD=… docker compose -f docker-compose.std-2cpu.yml up -d     # 127.0.0.1:8083, or ENGINE_PORT
STD_DB_PASSWORD=… docker compose -f docker-compose.std-2cpu.yml down      # back to the workstation's stack
```

```bash
docker compose -f docker-compose.yml -f docker-compose.std.yml up -d db
```

Startup order is enforced by healthchecks, not by hope. The embedding container accepts
connections roughly 40 seconds before it can embed anything; `depends_on:
service_healthy` is what stops the engine's canary from hitting a live socket that
refuses work, correctly refusing to serve, and restart-looping until the model warms.

---

## 2. Is it working?

```bash
curl -s localhost:8081/health
```

```json
{ "success": true, "clusters": 177, "permits_available": 4, "version": "0.1.0" }
```

| Reading | Means |
|---|---|
| `permits_available` = ceiling | idle |
| `permits_available` = 0, requests completing | at capacity, working |
| `permits_available` = 0, nothing completing | wedged — check the database |
| reads answer, searches wait | by design: reads have slots of their own (`READ_CONCURRENCY`), and this field counts the searches' |
| no response at all | still in startup, or refused to serve; read the logs |

All logs go to **stderr**, one line per event. Startup prints the corpus id, model,
width, pooling, cluster count and concurrency ceiling. The connection string is never
logged: it carries a password and an engine log is the one thing people paste into
tickets without thinking.

---

## 3. What the refusals mean

Vera fails closed by design. Each of these is the system working, not breaking.

| At startup | Cause | Fix |
|---|---|---|
| `DATABASE_URL is not set` | required variable missing | see `.env.example` |
| `MAX_CONCURRENCY="four" is not a valid positive integer` | unparseable value | the bad value is echoed back; fix it |
| `corpus … engine …` mismatch | the endpoint serves a different model than the corpus declares | point at the right endpoint, or re-embed |
| canary below threshold | the endpoint serves *different weights* under the same name | check pooling, dtype and the mounted model |
| vocabulary load failure | `BM25_VOCAB` missing or from another run | mount the vocabulary built with this corpus |

| While serving | Status | Means |
|---|---|---|
| `503` + `Retry-After: 1` | at capacity | never attempted — retry is safe |
| `200` with `success: false` | a tool-level error | the `hint` says what to do |
| `200` with empty `results`, `detected_domain: null` | below the domain gate | the query does not belong to this corpus |

! The last one is not a failure. A confidently wrong domain is worse than an honest
"nothing matched", and the difference between them is invisible downstream if the
engine guesses.

---

## 4. Exposing it

The engine has no auth, no TLS and no CORS, and `docker-compose.yml` binds it to
`127.0.0.1`. That is deliberate: it is infrastructure an agent calls over a private
network.

To reach it from elsewhere, put a reverse proxy in front that terminates TLS and
authenticates, and leave the engine on loopback. Do not change `ENGINE_BIND` to
`0.0.0.0` as a shortcut — the corpus and every provenance link in it become public the
moment you do.

The database is bound to loopback for the same reason.

---

## 5. Changing a dial

Everything in `CONFIGURATION.md` is an environment variable, so a change is a restart,
not a rebuild:

```bash
docker compose up -d --force-recreate engine
```

Two of them change **what the server returns** and must be re-measured, not guessed:

- `CLUSTERS_PROBED` — recall against latency.
- the three fusion weights — properties of the corpus, refitted after every re-chunk.

`CLUSTER_BATCH` is the exception: it changes latency and peak RAM but **not** what the
server returns, because windowing changes how many clusters one statement covers, never
which ones are probed. Re-measure memory when you change it, ✗ recall — and change the
container's memory limit in the same edit (`ARCHITECTURE.md` §4).

! That neutrality is a property of the code, not of the idea. One `LIMIT` cannot be
per-partition, so a window of `m` clusters has to ask for `m × PER_CLUSTER_K` or it
returns a fraction of what those clusters yield separately — a memory dial quietly
becoming a recall dial. At the shipped defaults it would not show, because `PER_ARM_K`
equals `PER_CLUSTER_K` and both spellings truncate to the same rows; it appears as soon
as someone raises `PER_ARM_K`. So it is asserted rather than assumed:

```bash
cargo test -p store -- --ignored batching_clusters_does_not_change_which_rows_win
```

Run `dev_tools/eval/harness/e2e.py` against the running server before and after. It scores
through the shipped binary, which is the only way to know what the *server* does — an
offline harness that reimplements fusion measures itself.

```bash
VERA_HTTP=http://localhost:8081 python dev_tools/eval/harness/e2e.py
```

---

## 5b. Leave `DTYPE=float32`, and give the embedder 3 GB

`float32` is the default in `docker/Dockerfile.embed` and
`docker-compose.yml`. Do not narrow it to save memory.

| | embed call | p50 end to end | `anon` |
|---|---|---|---|
| `float32` | **333 ms** | **2,998 ms** | 2,553 MB |
| `bfloat16` | 7,483 ms | 10,251 ms | 296 MB |
| `float16` | 9,285 ms | — | 1,409 MB |

**A narrow dtype trades 2.3 GB for a 22× slowdown.** PyTorch has no optimised
bf16/fp16 kernels on CPU and upcasts per operation. On any box with 3 GB to
spare this is not a trade worth making — and `float32` is additionally the space
this corpus was embedded in.

! **`QUANTIZE=1` is refused by the canary.** `qint8` over `nn.Linear` really is
180 ms, and it really does change the vector space: cosine **0.6356** against the
required 0.9800. The engine will not start. The fp16 variant's apparent 4 ms is
an HTTP 500. Do not reach for it.

! `corpus_meta` does not record dtype, although the embed server calls it part
of the contract. Nothing declares which dtype a corpus was built with; the canary
catches a mismatch empirically, which is how both quantized configurations above
were caught. Closing that gap starts in Ravel.

---

## 5c. Turning on the BM25 index

```bash
docker compose build db && docker compose up -d db
psql "$DATABASE_URL" -v ON_ERROR_STOP=1 -f migrations/0004_bm25_index.sql
docker compose restart engine     # has_bm25 is cached for the process's life
```

95 s on a 5.1M-row corpus. A corpus prepared by Ravel's `db prepare` has it already. The
engine picks the index up on restart and needs no configuration change.

! **`shared_preload_libraries` is the trap.** `pg_search` must be preloaded. The
image writes it into `postgresql.conf.sample`, which only reaches a cluster
`initdb` creates — an **existing** `pgdata` volume never sees it, and
`CREATE EXTENSION` then fails with a message about preloading that reads like a
broken package. Both compose files pass `-c shared_preload_libraries=pg_search`
explicitly for exactly this case.

! A compose `command:` **replaces** the base file's rather than merging, so the
VPS overlay repeats every flag. Dropping one there breaks only the overlay.

! Reversible. `DROP INDEX chunks_bm25` and restart: `has_bm25` probes false and
the `sparsevec` fallback answers again, more slowly and with the same rows.

---

## 6. Upgrading the corpus

A new corpus is a new set of vectors, a new vocabulary and new centroids, and all three
move together:

1. Build it offline (`dev_tools/`).
2. Point `BM25_VOCAB` at the vocabulary built **with that corpus**. Sparse vectors are
   indexed by vocabulary position; another run's vocabulary compares unrelated
   dimensions and returns plausible nonsense rather than failing.
3. Refit the fusion weights against the new corpus.
4. Restart. The canary re-verifies the vector space on the way up.

---

## 7. Backups

The only state is the `pgdata` volume. Everything else — engine, embedder, centroids in
memory — is reconstructible from it plus the images.

```bash
docker compose stop engine
docker exec vera-db pg_dump -U "$POSTGRES_USER" -Fc "$POSTGRES_DB" > vera.dump
docker compose start engine
```

Stopping the engine first is not required for correctness — the query path never
writes — but it keeps the dump from competing with live scans for the two cores.

Back up the BM25 vocabulary alongside the dump. A corpus without its vocabulary cannot
serve the sparse arm, and it is a small file that lives outside the database.
