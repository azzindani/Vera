# dev_tools

Everything that runs **off** the query path: building a corpus, clustering it, scoring
it, and seeding fixtures.

! None of this ships. The deployed system is the engine and the database; these are the
operator's tools for producing what the engine serves. They are Python because the
libraries are — GPU transformers, PDF extraction, k-means — and they run on the
operator's own hardware, not on the VPS.

---

## Layout

```
pre_embed/       the query embedder (server.py) and the original ingest path the fixtures use
cluster_maint/   k-means over the dense vectors; layer-2 centroids
eval/            the harness that gates retrieval quality (eval/README.md)
fixtures/        a ~30-row corpus so integration tests can run in CI
check_docs.py    every path and link in the docs resolves (CI)
check_compose.py the 2 vCPU stack states every setting docker-compose.yml serves (CI)
```

| Doc | |
|---|---|
| [PRE_EMBEDDING.md](PRE_EMBEDDING.md) | the query embedder: what it serves, its switches, what it was measured at |
| [eval/README.md](eval/README.md) | every eval script and question set, by what it is for |
| [CLUSTER_MAINTENANCE.md](CLUSTER_MAINTENANCE.md) | cluster drift, and the design for handling it |
| [../docs/eval/EVAL.md](../docs/eval/EVAL.md) | what the eval measures and what it gates |

---

## Deploying a Ravel bundle

There is no Vera pipeline for this. A corpus built by [Ravel](https://github.com/azzindani/Ravel)
arrives as a sealed bundle, and Ravel's own process makes it a domain: a schema of its own
in the serving database, beside the live ones.

```bash
ravel db prepare <bundle dir> --dsn "host=... dbname=std user=vera options=-csearch_path=<corpus>,public"
ravel db calibrate <corpus> --queries dev_tools/eval/sets/calibration/<corpus>.train.json --dsn "..."
```

`db prepare` fits the clusters (and their parents past 256), loads each row with its cluster,
writes `chunk_vectors` in cluster order, applies the provenance guard and the BM25 and RUM
indexes, records the canary, and reports ready only when the database says so. `db calibrate`
measures the gate's floor on the corpus's own training questions and records it in its
`corpus_meta`; an uncalibrated domain keeps the default floor and refuses real questions
(`SCALING.md` §4). Then add the domain to `config/domains.std.json` and restart the engine.
Full description: Ravel's `docs/pipeline/DATABASE.md`.

! **The canary comes from the bundle.** The bundle's reference sentence, embedded through
the same query path on both sides, is held to 0.98 (`docs/design/EMBEDDING.md` §3).

---

## Clustering

```bash
python cluster_maint/kmeans.py
python cluster_maint/eval_routing.py
```

Spherical k-means, not Euclidean: the vectors are L2-normalised, so cosine similarity
*is* the dot product and centroids must be renormalised after each update. Plain
Lloyd's on normalised vectors quietly optimises the wrong objective.

Cluster count is a config value, not a constant: about 2,000 rows per cluster, so `k`
grows with the corpus and a probe reads the same number of rows at any size. Ravel's
`db prepare` fits the clusters of every corpus it loads; these scripts are for measuring
and refitting a served one.

numpy only, no sklearn. The recipe is short enough to own outright, and owning it means
the assignment rule is inspectable rather than a library default.

---

## Scoring

One corpus, served and scored from what git holds: `python eval/eval_corpus.py <corpus>`
(`EVAL.md` §1). Underneath it:

```bash
VERA_HTTP=http://localhost:8081 python eval/e2e.py    # the deployed server
VERA_EXE=./target/release/vera-mcp python eval/e2e.py # a local binary over stdio
```

`e2e.py` is the gate. It drives the shipped binary, so it measures the same weights, the
same domain gate and the same contract a client gets.

`run.py` scores the **arms** — it reimplements fusion in Python with equal weights. It
is useful for arm-level experiments and it is not the gate. The two disagreeing is the
bug `e2e.py` exists to catch, and it has caught one: `run.py` reported 50.0% while the
server delivered 38.6%, because the engine's text weight was 0.0 and nothing was
measuring the engine.

```bash
VERA_HTTP=http://localhost:8081 python eval/cluster_batch_sweep.py
```

`cluster_batch_sweep.py` measures the one knob the eval cannot decide. It restarts the
engine at each `CLUSTER_BATCH`, clones the container's own image, env, mounts and limits
so it measures the deployment rather than a hand-written `docker run`, and reports p50 /
p95 against the cgroup's `memory.peak`. It leaves the engine on the last setting, so it
is for a test box, ✗ one serving traffic.

```bash
python eval/pool_depth.py            # needs only the database
```

`pool_depth.py` answers a different question from either: not "did the answer rank?" but
"was the answer retrieved at all?". It runs the text arm alone straight against Postgres,
so it needs **no embedder and no GPU**, and it is the cheapest check in the repo —
useful whenever a change to chunking or the corpus might have moved what is reachable.
Results in [../docs/eval/EVAL.md](../docs/eval/EVAL.md) §4.

---

## Fixtures

```bash
python fixtures/seed.py
```

Builds a ~33-row corpus in seconds so the `#[ignore]`d integration tests can run in CI.
"Needs a database" stops meaning "never runs".

```bash
export DSN="host=localhost port=5432 dbname=vera_fx user=vera password=vera"

DATABASE_URL="$DSN" python fixtures/seed.py          # seed (writes seed.dense.json)
DATABASE_URL="$DSN" cargo test -p store -- --ignored     # the SQL layer   · 14 tests
VERA_FX_DSN="$DSN" cargo test -p vera-mcp -- --ignored   # the pipeline    · 16 tests
```

! **The whole pipeline is testable without a GPU, and the startup canary still runs
for real.** The fixture's dense vectors used to come from `random.Random(SEED)` in
sequence, which no other language can reproduce — so the canary, which re-embeds a
stored chunk and checks it lands where ingestion put it, could only be satisfied by a
real embedding server. Everything above the SQL layer was therefore untestable in CI:
routing, the domain gate, fusion, factor scoring, the option surface, the response
contract.

They are now a pure function of `(theme, body)`:

```
dense = normalize(0.95 · unit(theme) + 0.05 · unit(body))
unit(s) = normalize(fnv_vector(s))       # mirrors embed::StubProvider::vector_for
```

`seed.dense.json` records the body → theme map, which is the only thing a provider
cannot derive from the text it is handed. `FixtureProvider` in `crates/mcp/src/pipeline.rs`
reproduces the formula, so `Pipeline::new` passes its canary at cosine 1.000 — **not
bypassed**. A test constructor that skipped the canary would be a hole in invariant 3,
and these tests exist partly to prove the canary works.

! These test **mechanics, ✗ retrieval quality.** The vectors are derived from hashes
and say nothing about meaning. `eval/e2e.py` is the only thing that scores quality.
