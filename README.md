# Vera

**Truth from sources.** An MCP retrieval server: routed, hybrid search over large legal
and government corpora that returns ranked, **source-cited** results for an AI agent to
summarize and a human to verify.

Runs on **2 vCPU / 8 GB** with no GPU on the query path. One engine serves 13 jurisdictions
and 5.1M chunks today, and one corpus has been served at 20.6M rows. Every number below
is measured; see [docs/operations/HARDWARE.md](docs/operations/HARDWARE.md).

---

## What it does

Given a question, Vera embeds it and asks every corpus's gate whether it holds the
question. It searches the corpus that does, or several when the question names them or
asks for all. Inside a corpus it routes to the few clusters that matter, runs dense, BM25,
exact-identifier and region arms, fuses them over ranks and orders the pool. Each result
comes back with a snippet, its scores, its corpus and its **provenance** (source document
and locator, as recorded at ingest).

The agent writes the summary. Vera supplies the evidence and the citation. The agent never
picks a corpus; the engine decides, and returns nothing rather than guess.

## What it is not

- Not an assistant. It never calls an LLM, never summarizes, never reranks with a model.
- Not generative. It surfaces what exists and returns the receipt.

## Current state · 2026-12-05

Database `std`: 13 corpora built by [Ravel](https://github.com/azzindani/Ravel), one schema
each. Indonesia, France, US Federal Register, Spain, Japan, EU, US CFR, UK, Taiwan, Canada,
Germany, Norway, Hong Kong: **5,127,705 chunks**, 64 GB.

| 1,288 questions over 8 corpora, 156 off-topic | |
|---|---|
| Recall @5 / @10 / @15 / @20 / @25, routed | **68.9 / 78.3 / 81.7 / 83.2 / 87.3** (MRR 0.549) |
| same, blind (all 13 corpora behind every question) | 66.8 / 75.5 / 79.1 / 80.7 / 81.4 |
| right corpus chosen | 1,249 / 1,288 |
| off-topic refused | 74 / 156 |
| p50 / p95, 1 client · throughput, 4 clients | 2,381 / 3,518 ms · 0.83 q/s (unpinned) |
| engine resident | 74 MB |

The target is 95% at @25 ([docs/project/ROADMAP.md](docs/project/ROADMAP.md)).

### One corpus at scale

Indonesia's 1.7M-chunk corpus and replicas of it, the whole stack pinned to two cores and
8 GB (`docker-compose.vps.yml`). Replica latency and memory are real; their recall is not
measured.

| | 1.7M (real) | 5.1M | 10.3M | 20.6M |
|---|---|---|---|---|
| p50 cold / warm | 556 / 430 ms | 530 / 430 ms | 604 / 480 ms | 676 / 613 ms |
| throughput, 4 clients | 2.7 q/s | 2.7 q/s | 2.7 q/s | 2.4 q/s |
| engine memory | 30 MB | 56 MB | 105 MB | 184 MB · **15 MB** with two-level routing |

Nothing was OOM-killed at any size. Past the concurrency ceiling, load is refused with
`503` + `Retry-After` and never queued.

### Public benchmark · BEIR, against pgvector and Qdrant

The same chunks and query vectors (Qwen3-Embedding-0.6B) for every engine, nothing tuned on
BEIR ([docs/eval/BEIR.md](docs/eval/BEIR.md)).

| nDCG@10 | SciFact | NFCorpus | FiQA |
|---|---|---|---|
| **Vera, hybrid** | **0.718** | **0.368** | 0.428 |
| pgvector HNSW | 0.692 | 0.365 | 0.463 |
| Qdrant, dense | 0.694 | 0.368 | **0.470** |
| Qdrant, hybrid (RRF) | 0.709 | 0.359 | 0.411 |
| BM25 alone | 0.661 | 0.307 | 0.239 |

Vera ranks best on SciFact, ties on NFCorpus and loses on FiQA: routing costs 1.5 points
there and a weak BM25 arm fused at a fixed weight 2.7. Latency is not compared fairly:
Vera's ~370 ms is mostly the CPU query embedding, and the others were timed on precomputed
vectors.

## Run it

```bash
cp .env.example .env      # DATABASE_URL, EMBED_ENDPOINT, DOMAINS_FILE …
docker compose up -d
curl -s 127.0.0.1:8081/health
```

Under the target profile:

```bash
docker compose -f docker-compose.yml -f docker-compose.vps.yml up -d
```

Configuration is environment-driven and validated at startup
([docs/operations/CONFIGURATION.md](docs/operations/CONFIGURATION.md)).

## Architecture at a glance

- **Engine**: stateless Rust MCP server, stdio and HTTP. Holds only centroids.
- **Domains**: a corpus each, a Postgres schema each, a calibrated gate each. One query is
  searched in one domain, or in several merged by dense cosine or grouped by corpus.
- **Store**: PostgreSQL with pgvector (`halfvec`), pg_search (BM25) and RUM. No global ANN
  index: routing prunes, and vectors are stored in cluster order so a probe reads
  contiguous pages.
- **Embedding**: one model, both ends. The corpus declares its space, and a startup canary
  refuses to serve a provider that does not reproduce it.
- **Fusion and scoring**: RRF over ranks, then a relevance floor and declared metadata
  factors. A revoked regulation never outranks the one that revoked it.

[docs/design/ARCHITECTURE.md](docs/design/ARCHITECTURE.md) has the whole engine on one screen.

## Layout

```
crates/          the engine · contract, embed, store, engine, mcp
config/          domains, algorithms and vocabularies, mounted read-only
migrations/      post-ingest SQL, applied by hand
docker/          images for the engine, the database and the embedder
docs/            how the running system works (docs/README.md is the index)
dev_tools/       offline: eval, clustering, embedding server, fixtures
```

`dev_tools/` never runs on the query path ([dev_tools/README.md](dev_tools/README.md)).

## Where the corpus comes from · [Ravel](https://github.com/azzindani/Ravel)

Vera serves corpora; it does not build them. That half is
**[azzindani/Ravel](https://github.com/azzindani/Ravel)**, the offline corpus compiler.

```
Ravel (offline, GPU, transient)              Vera (online, CPU, always-on)
─────────────────────────────────            ─────────────────────────────
sources → bundle → Postgres schema  ───────► query → gate → route → search → cite
    owns the schema                              reads the schema
```

The seam is the **`corpus_meta` row**. Ravel writes the schema and stamps the bundle's
manifest (model, width, pooling, instruction, chunker version, source hashes, the
calibrated gate) into it. Vera reads it at startup and builds its embedder to match; the
canary refuses a space it cannot reproduce. **Ravel takes precedence on the schema**: a
change starts there.

Family: Folio · Pipeline · Sift · **Vera** · Ravel.

## Licence

MIT.
