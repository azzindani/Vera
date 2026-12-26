# Vera

**Truth from sources.** An MCP retrieval server: routed, hybrid search over large legal
and government corpora that returns ranked, **source-cited** results for an AI agent to
summarize and a human to verify.

Runs on **2 vCPU / 8 GB** with no GPU on the query path. One engine serves 15 jurisdictions
and 11.1M chunks today, and one corpus has been served at 20.6M rows. Every number below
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

## Current state · 2026-12-27

Database `std`: 33 corpora built by [Ravel](https://github.com/azzindani/Ravel), one schema
each. Legislation of Indonesia, France, Spain, Japan, the EU, the UK, Taiwan, Austria, Canada, Germany,
Norway, Hong Kong, Finland and Sweden; the US Code, Constitution, CFR and Federal Register; the EU treaties; the tax authorities' own guidance in France, the UK and the US; the UK's visa rules and tax treaties; the Hague Conventions, the WTO agreements and the Basel Framework; France's official journal, collective
agreements and CNIL decisions; French and EU case law; the minutes of
Japan's Diet. **11.1M chunks**, 159 GB.

| Recall, one search as an agent asks it | @5 | @10 | @15 | @20 | @25 |
|---|---|---|---|---|---|
| 1,897 questions for one article, 13 corpora | 74.9 | 83.8 | 88.4 | 90.6 | **92.3** |
| 181 situations in a person's own words | 70.2 | 82.9 | 87.8 | 90.6 | **91.2** |

| | |
|---|---|
| an agent working through Vera cites | **86.9%** of the 283 provisions the 181 answers rest on |
| and quotes them | 513 of 513 passages word for word (20 cases with a follow-up, on 2 vCPU / 8 GB) |
| and concludes | the main conclusion holds in 40 of 40 answers, 37 with nothing to add (the same 20 cases, read by a model, ✗ a lawyer) |
| off-topic questions refused | 177 / 236 |
| p50 / p95, 1 client, 2 vCPU / 8 GB | the question alone 1.5 / 1.9 s on a quiet machine (21 corpora, 145 MB read a search); with an agent's rewordings, 26 corpora and a busy machine 6.2 / 10.7 s, 414 MB; 8.1 / 13.0 s beside programs on every core, when it still read 600 MB (919 / 1,140 ms on the whole workstation) |
| engine resident | 120 MB |

The recall is the same on 2 vCPU / 8 GB as on the whole workstation. How each was measured: [docs/eval/EVAL.md](docs/eval/EVAL.md), [docs/eval/HUMAN.md](docs/eval/HUMAN.md). The target is 95% at @25 ([docs/project/ROADMAP.md](docs/project/ROADMAP.md)).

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
- **Domains**: a corpus each, a Postgres schema each, a gate each. One query is
  searched in one domain, or in several merged by dense cosine or grouped by corpus.
- **Store**: PostgreSQL with pgvector (`halfvec`), pg_search (BM25). No global ANN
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
