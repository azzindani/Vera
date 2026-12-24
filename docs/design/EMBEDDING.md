# EMBEDDING.md

The vector space, and the machinery that keeps the corpus and the query inside the
same one.

---

## 1. The rule

**Same model, same version, same pooling, same normalization, same instruction —
both ends.**

A space mismatch produces no error. The vectors still normalize, the rankings still
look plausible, and the results are quietly wrong. It is the only failure mode in Vera
that costs nothing to create and is expensive to detect, which is why three separate
mechanisms defend it.

---

## 2. The corpus declares the space

The engine does **not** compile in a model name or a dimension. `corpus_meta` carries
them, and the engine builds its provider to match:

| Column | Used for |
|---|---|
| `dense_model` | the model the provider must claim to serve |
| `dense_dim` | the width every returned vector is checked against |
| `dense_pooling` | recorded so a mismatch is diagnosable |
| `dense_normalize` | as above |
| `dense_instruction` | prepended to queries, if the corpus was built with one |

! `dense_instruction` is applied to **queries only**, and only if the corpus recorded
one. Qwen3-Embedding is instruction-aware: an instruction on one side and not the other
puts the two in different spaces. Only the corpus knows which convention it was built
under, so only the corpus gets to say. Every corpus in `std` declares Ravel's `prefix`
style with the query instruction "Given a legal or regulatory question, retrieve passages
that answer it", and no document instruction.

### 2.1 Two `corpus_meta` schemas

The instruction is stored two ways, and `SearchOps::corpus_meta` reads both with one query
(`to_jsonb(corpus_meta) ->> 'col'`, so a missing column is NULL rather than an error):

| Schema | Columns | Resulting query prefix |
|---|---|---|
| Older | `dense_instruction` | that string, unchanged |
| Ravel | `dense_instruction_style`, `dense_query_instruction` (and `dense_doc_instruction`) | `none` → no prefix · `prefix` → `Instruct: {query_instruction}\nQuery: ` when the instruction is non-empty, else none · `chat_system` → **refused** |

! The Ravel form must produce Ravel's `render_query` byte for byte
(`f"Instruct: {instruction}\nQuery: {text}"`, with the space after `Query:`): a different
string is a different vector. `chat_system` is refused because this engine embeds through a
plain-text endpoint and cannot send a system turn; dropping it silently would put queries in
another space. `store::query_prefix` is the one place this is decided.

The `sparse_*` columns are nullable in Ravel's schema (a corpus without a sparse arm records
none) and are read as optional, so a missing sparse side does not stop startup. The BM25
vocabulary file the engine loads (`BM25_VOCAB`) is a separate requirement.

This is why `embed::validate_against` takes the expected model and width as arguments
rather than reading a constant. A constant could only ever encode the model the author
expected; the rule that matters is that query and corpus agree.

---

## 3. Three defences, in order

**Name check.** `CorpusMeta::ensure_compatible` compares the declared model and width
against the provider's. Cheap, and catches a misconfigured endpoint.

**Width check.** Every vector the provider returns is validated at the boundary. A
truncated or wrong-width vector is rejected there, not deep inside routing.

**The canary.** At startup the engine picks a stored chunk, re-embeds its own text
through the configured endpoint, and compares against the vector ingestion stored for
it. Below `CANARY_MIN_COSINE` (default 0.98) it refuses to serve.

A corpus that ships a reference (`corpus_canary`, stamped from the Ravel bundle's
`reference.txt` and `reference.npy` by Ravel's `ravel db prepare`) is checked against
that instead: the reference sentence goes through the corpus's own query prefix and the
provider, and must land on the recorded vector. The chunk-body check cannot hold a bar for
a corpus whose documents were embedded behind a header (0.84 correct, 0.73 wrong).

! Only the canary tests the actual space. The first two compare strings and integers;
an endpoint serving different weights under the same name passes both and fails here.
That is the whole reason it exists.

`halfvec` storage puts an exact round-trip near 0.999 rather than 1.0 — fp16 rounding,
not drift. A genuinely different model scores far below 0.98, so the threshold
separates "same space" from "different space" with room to spare. There is no code path
that skips it.

---

## 4. The model and the two embedders

**Qwen3-Embedding-0.6B**, 1024 dimensions, last-token pooling, normalised, stored as
`halfvec`. All 20 corpora in `std` declare it, so the engine embeds a query once for all.

- **Corpus side: Ravel**, offline, on a GPU through vLLM (`Ravel/docs/pipeline/EMBEDDING.md`).
  Each bundle carries a reference sentence and its vector, and Ravel's own verification
  checks the served endpoint against it before a single chunk is embedded.
- **Query side: `vera-embed`** (`docker/Dockerfile.embed`, `dev_tools/pre_embed/server.py`),
  transformers on CPU, `DTYPE=float32`. Three exact speed-ups, each measured not to move a
  vector (cosine 1.000000): the instruction prefix's keys and values computed once
  (`PREFIX_CACHE`), the token table held narrow (`NARROW_EMBEDDINGS`), and an LRU of the
  last 1,024 questions (`QUERY_CACHE`). Startup canary on `std`: **1.00000** in every domain.

No external embedding API, no API key anywhere in the query path. The embedder image is
pinned by tag, never `:latest`: the container defines the query side of the space.

---

## 5. What the canary cannot prove

The canary asks whether query and corpus are in the **same** space. It cannot ask whether
the space is **right**. Vera's first corpus proved it: embedded by a backend whose output
did not match the model's reference implementation, it passed its canary at 0.99998 for
months while the dense arm ranked the right clause at median 1,316 and contributed 0% of
Recall@5. Both sides agreed, and both were wrong. Only a retrieval measurement against an
independent implementation of the same model exposed it (`dense_probe.py`: Recall@5 2.6% in
the stored space, 79.5% in the reference one). The corpus was re-embedded on 2026-09-19 and
the dense arm became the strongest arm.

Two rules follow, and both now live in Ravel: a corpus is embedded by an implementation whose
space is checked against the reference before the run (Ravel's `verify-backend`), and every
bundle ships the reference vector the engine's canary checks (§3).

! Dense recall falls as the field grows: 76.9% at @5 against an 11K pool, 74.4% at 103K,
69.2% at 355K (39 questions, flat scan). A small-pool probe does not predict production.

---

## 6. The space is wider than it needs to be · 512 costs nothing

Qwen3-Embedding is trained with Matryoshka representation learning, so the first
`N` dimensions of a vector are independently meaningful. Truncating and
renormalising is therefore pure SQL — `l2_normalize(subvector(dense, 1, N))` — with
no GPU and no re-embedding. Measured against the eval set, flat scan, full corpus
(`python dev_tools/eval/studies/mrl_recall.py`, 39 queries with resolvable targets):

| dims | stored | @5 | @10 | @20 | @50 |
|---|---|---|---|---|---|
| **1024** (served) | 696 MB | 69.2% | 82.1% | 82.1% | 89.7% |
| **512** | 349 MB | 69.2% | 82.1% | **84.6%** | 89.7% |
| 256 | 176 MB | 69.2% | 71.8% | 74.4% | 87.2% |

**512 is free.** Identical at @5, @10 and @50, and 2.6 points *better* at @20 — the
width a calling agent is actually handed. 256 is not: it loses 10.3 points at @10
and 7.7 at @20, precisely where it would hurt.

Measured at 355K. Halving the width halves `chunk_vectors`, the table every probe reads:
2.7 KB a row today (`HARDWARE.md` §4).

! **Designed, ✗ built.** A corpus at 512 is Ravel's to declare (`corpus_meta.dense_dim`),
with centroids fitted in that space. The one piece that needs engine code: the provider
returns 1024, so the engine must truncate and renormalise the **query** to the declared
width before `validate_against` checks it, exactly as the corpus was. Half a Matryoshka
operation is a different space (§1), so this is a correctness requirement.

**A short copy that only shortlists** (`dev_tools/eval/studies/short_vectors.py`, `std`, 9.8M chunks, 2026-12-25). 77-87% of what a
search reads are the full vectors (three questions, `search_reads.py`). Here a short copy picks the candidates and their full vectors
give the order, so the only loss is what the shortlist leaves out. 66 questions, 40 of them human, each in its own domain's 12 clusters:

| copy | size | the best passage is in the first 20 / 60 / 120 | the best 60 are in the first 120 / 240 / 480 |
|---|---|---|---|
| 512 dimensions | 1/2 | 100 / 100 / 100% | 95.4 / 99.4 / 100% |
| 256 dimensions | 1/4 | 97.0 / 97.0 / 98.5% | 81.8 / 92.7 / 97.6% |
| 128 dimensions | 1/8 | 90.9 / 92.4 / 97.0% | 69.1 / 82.2 / 91.0% |
| **one bit a dimension** | **1/16** | 95.5 / **100 / 100%** | 81.5 / 92.8 / 98.0% |

One bit beats 128 dimensions at half the size. A **gate** asks only for the best passage, and gates are most of the reading. In
its own domain a question's best passage was among the first 60 for all 66; in the 17 others, which the gates are compared on,
60 is too few. 26 other questions, 18 gates each, twelve clusters:

| shortlist | the same cosine, of 468 | worst gap | pages a gate |
|---|---|---|---|
| 60 | 436 | 0.036 | 888 |
| 120 | 453 | 0.036 | 1,120 |
| **240** | **463** | 0.009 | 1,600 |
| 480 | 466 | 0.002 | 2,560 |

`GATE_SHORTLIST` counts them by the cluster: 20, so that a first look at one cluster reads 20 and a full gate 240. The copy is
`chunk_bits` (`migrations/0012_chunk_bits.sql`): 2.0 GB for `std`, beside 25.5 GB. A search then reads 272 MB, ✗ 613 (six questions in six
languages, `search_reads.py`), and recall is the same at every cut-off on 2,078 questions (`EVAL.md` §3); `std` serves it. 

The **arm** of a domain that is searched returns its best 20 (`PER_ARM_K`), and wants a longer list. 24 questions, their own domain:

| shortlist | of the best 10 / 30, held | pages |
|---|---|---|
| none: every full vector | 100 / 100% | 7,857 |
| 240 | 97.9 / 95.3% | 1,609 |
| 480 | 99.2 / 98.1% | 2,570 |
| **720** (`DENSE_SHORTLIST=60` a cluster) | 99.2 / 99.0% | 3,530 |
| 960 | 99.2 / 99.3% | 4,490 |

Of 287 questions 266 returned the very same at 480 and 278 at 720, and every cut-off was the same for both. 720 is served: on 2,078 questions
none crossed a cut-off and six changed rank (`EVAL.md` §3), for 255 → 145 MB read a search.

! The `dense_512` and `dense_256` columns this was measured from have been
**dropped**. The measurement is the asset; the columns were 525 MB of page cache
serving no query, and either is one statement to regenerate. Do not keep an
experiment resident to avoid re-running it.

! Measured at `LIMIT 50` on a flat scan, so it isolates truncation from routing.
Centroids are 1024-d and would need rebuilding per width; mixing that in would
measure a clustering change instead.

---

## 7. Reranker

Not used. RRF is the ranking mechanism. A cross-encoder reranker would put a model back
on the query path — a round-trip per request, a second set of weights to keep
consistent, and a dependency the lightweight design exists to avoid. It stays out until
the eval set shows fusion is the binding constraint.

---

## 8. Reproducing a corpus from its source

A corpus is a pure function of its sources and Ravel's code. Ravel records the source
hashes, chunker and model in the bundle's manifest, which it stamps into `corpus_meta`, and
`ravel build` remakes the bundle from them (`Ravel/docs/pipeline/EMBED_VERIFICATION.md`).
Vera reads that row and nothing else about the space.
