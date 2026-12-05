# PRE_EMBEDDING.md — the query embedder

`dev_tools/pre_embed/server.py`, built by `docker/Dockerfile.embed` and run as `vera-embed`:
the one model the query path calls. It embeds questions; corpora are embedded by Ravel.

---

## 1. What it serves

`POST /embed` with `{"inputs": [...]}` returns one vector per text: Qwen3-Embedding-0.6B
through transformers, last-token pooling, L2-normalised. No completions, no other model.
The engine prepends the corpus's declared query instruction before it calls
(`docs/design/EMBEDDING.md` §2), so the server never needs to know which corpus asked.

It reproduces the space every Ravel corpus declares: the startup canary passes at 1.00000
in every domain of `std`.

## 2. Switches

| variable | default | |
|---|---|---|
| `DTYPE` | `float32` | the only dtype that is both fast on CPU and in the corpus's space (`HARDWARE.md` §3) |
| `TORCH_THREADS` | `2` | one per core on the 2-vCPU profile; 1 / 2 / 3 measured, 2 best |
| `PREFIX_CACHE` | `1` | the instruction's keys and values computed once and reused: the model is causal, so they do not depend on the question. Cosine against a full pass 1.000000 |
| `NARROW_EMBEDDINGS` | `1` | the token table held as bfloat16 and widened per row: lossless, because the checkpoint is bfloat16 (checked at load) |
| `QUERY_CACHE` | `1024` | an LRU of question → vector. Exact. Set `0` to measure what a new question costs |
| `SERIAL` | `0` | one forward pass at a time; measured 14% slower, kept off |
| `QUANTIZE` | `0` | qint8 over `nn.Linear`; moves the space (cosine 0.6356) and the canary refuses it |

Measured on 2 pinned cores at 1.7M (`load_test.py`): the prefix cache took one-client p50
from 445 to 331 ms and four-client throughput from 2.85 to 3.86 q/s; a cache hit is 88 ms.

## 3. The rest of `pre_embed/`

The original ingest path (`ingest.py`, `chunking.py`, `sparse.py`, `reembed.py`) predates
Ravel and is kept because the fixtures and a few eval tools import it. A corpus is not built
with it. The benchmarks (`bench_prefix.py`, `bench_quant.py`, `bench_batch.py`) are how each
switch above was measured.
