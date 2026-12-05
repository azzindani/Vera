# ROADMAP.md — where Vera stands, and what is next

> Every target is measured through the deployed engine with `dev_tools/eval/eval_corpus.py`
> (`EVAL.md` §1), Recall reported at @5 / @10 / @15 / @20 / @25. A target counts as reached
> only on questions nothing was tuned on: a holdout split or a fresh set.

---

## Where it stands · 2026-12-05

| | now |
|---|---|
| served | database `std`: 13 domains, 5,127,705 chunks, one engine (`ARCHITECTURE.md` §6) |
| Recall @5 / @10 / @15 / @20 / @25, routed, 8 sets, 1,288 questions | **68.9 / 78.3 / 81.7 / 83.2 / 87.3**, MRR 0.549 |
| same, blind: all 13 domains behind every question | 66.8 / 75.5 / 79.1 / 80.7 / 81.4 |
| best and worst set at @25, routed | Norway 95.1 · Germany 94.2 · France 72.0 · US CFR 79.1 |
| right domain chosen | 1,249 / 1,288 |
| off-topic refused, real questions refused | 74 / 156 · none in any training split |
| latency on `std`, unpinned, 1 client · 4 clients | p50 2,381 ms · 0.83 q/s (`HARDWARE.md` §2) |
| engine resident | 74 MB |

Per set: `SCALING.md` §4 and §5.

---

## Built, and what each was worth

Measured on Indonesia's 1.7M corpus unless named. The holdout is in brackets.

| lever | effect |
|---|---|
| **named references**: the query's regulation, tier, region and article parsed (`identifier.rs`), the named article promoted to rank 1, routing bypassed | named article at rank 1: 31.4% → **100%** (51/51) [15/15]; named regulation at rank 1: 54.9% → 100% |
| **foreign jurisdictions**: a question naming a jurisdiction the corpus declares foreign is refused unless a retrieved text names it too (`corpus_meta.gate.foreign`) | off-topic refused 58% → 70%, no real question refused |
| **region arm**: BM25 inside the region a question names | the region misses that no arm found within 100 |
| **inside the regulation, definitions, explanations**: a named regulation's chunks nearest the question; the definitions article for a "what is" question; an explanation (*penjelasan*) never cited as its article | with the revoker lift below: Recall@5 / @10 / MRR **65.5 / 75.6 / 0.526** (2026-11-19) |
| **revoker lift**: the regulation that revoked a candidate is lifted above it (`SCORING.md` §11) | Recall@10 75.8 → 78.5% [72.0 → 75.6%] |
| **rewordings**: the agent sends up to 3 rewordings, or a hypothetical answer (HyDE), each searched and fused | with one hypothetical answer: [78.0 / 85.1 / 0.618] |
| **embedder**: instruction prefix cached, token table narrowed, an LRU of 1,024 questions | 1 client warm p50 445 → 321-349 ms; 4 clients 2.85 → 3.67-3.84 q/s, pinned, 1.7M; vectors unchanged (cosine 1.000000) |
| **domains**: a schema per corpus, per-domain calibrated gates, selection by nearest chunk | all 8 sets 58.6 → 87.3 at @25 once the gates were calibrated |
| **several domains per query**: named jurisdictions, a margin, `dense` or `grouped` merge | comparison across jurisdictions; blind search measured (`SCALING.md` §5) |

Dropped, with the reason kept where they were measured: viewpoints and consensus, tiered
effort (`SCORING.md` §5-6), the text arm by default (one case of Recall@5 for 2-4 s), a
region-scoped dense arm (30-41 s cold), int8 embedding (moves the space below the canary),
batching concurrent embeddings (7% saved, 14% lost to serialising).

---

## Next, in order

1. **Recall@25 ≥ 95% on fresh questions, on the newest corpus.** Today 87.3 over all sets,
   routed. Two sets are there (Norway, Germany). The gap is France (72.0, retrieval: the
   right domain 123/125), US CFR (79.1, selection: 21 questions go to US FR) and Indonesia
   (88.5). Blind rewordings lifted six sets 87.7 → 91.0 before `std` (`dev_tools/eval/README.md`);
   re-measure them on `std` first.
2. **The cross-domain merge.** Blind search loses 5.9 points at @25, and 84 of its 101 lost
   hits were found by their own domain and pushed out by other corpora's chunks
   (`SCALING.md` §5). Target: blind within 2 points of routed.
3. **Every domain measured.** Question sets and calibrated gates for eu_lex,
   uk_legislation, tw_law and hk_elegislation; the US FR set into `std_all`.
4. **Scoring tables in the Ravel 1.0 bundles.** `std` ranks every domain without a metadata
   prior, because no bundle declares authority or structural tables yet (`SCORING.md` §8).
5. **10M chunks in `std`**, legal and government records broadly (case law, gazettes,
   collective agreements), built by Ravel one corpus at a time. Then routing recall and BM25
   at a real 10M (`SCALING.md` §6).
6. **`std` latency on 2 pinned vCPU**, and the 13 gates' share of it.
7. **Labels reviewed by a domain expert**: `review-001.csv` (120 cases) is open, 0 reviewed.

---

## Guardrails · every change

- A held-out or fresh score does not get worse beyond one case per 100, overall or for any
  set.
- BEIR (`BEIR.md`) with `literal` does not drop more than 1 point on any set: a gain that
  works only on our own labels is a fit.
- No accuracy change costs more than +10% warm p50.
- The engine never calls a model to rank (principle 1). Accuracy comes from retrieval,
  structure, metadata and what the agent sends.
