# ROADMAP.md — where Vera stands, and what is next

> Every target is measured through the deployed engine with `dev_tools/eval/eval_corpus.py`
> (`EVAL.md` §1), Recall reported at @5 / @10 / @15 / @20 / @25. A target counts as reached
> only on questions nothing was tuned on: a holdout split or a fresh set.

---

## Where it stands · 2026-12-27

| | now |
|---|---|
| served | database `std`: 33 domains, 15 jurisdictions and three international bodies, 11.1M chunks, one engine (`ARCHITECTURE.md` §6) |
| Recall @5 / @10 / @15 / @20 / @25, 13 article sets, as an agent asks | **74.9 / 83.8 / 88.4 / 90.6 / 92.3** (the question alone 90.4 @25) |
| 181 human questions, as an agent asks | **70.2 / 82.9 / 87.8 / 90.6 / 91.2** (the question alone 49.2 @25) |
| best and worst article set @25 | Taiwan 100 · Germany 97.5 · EU 85.2 · France 80.8 |
| an agent through Vera cites | 86.9% of the provisions of the 181 (`HUMAN.md` §10); in rounds, on 2 vCPU / 8 GB, 95.2%, its quotations all word for word (§11) |
| its conclusions, 40 answers read against the stored law | none wrong, 37 with nothing to add: a first pass, no lawyer (`HUMAN.md` §12) |
| off-topic refused | 177 / 236 |
| a search on `std`, 2 vCPU / 8 GB, 1 client | p50 1.5 s on a quiet machine, 145 MB read (`HARDWARE.md` §2); 919 ms on the whole workstation |
| engine resident | 140 MB, 33 domains and 5,530 clusters |

Per set, and what each setting was worth: `EVAL.md` §3.

---

## The goal · what a legal advisor should give

Asked a legal question, an agent working through Vera should be right **95% of the time**, and say so plainly when it
is not sure. ✗ 100%: some legal questions have no single right answer. How far each part is:

| part | now | to reach 95% |
|---|---|---|
| Vera alone, the person's own words, @25 | 49.2 | ✗ the target: an agent rewords |
| Vera alone, with an agent's rewordings, @25 | 91.2 | item 1 below |
| the agent finds the law, 181 questions | **86.9** of 283 provisions (85.2 before five labels were corrected); 94% of the answers cite one or more, 83% all | 23 of the 37 it misses, mostly supporting articles |
| the same, 20 cases with a follow-up, 2 vCPU / 8 GB | **95.2** (59 of 62) | too few cases to call it reached |
| its quotations are the law's words | **100** (513 of 513) | hold it |
| its conclusions are right | 40 of 40, 37 with nothing to add; read by a model | an expert's review, then more cases |

**What better search cannot fix:** law Vera does not hold (Indonesia ends 2017/18, no Slovenian law, UK Acts without most
regulations); there the agent has to say so. No person has been given these questions, so nothing here compares it
with a human advisor.

---

## Built, and what each was worth

Those of the engine itself, measured on Indonesia's 1.7M corpus (holdout in brackets). Those of serving many corpora: `EVAL.md` §3.

| lever | effect |
|---|---|
| **named references**: the query's regulation, tier, region and article parsed (`identifier.rs`), the named article promoted to rank 1, routing bypassed | named article at rank 1: 31.4% → **100%** (51/51) [15/15] |
| **foreign jurisdictions**: a question naming one no corpus serves is refused unless a retrieved text names it too | off-topic refused 58% → 70%, no real question refused |
| **region arm**: BM25 inside the region a question names | Recall@5 [54.2 → 57.7%] |
| **inside the regulation, definitions, explanations**: a named regulation's chunks nearest the question; the definitions article for a "what is" question; an explanation (*penjelasan*) never cited as its article | with the lift below: Recall@5 / @10 / MRR [65.5 / 75.6 / 0.526] |
| **revoker lift**: the regulation that revoked a candidate is lifted above it (`SCORING.md` §11) | Recall@10 75.8 → 78.5% [72.0 → 75.6%] |
| **a later round** inside the first laws found, the tail ordered by dense distance | thirteen sets 89.7 → 90.1 @25 |
| **rewordings**: up to 3 the agent sends, each searched and fused | human questions 49.2 → 86.7 @25 |
| **a gate that looks twice**: one cluster in every domain, then all twelve in the six best, the named and those of the question's language | recall the same on 2,078 questions, disk reads 1,311 → 635 MB a search |
| **gates and the dense arm shortlist on one bit a dimension** (`migrations/0012_chunk_bits.sql`) | recall the same on 2,078 questions; 613 → 272 MB read a search by the gates, 255 → 145 by the arm; 2.0 GB of disk |
| **the titles of a common article number in an index** (`migrations/0011_article_titles.sql`), and up to 100,000 of them compared, ✗ 20,000 | 14,420 → 458 pages for a 第三条; of 31 questions naming such a number, @5 87.1 → 96.8, @25 96.8 → 100 |
| **reads in a lane of their own** | `read_chunk` beside six searching clients p50 7.9 → 0.3 s |
| **embedder**: instruction prefix cached, token table narrowed, an LRU of 1,024 questions | 1 client warm p50 445 → 321-349 ms, pinned, 1.7M; vectors unchanged |

Dropped, with the reason kept where they were measured: viewpoints and consensus, tiered
effort (`SCORING.md` §5-6), the text arm by default (one case of Recall@5 for 2-4 s), a
region-scoped dense arm (30-41 s cold), int8 embedding (moves the space below the canary),
batching concurrent embeddings (7% saved, 14% lost to serialising), a model reranker and a second
embedding model (one model, very limited hardware).

---

## Next, in order

1. **Recall@25 ≥ 95% on fresh questions, on the newest corpus.** Of the 20 human questions missed @25, 3 are
   refused, 8 are answered first from another corpus and 9 lose the article inside the right one (`EVAL.md` §3).
2. **The gates.** One floor for all, 0.51, chosen on the questions it is judged on; no corpus carries its calibrated floor since the
   database was rebuilt (`SCALING.md` §4). Fresh questions first.
3. **The right corpus first:** German and Austrian law bring each other; Hong Kong, the UK and Canada lose
   questions to each other and to the US.
4. **The advisory set's L2 and L4,** lower than on 2026-12-19 while L5 rose (`HUMAN.md` §7): which setting did it.
5. **Pages to open** for Canada, the French bulk archives and Indonesia's dataset paths (`HUMAN.md` §8).
6. **Case-law questions,** so that serving judgments can be measured at all, and questions for the CNIL's decisions.
7. **Less work a search, on 2 vCPU / 8 GB.** The gates and the dense arm read about a tenth of what they did, at the same recall (above). What is
   left is the BM25 index, up to 93 MB, which every gate's lexical half reads, and the time itself: four clients at once wait
   3.6 s at p50 on a quiet machine, and it is not the disk they wait for.
8. **Reviewed by a domain expert**: the conclusions (`rounds20-gate3-conclusions.jsonl`, 40 answers) and the labels
   (`review-001.csv`, 120 cases); 0 reviewed.
9. **PostgreSQL 19** (`POSTGRES.md`).

---

## Guardrails · every change

- A held-out or fresh score does not get worse beyond one case per 100, overall or for any
  set.
- BEIR (`BEIR.md`) with `literal` does not drop more than 1 point on any set: a gain that
  works only on our own labels is a fit.
- No accuracy change costs more than +10% warm p50.
- The engine never calls a model to rank (principle 1). Accuracy comes from retrieval,
  structure, metadata and what the agent sends.
