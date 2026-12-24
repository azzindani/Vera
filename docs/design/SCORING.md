# SCORING.md

How Vera ranks. Retrieval finds candidates; this decides their order.

> **Status.** §2 (the factors), §3 (the relevance floor), §7 (expansion, opt-in), §10
> (assembled scoring) and §11 (currency) are **built and shipping**
> (`crates/engine/src/factors.rs`). §4 (per-query-type weights) is designed, ✗ built: a
> fitted per-type vector would ship as an entry in `config/algorithms.json`. §5
> (viewpoints, consensus) and §6 (tiered effort) are **dropped**, with the reasoning kept.
> §8 is what runs.
>
> ! The tables §2 reads are the **corpus's**, not the engine's
> (`corpus_meta.scoring_vocabulary`, written by Ravel). Vera is a retrieval
> engine, not a legal one: `authority` asks how binding a source is and
> `structural` asks whether a chunk is operative text or an appendix. Neither
> question is Indonesian; only the answers are.

---

## 1. Why two arms is not enough

Vera currently ranks on semantic similarity, term overlap and exact wording.
Three signals, all of them *retrieval* signals — each answers "does this text
look like the query?" and nothing else.

That question has a known failure, visible in Vera's own output today. Asked
about tax penalties, it returns a district `PERATURAN BUPATI` above the national
`UNDANG-UNDANG` that governs it. Both texts match the query. One of them is the
law and the other implements it locally, and nothing in a text-similarity score
can tell them apart.

The information needed to rank them is already in the corpus — `regulation_type`,
`enacting_body`, `year`, `chapter`, `article`, `about` — and is thrown away at rank
time.

**Multi-factor scoring is the correction:** retrieval finds what is *relevant*,
factors decide what is *authoritative, current, and structurally right*.

---

## 2. The factors

Six families. Only the first two require retrieval; the rest are properties of
the chunk, computable at ingest and free at query time.

| Factor | Source | Answers |
|---|---|---|
| `relevance` | dense + sparse + text arms | does this text address the query? |
| `exactness` | `identifier` match | did the query name this regulation? |
| `authority` | `regulation_type`, `enacting_body` | how binding is this instrument? |
| `temporal` | `year` | is this current, or superseded? |
| `structural` | `chapter`, `article` | is this an operative clause or an annex? |
| `topical` | `about` | is the instrument *about* what was asked? |
| `completeness` | `length(body)`, legal-term density | is this a whole provision or a fragment? |

### authority

Indonesian regulation is a strict hierarchy, so this is a lookup, not a model:

```
UU 8  ·  PP 7  ·  PERPRES 6  ·  INPRES 5  ·  PERDA PROVINSI 4
PERGUB / PERDA KAB / PERDA KOTA 3  ·  PERBUP / PERWALI 2
authority = hierarchy / 10
```

Ordering follows UU 12/2011: the Art 7 ladder, with Art 8 instruments — a
governor's, regent's or mayor's own regulation — **below** the Perda they
implement. An earlier table had `PERATURAN BUPATI` above `PERATURAN DAERAH
KOTA`, inverting legislation and the regulation implementing it.

! **The eval cannot tell the two apart.** Fitted against the corrected table and
the inverted one, Recall@5 is identical (57.5% in-sample, 47.5% leave-one-out
at the time of the test), and a coarse national-vs-local split does at least as
well as either. At n=40 the fine ordering is not evidence-backed. It is correct
here because a table stating something legally false is wrong regardless of
whether this eval set can detect it — but no claim is made that it helps.

! **`enacting_body` is not used, and the term that once appeared in this formula
is gone.** The column is populated on all 367,069 rows and its contents are
unusable: `PERATURAN BUPATI` with `enacting_body = 'MA'` (10,395 rows),
`PERATURAN DAERAH KABUPATEN` with `'RI'` (7,770), `PERATURAN BUPATI` with `'RI'`
(5,644). Those are extraction artefacts, not enacting bodies. A weighted term
over them would be noise wearing a coefficient.

! **Still no authority term, but since 2026-11-15 the column scopes retrieval.** The
region arm (`REGION_WEIGHT`, migration 0007) searches within the region a question
names. That uses the column as a filter on real place names (`corpus_regions` drops the
two-letter artefacts and generic words like `KABUPATEN`), ✗ as a weight, and it is fused
as an arm before scoring, so nothing in this formula changed (`ROADMAP.md`).

### structural

Vera returns `LAMPIRAN / LAMPIRAN` hits above `Pasal` hits today. An annex is
rarely the answer to a question about obligations; an article usually is, and
`chapter` / `article` already record which is which — `locator_of` in
`pipeline.rs` reads exactly these two columns to build the citation.

---

## 3. The relevance gate — the factor model's load-bearing safety rule

! Factors are applied **after** a relevance floor, never instead of one.

```
coverage = share of the query's content terms the chunk contains
if coverage < RELEVANCE_FLOOR (0.3):  rank it after every candidate above the floor
                                     (dropped it entirely until 2026-11-14, §9b)
```

Without this, authority weighting ranks the most prestigious document in the
corpus first for *every* query — a banking law for a tax question, because it
scores high on authority and was never required to be relevant. High authority
and zero relevance is the specific failure the gate exists to prevent, and it is
a plausible-looking failure: the result is a real law, correctly cited.

### It is a threshold, ✗ the shape of the formula

An earlier version of this engine shipped **without** the floor, on the argument
that the multiplicative form made it unnecessary: a candidate with no retrieval
score has nothing for its metadata to multiply, so pool membership *was* the
floor. That argument is wrong, and the numbers say so:

| | |
|---|---|
| RRF relevance, pool rank 0 | 0.01667 |
| RRF relevance, pool rank 59 | 0.00840 |
| **spread across the whole pool** | **1.98×** |
| prior bound, `1 + Σ weights`, as shipped then | **2.00×** |

The prior could out-span the entire pool. Metadata alone could lift rank 59 to
rank 1, and in the fit **5.5% of delivered results came from beyond pool rank
40**. RRF scores are computed from *ranks*, so every pool member gets a
comfortable score whether or not it matches anything — which is exactly why
"it is in the pool" is not evidence of relevance.

### The bound is the rule; the floor is one way to serve it

The table above generalises into the rule this section actually enforces:

> **`1 + Σwᵢ` must stay inside the pool's own relevance spread.**

Both halves are measured, and both move. The spread is a property of the pool —
the fused pool spans **2.56× median** (min 1.31×, max 2.62×) over the 40 cases —
and the bound is a property of the weights. `SCORING.md` is not free to pick
weights without checking the first number.

What happens when it does is measurable. The best fit obtained without the
constraint — `authority=1.0 structural=0.25 completeness=1.0 topical=0.5`,
bound **3.75×** — out-spans the pool in **40 of 40 cases**, and in situ:

| | Recall@5 | Recall@10 | MRR |
|---|---|---|---|
| unconstrained, bound 3.75× | **56.8%** | 56.8% | 0.382 |
| shipped, bound 2.00× | 54.5% | **59.1%** | **0.454** |

```bash
python dev_tools/eval/harness/e2e_sweep.py       # the table above
python dev_tools/eval/studies/fit_factors.py     # the spread, and what the cap costs
```

The unconstrained fit has the best Recall@5 measured on this corpus and is the
worse retriever: Recall@10 equal to Recall@5 means positions six through ten
contribute nothing, and MRR barely clears factors-off (0.360). It promotes a few
metadata-favoured chunks into the top five and scrambles the rest. **A
single-threshold metric cannot see this**, which is why the bound lives in
`factors::tests::the_shipped_weights_stay_inside_the_pool_spread` and not in a
reviewer's judgement.

### What the floor is worth

! The +12.5 points this section used to claim for the floor were measured
against the **text arm**, reranked alone. The engine does not rank the text arm.
It ranks an RRF pool that already contains BM25 — a better lexical filter than
counting content terms — and on that pool the floor earns nothing on its own:

| floor | Recall@5, fused pool |
|---|---|
| 0.0 · 0.2 · **0.3** | 55.0% |
| 0.4 | 52.5% |
| 0.5 | 50.0% |

Refitting it against `bm25::evidence` — IDF-weighted, the better instrument, and
the experiment this document named when 0.4 shipped — does not change the shape:
every positive floor still costs, and the best is still the smallest.

It ships at **0.3** rather than 0.0 because it is free there and every
top-scoring bounded configuration uses it. It is a safety rule that currently
has nothing to catch, kept at the largest value that costs nothing.

! A threshold fitted against one arm is not a threshold for a different pool.
`fit_factors.py --pool fused` is the default for exactly this reason.

! It also explains a factor that used to earn its keep and no longer does.
Before the floor existed, `completeness` fitted to 0.25; longer chunks contain
more query terms, so it was serving as a crude relevance proxy. It earns nothing
once relevance is handled properly and ships at 0.0 — and it climbs straight
back to 1.0 in any fit that does not bound `Σw`, which is the clearest single
piece of evidence that the bound above is load-bearing. A factor silently doing
another factor's job is the failure mode of fitting weights separately, which is
why floor and weights are fitted **jointly**.

### A named regulation is exempt

! The floor is **skipped entirely when the query names a regulation** — the same
exemption the domain gate makes, for the same reason.

`"PP 26 tahun 2009"` reduces to the content terms `{tahun, 2009}`, and the
clause bodies contain neither. Measured on the fixture corpus, the floor
**dropped 19 of 21 candidates and the result list collapsed from ten to two**.
Invariant 4 survived — `exact_matches` is a separate channel and still carried
the regulation — but a result list that quietly empties for the queries users
are most confident about is its own defect.

An identifier *is* the relevance signal. The exemption is stated in `progress`,
never silent.

### Two rules the floor must obey

- **It never empties the answer.** "This corpus cannot answer the question" is
  the domain gate's decision (invariant 13). A second, silent refusal here would
  be indistinguishable from it, and the caller could not tell which component
  declined. If the floor would drop everything, the top candidate survives.
- **It accounts for what it drops**, in `progress`. A filter that leaves no
  trace cannot be audited.

! The floor measures **unweighted term overlap**, not `bm25::evidence`. Evidence
is the better primitive and is what the domain gate uses, so this document named
refitting against it as the next experiment. That experiment has now run
(`fit_factors.py --floor-measure evidence`): on the fused pool the IDF-weighted
floor behaves the same way — 0.0 to 0.2 free, everything above it costs, 0.4
costs 15 points — so there is nothing to swap in. The floor is not held back by
its instrument; it is held back by BM25 already being in the pool.

---

## 4. Weights are per query type, and measured

A question naming `Pasal 9` needs exact wording. A question about who holds a
power needs authority. One weight vector cannot serve both.

| query type | leans on |
|---|---|
| `specific_article` | exactness, relevance |
| `definitional` | relevance, authority |
| `sanction` | relevance, structural |
| `conceptual` | relevance, topical |
| `authority` | authority, structural |
| `procedural` | relevance, completeness |
| `numeric` | exactness, structural |

! These are **fitted against `dev_tools/eval/sets/articles/queries.json`, ✗ chosen.** Every
case in that set already carries its `type`, so per-type weights are directly
measurable — and a weight that does not improve Recall@5 for its type does not
ship. This is the same discipline that governs the fusion weights, and for the
same reason: they are properties of the corpus, not of the engine.

---

## 5. Viewpoints and consensus · **dropped, ✗ pending**

! The prior is bounded at
2.00x precisely so relevance dominates metadata, which forces several weight
vectors over one pool to produce near-identical orderings. Either viewpoints
disagree enough to be informative -- meaning the prior out-spans the pool and
invariant 9 is broken -- or they agree trivially and agreement carries no
signal. The same dial, turned opposite ways. It is also unfittable here:
`EVAL.md` §5 records that at n=40 a legally-correct hierarchy ordering and an
inverted one score identically, and an agreement statistic is finer than the
signal that set already cannot resolve.

The **caller** replaces them. An agent that judges a ranking unfit calls again
naming a different algorithm; it sees the results and the query intent, which is
strictly more than rank agreement between weight vectors can observe.

The design below is kept because the reasoning is the finding, and because
`06_ID_Legal` ships it — a reader who meets that system needs to know why this
one declined to copy it.

<details>
<summary>The design that was not built</summary>

Several weight vectors are applied to **one** candidate pool. Each is a
viewpoint — the analogue of asking several paralegals with different instincts
to rank the same shortlist.

! Cheap by construction. Retrieval is the expensive half; scoring is a weighted
sum over a pool already in memory. Eight viewpoints cost what one does, **as
long as they share a pool.** A design that re-runs retrieval per viewpoint pays
eight times for the same candidates and is the thing to avoid.

```
agreement(chunk) = viewpoints ranking it top-k / total viewpoints
score(chunk)     = mean_score × (0.7 + 0.3 × agreement)
```

Agreement is a **modifier, ✗ a gate**. A chunk one viewpoint loves and seven
ignore is probably an artefact; a chunk all eight rank highly is probably the
answer. Neither is certain enough to hard-filter on.

### Consensus is where `confidence` comes from

Vera's output contract already carries `confidence: high | medium | low | none`,
currently set by a heuristic over score spread. Consensus is a better source:

| agreement across viewpoints | confidence |
|---|---|
| high, low score variance | `high` |
| split | `medium` |
| scattered | `low` — and the signal to do more work |

One mechanism, two jobs: it orders the results *and* it says how much to trust
the ordering.

---

</details>

## 6. Tiered effort — **dropped, ✗ pending**

! Escalation is a second request, ✗ a longer one. An agent that judges a
ranking unfit calls again with a wider `candidate_pool`, a different algorithm
or `expand`, all of which are already per-request arguments.

That also dissolves the conflict this section recorded as unresolved: a 30s
tier-3 request would hold one of `MAX_CONCURRENCY`'s four permits for half a
minute and refuse the fifth caller after two seconds. A retry holds none.

<details>
<summary>The design that was not built</summary>

! The budget is a ceiling, ✗ a target. A query that is answered confidently in
one round must not be made to spend thirty seconds proving it.

```
tier 1   routed dense + global arms → factor score → viewpoints     ~1s
         └─ consensus strong?  return.
tier 2   widen probe, relax thresholds, re-score the larger pool    ~3s
         └─ still contested?
tier 3   expand the pool itself: siblings, then the hierarchy (§7)   ~10s+
```

Escalation is triggered by **measured disagreement**, not by query length or a
guess at difficulty. The system knows when it is uncertain, which is precisely
what §5 computes.

! Tier 2 is the cheapest of the three and, by §7's measurement, the one with
the most to give: going from a pool of 5 to a pool of 60 doubles how often the
answer is present at all. Widening the pool costs one larger `chunks_by_id`;
tier 3 costs a second round of retrieval. Spend tier 2 first.

! **This conflicts with the current concurrency model** and the conflict is
unresolved. `MAX_CONCURRENCY=4` with `QUEUE_WAIT_MS=2000` was sized for ~1s
requests; a 30s tier-3 request means four callers occupy the server for half a
minute and the fifth is refused after two seconds. Peak RAM is also
`ceiling × working set`, and a longer request holds its working set longer.
Interactive retrieval and deep research are different budgets. Either the tier
is requested by the caller, or Vera picks one.

---

</details>

## 7. Expansion — the pool is not fixed by what retrieval returned  · built, opt-in

Sections 1–6 assume the candidate pool is whatever the three arms produced.
That assumption has a measurable cost, and the measurement also settles what
the tiers of §6 should spend their budget on.

### What the pool already contains

`dev_tools/eval/studies/pool_depth.py` runs **only the text arm** — the best single arm
at 40.9% — to a given depth and asks where the labelled answer actually is:

```
python dev_tools/eval/studies/pool_depth.py          # 40 in-domain labelled cases
```

| pool depth | A · labelled article present | B · right regulation, wrong clause | C · regulation absent | A+B |
|---|---|---|---|---|
| 5 | 40.0% | 15.0% | 45.0% | 55.0% |
| 10 | 60.0% | 10.0% | 30.0% | 70.0% |
| 20 | 70.0% | 15.0% | 15.0% | 85.0% |
| **60** | **80.0%** | **10.0%** | **10.0%** | **90.0%** |

! **The bottleneck is ranking, not retrieval.** One arm, on its own, puts the
labelled article inside a 60-candidate pool four times in five — and the same
arm puts it in the top 5 twice in five. The answer is usually *retrieved* and
then *not surfaced*. That is the entire case for §2–§5, and it is now measured
rather than argued: the factor model is not chasing the 10% that retrieval
misses, it is chasing the 40 points between depth 5 and depth 60.

It also sets `CANDIDATE_POOL`. 60 is not a round number chosen for comfort —
it is where bucket C stops falling.

### Bucket B is what expansion is for

In 10% of cases the engine held the right law and returned the wrong clause of
it. No amount of re-weighting fixes that, because the right chunk was never a
candidate. Fetching the siblings of a candidate — the other chunks of the same
`(regulation_type, regulation_number, year)` — is the only way it enters the
pool at all.

Measured on the live corpus (`spike-02`, 367,069 chunks, 355,621 indexable):

| | |
|---|---|
| regulations | 6,504 |
| chunks per regulation | p50 22 · p95 210 · max 1,313 |
| worst case: siblings of 10 seeds, from the 10 largest regulations | 11,750 rows, **24 ms** |

```sql
EXPLAIN ANALYZE SELECT id FROM chunks c JOIN (…10 seeds…) b
  ON c.regulation_type=b.rt AND c.regulation_number=b.rn AND c.year=b.y;
-- Index Scan using chunks_identifier_idx · 23.972 ms
```

! The index this needs already exists. `chunks_identifier_idx` was built for
the exact-identifier path of invariant 4; sibling expansion is the same three
columns in the same order and rides it for free. No new index, no new column,
no re-ingest.

Two constraints the measurement makes obvious:

- **Cap per seed.** A seed in a 1,313-chunk regulation would alone swamp a
  60-candidate pool. The cap belongs on the seed, not on the total.
- **`indexable` still applies.** 11,448 chunks are excluded from retrieval
  deliberately, and an expansion that reached them through the identifier index
  would quietly re-admit what ingestion ruled out.

### Expansion must be admitted, never merged

An expanded chunk arrives with **no retrieval score at all** — nothing matched
it; it came in as somebody's neighbour. Ranking it alongside scored candidates
requires giving it a score, and any score invented for it is fiction.

The admission test is the relevance gate of §3, reused:
`bm25::evidence(query, [body])` against the same floor. A sibling that clears
it is a candidate; one that does not is discarded. This is deliberately the
same primitive the domain gate uses — one definition of "relevant to this
query" for the whole engine.

### What this is worth · measured

Built. Opt-in via `expand: ["siblings"]`, **off by default**, measured through
the real server on the 44-case set:

| | Recall@5 | Recall@10 | MRR | siblings admitted | p50 |
|---|---|---|---|---|---|
| off | 54.5% | 59.1% | 0.454 | 0 | 757 ms |
| `["siblings"]` | **56.8%** | 59.1% | 0.456 | 83 | 704 ms |

! **+2.3 points is one case.** Across 44 queries the walk admitted 83 siblings;
exactly **one** of them was a labelled answer, and it landed in the top five.
That is clean attribution — the gain is traceable to a specific expanded chunk
rather than to a shuffle — and it is still one case on a 44-case set, which this
eval cannot separate from noise (`EVAL.md` §3).

Bucket B is 4 cases of 40 at depth 60, so the ceiling was +10 points and the
measurement reached a quarter of it. It cannot touch bucket C.

**Off by default** for two reasons. It admits chunks *no arm retrieved*, which
changes what a result means, and the evidence for turning it on is one case.
Latency is not one of the reasons: 757 ms → 704 ms is noise, and the walk is one
indexed query per distinct regulation among the seeds.

### Borrowed from `06_ID_Legal`, and what was left behind

The multi-round expansion design comes from that project's
`core/search/expansion_engine.py`, which is worth reading. Four of its
decisions are deliberately **not** copied:

| There | Why not here |
|---|---|
| Hierarchy walk links by `\|level diff\| ≤ 1` **and** `\|year diff\| ≤ 5` | Subject is never checked, so it admits every regulation one tier away enacted within five years. On this corpus that is thousands of topically unrelated chunks. A hierarchy walk needs a subject link — `about`, which is populated on all 367,069 rows — not a date. |
| Each viewpoint runs its **own** retrieval | Then "no vote" and "never retrieved" are indistinguishable, and the cost is N× for candidates that are mostly identical. §5's one-pool rule exists precisely to keep the vote meaningful. |
| Viewpoints weighted by `experience_years / 15 + accuracy_bonus` | Those are biography numbers for a persona, not fitted coefficients. A weight that was never measured against the eval set cannot be defended when it moves a result. |
| Consensus adds flat bonuses (`+0.03` per agreeing viewpoint, `+0.05` for diversity) to a raw score, then thresholds it | Additive bonuses on an unnormalised score change meaning whenever the score scale changes. §5's `× (0.7 + 0.3 × agreement)` is bounded by construction. |

What **is** taken: the pool as a first-class object with provenance per
document (how it got in, from which seed, in which round), progressive
relaxation across rounds, and the stop rules — stop on enough high-quality
results, stop when a round adds nothing new, stop when every seed has already
been expanded. Those last three are the concrete form of §6's "consensus
strong? return", and they are cheap to evaluate.

---

## 8. What ships today

| | |
|---|---|
| arms | dense (weight 2.0), sparse BM25 (1.0), exact, region (2.0); text built, weight 0, not run |
| fusion | RRF over ranks, `RRF_K` 60, configurable |
| relevance floor | 0.3 of the query's content terms · a candidate below it is ranked after every candidate above it, ✗ dropped (§9) · reported in `progress` |
| factors (`balanced`) | authority 0.5 · structural 0.25 · topical 0.25 · completeness 0 · temporal 0 |
| prior bound | `1 + Σw ≤ 2.00` |
| algorithms | named in `config/algorithms.json` (or `algorithms.no_prior.json`), validated at startup; an algorithm whose tables the corpus does not declare is refused, ✗ silently a no-op |
| scoring vocabulary | the corpus's, from `corpus_meta.scoring_vocabulary` |
| named references | the named regulation and article are promoted to rank 1, routing bypassed |
| currency | a revoked document never above its revoker in the pool (§11) |
| expansion | siblings, opt-in (§7) |
| ties | each arm over-reads 3× and settles ties on id (`store::search::settle`): the same query ranks the same twice |
| per-query-type weights, viewpoints, consensus, effort tiers | ✗: §4 designed, §5 and §6 dropped |

! **On `std` every domain is ranked by `algorithms.rules.json`**: every metadata weight 0, `relevance_floor` 0.01, and the
structure rules on (currency, the in-document order, later rounds). Only Indonesia's bundle declares an
authority table, so a metadata prior would rank one corpus of twenty by it (`EVAL.md` §3 for what the rules are worth).
With `algorithms.no_prior.json`, whose weights are all zero and whose floor is too, that whole layer is off.

## 9. What the factors are worth, measured

`dev_tools/eval/studies/fit_pool.py` fits against the pool **the engine builds**: the engine at
`TOP_K=60` with every factor off returns its fused pool, and a Python mirror of
`factors.rs` (vocabulary, floor, currency rule) reranks it. The mirror reproduces the
engine's top 10 on 196 of 196 questions. Measured on Indonesia's 1.7M corpus, 166 questions
to fit and 30 held out:

| | Recall@5 | Recall@10 | MRR | answer inside top 60 |
|---|---|---|---|---|
| `literal` (factors off) | 55.1% | 65.8% | 0.415 | 85.2% |
| **`balanced`, floor demotes (shipped)** | **57.1%** | **68.4%** | **0.438** | **85.2%** |
| `balanced`, floor removes | 57.7% | 68.9% | 0.439 | 78.1% |
| best of 300 weight vectors on train | train MRR +0.007, worse on the holdout | | | |

- **The shipped weights stand.** The top of the grid is flat.
- **The factors are not a significant gain:** against `literal` +2.6 points Recall@5, 95%
  bootstrap CI [−2.6, +7.7].
- **Ranking inside the pool is the bottleneck**, and more metadata prior cannot close it.
  Better relevance inside the pool can: rewordings, the region arm and the named lookup
  each moved it where reweighting did not (`ROADMAP.md`).
- **The floor demotes, ✗ removes.** Removing cost the answer from the top 50 for 7.1% of
  questions for +0.6 at top 5, inside the noise. Demoting keeps the depth, and the "never
  empties the answer" rule of §3 holds by construction.

## 10. Scoring is assembled

A factor is `variable × transform × weight`, declared, and the combination rule is fixed:

```text
final = relevance × (1 + Σ wᵢ · fᵢ(variableᵢ))
```

**variable**: any column (`regulation_type`, `article`, `chapter`, `about`, `body`,
`body_len`, `year`) or `number:<key>` / `text:<key>` for an enrichment value the engine has
never heard of. **transform**: a closed set of bounded shapes (`authority`, `structural`,
`half_life`, `range`, `saturate`, `match_share`, `present`, `at_least`). **weight**: fitted.

! **The grammar is closed so the bound stays checkable.** `1 + Σw ≤ 2.00` is the one
mechanical guard in this layer, and it holds only because every term is bounded by
construction. The multiplication by relevance is not declarable: it is what encodes
"factors rank, but only after relevance".

Assembly costs nothing measurable (`scale_validate.py`, 367,069 chunks, 12 questions):
composed and compiled rankings equal on every query, reproducible on a second call, p50
2,956 against 2,964 ms. Equality is asserted per query, ✗ on an aggregate. Each query is
warmed with a discarded call first, or whichever algorithm runs first pays the cold
embedding.

---

## 11. Currency · a revoked regulation and the one that revoked it

Ravel reads, from the verb beside each citation, which regulation revokes, replaces or
amends which (`Ravel/docs/pipeline/RELATIONS.md`), and loads it as `doc_status`. A search for a
subject finds both the old regulation and the one that ended it, and relevance alone can
put the dead one first, because it was written in the words the query uses.

Two things happen, both read from the sidecar and both absent for a corpus without it
(`SearchOps::currency` probes `doc_status` and `chunks.doc_id` once and returns an empty
map otherwise, so every corpus loaded before Ravel wrote relations serves as it did):

1. **Labelled.** A result whose document is `revoked`, `partially_revoked` or `amended`
   carries `currency` (`OUTPUT_CONTRACT.md` §2) with the titles of the regulations that did
   so. `none_known` is never sent: it is the absence of a finding, and "no `currency`" must
   not read as "in force".
2. **Ordered, between two members of the pool.** A fully `revoked` candidate never sits
   above a candidate from a document that revokes it.
   * **The revoker is lifted** to just above the first chunk it revoked
     (`Pipeline::lift_revokers`, since 2026-11-19). Each chunk is lifted at most once,
     so a cycle ends.
   * **Then the hold:** `engine::rank_below_revokers`, a stable topological order, breaks
     any cycle the lift left. Everything else keeps the order relevance and the factors
     gave it.
   * **Why lifting, ✗ holding down.** Holding the revoked chunk below its revoker
     dropped it out of the reply whenever the revoker ranked low. That chunk is often
     the answer, because the question uses its words. Measured on Indonesia's 1.7M corpus,
     all 604 [holdout 168]: Recall@5
     67.2 → 68.5% [64.9 → 65.5%], Recall@10 75.8 → 78.5% [72.0 → 75.6%], 23 wins and 7
     losses at 10.

**A later rule from another collection: labelled, ✗ ordered.** A CFR part is the text as of
its edition; the Federal Register publishes each final rule that changes it afterwards.
Ravel reads which parts each rule's header names and keeps those dated after the part's
edition (`Ravel/docs/pipeline/CHANGES.md`), loaded as `later_changes` keyed by
`regulation_number`. `SearchOps::currency` probes it once and merges each part's rules,
newest first, into `amended_by` (a chunk with no stronger status becomes `amended`), each
named `89 FR 101884 (2024-12-17): <title> — <action>`. It labels only: the part is not
revoked, and which section the rule touched is in the rule, which the agent reads.

Why: a plain agent applied 29 CFR 531.56(f), the 2021 "dual jobs" limits, as in force, though
89 FR 101884 had removed it and both were in Vera (`HUMAN.md` §7). Measured: 2,037
rules on 660 of 8,443 parts (75,432 of 275,628 chunks); 100 of 100 advisory scenarios keep
their top 25 (`advisory.py vera scenarios_levels.json`).

**Why it is an ordering rule and not a weight.** A multiplier on revoked documents would be
a number nobody has measured, in a ranking whose weights the grid could not improve
(§9). This moves nothing unless both documents are candidates and one has revoked the
other, never removes a result, and does nothing for a revoked regulation whose revoker is
not in the pool: that one keeps its place and is labelled instead. A revoked regulation is
still the right answer to "what did the 2008 rule say".

**What it does not do.**

- *A named regulation is not reordered.* "UU 22 tahun 2009" asked for that instrument, so
  when the query is an identifier match nothing moves. The label still shows.
- *Ranking off means off.* Under an algorithm that is inert (`Composition::is_inert`: every weight and the floor
  0, `algorithms.no_prior.json`) the order is exactly fusion's
  (`zeroed_factor_weights_are_the_identity_on_the_fused_order`) and currency only labels. Labels stay.
- *A partially revoked regulation is not demoted.* It is partly in force, and its amender
  has no claim to outrank it.
- *A mutual pair is left alone.* The Ravel corpus holds one (a bad link between a regulation
  and its own amendments); ranking one below the other would be arbitrary.

**Measured here, and not.** The fixture marks UU 22/2009 as revoked by PP 79/2013
(synthetic: it tests the ordering and the label, not the law). With the rule off, relevance
puts a UU 22/2009 chunk above PP 79/2013; with it on, none is
(`a_revoked_regulation_is_labelled_and_never_outranks_its_revoker`, which asserts the rule
fired so it cannot pass on a fixture that happened to rank them correctly). The effect on
Recall@k is measured since 2026-11-19, on the 1.7M corpus (above). Ravel's coverage of
the revokes graph is a floor: 71% of revocation targets are not among the files.

`indexable` is a separate thing and needs nothing here: Ravel's load plan sets
`chunks.indexable = FALSE` for documents its quality gate rejected, and every arm already
searches `WHERE indexable`.

