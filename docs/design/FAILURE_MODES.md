# FAILURE_MODES.md

The ways this design can be wrong without saying so, and what stops each one.

A failure that raises an error is a small problem. Everything in this file is a
failure that returns a plausible answer — those are the ones worth a document.

---

## 1. Silent zero-recall on a routing miss

Layer-2 routes to the wrong clusters, the right chunk sits in an unprobed one, and it
is never scored. No error, no signal.

**Stopped by** the global arms. Only the dense arm is routed; sparse and text scan the
whole corpus, so a chunk missed by routing can still be retrieved on its wording. On
top of that, a query naming a regulation identifier bypasses routing entirely and is
reported separately as `exact_matches`, so the agent can tell a high-trust global hit
from a routed one.

**Residual risk.** A conceptual query whose answer shares no vocabulary with it depends on the dense arm alone, and so
on the probed clusters. Of the human questions' 283 provisions, 265 (93.6%) lie in the 12 clusters `std` probes
(`dev_tools/eval/studies/cluster_rank.py`). A rewording in the law's words is what closes it (`TOOL_SURFACE.md` §3).

---

## 2. Embedding-space drift

The query lands in a different space than the corpus. Vectors still normalize, rankings
still look reasonable, results are wrong.

**Stopped by** the corpus declaring its own space, boundary validation of every returned
vector, and a startup canary that re-embeds a stored chunk and refuses to serve below
threshold. `EMBEDDING.md` §3.

**Residual risk.** The canary verifies that query and corpus agree — not that either is
*correct*. Two sides in the same wrong space pass it, which is precisely what happened
(`EMBEDDING.md` §5). Catching that requires comparing against an independent
implementation, which is an offline check, not a startup one.

---

## 3. Stale fusion weights

The arms' weights are fitted on one corpus and the corpus is re-chunked. Every arm
still runs, results still look reasonable, and recall silently drops.

**Happened.** The defaults were fitted when the text arm scored 0.0% because the corpus
was unchunked and a whole 32,000-character article was one `tsvector`. Chunking took
that arm to 40.9% on its own — the best of the three — and nobody refitted. The engine
shipped at 38.6% Recall@5 while the offline harness reported 50.0%.

**Stopped by** two changes. The weights are read from the environment, so refitting does
not require a release. And `dev_tools/eval/harness/e2e.py` scores through the shipped binary
rather than reimplementing fusion — the old harness reported 50.0% for a server
delivering 38.6% because it fused with its own weights.

! An eval harness that reimplements the thing it measures is measuring itself.

---

## 4. Wrong domain, guessed or supplied

Two ways to land in the wrong knowledge base: the agent passes one that is wrong or
does not exist, or the engine forces a query that fits nothing into the nearest domain.

**Stopped by** removing the argument and gating the detection. `search_knowledge` takes
a query and nothing else, with `additionalProperties: false`. Below either floor of the
domain gate the engine returns `detected_domain: null` and an empty result set.

The two halves see different things. Centroid similarity alone cannot reject a plumbing question asked in Indonesian,
because it tracks language, not subject. Lexical evidence alone cannot reject an English general-knowledge
question, because English function words occur in every corpus. ! Neither separates cleanly: on `std` the gate
refuses 177 of 236 off-topic questions and 3 of 181 real ones asked in a person's own words (`EVAL.md` §3).

**A question about a country no domain serves** passes both halves: "What is the minimum
wage in Australia?" is a legal question, and every labour code holds its words. **Stopped by**
`JURISDICTIONS_FILE` (`config/jurisdictions.json`): the world's jurisdictions, one group of
names each in every language the corpora are asked in. A group none of whose names a served
domain lists is foreign, and every domain's gate, in `explain` (so selection across domains
sees it) and in `search`, refuses a query that names one unless the text retrieved for it
names it too: a treaty with Australia stays answerable. The text read is the dense arm's first `GATE_SAMPLE` chunks, ✗ the sparse arm's: a foreign name is the rarest word in the question, so BM25 puts first whatever few chunks contain it, and "minimum wage in Australia" was answered by a tariff schedule naming Australia. A query that also names a served
jurisdiction is not refused for it, being half answerable. Names that are also common words
(Georgia, Jordan, Indian) are left out of the file on purpose.

---

## 5. Unbounded queue, OOM via waiters

The concurrency semaphore caps what *executes*; an unbounded wait queue still grows
under load. An OOM vector hiding behind the concurrency limit.

**Stopped by** bounding time as well as depth. `QUEUE_WAIT_MS` refuses a request that
has waited too long, with `503` + `Retry-After` — never `500`, because the request was
never attempted and a client needs to know a retry is safe.

Tested without a database: `the_ceiling_is_a_ceiling`,
`waiting_is_bounded_by_the_wait_ceiling`. A guarantee that needs a corpus to test is a
guarantee nobody tests.

---

## 5b. Connections run out before cores do

The arms of one request run concurrently (`tokio::try_join!` in `pipeline.rs`), so a
request holds up to four statements at once. A query searched in several domains holds
that many per domain, `DOMAIN_CONCURRENCY` of them at a time, and `MAX_CONCURRENCY`
requests run together. Their product is connections, and Postgres's `max_connections` is
fixed when the database starts. Nothing in the engine reports the shortfall: a statement
waits for a connection and the request is simply slow, or fails at its pool timeout.

Met twice: a search over 13 domains needed more than the 32 connections the database was started with, and one pool
per domain held 119 of the server's 120 idle, so a second engine was refused.

**Stopped by** one pool per database, shared by its domains (`main.rs::Pools`), each
checkout setting its domain's `search_path` (`SearchOps::in_schema`; safe because no
statement is prepared once and reused). It holds what the engine's requests can use at
once, `MAX_CONCURRENCY × min(DOMAIN_CONCURRENCY, domains) × 4 + READ_CONCURRENCY + 2` (`DB_POOL_SIZE`
overrides it): a request gates its domains one after another, so its domains share it. A
pool larger than the database accepts is **refused at startup**, with what is open now
logged; a request that finds every connection busy fails after `STATEMENT_TIMEOUT_MS`
rather than waiting forever. A database holding one domain keeps a pool of its own, its
schema pinned on the connection as before, at no cost per checkout.

---

## 6. Peak RAM as a function of probe width

Loading all probed clusters at once makes peak memory scale with `CLUSTERS_PROBED` — a
dial an operator would reasonably raise for recall, with no visible connection to an
OOM two weeks later.

**Stopped by** the engine never holding a cluster at all. Arms return `(id, score)`
rows under a `LIMIT`; Postgres does the scanning. Engine peak RSS is flat across
`CLUSTER_BATCH` 1/2/5 (`HARDWARE.md` §5) and barely moves between idle and a
12-way burst, so probe width cannot drag it anywhere. Corpus size can, through
the hot centroid table — a different term, measured in `HARDWARE.md` §3.

The coupling that does exist is between probe width and how many pages **Postgres** touches, which its own
configuration bounds. `CLUSTER_BATCH` is a latency trade with no measured memory cost.

---

## 7. Wrong or synthesized provenance

The whole value is a human verifying through the link and locator. Provenance that is
wrong, or invented at query time, collapses that.

**Stopped by** capturing provenance at ingestion. The engine never synthesizes a link,
and where ingestion recorded no URL the field is omitted rather than filled with an
empty string that would render as a link leading nowhere.

! The trigger that enforces it (`source_url`, `source_title`, `chapter`, `article`) must be applied by hand:

```bash
psql "$DATABASE_URL" -f migrations/0002_provenance_immutable.sql
```

Until it is run against a given corpus, provenance in that corpus is mutable.

---

## 8. Wrong vocabulary against the right corpus

Sparse vectors are indexed by vocabulary **position**. Serving a corpus against another
run's vocabulary compares unrelated dimensions — and returns results, plausibly ranked.

**Stopped by** requiring `BM25_VOCAB` explicitly, with no default, and mounting it
beside the corpus it was built from. `corpus_meta.sparse_vocab_sha256` records which
vocabulary the corpus was built with.

**Residual risk.** The engine does not currently verify that hash against the loaded
file. It is a one-line check and it is not written.

---

## 9. A configuration typo that parses

`MAX_CONCURRENCY=four` silently falling back to the default is a memory bound nobody
chose. `MAX_CONCURRENCY=0` parses perfectly and builds a server that reports healthy and
refuses every request.

**Stopped by** treating both as fatal. Unparseable values stop the process and echo the
bad value back; values that parse but cannot work are caught by a range check. Both
happen at startup, before the orchestrator has been told anything is healthy.

**A setting that is missing parses too.** `docker-compose.std-2cpu.yml` is a file of its own and left out `DENSE_WEIGHT`: the
engine's built-in 0 took the place of the 2.0 served, the dense arm counted for nothing in the ranking, and nothing
failed. The human set read 71.8% @25, ✗ 86.7, and a day's measurements were taken on it before a full evaluation showed it
(2026-12-24, `HARDWARE.md` §2). A comparison of two engines that share the fault finds them equal.

**Stopped by** `dev_tools/check_compose.py`, in CI: every setting `docker-compose.yml` gives a value must be stated there.

---

## 10. A cluster mutated while a query reads it

Incremental inserts, splits or re-clusters running during a query could let it read a
half-updated cluster.

**Not currently reachable**: a corpus is prepared offline as a schema of its own and swapped in, and nothing writes
while the engine serves. In-place maintenance would need copy-on-write with an atomic version swap
(`dev_tools/CLUSTER_MAINTENANCE.md`), which is **not implemented**.

---

## 11. A signal the contract promises and never sends

The output contract exists so an agent can act on more than the results themselves.
A field that does not carry what it claims fails *quietly*: the agent reads a plausible value and draws a wrong
conclusion. Four once did. The sharpest: `detected_domain: null` was also returned when the domain matched and
nothing was found, and an agent told that stops asking.

**Stopped by** filling each field from the thing it describes:

- `truncated` is `scored > returned`, counted **before** the cut to `top_k` — after
  `truncate` the number that would have said so is gone.
- `token_estimate` is measured by `tools::sized`, which serialises the response and
  applies the same `len / 4` rule `SearchResponse::estimate_tokens` uses, so all the
  tools are comparable. It costs one extra serialisation per reply.
- A matched domain with an empty pool now returns `SearchResponse::no_match_in_domain`
  — `detected_domain` set, `clusters_probed` reported, and a hint that says *rephrase*
  rather than *go elsewhere*.
- `explain_routing` runs the gate. That means it pays for a real sparse retrieval: a
  transparency tool cheaper than the thing it explains is explaining something else. It
  reports both halves with their thresholds, so a refusal can be attributed to the
  lexical or the centroid side rather than guessed at.

! The shared cause was **a field added to the contract before the code that fills it**,
with nothing failing in between. The tests added with the fix assert the two tools
*agree with each other* (`explain_routing_agrees_with_what_search_would_do`) rather than
that each returns something plausible, because plausible is exactly what all four did.

---

## 12. A slow query holds its permit forever

`QUEUE_WAIT_MS` bounds how long a request may **wait**. What bounds how long one may
**run** is a separate limit.

```
admission   QUEUE_WAIT_MS = 2000 ms      bounded
embed       reqwest timeout = 30 s       bounded
every SQL query  STATEMENT_TIMEOUT_MS = 15 s   bounded
```

A query that takes minutes would hold its semaphore permit for minutes; as many of those as there are slots and
every caller is refused. Reachable, ✗ hypothetical: a text query built from a whole chunk body took 48 seconds.

**Stopped by** `STATEMENT_TIMEOUT_MS` (default 15,000), applied as a connection
**option** rather than a `SET` per checkout — libpq installs it when the session is
established, so it costs no round trip and no code path can forget to issue it. `0`
disables it. An operator's existing `options` in the connection string are appended to,
never replaced.

Bounded queue, bounded wait, bounded memory, **bounded duration**.

Tested against a live corpus — `a_runaway_query_is_killed_rather_than_held` asserts a
10-second sleep dies under a 250 ms timeout, and on SQLSTATE `57014` rather than the
error text, since tokio-postgres renders a server error as the bare string "db error".
`zero_disables_the_timeout` holds the escape hatch honest.

! **The bound cut real lookups on a busy box.** 14,825 passages of `jp_egov` are a 第三条, and the lookup of a named article
read the title of each from its row to find the law it belongs to: 14,420 scattered pages. In the evaluation of 2026-12-24,
with other programs on every core, that ran past 15 s eight times. The search goes on without that arm: `jp002`, which names a
第三条, fell from 4th to 19th, and asked alone it is 4th again. **Stopped by** reading less, ✗ waiting longer: the titles stand in
an index (`migrations/0011_article_titles.sql`), 458 pages, and each is compared without opening an array for it (`title_score`).

! **A cut-off refinement threw away the search it refines.** The later round (`ROUNDS`) opens the best law found and ranks every
passage of it: 13,629 in France's public health code. Past the bound, its error became the domain's: every result of that
country was dropped, where round 1 had already answered. `ca_w09` fell from 1st to 11th that way, most likely, in the evaluation
of 2026-12-24. **Stopped by** `later_rounds` keeping what it has and saying `round 2: skipped`. Forced, with the timeout at
160 ms and two questions about French law: 0 results before, 25 now. The rule for every arm: a failed addition is left out and
named in `progress`, ✗ the search.

---

## 13. CI tests a different text arm than production runs

`SearchOps::text` has two SQL paths, chosen by probing for the RUM index:

```
RUM present   ORDER BY tsv <=> q.tq        one ordered index scan   ← what ships
RUM absent    ORDER BY ts_rank(...) DESC   score and sort every match
```

The plain integration job runs on `pgvector/pgvector`, which has no RUM extension, so it exercises the fallback: a
change to the RUM query would pass it green.

**Stopped by** a second integration job, `integration-rum`, which builds
`docker/Dockerfile.db` and runs the same `--ignored` tests against it.

! It asserts RUM is actually present before running them. A job that silently fell back
would pass green while testing exactly the path this one exists to stop testing — the
same failure, one level up.

A third job builds `docker/Dockerfile.engine` and checks the binary **refuses to start
without configuration**, because an image that builds can still produce something that
cannot run.

---

## Review rule

A change to routing, the candidate caps, the provider, the queue, or the cluster-update
path is checked against the relevant section above before it merges.
