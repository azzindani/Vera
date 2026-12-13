# CITATIONS — one provision, found through another source

**Status: designed, ✗ built.** What happens when the right provision reaches the
caller through a *different* document: a gazette copy, or a court decision that says
"on the basis of article L. 761-1 of the code de justice administrative". How the eval
scores it today, how the engine would follow such a citation to the provision itself,
and how that sits beside what the agent already does (rewordings, HyDE). It generalizes
`TOOL_SURFACE.md` §6 (`expand: ["citations"]`, designed for Indonesia, parsed at query
time) to citations across corpora, resolved at ingest.

## 1. The scenario

A question has one right answer: a provision, labelled by its chunk id in the corpus that
holds the law (`fr_legi`, `at_ris` …). The same provision also lives elsewhere:

| where else | how | example |
|---|---|---|
| the gazette | the same text, as published | `fr_jorf` beside `fr_legi` |
| a court decision | quoted in full | "aux termes de l'article 1240 du code civil : « … »" |
| a court decision | cited, ✗ quoted | "sur le fondement de l'article L. 761-1 du code de justice administrative" |

The context is right in all three; only the source differs. A strict score counts all
three a miss, and the engine may rank the other source above the law:

- Adding `fr_jorf` to `std` took `fr_legi`'s set from 52.8% to 39.2% Recall@5
  (2026-12-12, `e2e.same_text_hits`): 69 of its 125 questions were answered by `fr_jorf`'s
  copy. Retrieval had not got worse.
- `fr_juri`, queued for `std`: 1,124,398 of its 1,444,545 chunks (77.8%) cite an article
  of a code, and 390,602 (27.0%) a text by number (`ravel build fr_juri`, signals stage,
  `work/fr_juri/build.log`). `at_judikatur`: 335,769 of 2,571,122 (13.1%) cite the
  gazette (2026-12-13). Once they are served, a decision citing the provision will often
  outrank the provision.

Collapsing the copies has been tried twice and dropped. Regional twins in the Indonesian
corpus (commit 943bec0, 2026-11-15): moving twins below the first copy cost Recall@5,
because the twin pushed down is often the copy from the right region. And migration 0009
on `fr_jorf` (2026-12-12), reverted without closing the gap; its run was not written down,
and it is not in `migrations/`. Which copy is "the" answer is the caller's question, so
the engine returns them and the eval scores them (§2).

## 2. What the eval does today · built

Every run reports two Recalls at @5 … @25 (`EVAL.md` §4):

- **strict**: the labelled chunk itself;
- **same text in any corpus** (`e2e.same_text`): a returned chunk carrying the labelled
  provision's text, from any corpus. Equal once normalized, or wholly inside the other
  when it is at least 40 words or a quarter of it, so a formula shared by 69,447 acts is
  not a match. `fr_legi`: 39.2 strict, 48.0 same text at @5.

That covers the gazette copy and the decision that **quotes** the provision. It does not
cover the decision that only **cites** it, and should not: that chunk does not carry the
provision, so a person cannot verify the answer from it. That case is for the engine.

## 3. Following a citation · designed

The cited provision is fetched, not guessed. Two halves, both deterministic, no model
(`CLAUDE.md` §5.1):

**At ingest (Ravel).** The citations are already extracted: each profile's `signals`
lists the patterns (`fr_juri`: `code_references`, `text_references`,
`decision_references`), and `chunk_signals` holds the matches. The new step resolves each
match to the chunk that holds the cited provision, in whichever corpus holds it, and
writes a sidecar:

```
chunk_citations (source_chunk_id, target_chunk_id, quote, resolution)
    resolution: resolved | ambiguous | unresolved
```

- Resolution is a lookup on the target corpus's own fields (code + article for
  `fr_legi`; type, number, year for a text), declared per profile in YAML, ✗ code.
- An unresolved citation is kept and marked, never pointed at a near match
  (`CLAUDE.md` §7.8). A citation to a provision since amended resolves to the version
  the target corpus holds, and says so.
- Cross-corpus, so it runs after both corpora are loaded, as a post-load pass, and is
  disposable: dropped and rebuilt without touching `chunks`.

**At query time (Vera).** For a result that has citations:

- `cites` on the result: each resolved target's id and the citing quote. Always on; it is
  a few ids, and it is what lets the agent decide (§4).
- `expand: ["citations"]`: the cited provisions are admitted into the reply, marked
  `expanded_from: <citing chunk>`, like `siblings` (`TOOL_SURFACE.md` §6): admitted,
  ✗ merged, no invented score. Opt-in until measured (`CLAUDE.md` §5.10).

Open, to settle by measurement: whether an admitted provision must also pass the
relevance gate (`bm25::evidence` against the query). The decision matched the query; the
provision it cites may use other words. Both are run, and the eval picks.

## 4. Where the agent comes in

The engine never rewrites a query, and the agent already can:

| the agent's move | what it fixes | built |
|---|---|---|
| `rewordings`, best a hypothetical answer in statute style (HyDE) | a question in lay words that no arm matches; the statute-style passage pulls the **law** itself, ✗ a decision about it | ✔, +3 points Recall@25 for a writer who does not know the answer (`TOOL_SURFACE.md` §3) |
| read `cites`, then `read_chunk` the target | a decision ranked first: the agent opens the provision it rests on | designed |
| `expand: ["citations"]` | the same, in one round, for an agent that wants it done | designed |

They do not compete. HyDE changes **what is retrieved**; citations change **what a
retrieved decision leads to**. An agent may send rewordings and ask for citations in the
same call: the rewordings are fused first, then the citations of the fused top results
are admitted. Vera guides through structure, never prose (`OUTPUT_CONTRACT.md`): the
`cites` field, and a `hint` when the top results are decisions citing one provision none
of them is.

## 5. How it is measured

Not before a corpus of decisions is in `std`; `fr_juri` is the first.

1. After `fr_juri` loads: the `fr_legi` set and the French issue set, strict and same
   text, with the std settings (`EVAL.md` §1), against the same sets before the load.
   That is the size of the problem.
2. The same runs with `expand: ["citations"]`, gate on and off. Strict Recall counts a
   cited provision the engine returned, because it is the labelled chunk.
3. Default on only if strict Recall rises and no other set loses at @25.
