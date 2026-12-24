# CITATIONS — one provision, found through another source

**Status: the scoring (§2) is built; following a citation across corpora (§3) is designed, ✗ built.** What happens
when the right provision reaches the caller through a *different* document: a gazette copy, or a court decision
that says "on the basis of article L. 761-1 of the code de justice administrative". Built since, inside one corpus:
`refers_to`, the articles of its own law a result names, as pointers (`OUTPUT_CONTRACT.md` §2).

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

- France's official journal (`fr_jorf`) took questions from its codes (`fr_legi`) until each domain's own noise was
  subtracted from its standing (`DOMAIN_BASELINE_WEIGHT`, `EVAL.md` §3).
- Of French case law's 1,444,545 chunks 77.8% cite an article of a code and 27.0% a text by number. Served like any
  domain it outranked the statutes, so it is searched only when a question asks for judgments (`when_named`).

Collapsing the copies has been tried twice and dropped: the twin pushed down is often the copy from the right region.
Which copy is "the" answer is the caller's question, so the engine returns them and the eval scores them (§2).

## 2. What the eval does today · built

Every run reports two Recalls at @5 … @25 (`EVAL.md` §4):

- **strict**: the labelled chunk itself;
- **same text in any corpus** (`e2e.same_text`): a returned chunk carrying the labelled
  provision's text, from any corpus. Equal once normalized, or wholly inside the other
  when it is at least 40 words or a quarter of it, so a formula shared by 69,447 acts is
  not a match.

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
| `rewordings`, best a hypothetical answer in statute style (HyDE) | a question in lay words that no arm matches; the statute-style passage pulls the **law** itself, ✗ a decision about it | ✔ (`TOOL_SURFACE.md` §3, `EVAL.md` §3) |
| read `cites`, then `read_chunk` the target | a decision ranked first: the agent opens the provision it rests on | designed |
| `expand: ["citations"]` | the same, in one round, for an agent that wants it done | designed |

They do not compete. HyDE changes **what is retrieved**; citations change **what a
retrieved decision leads to**. An agent may send rewordings and ask for citations in the
same call: the rewordings are fused first, then the citations of the fused top results
are admitted. Vera guides through structure, never prose (`OUTPUT_CONTRACT.md`): the
`cites` field, and a `hint` when the top results are decisions citing one provision none
of them is.

## 5. How it is measured

1. A set of questions a judgment answers: none exists, so what case law adds is not measured.
2. The French article and issue sets with `expand: ["citations"]`, gate on and off, against the same without. Strict
   Recall counts a cited provision the engine returned, because it is the labelled chunk.
3. Default on only if strict Recall rises and no other set loses at @25.
