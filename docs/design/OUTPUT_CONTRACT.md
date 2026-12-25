# OUTPUT_CONTRACT.md

What `search_knowledge` returns, and why none of it is prose.

The types are in `crates/contract/src/contract.rs`. Field names there are the wire
format an agent parses: renaming one is a breaking change, not a refactor.

---

## 1. Vera returns evidence; the agent writes the prose

The user-facing answer is a summary plus links and locators a human can check. The
**calling agent** composes it. Vera returns everything needed to: ranked results with
snippets and component scores, complete provenance per result, and a ready-to-render
citation block.

Summarizing requires an LLM. An LLM inside the engine would break statelessness, add a
model round-trip to every call, and create the dependency this design exists to avoid.
Because Vera is called *by* an agent, the model already exists on the caller's side —
so summarization is free where it belongs and absent where it would be expensive.

Nothing in the response type holds a summary field, and nothing in it may ever hold
one.

---

## 2. Schema

```jsonc
{
  "success": true,
  "op": "search_knowledge",
  "query": "ketentuan sanksi keterlambatan pelaporan pajak",

  // Detected by the engine via the domain gate, ✗ supplied by the agent.
  // null when nothing matched above threshold — see §4.
  "detected_domain": "regulations",
  "domain_confidence": 0.88,
  "clusters_probed": 5,

  "results": [
    {
      "id": "reg::uu-28-2007::pasal-9::c3",
      "snippet": "Wajib Pajak yang terlambat ...",   // bounded preview, ✗ full text
      "score": 0.871,                                 // fused RRF score
      // ! Two of three arms. The text arm — the best performer at 40.9% — has
      // no field here, so a result it alone found shows all-zero components.
      // `dense` is the cosine to the question, read also for a result only the words found; 0 is "not
      // measured", which happens only without later rounds (`DENSE_TAIL_FROM=0`).
      "scores": { "dense": 0.83, "bm25": 0.61 },
      "source": {
        "title": "UU No. 28 Tahun 2007 — Ketentuan Umum Perpajakan",
        // The country (or union) whose documents these are, as the domain registry declares
        // it (`DOMAINS_FILE` `country`): read here, ✗ guessed from a domain id. Omitted for a
        // collection that belongs to no place.
        "jurisdiction": "Indonesia",
        // The document the passage belongs to (in law, the instrument), on the first result of each document in the list
        // (a later result of the same law omits it), each field as the publisher gave it (✗
        // normalised: `title` is an Act's name in one corpus, a CFR part's heading in another;
        // `date` ISO in one, `29 Agustus 1947` in another). Fields not recorded,
        // and the object when none was, are omitted.
        "document": {
          "title": "Ketentuan Umum dan Tata Cara Perpajakan",
          "type": "UNDANG-UNDANG",
          "number": "28",
          "year": 2007,
          "issuer": "Pemerintah Pusat",
          // The version in force, the edition or the publication date, as recorded.
          "date": "2007-07-17"
        },
        // How the publisher cites the provision, as Ravel built it (`chunks.identifier`):
        // what an answer names, and what `citation_block` prints. Omitted if none.
        "citation": "UU 28/2007 Pasal 9",
        // The publisher's own page for the document (Ravel `ravel pages`, table `doc_pages`),
        // checked on a sample at build time: what an answer links. `url` stays provenance,
        // where the bytes came from (an archive member, an API). Omitted where none was built.
        "page": "https://www.boe.es/buscar/act.php?id=BOE-A-2015-11430",
        "url": "https://...",                         // omitted if ingest recorded none
        // ! page is reachable only for a corpus ingested with page numbers.
        // The current one has no page column, so every locator is section-only.
        "locator": { "section": "Pasal 9 ayat (3)" }
      },
      // Articles of the same law this result names, resolved by Ravel (`chunk_refs`): what
      // the agent may `read_chunk` next. Pointers, ✗ results (`HUMAN.md` §7). Omitted if none.
      "refers_to": [{ "id": "b1c2…", "citation": "§ 17 InsO" }],
      // ! Present only when another regulation is KNOWN to have ended or changed this
      // one (`docs/design/SCORING.md` §11). Its absence means no revocation was found, ✗ that
      // the regulation is in force: the revoker may not be in the corpus.
      "currency": {
        "status": "revoked",                          // revoked | partially_revoked | amended
        "revoked_by": ["Peraturan Daerah Nomor 5 Tahun 2015 tentang ..."],  // as ingested
        "amended_total": 41   // only when a list was cut to its first 3 names
        // A CFR part changed after its edition names the Federal Register rule instead:
        // "89 FR 101884 (2024-12-17): Tip Regulations … — Final rule; technical amendment."
        // and gives its id to read, newest first, at most 3:
        // "read": [{ "id": "06076b9d…", "citation": "89 FR 101884" }]
      }
    }
  ],

  // Each collection the results come from, once: what it is, who publishes it, what kind of
  // documents, whose (`DOMAINS_FILE` `collection`, `publisher`, `kind`, `country`). Every
  // result names its own in `domain`. Fields not declared are omitted.
  "collections": [
    { "domain": "id_reg_markdown", "name": "Indonesian national regulations",
      "publisher": "JDIH / peraturan.go.id", "kind": "legislation", "jurisdiction": "Indonesia" }
  ],

  "citation_block": [
    // The country first, then the publisher's citation, then the page to open.
    { "index": 1, "text": "[1] Indonesia · UU 28/2007 Pasal 9 — https://..." }
  ],

  "summary_payload": {
    "snippets": ["...", "..."],
    "sources":  ["[1]", "[2]"],
    "coverage": "5 clusters probed, 3 distinct documents, top score 0.87"
  },

  // Hits from the GLOBAL exact-identifier path, which bypasses routing.
  "exact_matches": [
    { "id": "reg::uu-28-2007::pasal-9", "matched_on": "UU 28/2007" }
  ],

  "confidence": "high",        // high | medium | low | none — §4
  "progress": ["embedded query (1024 dims)", "probed 5 of 177 clusters", "..."],
  "token_estimate": 412,   // measured, ✗ constant — the response's own length / 4
  // true when scoring produced more candidates than `top_k` returned, so a
  // caller can tell a complete answer from the visible tenth of one.
  "truncated": false,
  "hint": null                 // present only when there is something to act on
}
```

`success` is first in the serialization, not by luck: `serde_json` runs with
`preserve_order` because without it keys sort alphabetically and that ordering silently
stops holding.

---

## 3. Provenance

The locator is the whole double-check promise.

| Field | Example | Verified by |
|---|---|---|
| `page` | `14` | opening the source at that page |
| `section` | `"Pasal 9 ayat (3)"` | reading that clause |

! `page` is **not populated by the current corpus** — there is no page column in
the schema and `to_results` sets it `None`. The field stays in the contract
because a future corpus ingested from paginated sources can fill it; until then
every locator is section-only, built from `chapter` and `article`.

Rules:

- Provenance is **captured at ingestion** and stored immutably with the chunk. The
  engine never synthesizes or guesses a link at query time.
- `url` is the **original** source a human clicks, never an internal path.
- Prefer the most precise locator available: clause > section > page.
- A missing `url` is **omitted**, not emptied. This corpus genuinely has chunks without
  one; an empty string would render as a link leading nowhere, which is worse than an
  honest absence.

`get_provenance` returns the same bundle for a set of ids, for an agent that wants to
verify without re-searching.

---

## 4. Confidence, and the honest empty answer

| Value | Means |
|---|---|
| `high` | strong top scores, an exact-identifier match, or agreement between arms |
| `medium` | moderate scores, single-arm support |
| `low` | top scores clustered and weak — the agent should widen or surface uncertainty |
| `none` | nothing matched the domain gate |

`exact_matches` is reported separately so the agent can see when a hit came from the
global identifier path rather than semantic routing. Those are the high-trust "this
regulation exists and here it is" results.

### Two empty answers, and they mean opposite things

Both return `success: true` with empty `results` — the engine worked correctly and
found nothing, which is deliberately distinct from an error. They differ in what the
agent should do next:

| | `detected_domain` | `clusters_probed` | the hint says |
|---|---|---|---|
| the gate refused | `null` | 0 | this engine does not cover the subject |
| the domain matched, retrieval found nothing | the corpus id | what was probed | rephrase, or name the regulation |

! An agent told `detected_domain: null` **stops asking** — correctly when the corpus
does not cover the subject, and wrongly when it does and only the phrasing missed. Both
cases used to return the first row, including a hint reading "query matched no known
knowledge base" when the domain had matched and clusters had been probed. It could even
carry non-empty `exact_matches` beside a null domain, which is self-contradictory.

`explain_routing` reports the same `detected_domain` for the same query, because it now
runs the gate rather than naming the corpus unconditionally.

---

## 5. Size discipline

- `search_knowledge` returns snippets and addresses, never documents. Full text comes
  from `read_chunk`, one chunk at a time, under a server cap a caller may lower but
  never raise.
- `get_provenance` honours at most `MAX_PROVENANCE_IDS` ids. An agent pasting a whole
  result set back is the normal case, and an uncapped id list is the one place a
  read-only server can still be made to allocate without limit.
- Every response carries `token_estimate` so the agent can budget its own context.
  Agentic loops are token-expensive, and the caller is the one that pays. It is
  **measured** — `len(json) / 4`, the same rule on all five tools — and costs one extra
  serialisation per reply. Four of the five used to return a constant, which is wrong by
  whatever the response actually was, in the direction that overruns.
