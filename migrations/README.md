# migrations

! **The corpus schema is Ravel's**: generated from the bundle manifest by Ravel's
`src/bundle/schema.py` and applied by `ravel db prepare` (Ravel writes, Vera reads).
`dev_tools/pre_embed/schema.sql` is the copy the legacy `ingest.py` path and the test
fixtures (`dev_tools/fixtures/seed.py`) apply. Nothing in this directory is applied
automatically, by the engine or by anything else.

What lives here is what a corpus needs *after* ingestion, applied by hand:

| | |
|---|---|
| `0002_provenance_immutable.sql` | trigger forbidding UPDATEs to provenance columns |
| `0003_rum_text_index.sql` | the RUM index the text arm's ordering is served from; needed only at `TEXT_WEIGHT` > 0, and dropped from `std` on 2026-12-25 (15 GB) |
| `0004_bm25_index.sql` | the optional pg_search BM25 index for the sparse arm |
| `0005_corpus_canary.sql` | the corpus's own canary: a sentence and its vector, from the Ravel bundle |
| `0006_gate_foreign.sql` | the foreign jurisdictions the domain gate refuses unless retrieved text names them (`ROADMAP.md` Stage 1) |
| `0007_region_scope.sql` | `enacting_body` as a filterable field of `chunks_bm25`, and `corpus_regions`, the region names a question is matched against: the region arm (`ROADMAP.md`) |
| `0008_article_key.sql` | `public.vera_article_key` and an index on it: the named-article lookup in every language (`CITATIONS_FILE`, `crates/mcp/src/articles.rs`); per schema, ✗ applied by `ravel db prepare` yet |
| `0009_citation_index.sql` | `chunks_citation_idx`, a hash index on the whole citation: the word-for-word lookup (`CITED_CHUNKS`); optional, per schema, ✗ applied by `ravel db prepare` yet |
| `0010_refs_target_index.sql` | `chunk_refs_target_idx`: which passages refer to one (`REFERRED_BY_MAX`); optional, per schema, ✗ applied by `ravel db prepare` yet |
| `0011_article_titles.sql` | `chunks_article_title_idx`: the titles of the passages carrying an article number, so the named-article lookup reads them from the index alone, 1/14 to 1/50 of the pages; optional, per schema, ✗ applied by `ravel db prepare` yet |
| `0012_chunk_bits.sql` | `chunk_bits`: one bit a dimension of every row of `chunk_vectors`, in the same order, 1/13 of its size, on which a gate shortlists (`GATE_SHORTLIST`); optional, per schema, made again whenever `chunk_vectors` is, ✗ applied by `ravel db prepare` yet |

`dev_tools/load_corpus.sh <corpus>...` loads a finished Ravel bundle into `std`: `ravel db prepare`, then 0008-0012 and the
references, one corpus after another. Five corpora, 274,448 chunks, took three minutes (2026-12-25).

`ravel db prepare` (Ravel) applies the same guard and indexes as part of making a database ready; these files remain the manual path for a corpus loaded some other way.

```bash
psql "$DATABASE_URL" -f migrations/0003_rum_text_index.sql
```

`0001_init.sql` was deleted. It described a system that was never built —
`halfvec(4096)`, a `domains` table with pre-embedded anchors, `chunks`
partitioned by `HASH(cluster_id)`, `NOT NULL` provenance. The live corpus is
`halfvec(1024)`, has no `domains` table, is not partitioned, and has nullable
`source_url`. Keeping a schema file that contradicts the database in every
particular is worse than having none: it is the first thing someone reads.
