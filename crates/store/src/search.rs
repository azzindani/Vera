//! The read-only query surface: three retrieval arms plus the routing bypass.
//!
//! ! **Nothing here returns a vector**, and that — ✗ any loop shape — is why the
//! engine's resident set is flat. Every arm selects `(id, score)` under a
//! `LIMIT`, so Postgres performs the scan and a few hundred short rows cross the
//! wire. Measured engine peak RSS is 14 / 12 / 14 MB at `CLUSTER_BATCH` 1 / 2 / 5
//! (`docs/operations/HARDWARE.md` §5). Adding a column that returns `dense` would undo the
//! guarantee that the loop below is often credited with.
//!
//! ! Clusters are scanned in **batches of `CLUSTER_BATCH`** (`CLAUDE.md` §7.5).
//! This is a **latency** knob: one statement over five clusters is 3× faster than
//! five statements (81 ms against 268 ms), worth −182 ms end to end. It is
//! configuration rather than a constant because hardcoding it would hardcode a
//! limit, which §7.12 forbids — ✗ because it trades memory for speed. It does
//! not; that was arithmetic this module used to assert and the measurement
//! refuted.
//!
//! ! The cluster-sized working set is real and belongs to **Postgres** — median
//! 4.2 MB, worst 23.4 MB of pages per cluster — bounded by `shared_buffers`,
//! `work_mem` and the database container's limit. No setting in this crate
//! governs it.

use std::collections::HashMap;

use deadpool_postgres::Pool;
use tokio_postgres::Row;

use crate::{CorpusMeta, StoreError, dense_literal};

// ! Vector parameters are bound as `$1::text::halfvec`, never `$1::halfvec`.
// The latter makes Postgres infer the PARAMETER type as halfvec, and
// tokio-postgres then refuses to send a Rust string for it (WrongType). Casting
// text -> vector inside the query keeps the wire type text, which is the only
// type both sides agree on.

/// One scored hit from a single arm.
#[derive(Debug, Clone, PartialEq)]
pub struct Scored {
    pub id: String,
    /// Arm-native score. Comparable within an arm, ✗ across arms — which is
    /// why fusion works on ranks (`engine::fusion`).
    pub score: f32,
}

/// One chunk of a document searched by a later round (`SearchOps::within_documents`).
///
/// ! Ranks, ✗ a fused score. The caller fuses them, as it fuses the arms: inside one
/// document a dense distance and a text rank are no more comparable than across the
/// corpus.
#[derive(Debug, Clone, PartialEq)]
pub struct DocHit {
    pub id: String,
    pub doc_id: String,
    pub chapter: Option<String>,
    pub article: Option<String>,
    /// Cosine distance to the question.
    pub distance: f32,
    /// 1-based, within its document.
    pub dense_rank: i64,
    /// 1-based, within its document; text that matches no term ranks after all that do.
    pub text_rank: i64,
}

/// Which regulation a candidate belongs to · the key sibling expansion walks.
///
/// ! All three parts, ✗ number and year. `chunks_identifier_idx` is
/// `(regulation_type, regulation_number, year)` and the tier is the leading
/// column, so this is both the correct key and the fast one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SiblingKey<'a> {
    pub regulation_type: &'a str,
    pub regulation_number: &'a str,
    pub year: Option<i32>,
}

impl<'a> SiblingKey<'a> {
    /// `None` when the row does not carry enough identity to walk from.
    #[must_use]
    pub fn of(row: &'a ChunkRow) -> Option<Self> {
        Some(Self {
            regulation_type: row.regulation_type.as_deref()?,
            regulation_number: row.regulation_number.as_deref()?,
            year: row.year,
        })
    }
}

/// A passage that refers to another one (`SearchOps::referring`): its citation as the
/// publisher writes it, and its heading ("509. Exception for home loan"), which says why.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Referrer {
    pub id: String,
    pub citation: Option<String>,
    pub heading: Option<String>,
}

/// A hit from the global exact-identifier path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExactHit {
    pub id: String,
    pub matched_on: String,
    /// The chunk's structural labels, so the caller can put operative text before
    /// an annex of the same article (`chunks.chapter` is `PENJELASAN - ...` for the
    /// explanation of `Pasal 6`, whose `article` is also `Pasal 6`).
    pub chapter: Option<String>,
    pub article: Option<String>,
}

/// A reference the query named, as `SearchOps::named` looks it up.
#[derive(Debug, Clone, Copy)]
pub struct NamedRef<'a> {
    /// Every stored spelling of the tier the user typed; empty when none was typed.
    pub types: &'a [String],
    pub number: &'a str,
    pub year: Option<i32>,
    /// Uppercased region words; each must appear in the title or the enacting body.
    pub region: &'a [String],
    /// "Pasal 14" as `chunks.article` stores it.
    pub article: Option<&'a str>,
}

/// A document named by the sidecar: its id, and a title a reader can cite.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Cited {
    pub doc_id: String,
    pub title: String,
    /// A chunk of it the agent can `read_chunk`, where one is known (`later_changes`).
    pub read: Option<String>,
}

/// What Ravel's sidecars say about the document a chunk belongs to (`RELATIONS.md`).
///
/// ! `status` is `revoked`, `partially_revoked`, `amended` or `none_known`. `none_known`
/// is the ABSENCE of a known revocation, never a claim that the regulation is in force:
/// the regulation that revoked it may not be in the corpus.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Currency {
    pub doc_id: String,
    pub status: String,
    pub revoked_by: Vec<Cited>,
    pub amended_by: Vec<Cited>,
}

impl Currency {
    /// Whether a reader should be told anything: some document ended or changed this one.
    #[must_use]
    pub fn is_noteworthy(&self) -> bool {
        self.status != "none_known"
    }
}

/// Read-only operations over an ingested corpus.
pub struct SearchOps {
    pool: Pool,
    /// Whether this corpus has the RUM index. Probed once, on first text
    /// search, then cached for the life of the process.
    rum: std::sync::OnceLock<bool>,
    /// Whether this corpus has the `pg_search` BM25 index (migration 0004).
    /// Same contract as `rum`: probed once, cached, and its absence costs
    /// latency rather than answers.
    bm25: std::sync::OnceLock<bool>,
    /// Whether this corpus carries Ravel's `doc_status` sidecar and `chunks.doc_id`.
    /// Probed once, cached; a corpus loaded before they existed serves as it always did.
    currency: std::sync::OnceLock<bool>,
    /// Whether `chunks.identifier` exists (Ravel's standard). Probed once, cached.
    identifier: std::sync::OnceLock<bool>,
    /// Whether `chunks` has `enacting_body` and `effective_date` (`document_columns`).
    document: std::sync::OnceLock<bool>,
    /// Whether `doc_pages` exists. Probed once, cached.
    pages: std::sync::OnceLock<bool>,
    /// Whether `chunk_refs` exists. Probed once, cached.
    refs: std::sync::OnceLock<bool>,
    /// Whether `later_changes` exists (Ravel `CHANGES.md`). Probed once, cached.
    changes: std::sync::OnceLock<bool>,
    /// Whether this corpus carries `chunk_vectors`, the dense column stored again
    /// in cluster order. Same contract: probed once, cached, absence costs latency.
    vectors: std::sync::OnceLock<bool>,
    /// Whether `chunk_bits` exists (`migrations/0012_chunk_bits.sql`). Probed once, cached.
    bits: std::sync::OnceLock<bool>,
    /// Run on every checkout, when the pool is shared by several schemas: the
    /// `SET search_path` that makes this corpus's tables the ones every unqualified query
    /// reads. `None` for a pool of this corpus alone, whose connections carry the path.
    path: Option<String>,
}

impl SearchOps {
    #[must_use]
    pub fn new(pool: Pool) -> Self {
        Self {
            pool,
            rum: std::sync::OnceLock::new(),
            bm25: std::sync::OnceLock::new(),
            currency: std::sync::OnceLock::new(),
            identifier: std::sync::OnceLock::new(),
            document: std::sync::OnceLock::new(),
            pages: std::sync::OnceLock::new(),
            refs: std::sync::OnceLock::new(),
            changes: std::sync::OnceLock::new(),
            vectors: std::sync::OnceLock::new(),
            bits: std::sync::OnceLock::new(),
            path: None,
        }
    }

    /// Operations on `schema` over a pool other schemas share: each checkout sets the
    /// connection's `search_path` first. `None` is the database's own default path.
    ///
    /// ! One pool per database, ✗ one per schema. Each schema's pool kept the connections
    /// its busiest moment opened, so an engine serving 16 domains of one database could
    /// hold 16 × (`MAX_CONCURRENCY` × 3 + 2) = 320; measured 119 idle of a server's 120,
    /// and a second engine on the same database could not start (2026-12-09). Shared, the
    /// engine holds what one request at a time across all of them needs.
    ///
    /// ! Safe because no statement here is prepared once and reused: each query is
    /// planned on the connection's path at the time it runs, so a connection that last
    /// served another schema cannot answer from that schema's tables.
    ///
    /// # Errors
    /// [`StoreError::Pool`] for a schema that is not a plain name (`crate::plain_schema`).
    pub fn in_schema(pool: Pool, schema: Option<&str>) -> Result<Self, StoreError> {
        let path = match schema {
            Some(name) => {
                crate::plain_schema(name)?;
                format!("SET search_path TO {name}, public")
            }
            None => "RESET search_path".to_owned(),
        };
        Ok(Self {
            path: Some(path),
            ..Self::new(pool)
        })
    }

    /// Whether the dense arm can read `chunk_vectors` here.
    ///
    /// ! The side table is the layout that makes routing hold on a COLD cache.
    /// `cluster_id` is assigned after the rows exist, so in `chunks` a cluster's
    /// ~2,000 rows are scattered over the heap and every vector is a TOAST fetch:
    /// measured on the 1.7M corpus, a cold 5-cluster probe read 114K buffers and
    /// took 7.3 s. `chunk_vectors` holds `(cluster_id, id, dense)` for servable
    /// rows only, sorted by cluster, with `dense` stored PLAIN (inline, ✗ TOAST),
    /// so a probe is a few contiguous megabytes (`docs/operations/HARDWARE.md` §4).
    ///
    /// ! It holds ONLY servable rows: whoever builds it applies `indexable`, so the
    /// arm does not join back to `chunks` to check it.
    async fn has_vectors(&self) -> Result<bool, StoreError> {
        if let Some(v) = self.vectors.get() {
            return Ok(*v);
        }
        let c = self.client().await?;
        let row = c
            .query_one("SELECT to_regclass('chunk_vectors') IS NOT NULL", &[])
            .await?;
        let found: bool = row.get(0);
        let _ = self.vectors.set(found);
        Ok(found)
    }

    /// Whether the gate can shortlist on `chunk_bits` here: one bit a dimension of every row of
    /// `chunk_vectors`, in the same order, at 1/13 of its pages.
    async fn has_bits(&self) -> Result<bool, StoreError> {
        if let Some(v) = self.bits.get() {
            return Ok(*v);
        }
        let c = self.client().await?;
        let row = c
            .query_one(
                "SELECT to_regclass('chunk_bits') IS NOT NULL
                    AND to_regclass('chunk_vectors') IS NOT NULL",
                &[],
            )
            .await?;
        let found: bool = row.get(0);
        let _ = self.bits.set(found);
        Ok(found)
    }

    /// Whether `doc_status` and `chunks.doc_id` are here.
    ///
    /// ! Probed, ✗ assumed, and its absence costs a label, ✗ an answer: every corpus built
    /// before Ravel wrote relations has neither, and must keep serving.
    /// `identifier` or a NULL in its place, for a SELECT list.
    async fn identifier_column(&self) -> Result<&'static str, StoreError> {
        let found = if let Some(v) = self.identifier.get() {
            *v
        } else {
            let c = self.client().await?;
            let row = c
                .query_one(
                    "SELECT EXISTS (SELECT 1 FROM information_schema.columns
                                    WHERE table_schema = current_schema()
                                      AND table_name = 'chunks' AND column_name = 'identifier')",
                    &[],
                )
                .await?;
            let found: bool = row.get(0);
            let _ = self.identifier.set(found);
            found
        };
        Ok(if found {
            "identifier"
        } else {
            "NULL::text AS identifier"
        })
    }

    /// `enacting_body, effective_date`, or NULLs in their place, for a SELECT list.
    ///
    /// ! Probed like `identifier`: a corpus loaded before Ravel wrote them must keep serving
    /// (the CI fixture has neither, 2026-12-19).
    async fn document_columns(&self) -> Result<&'static str, StoreError> {
        let found = if let Some(v) = self.document.get() {
            *v
        } else {
            let c = self.client().await?;
            let row = c
                .query_one(
                    "SELECT count(*) = 2 FROM information_schema.columns
                     WHERE table_schema = current_schema() AND table_name = 'chunks'
                       AND column_name IN ('enacting_body', 'effective_date')",
                    &[],
                )
                .await?;
            let found: bool = row.get(0);
            let _ = self.document.set(found);
            found
        };
        Ok(if found {
            "c.enacting_body, c.effective_date"
        } else {
            "NULL::text AS enacting_body, NULL::text AS effective_date"
        })
    }

    async fn has_pages(&self) -> Result<bool, StoreError> {
        if let Some(v) = self.pages.get() {
            return Ok(*v);
        }
        let c = self.client().await?;
        let row = c
            .query_one("SELECT to_regclass('doc_pages') IS NOT NULL", &[])
            .await?;
        let found: bool = row.get(0);
        let _ = self.pages.set(found);
        Ok(found)
    }

    async fn has_changes(&self) -> Result<bool, StoreError> {
        if let Some(v) = self.changes.get() {
            return Ok(*v);
        }
        let c = self.client().await?;
        let row = c
            .query_one("SELECT to_regclass('later_changes') IS NOT NULL", &[])
            .await?;
        let found: bool = row.get(0);
        let _ = self.changes.set(found);
        Ok(found)
    }

    async fn has_refs(&self) -> Result<bool, StoreError> {
        if let Some(v) = self.refs.get() {
            return Ok(*v);
        }
        let c = self.client().await?;
        let row = c
            .query_one("SELECT to_regclass('chunk_refs') IS NOT NULL", &[])
            .await?;
        let found: bool = row.get(0);
        let _ = self.refs.set(found);
        Ok(found)
    }

    /// The articles of its own law each of `ids` names, in its order, at most `per` each:
    /// `id → [(target id, target citation)]`. Empty for a corpus without `chunk_refs`.
    ///
    /// # Errors
    /// Database failure.
    pub async fn references(
        &self,
        ids: &[String],
        per: i64,
    ) -> Result<HashMap<String, Vec<(String, Option<String>)>>, StoreError> {
        let mut out: HashMap<String, Vec<(String, Option<String>)>> = HashMap::new();
        if ids.is_empty() || per <= 0 || !self.has_refs().await? {
            return Ok(out);
        }
        let ident = self.identifier_column().await?;
        let c = self.client().await?;
        let rows = c
            .query(
                &format!(
                    "SELECT r.chunk_id, r.target_id, {ident}
                     FROM chunk_refs r JOIN chunks c ON c.id = r.target_id
                     WHERE r.chunk_id = ANY($1) AND r.ord < $2
                     ORDER BY r.chunk_id, r.ord"
                ),
                &[&ids, &i16::try_from(per).unwrap_or(i16::MAX)],
            )
            .await?;
        for r in &rows {
            out.entry(r.get(0)).or_default().push((r.get(1), r.get(2)));
        }
        Ok(out)
    }

    /// The passages that refer to `id`, nearest in the document first, at most `k`, each
    /// provision once; and how many refer to it in all. Empty without `chunk_refs`.
    ///
    /// ! The other direction of [`Self::references`]. An exception names the rule, ✗ the rule
    /// its exceptions: `Cap. 622 s. 509` (a home loan) says "not prohibited by section 500",
    /// and s. 500 says nothing of it. Of 169 provisions that belong together in an answer, 32
    /// are reached by a sibling's own references, 60 by both directions (`HUMAN.md` §12).
    ///
    /// # Errors
    /// Database failure.
    pub async fn referring(&self, id: &str, k: usize) -> Result<(Vec<Referrer>, i64), StoreError> {
        if k == 0 || !self.has_refs().await? {
            return Ok((Vec::new(), 0));
        }
        let ident = self.identifier_column().await?;
        let c = self.client().await?;
        // ! More rows than are kept: a long provision is several chunks under one citation.
        let rows = c
            .query(
                &format!(
                    "SELECT c.id, {ident}, c.locator_section, count(*) OVER ()
                     FROM chunk_refs r
                     JOIN chunks c ON c.id = r.chunk_id
                     WHERE r.target_id = $1 AND r.chunk_id <> $1
                     ORDER BY abs(coalesce(c.seq, 0)
                                  - coalesce((SELECT t.seq FROM chunks t WHERE t.id = $1), 0)),
                              c.seq, c.id
                     LIMIT $2"
                ),
                &[&id, &i64::try_from(k * 4).unwrap_or(i64::MAX)],
            )
            .await?;
        let total = rows.first().map_or(0, |r| r.get(3));
        let mut out: Vec<Referrer> = Vec::new();
        for r in &rows {
            let one = Referrer {
                id: r.get(0),
                citation: r.get(1),
                heading: r.get(2),
            };
            let seen = one.citation.is_some() && out.iter().any(|o| o.citation == one.citation);
            if !seen && out.len() < k {
                out.push(one);
            }
        }
        Ok((out, total))
    }

    /// The passage the provision of `id` goes on in: the next one of its document, when it
    /// carries the same citation. `None` at a provision's end, and without citations.
    ///
    /// ! A long provision is several chunks under one citation, and reading one to its end
    /// looked like reading it all: an agent read the first of the three parts of `C-26,
    /// Schedule VI`, and the deadlines it then could not find stand in the second.
    ///
    /// # Errors
    /// Database failure.
    pub async fn next_part(&self, id: &str) -> Result<Option<String>, StoreError> {
        if self.identifier_column().await? != "identifier" {
            return Ok(None);
        }
        let c = self.client().await?;
        let row = c
            .query_opt(
                "SELECT n.id
                 FROM chunks c
                 JOIN LATERAL (SELECT id, identifier FROM chunks
                               WHERE doc_id = c.doc_id AND seq > c.seq
                               ORDER BY seq LIMIT 1) n ON true
                 WHERE c.id = $1 AND c.doc_id <> '' AND n.identifier = c.identifier",
                &[&id],
            )
            .await?;
        Ok(row.map(|r| r.get(0)))
    }

    async fn has_currency(&self) -> Result<bool, StoreError> {
        if let Some(v) = self.currency.get() {
            return Ok(*v);
        }
        let c = self.client().await?;
        let row = c
            .query_one(
                "SELECT to_regclass('doc_status') IS NOT NULL
                    AND EXISTS (SELECT 1 FROM information_schema.columns
                                WHERE table_schema = current_schema()
                                  AND table_name = 'chunks' AND column_name = 'doc_id')",
                &[],
            )
            .await?;
        let found: bool = row.get(0);
        let _ = self.currency.set(found);
        Ok(found)
    }

    /// Whether `ORDER BY tsv <=> tq` can be served from an index here.
    ///
    /// ! Probed, ✗ assumed. RUM is an accelerator, not a requirement: it is
    /// built from source rather than shipped in `pgvector/pgvector:pg16`, so
    /// CI and a fresh clone run without it. Both paths return the same rows —
    /// measured 98.9% top-20 overlap and the same rank-1 on 44/44 eval
    /// queries — so falling back costs latency, ✗ answers.
    async fn has_rum(&self) -> Result<bool, StoreError> {
        if let Some(v) = self.rum.get() {
            return Ok(*v);
        }
        let c = self.client().await?;
        let row = c
            .query_one(
                "SELECT EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'rum')
                    AND EXISTS (SELECT 1 FROM pg_class WHERE relname = 'chunks_tsv_rum')",
                &[],
            )
            .await?;
        let found: bool = row.get(0);
        let _ = self.rum.set(found);
        Ok(found)
    }

    /// Whether `pg_search` and its index are present (migration 0004).
    ///
    /// ! The same optional-extension contract as `has_rum`, and for the same
    /// reason: `pg_search` is not in stock Postgres, so CI and a fresh clone run
    /// without it. Both paths are BM25 over the same text and return
    /// substantially the same rows — measured 84.4% Jaccard at depth 100, and
    /// fused recall identical at @20 and @50 (`dev_tools/eval/studies/fused_bm25.py`) —
    /// so falling back costs latency, ✗ answers.
    ///
    /// ! It costs a LOT of latency: 1,858 ms against 6,282 ms at 5M rows, and
    /// the fallback is the worst-scaling arm in the system (41.9× for 14× the
    /// rows, `docs/operations/HARDWARE.md` §4). This probe is why that is a deployment
    /// choice rather than a code change.
    async fn has_bm25(&self) -> Result<bool, StoreError> {
        if let Some(v) = self.bm25.get() {
            return Ok(*v);
        }
        let c = self.client().await?;
        let row = c
            .query_one(
                "SELECT EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'pg_search')
                    AND EXISTS (SELECT 1 FROM pg_class WHERE relname = 'chunks_bm25')",
                &[],
            )
            .await?;
        let found: bool = row.get(0);
        let _ = self.bm25.set(found);
        Ok(found)
    }

    async fn client(&self) -> Result<deadpool_postgres::Object, StoreError> {
        let c = self
            .pool
            .get()
            .await
            .map_err(|e| StoreError::Pool(e.to_string()))?;
        if let Some(path) = &self.path {
            // ! One round trip per checkout, ✗ per query: a checkout serves one arm's query.
            c.batch_execute(path).await?;
        }
        Ok(c)
    }

    /// Connections the server accepts from ordinary users (`max_connections` less the
    /// superuser reserve), and how many are open now. Read once, at startup.
    ///
    /// # Errors
    /// The database could not be asked.
    pub async fn connection_capacity(&self) -> Result<(usize, usize), StoreError> {
        let c = self.client().await?;
        let row = c
            .query_one(
                "SELECT current_setting('max_connections')::int
                        - current_setting('superuser_reserved_connections')::int,
                        (SELECT count(*)::int FROM pg_stat_activity)",
                &[],
            )
            .await?;
        let (accepts, open): (i32, i32) = (row.get(0), row.get(1));
        Ok((
            usize::try_from(accepts).unwrap_or(0),
            usize::try_from(open).unwrap_or(0),
        ))
    }

    /// Load the corpus recipe. Startup calls this before serving anything.
    ///
    /// # Errors
    /// [`StoreError::NoCorpus`] when nothing has been ingested.
    pub async fn corpus_meta(&self) -> Result<CorpusMeta, StoreError> {
        let c = self.client().await?;
        let row = c
            .query_opt(
                // ! `to_jsonb(corpus_meta) ->> ...` rather than naming the column.
                // Every corpus loaded before Ravel added `scoring_vocabulary` has a
                // table without it, and naming a missing column is an error, not a
                // NULL. Through `to_jsonb` the key is simply absent and the result is
                // NULL -- so one query serves both schemas with no probe and no
                // version flag.
                //
                // ! The same trick serves the instruction, whose columns differ by
                // schema: the older one has `dense_instruction`, Ravel's has a style and
                // separate document and query strings. `query_prefix` reads whichever is
                // there. The sparse columns are nullable in Ravel's schema (a corpus with
                // no sparse arm records none), so they are read as optional.
                "SELECT id, dense_model, dense_dim, dense_pooling, dense_normalize,
                        sparse_scheme, sparse_dim, sparse_vocab_sha256,
                        to_jsonb(corpus_meta) ->> 'dense_instruction',
                        to_jsonb(corpus_meta) ->> 'scoring_vocabulary',
                        to_jsonb(corpus_meta) ->> 'dense_instruction_style',
                        to_jsonb(corpus_meta) ->> 'dense_query_instruction',
                        to_jsonb(corpus_meta) ->> 'gate'
                 FROM corpus_meta ORDER BY created_at DESC LIMIT 1",
                &[],
            )
            .await?
            .ok_or(StoreError::NoCorpus)?;
        Ok(CorpusMeta {
            id: row.get(0),
            dense_model: row.get(1),
            dense_dim: row.get(2),
            dense_pooling: row.get(3),
            dense_normalize: row.get(4),
            sparse_scheme: row.get::<_, Option<String>>(5).unwrap_or_default(),
            sparse_dim: row.get::<_, Option<i32>>(6).unwrap_or_default(),
            sparse_vocab_sha256: row.get::<_, Option<String>>(7).unwrap_or_default(),
            dense_instruction: crate::query_prefix(
                row.get(8),
                row.get::<_, Option<String>>(10).as_deref(),
                row.get::<_, Option<String>>(11).as_deref(),
            )?,
            scoring_vocabulary: row.get(9),
            gate: row.get(12),
        })
    }

    /// Layer-2 centroids, loaded hot at startup and kept in memory.
    ///
    /// # Errors
    /// Database failure.
    pub async fn centroids(&self) -> Result<Vec<(i32, Vec<f32>)>, StoreError> {
        let c = self.client().await?;
        let rows = c
            .query("SELECT id, centroid::text FROM clusters ORDER BY id", &[])
            .await?;
        Ok(rows
            .iter()
            .map(|r| (r.get(0), parse_vector(r.get(1))))
            .collect())
    }

    /// Whether this database carries a parent level for two-level routing
    /// (`cluster_parents` and `clusters.parent_id`, written by Ravel's `db prepare`).
    ///
    /// # Errors
    /// Database failure.
    pub async fn has_parents(&self) -> Result<bool, StoreError> {
        let c = self.client().await?;
        let row = c
            .query_one(
                "SELECT to_regclass('cluster_parents') IS NOT NULL
                    AND EXISTS (SELECT 1 FROM information_schema.columns
                                WHERE table_schema = current_schema()
                                  AND table_name = 'clusters' AND column_name = 'parent_id')",
                &[],
            )
            .await?;
        Ok(row.get(0))
    }

    /// The parent centroids · the only routing level held hot when there are two.
    ///
    /// # Errors
    /// Database failure.
    pub async fn parents(&self) -> Result<Vec<(i32, Vec<f32>)>, StoreError> {
        let c = self.client().await?;
        let rows = c
            .query(
                "SELECT id, centroid::text FROM cluster_parents ORDER BY id",
                &[],
            )
            .await?;
        Ok(rows
            .iter()
            .map(|r| (r.get(0), parse_vector(r.get(1))))
            .collect())
    }

    /// How many leaf clusters exist · what `explain_routing` and the gate's staleness
    /// check count, whether or not the leaves are held in memory.
    ///
    /// # Errors
    /// Database failure.
    pub async fn leaf_count(&self) -> Result<usize, StoreError> {
        let c = self.client().await?;
        let n: i64 = c
            .query_one("SELECT count(*) FROM clusters", &[])
            .await?
            .get(0);
        Ok(usize::try_from(n).unwrap_or(0))
    }

    /// The `k` leaf clusters nearest the query among the children of `parents`.
    ///
    /// ! Postgres ranks the leaves and returns `(id, similarity)`; the centroids never
    /// cross the wire, the same rule every arm keeps (`CLAUDE.md` §7.5). Ties break on
    /// id, as `engine::select_clusters` breaks them.
    ///
    /// # Errors
    /// Database failure.
    pub async fn leaves_near(
        &self,
        parents: &[i32],
        query: &[f32],
        k: i64,
    ) -> Result<Vec<(i32, f32)>, StoreError> {
        let c = self.client().await?;
        let rows = c
            .query(
                "SELECT id, (1.0 - (centroid <=> $1::text::halfvec))::real AS sim
                 FROM clusters WHERE parent_id = ANY($2)
                 ORDER BY centroid <=> $1::text::halfvec, id
                 LIMIT $3",
                &[&dense_literal(query), &parents, &k],
            )
            .await?;
        Ok(rows.iter().map(|r| (r.get(0), r.get(1))).collect())
    }

    /// Dense top-k within **one batch of clusters**.
    ///
    /// ! The caller decides the batch size. Passing every probed cluster in one
    /// call is **allowed and measured safe** for this process — engine RSS does
    /// not move with the window — but it widens the statement Postgres plans,
    /// and that side is unmeasured. The pipeline chunks by `CLUSTER_BATCH` so
    /// the width stays a stated choice rather than a consequence of
    /// `clusters_probed`.
    ///
    /// ! `k` is a budget for the WHOLE window, ✗ per cluster, because one
    /// `LIMIT` cannot be per-partition. A caller batching `m` clusters must
    /// therefore ask for `m × k` or the window silently returns a fraction of
    /// what the same clusters yield one at a time — batching would quietly
    /// change results, which is the one thing it must not do.
    ///
    /// # Errors
    /// Database failure.
    pub async fn dense_in_clusters(
        &self,
        cluster_ids: &[i32],
        query: &[f32],
        k: i64,
    ) -> Result<Vec<Scored>, StoreError> {
        if cluster_ids.is_empty() {
            return Ok(Vec::new());
        }
        let sql = if self.has_vectors().await? {
            "SELECT id, 1.0 - (dense <=> $1::text::halfvec) AS sim
             FROM chunk_vectors
             WHERE cluster_id = ANY($2)
             ORDER BY dense <=> $1::text::halfvec, id
             LIMIT $3"
        } else {
            "SELECT id, 1.0 - (dense <=> $1::text::halfvec) AS sim
             FROM chunks
             WHERE indexable AND dense IS NOT NULL AND cluster_id = ANY($2)
             ORDER BY dense <=> $1::text::halfvec, id
             LIMIT $3"
        };
        let c = self.client().await?;
        let rows = c
            .query(
                sql,
                &[&dense_literal(query), &cluster_ids, &(k * OVERFETCH)],
            )
            .await?;
        Ok(settle(rows.iter().map(scored_f64).collect(), k))
    }

    /// The `k` chunks of `cluster_ids` nearest `query`, as [`Self::dense_in_clusters`], out of the
    /// `per_cluster` times as many nearest by one bit a dimension as there are clusters: what a gate asks, which wants the best chunk
    /// of each domain and would read every full vector of its clusters to find it.
    ///
    /// ! The score is the full vector's cosine, the same number, so a gate's floor and the ranking
    /// of domains mean what they did. Only a best chunk outside the shortlist is missed.
    /// ! A cluster, ✗ in all: a shortlisted chunk costs about 4 pages, so the 240 that suit twelve
    /// clusters (8,000 pages of full vectors) would read more than the 667 of one.
    /// ! `per_cluster` 0, too few for `k`, or a corpus without `chunk_bits`: the full vectors.
    ///
    /// # Errors
    /// Database failure.
    pub async fn nearest_in_clusters(
        &self,
        cluster_ids: &[i32],
        query: &[f32],
        k: i64,
        per_cluster: i64,
    ) -> Result<Vec<Scored>, StoreError> {
        let shortlist =
            per_cluster.saturating_mul(i64::try_from(cluster_ids.len()).unwrap_or(i64::MAX));
        if cluster_ids.is_empty() || shortlist < k.max(1) || !self.has_bits().await? {
            return self.dense_in_clusters(cluster_ids, query, k).await;
        }
        let c = self.client().await?;
        let rows = c
            .query(
                "SELECT v.id, 1.0 - (v.dense <=> $1::text::halfvec) AS sim
                   FROM (SELECT id FROM chunk_bits
                          WHERE cluster_id = ANY($2)
                          ORDER BY bits <~> binary_quantize($1::text::halfvec), id
                          LIMIT $3) s
                   JOIN chunk_vectors v USING (id)",
                &[&dense_literal(query), &cluster_ids, &shortlist],
            )
            .await?;
        Ok(settle(rows.iter().map(scored_f64).collect(), k))
    }

    /// One cluster · the `CLUSTER_BATCH=1` case, kept for callers that mean it.
    ///
    /// # Errors
    /// Database failure.
    pub async fn dense_in_cluster(
        &self,
        cluster_id: i32,
        query: &[f32],
        k: i64,
    ) -> Result<Vec<Scored>, StoreError> {
        self.dense_in_clusters(&[cluster_id], query, k).await
    }

    /// BM25 top-k over the whole corpus · the lexical arm.
    ///
    /// Two implementations of one arm, chosen by what the database has:
    ///
    /// - **`pg_search`** (migration 0004): Tantivy's BM25 served from a real
    ///   index. Posting lists, ✗ a scan.
    /// - **`sparsevec`**: BM25 weights precomputed by the corpus compiler and
    ///   compared with pgvector's `<#>`. No index exists for this operator, so
    ///   it walks every row.
    ///
    /// Inner product, ✗ cosine, on the fallback path: BM25 weights already
    /// encode length normalisation and cosine would undo it. pgvector's `<#>`
    /// returns the negative inner product, so the sign is flipped back.
    ///
    /// ! Both arguments are always supplied because the choice is made here,
    /// ✗ by the caller. `literal` is cheap to build from a short query and is
    /// discarded unused when the index is present; making the caller probe
    /// first would leak a storage detail into the pipeline.
    ///
    /// # Errors
    /// Database failure.
    pub async fn sparse(
        &self,
        query: &str,
        literal: &str,
        k: i64,
    ) -> Result<Vec<Scored>, StoreError> {
        let c = self.client().await?;
        if self.has_bm25().await? {
            // ! `id @@@ ...` with `key_field = 'id'`, and `paradedb.score` takes
            // that same column. Scoring a different column returns NULL rather
            // than failing, which would rank everything equally and look like a
            // bad corpus.
            //
            // ! `indexable` is applied OUTSIDE the index's top-k, ✗ beside the
            // match. `indexable` is not in the BM25 index, so written as one
            // WHERE clause pg_search turns it into a heap filter and checks the
            // heap for every row that matches: measured on the 1.7M corpus,
            // 343,626 page reads and 940 ms, against 303 reads and 35 ms for the
            // index's own top-k. The inner query keeps that top-k (twice the
            // rows the arm needs, since 1.5% of the corpus is not indexable)
            // and the outer one drops what ingestion ruled out, by primary key.
            let rows = c
                .query(
                    "SELECT s.id, s.score
                     FROM (SELECT id, paradedb.score(id) AS score
                             FROM chunks
                            WHERE id @@@ paradedb.match('body', $1)
                            ORDER BY paradedb.score(id) DESC, id
                            LIMIT $2::int8 * 2) s
                     JOIN chunks c ON c.id = s.id
                     WHERE c.indexable
                     ORDER BY s.score DESC, s.id
                     LIMIT $2",
                    &[&query, &(k * OVERFETCH)],
                )
                .await?;
            return Ok(settle(rows.iter().map(scored_f32).collect(), k));
        }
        let rows = c
            .query(
                "SELECT id, -(sparse <#> $1::text::sparsevec) AS score
                 FROM chunks
                 WHERE indexable AND sparse IS NOT NULL
                 ORDER BY sparse <#> $1::text::sparsevec
                 LIMIT $2",
                &[&literal, &(k * OVERFETCH)],
            )
            .await?;
        Ok(settle(rows.iter().map(scored_f64).collect(), k))
    }

    /// Stemmed lexical top-k via the Indonesian text search configuration.
    ///
    /// ! OR semantics, ✗ `plainto_tsquery`. plainto ANDs every term, so a
    /// natural question — "siapa yang berwenang menetapkan kelas jalan
    /// provinsi" — demands one chunk containing all seven lexemes and matched
    /// **nothing** on the whole eval set. OR restores recall.
    ///
    /// ! This arm is a recall net, ✗ a precision instrument. `ts_rank` is
    /// term-frequency only with no IDF, so "yang" weighs as much as
    /// "provinsi" — which is why `CLAUDE.md` §3's "Postgres full-text BM25" is
    /// really the `sparse` arm, where IDF is computed properly. Measured at
    /// 40.9% Recall@5 on spike-02; it was 4.5% before the corpus was chunked.
    ///
    /// # Errors
    /// Database failure.
    pub async fn text(&self, query: &str, k: i64) -> Result<Vec<Scored>, StoreError> {
        // ! `ts_rank` cannot be served from a GIN index: the index finds the
        // matches, then every one of them is scored and sorted. An OR query
        // over this corpus matches a median of 220K rows (62%), so that sort
        // is the single most expensive thing a search does. RUM stores the
        // ranking data in the index, turning the whole arm into one ordered
        // index scan — measured 750ms -> 404ms at p50, same Recall@5.
        let sql = if self.has_rum().await? {
            "WITH q AS (
                 SELECT array_to_string(
                     tsvector_to_array(to_tsvector('indonesian', $1)), ' | '
                 )::tsquery AS tq
             )
             SELECT id, (1.0 / (1.0 + (tsv <=> q.tq)))::real AS score
             FROM chunks, q
             WHERE indexable AND tsv @@ q.tq
             ORDER BY tsv <=> q.tq
             LIMIT $2"
        } else {
            "WITH q AS (
                 SELECT array_to_string(
                     tsvector_to_array(to_tsvector('indonesian', $1)), ' | '
                 )::tsquery AS tq
             )
             SELECT id, ts_rank(tsv, q.tq) AS score
             FROM chunks, q
             WHERE indexable AND tsv @@ q.tq
             ORDER BY score DESC
             LIMIT $2"
        };
        let c = self.client().await?;
        let rows = c.query(sql, &[&query, &(k * OVERFETCH)]).await?;
        Ok(settle(rows.iter().map(scored_f32).collect(), k))
    }

    /// The enacting bodies a question may name, when this corpus can search by one
    /// (migration 0007). Empty means the region arm does not run.
    ///
    /// ! Both halves or neither. The list without the index field would scope a query
    /// the arm cannot serve; the field without the list leaves nothing to match. So the
    /// probe asks for both, and an absent half costs answers that 0007 would add, ✗ any
    /// answer the engine gives today.
    ///
    /// # Errors
    /// Database failure.
    pub async fn regions(&self) -> Result<Vec<String>, StoreError> {
        let c = self.client().await?;
        let row = c
            .query_one(
                "SELECT to_regclass('corpus_regions') IS NOT NULL
                    AND EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'pg_search')
                    AND EXISTS (SELECT 1 FROM pg_indexes WHERE indexname = 'chunks_bm25'
                                AND schemaname = current_schema()
                                AND indexdef LIKE '%enacting_body%')",
                &[],
            )
            .await?;
        if !row.get::<_, bool>(0) {
            return Ok(Vec::new());
        }
        let rows = c
            .query(
                "SELECT enacting_body FROM corpus_regions ORDER BY enacting_body",
                &[],
            )
            .await?;
        Ok(rows.iter().map(|r| r.get(0)).collect())
    }

    /// BM25 over the chunks of the named regions only · the region arm.
    ///
    /// ! One Tantivy query, ✗ a heap filter: `body` matched AND `enacting_body` in the
    /// set, top-k served from the index. Measured on the 1.7M corpus at 26 ms p50,
    /// 92 ms max over 133 region-naming questions. `indexable` is applied outside the
    /// index's top-k, exactly as in [`Self::sparse`] and for the same measured reason.
    ///
    /// # Errors
    /// Database failure.
    pub async fn sparse_in_regions(
        &self,
        query: &str,
        bodies: &[String],
        k: i64,
    ) -> Result<Vec<Scored>, StoreError> {
        if bodies.is_empty() || query.trim().is_empty() {
            return Ok(Vec::new());
        }
        let c = self.client().await?;
        let rows = c
            .query(
                "SELECT s.id, s.score
                 FROM (SELECT id, paradedb.score(id) AS score
                         FROM chunks
                        WHERE id @@@ paradedb.boolean(must => ARRAY[
                                paradedb.match('body', $1),
                                paradedb.term_set(ARRAY(
                                    SELECT paradedb.term('enacting_body', b)
                                      FROM unnest($3::text[]) b))])
                        ORDER BY paradedb.score(id) DESC, id
                        LIMIT $2::int8 * 2) s
                 JOIN chunks c ON c.id = s.id
                 WHERE c.indexable
                 ORDER BY s.score DESC, s.id
                 LIMIT $2",
                &[&query, &(k * OVERFETCH), &bodies],
            )
            .await?;
        Ok(settle(rows.iter().map(scored_f32).collect(), k))
    }

    /// For each explanation id, the other chunks of the same document that carry the same
    /// article label, in document order, at most `per` each: `(explanation id, row)`.
    ///
    /// ! Keyed on `doc_id` + `article`, served by `chunks_doc_seq_idx`. Which of the rows
    /// are the operative text is the caller's decision, on the corpus's structural ladder:
    /// this returns every same-label row, explanation chunks of the same article included.
    /// A corpus without `doc_id` returns nothing, and the rule that uses it is off.
    ///
    /// # Errors
    /// Database failure.
    pub async fn same_article(
        &self,
        explanation_ids: &[String],
        per: i64,
    ) -> Result<Vec<(String, ChunkRow)>, StoreError> {
        if explanation_ids.is_empty() || !self.has_currency().await? {
            return Ok(Vec::new());
        }
        let c = self.client().await?;
        let rows = c
            .query(
                "SELECT id, body, source_title, source_url, chapter, article,
                        regulation_type, regulation_number, year, about,
                        truncated_at_source, cluster_id, doc_id, explained
                 FROM (SELECT o.id, o.body, o.source_title, o.source_url, o.chapter,
                              o.article, o.regulation_type, o.regulation_number, o.year,
                              o.about, o.truncated_at_source, o.cluster_id, o.doc_id,
                              e.id AS explained,
                              row_number() OVER (PARTITION BY e.id ORDER BY o.seq) AS n
                         FROM chunks e
                         JOIN chunks o ON o.doc_id = e.doc_id AND o.article = e.article
                                      AND o.id <> e.id AND o.indexable
                        WHERE e.id = ANY($1)) s
                 WHERE n <= $2
                 ORDER BY explained, n",
                &[&explanation_ids, &per],
            )
            .await?;
        Ok(rows
            .iter()
            .map(|r| (r.get(13), ChunkRow::from_row(r)))
            .collect())
    }

    /// Other chunks of the same regulation · the sibling expansion of
    /// `docs/design/SCORING.md` §7.
    ///
    /// ! Keyed on `(regulation_type, regulation_number, year)`, which is
    /// exactly `chunks_identifier_idx`. Number and year alone are NOT unique
    /// in this corpus — 60/2014 matches 12 regulations — so dropping the tier
    /// would pull in siblings from a different law entirely.
    ///
    /// ! `exclude` is the pool. A sibling already retrieved is not an
    /// expansion, and admitting it twice would let one chunk hold two slots.
    ///
    /// # Errors
    /// Database failure.
    pub async fn siblings(
        &self,
        key: &SiblingKey<'_>,
        exclude: &[String],
        k: i64,
    ) -> Result<Vec<ChunkRow>, StoreError> {
        let c = self.client().await?;
        let rows = c
            .query(
                "SELECT id, body, source_title, source_url, chapter, article,
                        regulation_type, regulation_number, year, about,
                        truncated_at_source, cluster_id, doc_id
                 FROM chunks
                 WHERE indexable
                   AND regulation_type = $1
                   AND regulation_number = $2
                   AND ($3::int IS NULL OR year = $3)
                   AND NOT (id = ANY($4))
                 ORDER BY chunk_no, id
                 LIMIT $5",
                &[
                    &key.regulation_type,
                    &key.regulation_number,
                    &key.year,
                    &exclude,
                    &k,
                ],
            )
            .await?;
        Ok(rows.iter().map(ChunkRow::from_row).collect())
    }

    /// Global exact-identifier lookup · **bypasses routing entirely**.
    ///
    /// ! Invariant 4. Semantic routing measured 95.0% recall on the spike
    /// corpus, so 5% of the time the right document sits in a cluster that was
    /// never probed. A known regulation number must never be lost that way, so
    /// this scans globally and is never gated by cluster selection
    /// (`docs/design/FAILURE_MODES.md` §1).
    ///
    /// # Errors
    /// Database failure.
    pub async fn exact_identifier(
        &self,
        regulation_number: &str,
        year: Option<i32>,
        reg_type: Option<&str>,
        k: i64,
    ) -> Result<Vec<ExactHit>, StoreError> {
        let c = self.client().await?;
        // ! `regulation_type` filters when the query named a tier. Number and
        // year are NOT a unique reference in this corpus — 60/2014 alone
        // matches 12 regulations, nine of them PERATURAN BUPATI — so dropping
        // the tier the user typed answers a different question. Filtering
        // strictly is right: returning nothing here still leaves the semantic
        // arms, while returning the wrong tier looks authoritative.
        let rows = c
            .query(
                "SELECT id, regulation_type, regulation_number, year
                 FROM chunks
                 WHERE regulation_number = $1
                   AND ($2::int IS NULL OR year = $2)
                   AND ($3::text IS NULL OR regulation_type = $3)
                 -- ! `id` last, ✗ decoration: chunk_no repeats across the
                 -- regulations a number+year can match, and a tie here picks a
                 -- different CLAUSE each run. This result set is small and
                 -- already filtered, so the sort is free.
                 ORDER BY year DESC NULLS LAST, chunk_no, id
                 LIMIT $4",
                &[&regulation_number, &year, &reg_type, &k],
            )
            .await?;
        Ok(rows
            .iter()
            .map(|r| {
                let rtype: Option<String> = r.get(1);
                let num: Option<String> = r.get(2);
                let yr: Option<i32> = r.get(3);
                ExactHit {
                    id: r.get(0),
                    chapter: None,
                    article: None,
                    matched_on: format!(
                        "{} {}/{}",
                        rtype.unwrap_or_default(),
                        num.unwrap_or_default(),
                        yr.map_or_else(|| "?".to_owned(), |y| y.to_string())
                    )
                    .trim()
                    .to_owned(),
                }
            })
            .collect())
    }

    /// The chunks whose stored `article` has one of `keys` as its designation
    /// (`public.vera_article_key`, `migrations/0008_article_key.sql`), best-titled first,
    /// then nearest the query, at most `k`.
    ///
    /// At most `cap` matches are scored on their title (`about` and `identifier`): one
    /// point for each of `words` it holds whole, and for each of `cjk` it holds at all.
    /// Only the best-scoring `pool` are ranked by meaning, and none when no match scores
    /// and there are more than `pool`.
    ///
    /// ! With `migrations/0011_article_titles.sql` the titles come from an index alone, without it
    /// from the rows: 14,825 passages of `jp_egov` are a 第三条, on 14,420 scattered pages.
    /// Its predicate and this statement's are the same words: `octet_length(article) <= 200` leaves
    /// out headings ("ANNEX II" in 23 languages, 2,728 bytes) no question's designation can equal.
    ///
    /// ! Scored by title, ✗ all ranked by meaning: "section 7" is 2,161 chunks in `ca_laws`,
    /// and ordering them by distance read every vector from disk, 11.8 s cold (measured
    /// 2026-12-20), past the statement timeout. A title is read from the row; a vector
    /// from TOAST.
    ///
    /// # Errors
    /// Database failure.
    #[allow(clippy::too_many_arguments)]
    pub async fn named_articles(
        &self,
        keys: &[String],
        words: &[String],
        cjk: &[String],
        query: &[f32],
        k: i64,
        pool: i64,
        cap: i64,
    ) -> Result<Vec<ExactHit>, StoreError> {
        if keys.is_empty() {
            return Ok(Vec::new());
        }
        // A title is padded with a space at each end, so a word is found whole by its spaces.
        let terms: Vec<String> = words
            .iter()
            .map(|w| format!(" {w} "))
            .chain(cjk.iter().cloned())
            .collect();
        let score = title_score(terms.len());
        let c = self.client().await?;
        let rows = c
            .query(
                &format!(
                    "WITH m AS (
                     SELECT id, ' ' || lower(regexp_replace(
                                coalesce(about, '') || ' ' || coalesce(identifier, ''),
                                '[][(),;:\"«»]|\\.(\\s|$)', ' ', 'g')) || ' ' AS t
                       FROM chunks
                      WHERE article IS NOT NULL AND public.vera_article_key(article) = ANY($1)
                        AND indexable AND dense IS NOT NULL AND octet_length(article) <= 200
                      LIMIT $6::bigint
                 ), s AS (
                     SELECT id, {score} AS sc FROM m
                 ), p AS (
                     SELECT id FROM s
                      WHERE sc = (SELECT max(sc) FROM s)
                        AND (sc > 0 OR (SELECT count(*) FROM s) <= $5::bigint)
                      LIMIT $5::bigint
                 )
                 SELECT c.id, c.article, c.chapter, c.identifier
                   FROM p JOIN chunks c USING (id)
                  ORDER BY c.dense <=> $3::text::halfvec, c.id
                  LIMIT $4::bigint"
                ),
                &[&keys, &terms, &dense_literal(query), &k, &pool, &cap],
            )
            .await?;
        Ok(rows
            .iter()
            .map(|r| {
                let ident: Option<String> = r.get(3);
                ExactHit {
                    id: r.get(0),
                    matched_on: format!("article {}", ident.unwrap_or_default()),
                    chapter: r.get(2),
                    article: r.get(1),
                }
            })
            .collect())
    }

    /// The chunks of the provisions whose `identifier`, lowercased, is one of `phrases`: the
    /// longest identifier first, each provision's parts in order, at most `k`.
    ///
    /// ! ✗ `named_articles`: a citation made of numbers (`Cap. 571 s. 270`) shares no word
    /// with a title, so it scored nothing there and was dropped among the other sections of
    /// that number. ! Equality on `chunks_citation_idx` (`migrations/0009_citation_index.sql`),
    /// ✗ a substring test: "Article 3" is tens of thousands of rows to read (33 s, measured).
    /// ! Provisions only (`article`): a whole law's name stands in many a question, and its
    /// title chunks answer none of them.
    ///
    /// # Errors
    /// Database failure.
    pub async fn cited(&self, phrases: &[String], k: i64) -> Result<Vec<ExactHit>, StoreError> {
        if phrases.is_empty() || k <= 0 {
            return Ok(Vec::new());
        }
        let c = self.client().await?;
        let rows = c
            .query(
                "SELECT id, article, chapter, identifier
                   FROM chunks
                  WHERE lower(identifier) = ANY($1::text[])
                    AND indexable AND article <> ''
                  ORDER BY length(identifier) DESC, seq, id
                  LIMIT $2::bigint",
                &[&phrases, &k],
            )
            .await?;
        Ok(rows
            .iter()
            .map(|r| {
                let ident: Option<String> = r.get(3);
                ExactHit {
                    id: r.get(0),
                    matched_on: ident.unwrap_or_default(),
                    chapter: r.get(2),
                    article: r.get(1),
                }
            })
            .collect())
    }

    /// Whether this corpus has the index `cited` reads.
    ///
    /// # Errors
    /// Database failure.
    pub async fn has_citation_index(&self) -> Result<bool, StoreError> {
        let c = self.client().await?;
        let row = c
            .query_one("SELECT to_regclass('chunks_citation_idx') IS NOT NULL", &[])
            .await?;
        Ok(row.get(0))
    }

    /// Whether `public.vera_article_key` exists: the named-article lookup needs it.
    ///
    /// # Errors
    /// Database failure.
    pub async fn has_article_key(&self) -> Result<bool, StoreError> {
        let c = self.client().await?;
        let row = c
            .query_one(
                "SELECT to_regprocedure('public.vera_article_key(text)') IS NOT NULL",
                &[],
            )
            .await?;
        Ok(row.get(0))
    }

    /// The chunks a query names: its regulation, and its article when it names one,
    /// best match to the query first (`ROADMAP.md` Stage 1).
    ///
    /// ! Unlike `exact_identifier` this returns the clause the user ASKED for, ✗ the
    /// first chunks of the document. "Menurut Pasal 14 PP 26/2009, berapa dendanya" is
    /// answered by Pasal 14, and the first five chunks of PP 26/2009 are its preamble.
    ///
    /// Narrowed in order, and each narrowing is dropped only when it finds nothing:
    /// the tier the user typed (every stored spelling of it, `types`), number with
    /// leading zeros ignored ("03" is "3"), year, region words (each must appear in the
    /// title or the enacting body), then the article. A named article that does not
    /// exist falls back to the whole regulation, ranked by the query; a region no title
    /// carries falls back to every region, ranked by the query. Neither fallback can
    /// cross into another number, year or tier.
    ///
    /// # Errors
    /// Database failure.
    pub async fn named(
        &self,
        r: &NamedRef<'_>,
        query: &[f32],
        k: i64,
    ) -> Result<Vec<ExactHit>, StoreError> {
        let regions: Vec<&[String]> = if r.region.is_empty() {
            vec![&[]]
        } else {
            vec![r.region, &[]]
        };
        let articles: Vec<Option<&str>> = match r.article {
            Some(a) => vec![Some(a), None],
            None => vec![None],
        };
        let c = self.client().await?;
        let vec = dense_literal(query);
        // ! The number as every zero-padded spelling, ✗ `ltrim(regulation_number)`: a
        // function on the column keeps the identifier index from narrowing by number, and
        // a cold lookup then reads every regulation of that tier and year (2.2 s for
        // PERATURAN BUPATI x/2017, measured).
        let bare = r.number.trim_start_matches('0');
        let numbers: Vec<String> = (0..3).map(|z| format!("{}{bare}", "0".repeat(z))).collect();
        for region in &regions {
            for article in &articles {
                let rows = c
                    .query(
                        "SELECT id, regulation_type, regulation_number, year, article, chapter
                         FROM chunks
                         WHERE indexable AND dense IS NOT NULL
                           AND (cardinality($1::text[]) = 0 OR regulation_type = ANY($1))
                           AND regulation_number = ANY($2)
                           AND ($3::int IS NULL OR year = $3)
                           AND ($4::text IS NULL OR article = $4)
                           AND NOT EXISTS (
                               SELECT 1 FROM unnest($5::text[]) w
                               WHERE upper(coalesce(about, '') || ' ' || coalesce(enacting_body, ''))
                                     NOT LIKE '%' || w || '%')
                         ORDER BY dense <=> $6::text::halfvec, id
                         LIMIT $7",
                        &[&r.types, &numbers, &r.year, article, region, &vec, &k],
                    )
                    .await?;
                if rows.is_empty() {
                    continue;
                }
                return Ok(rows
                    .iter()
                    .map(|row| {
                        let rtype: Option<String> = row.get(1);
                        let num: Option<String> = row.get(2);
                        let yr: Option<i32> = row.get(3);
                        let art: Option<String> = row.get(4);
                        let mut on = format!(
                            "{} {}/{}",
                            rtype.unwrap_or_default(),
                            num.unwrap_or_default(),
                            yr.map_or_else(|| "?".to_owned(), |y| y.to_string())
                        );
                        if article.is_some() {
                            on.push(' ');
                            on.push_str(art.as_deref().unwrap_or_default());
                        } else if r.article.is_some() {
                            on.push_str(" (named article not found, ranked within the regulation)");
                        }
                        if region.is_empty() && !r.region.is_empty() {
                            on.push_str(" (named region not found in any title)");
                        }
                        ExactHit {
                            id: row.get(0),
                            matched_on: on.trim().to_owned(),
                            chapter: row.get(5),
                            article: art,
                        }
                    })
                    .collect());
            }
        }
        Ok(Vec::new())
    }

    /// The corpus's own canary: a sentence and the vector its embedder gave it, if the
    /// corpus shipped one.
    ///
    /// ! Probed, ✗ assumed: a corpus deployed before bundles carried a reference has no
    /// `corpus_canary` table, and must keep starting on the body check below. The text is
    /// returned as the corpus wrote it, ✗ with the query prefix: applying the prefix is the
    /// caller's job, because the prefix is read from `corpus_meta` and this is the
    /// store's job to return only what was recorded.
    ///
    /// # Errors
    /// Database failure.
    pub async fn canary_reference(&self) -> Result<Option<(String, Vec<f32>)>, StoreError> {
        let c = self.client().await?;
        let present: bool = c
            .query_one("SELECT to_regclass('corpus_canary') IS NOT NULL", &[])
            .await?
            .get(0);
        if !present {
            return Ok(None);
        }
        let Some(row) = c
            .query_opt(
                "SELECT text, dense::text FROM corpus_canary ORDER BY corpus_id LIMIT 1",
                &[],
            )
            .await?
        else {
            return Ok(None);
        };
        let raw: String = row.get(1);
        let v = raw
            .trim_matches(['[', ']'])
            .split(',')
            .filter_map(|x| x.trim().parse::<f32>().ok())
            .collect();
        Ok(Some((row.get(0), v)))
    }

    /// One deterministic chunk with its stored vector, for the startup canary.
    ///
    /// ! This is what makes invariant 2 enforceable rather than declarative.
    /// Comparing the configured model NAME against `corpus_meta` only proves
    /// two strings match; it cannot notice an endpoint serving different
    /// weights under the same name. Re-embedding a chunk's own text and
    /// comparing against the vector ingestion stored for it tests the actual
    /// vector space, using data the corpus already contains.
    ///
    /// Picks a mid-length body: long enough to be distinctive, short enough
    /// that no provider truncates it differently than ingestion did.
    ///
    /// # Errors
    /// Database failure.
    pub async fn canary_sample(&self) -> Result<(String, String, Vec<f32>), StoreError> {
        let c = self.client().await?;
        let row = c
            .query_opt(
                "SELECT id, body, dense::text FROM chunks
                 WHERE dense IS NOT NULL AND indexable
                   AND length(body) BETWEEN 200 AND 500
                 ORDER BY id LIMIT 1",
                &[],
            )
            .await?
            .ok_or(StoreError::NoCanary)?;
        let raw: String = row.get(2);
        let v = raw
            .trim_matches(['[', ']'])
            .split(',')
            .filter_map(|x| x.trim().parse::<f32>().ok())
            .collect();
        Ok((row.get(0), row.get(1), v))
    }

    /// The document each chunk belongs to, and whether another document revoked or amended it.
    ///
    /// Keyed by chunk id. Empty when the corpus has no `doc_status`; a chunk with no
    /// `doc_id` is left out, because a status needs a document to attach to.
    ///
    /// ! Two reads, both by primary key or document id, over at most the candidate pool.
    /// The second turns the revoking documents' ids into titles a reader can cite, so the
    /// engine never invents a label.
    ///
    /// # Errors
    /// Database failure.
    pub async fn currency(&self, ids: &[String]) -> Result<HashMap<String, Currency>, StoreError> {
        let mut out = self.doc_currency(ids).await?;
        if !ids.is_empty() && self.has_changes().await? {
            self.later_changes(ids, &mut out).await?;
        }
        Ok(out)
    }

    /// The later documents of another corpus that changed the part each of `ids` is from
    /// (`later_changes`, Ravel `CHANGES.md`): the Federal Register's final rules after a CFR
    /// part's edition. Each names one in `amended_by`, newest first; a chunk with no stronger
    /// status becomes `amended`.
    ///
    /// ! Read per part, ✗ per chunk: one part can have hundreds (14 CFR Part 39's
    /// airworthiness directives), and a list's chunks share their parts. The label caps the
    /// names it shows (`CURRENCY_NAMES`).
    async fn later_changes(
        &self,
        ids: &[String],
        out: &mut HashMap<String, Currency>,
    ) -> Result<(), StoreError> {
        let c = self.client().await?;
        let parts: Vec<(String, String, String)> = c
            .query(
                "SELECT id, doc_id, regulation_number FROM chunks
                  WHERE id = ANY($1) AND regulation_number IS NOT NULL",
                &[&ids],
            )
            .await?
            .iter()
            .map(|r| (r.get(0), r.get(1), r.get(2)))
            .collect();
        let mut keys: Vec<String> = parts.iter().map(|p| p.2.clone()).collect();
        keys.sort();
        keys.dedup();
        if keys.is_empty() {
            return Ok(());
        }
        let mut by_part: HashMap<String, Vec<Cited>> = HashMap::new();
        for r in c
            .query(
                "SELECT key, citation, date, title, action, source_id FROM later_changes
                  WHERE key = ANY($1) ORDER BY key, date DESC, citation DESC",
                &[&keys],
            )
            .await?
        {
            let (citation, date, title, action): (String, String, String, String) =
                (r.get(1), r.get(2), r.get(3), r.get(4));
            by_part.entry(r.get(0)).or_default().push(Cited {
                title: format!("{citation} ({date}): {title} \u{2014} {action}"),
                doc_id: citation,
                read: Some(r.get(5)),
            });
        }
        for (id, doc_id, key) in parts {
            let Some(changes) = by_part.get(&key) else {
                continue;
            };
            let cur = out.entry(id).or_insert_with(|| Currency {
                doc_id,
                status: "none_known".to_owned(),
                revoked_by: Vec::new(),
                amended_by: Vec::new(),
            });
            if cur.status == "none_known" {
                "amended".clone_into(&mut cur.status);
            }
            cur.amended_by.extend(changes.iter().cloned());
        }
        Ok(())
    }

    /// The documents that revoked or amended the document each of `ids` belongs to
    /// (`doc_status`). Empty when the corpus has none.
    async fn doc_currency(&self, ids: &[String]) -> Result<HashMap<String, Currency>, StoreError> {
        if ids.is_empty() || !self.has_currency().await? {
            return Ok(HashMap::new());
        }
        let c = self.client().await?;
        let rows = c
            .query(
                "SELECT ch.id, ch.doc_id, COALESCE(s.status, 'none_known'),
                        COALESCE(s.revoked_by, '{}'), COALESCE(s.amended_by, '{}')
                 FROM chunks ch
                 LEFT JOIN doc_status s
                        ON s.corpus_id = ch.corpus_id AND s.doc_id = ch.doc_id
                 WHERE ch.id = ANY($1) AND ch.doc_id <> ''",
                &[&ids],
            )
            .await?;

        let mut named: Vec<String> = Vec::new();
        for r in &rows {
            let by: Vec<String> = r.get(3);
            let amended: Vec<String> = r.get(4);
            named.extend(by);
            named.extend(amended);
        }
        named.sort();
        named.dedup();
        let titles: HashMap<String, String> = if named.is_empty() {
            HashMap::new()
        } else {
            // ! ONE row per document, read from `chunks_doc_seq_idx`, ✗ `DISTINCT ON`
            // over every chunk of it. The title is the document's, the same on all its
            // chunks, and `DISTINCT ON ... ORDER BY doc_id, id` fetched and sorted all of
            // them to keep one: measured 18.5 s against 0.6 ms for 40 revoking documents
            // at 20M rows, and the slowest statement in the whole request.
            //
            // ! No ORDER BY. Any chunk carries the title, and ordering by `seq` named a
            // column that corpora loaded before Ravel's schema do not have.
            //
            // ! A `source_title` with no word in it is not a title: es_boe's is the edition
            // timestamp (`20261126T094539Z`), so a repealer was named by its fetch date
            // (2026-12-19). Then the law's own citation, `Real Decreto Legislativo 2/2015`.
            c.query(
                "SELECT d.doc_id,
                        CASE WHEN t.source_title ~ '[[:alpha:]]{3}' THEN t.source_title
                             ELSE COALESCE(NULLIF(btrim(concat_ws(' ', t.regulation_type,
                                  t.regulation_number)), ''), t.source_title) END
                 FROM unnest($1::text[]) AS d(doc_id)
                 CROSS JOIN LATERAL (
                     SELECT source_title, regulation_type, regulation_number FROM chunks c
                      WHERE c.doc_id = d.doc_id LIMIT 1
                 ) t",
                &[&named],
            )
            .await?
            .iter()
            .map(|r| (r.get::<_, String>(0), r.get::<_, String>(1)))
            .collect()
        };
        let cite = |docs: Vec<String>| -> Vec<Cited> {
            docs.into_iter()
                .map(|doc_id| Cited {
                    // ! A document with no chunk of its own cannot be titled; its id
                    // stands in, ✗ a made-up name.
                    title: titles
                        .get(&doc_id)
                        .cloned()
                        .unwrap_or_else(|| doc_id.clone()),
                    doc_id,
                    read: None,
                })
                .collect()
        };
        Ok(rows
            .iter()
            .map(|r| {
                (
                    r.get::<_, String>(0),
                    Currency {
                        doc_id: r.get(1),
                        status: r.get(2),
                        revoked_by: cite(r.get(3)),
                        amended_by: cite(r.get(4)),
                    },
                )
            })
            .collect())
    }

    /// Fetch chunks by id, for snippets, `read_chunk` and `get_provenance`.
    ///
    /// # Errors
    /// Database failure.
    pub async fn chunks_by_id(&self, ids: &[String]) -> Result<Vec<ChunkRow>, StoreError> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let ident = self.identifier_column().await?;
        let document = self.document_columns().await?;
        // ! Joined only where Ravel built pages; a corpus without them selects a NULL.
        let (page, join) = if self.has_pages().await? {
            (
                "p.page_url",
                "LEFT JOIN doc_pages p ON p.corpus_id = c.corpus_id AND p.doc_id = c.doc_id",
            )
        } else {
            ("NULL::text", "")
        };
        let c = self.client().await?;
        let rows = c
            .query(
                // ! `about` is selected because the topical factor needs it
                // (`docs/design/SCORING.md` §2) and ships at weight 0.25. Omitting it
                // made that weight silently inert: the factor was fitted
                // against real subject lines and evaluated against NULL.
                &format!(
                    "SELECT c.id, c.body, c.source_title, c.source_url, c.chapter, c.article,
                            c.regulation_type, c.regulation_number, c.year, c.about,
                            c.truncated_at_source, c.cluster_id, c.doc_id, {ident},
                            {page} AS page_url, {document}
                     FROM chunks c {join} WHERE c.id = ANY($1)"
                ),
                &[&ids],
            )
            .await?;
        Ok(rows.iter().map(ChunkRow::from_row).collect())
    }

    /// Cosine distance from the question to each id that has a vector.
    ///
    /// ! By primary key, at most the pool: the arms that did not compute a distance
    /// (sparse, region, a named reference) leave candidates without one, and ordering by
    /// distance needs it for all of them.
    ///
    /// # Errors
    /// Database failure.
    pub async fn distances(
        &self,
        ids: &[String],
        query: &[f32],
    ) -> Result<Vec<(String, f32)>, StoreError> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let c = self.client().await?;
        let rows = c
            .query(
                "SELECT id, (dense <=> $1::text::halfvec)::float8
                 FROM chunks WHERE id = ANY($2) AND dense IS NOT NULL",
                &[&crate::dense_literal(query), &ids],
            )
            .await?;
        #[allow(clippy::cast_possible_truncation)]
        Ok(rows
            .iter()
            .map(|r| (r.get::<_, String>(0), r.get::<_, f64>(1) as f32))
            .collect())
    }

    /// A later search round: the indexable chunks of `docs`, each document's best
    /// `scan` by dense distance and its best `scan` by stemmed text match.
    ///
    /// ! Scoped by `doc_id` (`chunks_doc_seq_idx`), so it reads the named documents and
    /// nothing else: a regulation is 21 chunks at the median and 8,028 at most. The text
    /// match is OR'd, as the text arm's is, and needs no BM25 index.
    ///
    /// # Errors
    /// Database failure.
    pub async fn within_documents(
        &self,
        docs: &[String],
        query: &[f32],
        text: &str,
        scan: i64,
    ) -> Result<Vec<DocHit>, StoreError> {
        if docs.is_empty() {
            return Ok(Vec::new());
        }
        let c = self.client().await?;
        let rows = c
            .query(
                "WITH q AS (
                     SELECT NULLIF(array_to_string(
                                tsvector_to_array(to_tsvector('indonesian', $2)), ' | '),
                            '')::tsquery AS tq
                 ), d AS (
                     SELECT id, doc_id, chapter, article,
                            dense <=> $1::text::halfvec AS dist,
                            COALESCE(ts_rank_cd(tsv, q.tq), 0) AS t
                       FROM chunks, q
                      WHERE doc_id = ANY($3) AND indexable AND dense IS NOT NULL
                 ), r AS (
                     SELECT *, row_number() OVER (PARTITION BY doc_id ORDER BY dist, id) AS rd,
                               row_number() OVER (PARTITION BY doc_id ORDER BY t DESC, dist, id)
                                   AS rt
                       FROM d
                 )
                 SELECT id, doc_id, chapter, article, dist::float8, rd, rt
                   FROM r WHERE rd <= $4 OR rt <= $4",
                &[&crate::dense_literal(query), &text, &docs, &scan],
            )
            .await?;
        #[allow(clippy::cast_possible_truncation)]
        Ok(rows
            .iter()
            .map(|r| DocHit {
                id: r.get(0),
                doc_id: r.get(1),
                chapter: r.get(2),
                article: r.get(3),
                distance: r.get::<_, f64>(4) as f32,
                dense_rank: r.get(5),
                text_rank: r.get(6),
            })
            .collect())
    }
}

/// A stored chunk as the engine sees it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkRow {
    pub id: String,
    pub body: String,
    pub source_title: String,
    /// ! `None` when ingestion recorded no URL. Never synthesised at query
    /// time (invariant 8) — a result with no URL is reported as
    /// provenance-incomplete, ✗ dressed up as verifiable.
    pub source_url: Option<String>,
    pub chapter: Option<String>,
    pub article: Option<String>,
    pub regulation_type: Option<String>,
    pub regulation_number: Option<String>,
    pub year: Option<i32>,
    /// What the instrument is about · the topical factor's input.
    pub about: Option<String>,
    pub truncated_at_source: bool,
    pub cluster_id: Option<i32>,
    /// The document this chunk belongs to · what "one regulation" means.
    ///
    /// ! ✗ `source_title`. Titles are file names, and 912 of them are shared by
    /// about 2,100 regulations of different regions (`Perda_No._5_Tahun_2016` names
    /// six). Grouping by title mixed one region's law into another's slots.
    pub doc_id: String,
    /// How the publisher cites this provision, as Ravel built it (`Real Decreto Legislativo
    /// 2/2015, Artículo 53`, `§ 573 BGB`, `33 CFR 154.2023`). `None` for a corpus loaded
    /// before Ravel wrote the column. What a person reads, ✗ the file name in
    /// `source_title`.
    pub identifier: Option<String>,
    /// The publisher's own page for the document (`doc_pages`, Ravel `PAGES.md`): where a
    /// person reads it. ✗ provenance, which stays `source_url`. `None` where none was built.
    pub page: Option<String>,
    /// The body that made the instrument (`enacting_body`), as ingested.
    pub issuer: Option<String>,
    /// The date its text is in force from, or the edition's (`effective_date`), as ingested.
    pub effective_date: Option<String>,
}

impl ChunkRow {
    fn from_row(r: &Row) -> Self {
        Self {
            id: r.get(0),
            body: r.get(1),
            source_title: r.get(2),
            source_url: r.get(3),
            chapter: r.get(4),
            article: r.get(5),
            regulation_type: r.get(6),
            regulation_number: r.get(7),
            year: r.get(8),
            about: r.get(9),
            truncated_at_source: r.get(10),
            cluster_id: r.get(11),
            doc_id: r.get(12),
            // By name: `same_article` puts another column at 13.
            identifier: r.try_get::<_, Option<String>>("identifier").ok().flatten(),
            page: r.try_get::<_, Option<String>>("page_url").ok().flatten(),
            // By name, like `identifier`: only `chunks_by_id` selects them.
            issuer: r
                .try_get::<_, Option<String>>("enacting_body")
                .ok()
                .flatten(),
            effective_date: r
                .try_get::<_, Option<String>>("effective_date")
                .ok()
                .flatten(),
        }
    }

    /// Whether this result can actually be double-checked by a human.
    #[must_use]
    pub fn provenance_complete(&self) -> bool {
        self.source_url.is_some()
    }
}

/// How much deeper than `k` each arm reads before it settles ties itself.
///
/// ! `ORDER BY <distance> LIMIT k` is **not deterministic**. Rows at equal
/// distance come back in any order, and a tie group straddling the limit
/// yields a different SET on each run. Measured on spike-02: 7 of the 44 eval
/// queries returned different results across three runs of ONE server process,
/// which moved Recall@5 by 2.3 points between two identical evaluations.
///
/// The obvious fix — appending `, id` to the ORDER BY — costs **8×**: it
/// defeats the RUM index's early termination and sorts all 286,199 matching
/// rows (765ms → 6,069ms, measured with EXPLAIN ANALYZE). Reading deeper does
/// not, because RUM's cost is in the scan setup rather than the depth (922ms
/// at LIMIT 20, 944ms at LIMIT 60). So each arm over-reads and [`settle`]
/// applies the tie-break in memory.
///
/// ! This shrinks the window rather than closing it: a tie group straddling
/// `OVERFETCH × k` is still resolved by the database. `docs/eval/EVAL.md` §3
/// records the residual, measured rather than assumed.
///
/// ! So the BM25 and the dense arms name `id` in their own ORDER BY too, where it is cheap:
/// `pg_search` takes it into the index's top-k (72 → 110 ms), and a cluster is sorted whole
/// anyway. Regencies copy each other's regulations word for word: 36 passages tied at place
/// 120, one query gave five sets in five runs, and `s842`'s answer stood 1st or 6th
/// (2026-12-26). The `RUM` arm alone keeps the residual.
const OVERFETCH: i64 = 3;
// ! Below 1 every arm would silently read LESS than it was asked for, and the
// recall loss would present as a ranking bug. Checked at compile time, because
// this is a constant and a runtime assertion over one would never fail.
const _: () = assert!(OVERFETCH >= 1, "OVERFETCH must never shrink an arm");

/// Order by score, break ties on id, cut to `k`.
///
/// ! The same rule `engine::fusion` uses, for the same reason. Both halves
/// have to obey it: a deterministic fusion over a non-deterministic pool is
/// still non-deterministic.
fn settle(mut rows: Vec<Scored>, k: i64) -> Vec<Scored> {
    rows.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.id.cmp(&b.id)));
    rows.truncate(usize::try_from(k).unwrap_or(usize::MAX));
    rows
}

#[allow(clippy::cast_possible_truncation)]
fn scored_f64(r: &Row) -> Scored {
    Scored {
        id: r.get(0),
        score: r.get::<_, f64>(1) as f32,
    }
}

fn scored_f32(r: &Row) -> Scored {
    Scored {
        id: r.get(0),
        score: r.get(1),
    }
}

/// Parse a pgvector text literal back into floats.
fn parse_vector(text: &str) -> Vec<f32> {
    text.trim_matches(['[', ']'])
        .split(',')
        .filter(|s| !s.is_empty())
        .filter_map(|s| s.trim().parse().ok())
        .collect()
}

/// How many of the `$2` terms a title `t` holds, for `n` of them.
///
/// ! One `strpos` a term, ✗ `count(*) FROM unnest($2) WHERE t LIKE ...`: that opens a scan of the
/// array for every title, 1,252 ms against 497 over 14,825 titles and 23 terms, same counts.
fn title_score(n: usize) -> String {
    if n == 0 {
        return "0 * cardinality($2::text[])".to_owned();
    }
    let each: Vec<String> = (1..=n)
        .map(|i| format!("(strpos(t, ($2::text[])[{i}]) > 0)::int"))
        .collect();
    // ! In groups: one long sum nests as deep as it has terms, and Postgres refuses 2,000 of them.
    let groups: Vec<String> = each
        .chunks(64)
        .map(|g| format!("({})", g.join(" + ")))
        .collect();
    groups.join(" + ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_title_s_score_counts_each_term_once_and_always_names_its_parameter() {
        assert_eq!(title_score(2).matches("strpos").count(), 2);
        assert!(title_score(2).contains("[1]") && title_score(2).contains("[2]"));
        assert!(
            title_score(0).contains("$2"),
            "Postgres cannot type a parameter nothing uses"
        );
    }

    #[test]
    fn vectors_round_trip_through_their_text_form() {
        let v = vec![0.25_f32, -0.5, 1.0];
        let parsed = parse_vector(&dense_literal(&v));
        assert_eq!(parsed.len(), 3);
        for (a, b) in v.iter().zip(&parsed) {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }
    }

    #[test]
    fn parsing_tolerates_whitespace_and_empty_input() {
        assert_eq!(parse_vector("[1.0, 2.0]").len(), 2);
        assert!(parse_vector("[]").is_empty());
        assert!(parse_vector("").is_empty());
    }

    #[test]
    fn a_chunk_without_a_url_is_not_provenance_complete() {
        // The spike corpus has no source_url at all · every result must admit
        // that rather than imply a link a human could open.
        let row = ChunkRow {
            id: "c1".into(),
            body: "x".into(),
            source_title: "UU No. 28 Tahun 2007".into(),
            source_url: None,
            chapter: None,
            article: Some("Pasal 9".into()),
            regulation_type: Some("UNDANG-UNDANG".into()),
            regulation_number: Some("28".into()),
            year: Some(2007),
            about: Some("PAJAK DAERAH DAN RETRIBUSI DAERAH".into()),
            truncated_at_source: false,
            cluster_id: Some(3),
            doc_id: "d".to_owned(),
            identifier: None,
            page: None,
            issuer: None,
            effective_date: None,
        };
        assert!(!row.provenance_complete());
        let with_url = ChunkRow {
            source_url: Some("https://x".into()),
            ..row
        };
        assert!(with_url.provenance_complete());
    }

    fn s(id: &str, score: f32) -> Scored {
        Scored {
            id: id.into(),
            score,
        }
    }

    #[test]
    fn settle_breaks_ties_on_id_rather_than_on_arrival_order() {
        // ! The defect this exists for: `ORDER BY <distance> LIMIT k` returns
        // tied rows in whatever order the plan produced, and that order is not
        // stable across runs. Measured on spike-02, 7 of 44 eval queries
        // returned different results across three runs of one process, moving
        // Recall@5 by 2.3 points between two identical evaluations.
        let forward = settle(vec![s("b", 1.0), s("a", 1.0), s("c", 0.5)], 3);
        let reverse = settle(vec![s("a", 1.0), s("b", 1.0), s("c", 0.5)], 3);
        let ids: Vec<&str> = forward.iter().map(|x| x.id.as_str()).collect();
        assert_eq!(ids, ["a", "b", "c"], "ties must order on id");
        assert_eq!(forward, reverse, "input order must not reach the output");
    }

    #[test]
    fn settle_picks_the_same_members_out_of_a_tie_group_at_the_cut() {
        // The case that changes the ANSWER rather than the order: more rows
        // tie at the cut than fit through it. Over-reading is what puts the
        // whole tie group in front of this function; the tie-break is what
        // makes the choice among them repeatable.
        let group = |first: &str| {
            vec![
                s("keep", 2.0),
                s(first, 1.0),
                s("tie-b", 1.0),
                s("tie-c", 1.0),
            ]
        };
        let a = settle(group("tie-a"), 2);
        let b = settle(
            vec![
                s("tie-c", 1.0),
                s("tie-b", 1.0),
                s("keep", 2.0),
                s("tie-a", 1.0),
            ],
            2,
        );
        assert_eq!(a, b);
        assert_eq!(a[1].id, "tie-a", "the lowest id wins the last slot");
    }

    #[test]
    fn settle_keeps_the_arms_score_order() {
        // Tie-breaking must not reorder anything the arm actually separated.
        let out = settle(vec![s("low", 0.1), s("high", 0.9), s("mid", 0.5)], 3);
        let ids: Vec<&str> = out.iter().map(|x| x.id.as_str()).collect();
        assert_eq!(ids, ["high", "mid", "low"]);
    }
}
