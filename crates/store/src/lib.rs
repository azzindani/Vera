//! `store`
//!
//! Postgres and pgvector access · the only crate that talks to the database.
//!
//! ! The query path is **read-only** (`CLAUDE.md` §5.6). Nothing here writes:
//! ingestion and cluster maintenance are offline pipelines that swap versions
//! atomically, and a serving engine that can write is a serving engine that can
//! corrupt a corpus mid-query.
//!
//! ! Vectors cross the wire as **text literals**, cast in SQL. halfvec and
//! sparsevec have no stable Rust binary codec, and a hand-rolled one is a
//! silent-corruption bug waiting to happen. Text is slower per row and
//! obviously correct; the per-cluster scan is disk-bound anyway.

pub mod search;

use std::fmt::Write as _;

pub use search::{
    ChunkRow, Cited, Currency, DocHit, ExactHit, NamedRef, Referrer, Scored, SearchOps, SiblingKey,
};

/// Connection pooling and the corpus contract.
pub use deadpool_postgres::Pool;

#[derive(Debug, thiserror::Error)]
pub enum StoreError {
    #[error("database: {0}")]
    Db(#[from] tokio_postgres::Error),

    #[error("pool: {0}")]
    Pool(String),

    #[error("no corpus_meta row · the database holds no ingested corpus")]
    NoCorpus,

    #[error(
        "corpus was embedded with '{corpus_model}' at {corpus_dim} dims but this \
         engine is configured for '{engine_model}' at {engine_dim} · queries would \
         land in a different vector space · refusing to serve"
    )]
    CorpusMismatch {
        corpus_model: String,
        corpus_dim: i32,
        engine_model: String,
        engine_dim: usize,
    },

    #[error(
        "corpus declares instruction style '{0}' · this engine embeds queries through a \
         plain-text endpoint and cannot send that form · a query in a different form lands \
         in a different vector space · refusing to serve"
    )]
    UnsupportedInstructionStyle(String),

    // ! One literal, no line continuations. A `\` + newline inside a Rust
    // string only folds cleanly with LF endings; on a CRLF working copy the
    // indentation survives into the message an operator reads.
    #[error(
        "canary round-trip failed on chunk {chunk_id}: re-embedding its own text through the configured provider returned cosine {got:.4} against the stored vector, below the required {want:.4} · the provider is not the model that produced this corpus · refusing to serve"
    )]
    CanaryFailed {
        chunk_id: String,
        got: f32,
        want: f32,
    },

    #[error("corpus has no chunk usable as a canary sample")]
    NoCanary,
}

/// The recipe that produced the corpus · `corpus_meta`.
///
/// ! This row is the authority on the vector space, ✗ a constant compiled into
/// the binary. The corpus we inherited had no such record, which is why its
/// vectors could not be verified, extended, or trusted. Validating the engine
/// against what the corpus *declares* is what makes invariant 2 enforceable.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CorpusMeta {
    pub id: String,
    pub dense_model: String,
    pub dense_dim: i32,
    pub dense_pooling: String,
    pub dense_normalize: bool,
    /// Instruction the corpus was embedded with, or `None` if it was embedded
    /// without one.
    ///
    /// ! Qwen3-Embedding is instruction-aware, and an instruction applied to
    /// one side only puts query and corpus in different spaces. Storing it
    /// with the corpus is what lets the engine reproduce the corpus's own
    /// convention instead of compiling a guess into the binary.
    pub dense_instruction: Option<String>,
    pub sparse_scheme: String,
    pub sparse_dim: i32,
    pub sparse_vocab_sha256: String,
    /// The corpus's own scoring vocabulary, as the JSON text Ravel stamped ·
    /// `None` for a corpus loaded before the column existed.
    ///
    /// ! Text, ✗ a parsed type. `store` is the only crate that talks to the
    /// database and it carries no JSON dependency; the shape belongs to
    /// whatever reads it. The same reasoning keeps `dense_instruction` a String
    /// here and an `InstructionStyle` upstream.
    ///
    /// ! `None` means **not recorded**, which is different from a corpus that
    /// declares an empty vocabulary. The engine falls back to its compiled
    /// tables for the first and honours the declaration for the second, and it
    /// says at startup which happened.
    pub scoring_vocabulary: Option<String>,
    /// The domain gate's floors as Ravel measured them on this database's clusters
    /// (`ravel db calibrate`), raw JSON. `None` for a corpus never calibrated.
    pub gate: Option<String>,
}

impl CorpusMeta {
    /// Refuse to serve unless the engine and the corpus agree.
    ///
    /// # Errors
    /// [`StoreError::CorpusMismatch`] when the model or width differs.
    pub fn ensure_compatible(
        &self,
        engine_model: &str,
        engine_dim: usize,
    ) -> Result<(), StoreError> {
        if self.dense_model != engine_model
            || usize::try_from(self.dense_dim).unwrap_or(0) != engine_dim
        {
            return Err(StoreError::CorpusMismatch {
                corpus_model: self.dense_model.clone(),
                corpus_dim: self.dense_dim,
                engine_model: engine_model.to_owned(),
                engine_dim,
            });
        }
        Ok(())
    }
}

/// The text prepended to a query, from whichever `corpus_meta` schema the corpus has.
///
/// Two schemas exist. The older one carries a single `dense_instruction` that IS the
/// prefix. Ravel's carries `dense_instruction_style` plus separate document and query
/// instructions, because one column cannot say whether an instruction is a prefix or a
/// system turn, and cannot hold different strings for the two sides.
///
/// ! With no style recorded, the legacy value passes through untouched, so an older corpus
/// behaves exactly as it did. With a style, the string is Ravel's `render_query`: Qwen3's own
/// template `Instruct: {instruction}\nQuery: {text}`, of which the prefix returned here is
/// everything up to and including the space after `Query:`. A different string is a
/// different vector.
///
/// # Errors
/// [`StoreError::UnsupportedInstructionStyle`] for any style other than `none` and
/// `prefix`: a system-turn instruction cannot be sent through a plain-text embedding
/// endpoint, and silently dropping it would embed queries into another space.
pub fn query_prefix(
    legacy: Option<String>,
    style: Option<&str>,
    query_instruction: Option<&str>,
) -> Result<Option<String>, StoreError> {
    match style {
        None => Ok(legacy),
        Some("none") => Ok(None),
        Some("prefix") => Ok(query_instruction
            .map(str::trim)
            .filter(|q| !q.is_empty())
            .map(|q| format!("Instruct: {q}\nQuery: "))),
        Some(other) => Err(StoreError::UnsupportedInstructionStyle(other.to_owned())),
    }
}

/// Build a bounded connection pool.
///
/// ! `max_size` is the database half of the concurrency budget
/// (`docs/design/MCP_ENGINE.md` §4). Postgres connections each carry `work_mem`, so an
/// unbounded pool is an OOM vector on the 4 GB target just as surely as an
/// unbounded request queue is.
///
/// ! No `statement_timeout` is set here, so a slow query holds its permit for
/// as long as it runs (`docs/design/FAILURE_MODES.md` §12).
///
/// `NoTls` because the engine and the database share a host or a private
/// network in every deployment described in `docs/operations/HARDWARE.md`. Exposing Postgres
/// across a public network is a deployment change that must add TLS here.
///
/// `statement_timeout_ms` is the **third** concurrency bound, beside the
/// semaphore and the wait ceiling. Without it a slow query holds its permit for
/// as long as it runs: four of those and every later caller is refused while
/// `permits_available` sits at zero forever. It is reachable, ✗ theoretical —
/// the text arm ORs every lexeme of its input, and a pathological query
/// measured 48 seconds over 98.7% of the corpus (`docs/design/FAILURE_MODES.md` §12).
///
/// ! Set as a connection **option**, ✗ a `SET` per checkout. libpq applies it
/// when the session is established, so it costs no round-trip and cannot be
/// skipped by a code path that forgets to issue it. `0` disables it.
///
/// # Errors
/// An unparseable connection string, or a pool that cannot be built.
pub fn connect(
    conn_str: &str,
    max_size: usize,
    statement_timeout_ms: u64,
) -> Result<Pool, StoreError> {
    connect_in(conn_str, None, max_size, statement_timeout_ms)
}

/// [`connect`], with every connection's `search_path` set to `schema, public`.
///
/// ! A domain is `(database, schema)` (`docs/operations/SCALING.md` §4): one database can
/// hold several corpora, a schema each. Every query here is unqualified, so the path is
/// the only thing that says which corpus a pool reads. `public` stays on it, after the
/// schema, because the extensions' types (`halfvec`, `sparsevec`) live there.
///
/// # Errors
/// An unparseable connection string, a schema that is not a plain lower-case name, or a
/// pool that cannot be built.
pub fn connect_in(
    conn_str: &str,
    schema: Option<&str>,
    max_size: usize,
    statement_timeout_ms: u64,
) -> Result<Pool, StoreError> {
    let mut pg_cfg: tokio_postgres::Config = conn_str.parse()?;
    let mut mine = Vec::new();
    if let Some(name) = schema {
        plain_schema(name)?;
        mine.push(format!("-c search_path={name},public"));
    }
    if statement_timeout_ms > 0 {
        mine.push(format!("-c statement_timeout={statement_timeout_ms}"));
    }
    if !mine.is_empty() {
        // ! Appended, ✗ replacing. A connection string may already carry
        // options an operator set deliberately.
        let existing = pg_cfg.get_options().unwrap_or_default().to_owned();
        let mine = mine.join(" ");
        let merged = if existing.is_empty() {
            mine
        } else {
            format!("{existing} {mine}")
        };
        pg_cfg.options(&merged);
    }
    let mgr = deadpool_postgres::Manager::from_config(
        pg_cfg,
        tokio_postgres::NoTls,
        deadpool_postgres::ManagerConfig {
            recycling_method: deadpool_postgres::RecyclingMethod::Fast,
        },
    );
    // ! A checkout waits at most as long as one statement may run: a connection is held
    // for one statement at a time, so a longer wait means the pool is not coming back,
    // and the request fails instead of hanging (`CLAUDE.md` §7.6). `0` waits unbounded,
    // as the statement timeout it mirrors does.
    let wait =
        (statement_timeout_ms > 0).then(|| std::time::Duration::from_millis(statement_timeout_ms));
    Pool::builder(mgr)
        .max_size(max_size)
        .wait_timeout(wait)
        .runtime(deadpool_postgres::Runtime::Tokio1)
        .build()
        .map_err(|e| StoreError::Pool(e.to_string()))
}

/// A schema name the engine will put on a connection: lower-case letters, digits and `_`.
///
/// ! Checked, ✗ quoted: the name goes into a connection option or a `SET search_path`,
/// where a space or a comma would silently become a second option or a second schema.
///
/// # Errors
/// [`StoreError::Pool`] naming the schema, for anything else.
pub fn plain_schema(name: &str) -> Result<(), StoreError> {
    let plain = !name.is_empty()
        && name.len() < 64
        && name.starts_with(|c: char| c.is_ascii_lowercase() || c == '_')
        && name
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_');
    if plain {
        Ok(())
    } else {
        Err(StoreError::Pool(format!(
            "schema {name:?}: lower-case letters, digits and _ only"
        )))
    }
}

/// Render a dense vector as a pgvector literal: `[0.1,0.2,…]`.
#[must_use]
pub fn dense_literal(v: &[f32]) -> String {
    let mut s = String::with_capacity(v.len() * 10 + 2);
    s.push('[');
    for (i, x) in v.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        let _ = write!(s, "{x:.6}");
    }
    s.push(']');
    s
}

/// Render a sparse vector as a pgvector literal: `{1:0.5,7:0.25}/20000`.
///
/// ! pgvector sparsevec indices are **1-based**; the vectoriser emits 0-based.
/// Off by one here silently shifts every term to its neighbour's weight, which
/// ranks plausibly and is entirely wrong.
#[must_use]
pub fn sparse_literal(entries: &[(u32, f32)], dim: u32) -> String {
    let mut s = String::with_capacity(entries.len() * 12 + 12);
    s.push('{');
    let mut sorted: Vec<(u32, f32)> = entries.to_vec();
    sorted.sort_by_key(|(i, _)| *i);
    for (n, (i, w)) in sorted.iter().enumerate() {
        if n > 0 {
            s.push(',');
        }
        let _ = write!(s, "{}:{:.6}", i + 1, w);
    }
    let _ = write!(s, "}}/{dim}");
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    fn meta() -> CorpusMeta {
        CorpusMeta {
            id: "spike-01".into(),
            dense_model: "qwen/qwen3-embedding-0.6b".into(),
            dense_dim: 1024,
            dense_pooling: "last-token".into(),
            dense_normalize: true,
            dense_instruction: None,
            sparse_scheme: "bm25".into(),
            sparse_dim: 20000,
            sparse_vocab_sha256: "abc".into(),
            scoring_vocabulary: None,
            gate: None,
        }
    }

    // -- query_prefix: both `corpus_meta` schemas ---------------------------------

    const RAVEL_QUERY: &str =
        "Given a legal or regulatory question, retrieve passages that answer it";

    #[test]
    fn an_older_corpus_keeps_its_stored_prefix_untouched() {
        let kept = query_prefix(Some("Instruct: x\nQuery: ".into()), None, None).unwrap();
        assert_eq!(kept.as_deref(), Some("Instruct: x\nQuery: "));
        assert_eq!(query_prefix(None, None, None).unwrap(), None);
    }

    #[test]
    fn a_style_wins_over_a_stale_legacy_value() {
        let got = query_prefix(Some("old".into()), Some("none"), Some(RAVEL_QUERY)).unwrap();
        assert_eq!(got, None);
    }

    #[test]
    fn a_prefix_corpus_gets_ravels_exact_query_template() {
        // ! Must equal Ravel's `render_query`: f"Instruct: {instruction}\nQuery: {text}",
        // with the space after `Query:` inside the prefix. Any other string is a
        // different vector.
        let prefix = query_prefix(None, Some("prefix"), Some(RAVEL_QUERY))
            .unwrap()
            .unwrap();
        assert_eq!(
            prefix,
            "Instruct: Given a legal or regulatory question, retrieve passages that answer it\nQuery: "
        );
        assert_eq!(
            format!("{prefix}tarif retribusi"),
            "Instruct: Given a legal or regulatory question, retrieve passages that answer it\nQuery: tarif retribusi"
        );
    }

    #[test]
    fn a_prefix_corpus_with_no_query_instruction_sends_the_bare_query() {
        // ! Ravel's rule: no instruction, no template. An empty template is not the same
        // thing as no instruction.
        assert_eq!(query_prefix(None, Some("prefix"), Some("")).unwrap(), None);
        assert_eq!(
            query_prefix(None, Some("prefix"), Some("  ")).unwrap(),
            None
        );
        assert_eq!(query_prefix(None, Some("prefix"), None).unwrap(), None);
    }

    #[test]
    fn a_system_turn_instruction_is_refused_rather_than_dropped() {
        let e = query_prefix(None, Some("chat_system"), Some(RAVEL_QUERY)).unwrap_err();
        assert!(matches!(e, StoreError::UnsupportedInstructionStyle(_)));
        assert!(e.to_string().contains("different vector space"));
    }

    #[test]
    fn a_matching_corpus_and_engine_may_serve() {
        assert!(
            meta()
                .ensure_compatible("qwen/qwen3-embedding-0.6b", 1024)
                .is_ok()
        );
    }

    #[test]
    fn a_different_model_refuses_to_serve() {
        // ! The failure this project exists to prevent: the inherited corpus
        // scored cosine 0.13 against a re-embed and still returned ranked,
        // cited, plausible results.
        let e = meta()
            .ensure_compatible("qwen/qwen3-embedding-8b", 1024)
            .unwrap_err();
        assert!(matches!(e, StoreError::CorpusMismatch { .. }));
        assert!(e.to_string().contains("different vector space"));
    }

    #[test]
    fn a_different_width_refuses_to_serve() {
        let e = meta()
            .ensure_compatible("qwen/qwen3-embedding-0.6b", 4096)
            .unwrap_err();
        assert!(matches!(
            e,
            StoreError::CorpusMismatch {
                corpus_dim: 1024,
                ..
            }
        ));
    }

    #[test]
    fn dense_literals_are_pgvector_shaped() {
        assert_eq!(dense_literal(&[1.0, -0.5]), "[1.000000,-0.500000]");
        assert_eq!(dense_literal(&[]), "[]");
    }

    #[test]
    fn sparse_literals_are_one_based_and_sorted() {
        // ! 0-based in, 1-based out. Index 0 must render as 1.
        let s = sparse_literal(&[(7, 0.25), (0, 0.5)], 20000);
        assert_eq!(s, "{1:0.500000,8:0.250000}/20000");
    }

    #[test]
    fn an_empty_sparse_vector_is_still_well_formed() {
        assert_eq!(sparse_literal(&[], 20000), "{}/20000");
    }
}
