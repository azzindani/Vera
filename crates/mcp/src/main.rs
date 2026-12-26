//! `vera-mcp` · the MCP server: transport and tool dispatch, no domain logic.
//!
//! ! Every log line goes to **stderr** (`CLAUDE.md` §7.10). stdout carries the
//! JSON-RPC stream and nothing else; one stray `println!` corrupts the channel
//! and the client sees a protocol error rather than a message.
//!
//! All configuration is read from the environment (invariant 12) and resolved
//! once, at startup, by [`Settings::from_env`]. See `docs/operations/CONFIGURATION.md` for
//! the full table and `.env.example` for a working set.

mod articles;
mod bm25;
mod domains;
mod http;
mod identifier;
mod pipeline;
mod protocol;
mod region;
mod tools;
mod vocabulary;

use std::sync::Arc;

use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

use pipeline::{Config, Pipeline};

/// JSON-RPC codes and framing live in `protocol`, which is testable without a
/// corpus. `BUSY_CODE` is re-exported because `http` maps it to 503.
pub(crate) use protocol::BUSY_CODE;

/// Log to stderr. ! Never stdout.
macro_rules! log {
    ($($arg:tt)*) => { eprintln!($($arg)*) };
}

/// Connections one permitted search may hold: its four arms (dense, sparse, text, region)
/// run concurrently (`pipeline.rs::arms`). ! 4, ✗ the 3 this said before the region arm
/// joined them: `FAILURE_MODES.md` §5b already counted four.
const ARM_FANOUT: usize = 4;

/// A required variable is missing, or one that is set cannot be parsed.
///
/// ! Both are fatal, ✗ defaulted. A typo in `MAX_CONCURRENCY` that silently
/// became 4 would be a memory bound nobody chose, and a `DATABASE_URL` that
/// defaults to localhost is how a container ends up serving an empty corpus and
/// saying nothing about it.
#[derive(Debug, thiserror::Error)]
enum ConfigError {
    #[error("{0} is not set · see .env.example")]
    Missing(&'static str),
    #[error("{key}={value:?} is not a valid {kind}")]
    Invalid {
        key: &'static str,
        value: String,
        kind: &'static str,
    },
    /// `VOCABULARY_PATH` names a file that cannot be read, or one whose
    /// contents the engine will not score with.
    #[error("VOCABULARY_PATH={path} · {why}")]
    Vocabulary { path: String, why: String },
    /// `ALGORITHMS_PATH` names a file that cannot be read, or one whose contents
    /// are not a registry this engine will serve.
    ///
    /// ! Fatal, like every other configuration fault. An algorithm whose prior
    /// out-spans the candidate pool ranks on metadata alone (invariant 9), and
    /// the request that would reveal it is whichever one happens to name it —
    /// possibly weeks later. Refuse at startup, where a rollout can still see.
    #[error("ALGORITHMS_PATH={path} · {why}")]
    Algorithms { path: String, why: String },
}

/// A variable that must be set. There is no sensible default for any of these:
/// each names something outside the process that only the operator knows.
fn required(key: &'static str) -> Result<String, ConfigError> {
    std::env::var(key)
        .ok()
        .filter(|v| !v.trim().is_empty())
        .ok_or(ConfigError::Missing(key))
}

/// `DOMAINS_PER_QUERY`, `DOMAIN_MARGIN` (`domains::select`).
///
/// ! 1 by default: one query, one domain, as every number before 2026-12-05 was measured.
/// More is a deployment's choice, and each domain is a full search.
fn domain_selection() -> Result<domains::Selection, ConfigError> {
    let named_floor = parsed("DOMAIN_NAMED_FLOOR", "number", 0.62f32)?;
    // ! A cosine: outside -1..1 it admits every query, or none, without saying so.
    if !(-1.0..=1.0).contains(&named_floor) {
        return Err(ConfigError::Invalid {
            key: "DOMAIN_NAMED_FLOOR",
            value: named_floor.to_string(),
            kind: "cosine from -1 to 1",
        });
    }
    Ok(domains::Selection {
        max: parsed("DOMAINS_PER_QUERY", "positive integer", 1usize)?,
        margin: parsed("DOMAIN_MARGIN", "number", 0.0f32)?,
        by_evidence: domain_rank()?,
        named: domain_named()?,
        named_floor,
    })
}

/// `DOMAIN_NAMED`: `off`, or `only` (a query naming served jurisdictions searches those alone,
/// `domains::named_alone`); empty is unset.
fn domain_named() -> Result<domains::Named, ConfigError> {
    let raw = std::env::var("DOMAIN_NAMED")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .unwrap_or_else(|| "off".to_owned());
    match raw.trim() {
        "off" => Ok(domains::Named::Off),
        "only" => Ok(domains::Named::Only),
        "legal" => Ok(domains::Named::Legal),
        _ => Err(ConfigError::Invalid {
            key: "DOMAIN_NAMED",
            value: raw.clone(),
            kind: "`off`, `only` or `legal`",
        }),
    }
}

/// `DOMAIN_RANK`: `serves` (a domain whose own gate serves ranks first, as measured before
/// 2026-12-14) or `evidence` (`domains::pick_by_evidence`); empty is unset.
fn domain_rank() -> Result<bool, ConfigError> {
    let raw = std::env::var("DOMAIN_RANK")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .unwrap_or_else(|| "serves".to_owned());
    match raw.trim() {
        "serves" => Ok(false),
        "evidence" => Ok(true),
        _ => Err(ConfigError::Invalid {
            key: "DOMAIN_RANK",
            value: raw.clone(),
            kind: "`serves` or `evidence`",
        }),
    }
}

/// `DOMAIN_CHOICE`: `question`, `rewording` or `both` (`domains::Choice`); empty is unset.
fn domain_choice() -> Result<domains::Choice, ConfigError> {
    let raw = std::env::var("DOMAIN_CHOICE")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .unwrap_or_else(|| "question".to_owned());
    domains::Choice::parse(raw.trim()).ok_or(ConfigError::Invalid {
        key: "DOMAIN_CHOICE",
        value: raw.clone(),
        kind: "`question`, `rewording` or `both`",
    })
}

/// A duration set in milliseconds.
fn millis(key: &'static str, default: u64) -> Result<std::time::Duration, ConfigError> {
    let ms = parsed(key, "duration in milliseconds", default)?;
    Ok(std::time::Duration::from_millis(ms))
}

/// `GATE_CLUSTERS`, `GATE_FULL_DOMAINS`.
fn gate_looks() -> Result<domains::Looks, ConfigError> {
    Ok(domains::Looks {
        clusters: parsed("GATE_CLUSTERS", "integer", 0usize)?,
        full: parsed("GATE_FULL_DOMAINS", "positive integer", 6usize)?,
    })
}

/// `DOMAIN_MERGE`: `dense`, `grouped` or `ranks`; empty is unset, as for every other knob (`parsed`).
fn domain_merge() -> Result<domains::Merge, ConfigError> {
    let raw = std::env::var("DOMAIN_MERGE")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .unwrap_or_else(|| "dense".to_owned());
    domains::Merge::parse(raw.trim()).ok_or(ConfigError::Invalid {
        key: "DOMAIN_MERGE",
        value: raw.clone(),
        kind: "`dense`, `grouped` or `ranks`",
    })
}

/// A file a variable names, or `None` when it is unset or empty.
fn optional_path(key: &str) -> Option<std::path::PathBuf> {
    std::env::var(key)
        .ok()
        .filter(|v| !v.trim().is_empty())
        .map(|v| v.trim().into())
}

/// A variable with a defensible default, parsed strictly.
fn parsed<T: std::str::FromStr>(
    key: &'static str,
    kind: &'static str,
    fallback: T,
) -> Result<T, ConfigError> {
    match std::env::var(key) {
        Err(_) => Ok(fallback),
        Ok(v) if v.trim().is_empty() => Ok(fallback),
        Ok(v) => v.trim().parse().map_err(|_| ConfigError::Invalid {
            key,
            value: v,
            kind,
        }),
    }
}

/// The corpus's scoring vocabulary · a file when `VOCABULARY_PATH` names one,
/// otherwise the tables of the corpus this engine was first built for.
///
/// ! Unset is supported and **reported**. An operator serving a corpus that is
/// not Indonesian regulation gets a line at startup saying which vocabulary is
/// in use, because the failure it prevents is silent: every factor evaluates
/// neutrally and the weights do nothing.
fn load_vocabulary() -> Result<engine::Vocabulary, ConfigError> {
    let Some(path) = std::env::var("VOCABULARY_PATH")
        .ok()
        .filter(|v| !v.trim().is_empty())
    else {
        return Ok(engine::Vocabulary::id_regulation());
    };
    let path = path.trim();
    let body = std::fs::read_to_string(path).map_err(|e| ConfigError::Vocabulary {
        path: path.to_owned(),
        why: e.to_string(),
    })?;
    vocabulary::VocabularyFile::load(&body).map_err(|e| ConfigError::Vocabulary {
        path: path.to_owned(),
        why: e.to_string(),
    })
}

/// The algorithm registry · a file when `ALGORITHMS_PATH` names one, otherwise
/// exactly today's behaviour under the name every caller already gets.
///
/// ! Unset is a supported deployment, ✗ a degraded one. A corpus with one
/// fitted way to rank needs no file, and requiring one would mean every
/// deployment carries a copy of numbers the binary already has.
fn load_algorithms(env_weights: &engine::Weights) -> Result<contract::Registry, ConfigError> {
    load_algorithms_from(
        std::env::var("ALGORITHMS_PATH").ok().as_deref(),
        env_weights,
    )
}

/// [`load_algorithms`] from a named file, for a domain whose `DOMAINS_FILE` entry names
/// its own: Indonesia ranks by `balanced`, a corpus that declares no prior by `no_prior`.
fn load_algorithms_from(
    path: Option<&str>,
    env_weights: &engine::Weights,
) -> Result<contract::Registry, ConfigError> {
    let fallback = contract::Registry::builtin(contract::FactorWeights {
        relevance_floor: env_weights.relevance_floor,
        authority: env_weights.authority,
        structural: env_weights.structural,
        temporal: env_weights.temporal,
        completeness: env_weights.completeness,
        topical: env_weights.topical,
    });
    let Some(path) = path.filter(|v| !v.trim().is_empty()) else {
        // ! Validated too. `builtin` is assembled from the FACTOR_* variables,
        // so an operator can push the prior bound past MAX_PRIOR_BOUND without
        // ever writing a registry file -- and `.env.example` itself shipped
        // values summing to 2.75x while this was unchecked. A rule enforced on
        // one of two construction paths is not enforced.
        fallback.validate().map_err(|e| ConfigError::Algorithms {
            path: "<FACTOR_* environment>".to_owned(),
            why: e.to_string(),
        })?;
        return Ok(fallback);
    };
    let path = path.trim();
    let body = std::fs::read_to_string(path).map_err(|e| ConfigError::Algorithms {
        path: path.to_owned(),
        why: e.to_string(),
    })?;
    // ! `parse` validates. A Registry that exists has been checked, so nothing
    // downstream re-checks it and nothing downstream can forget to.
    contract::Registry::parse(&body).map_err(|e| ConfigError::Algorithms {
        path: path.to_owned(),
        why: e.to_string(),
    })
}

/// Which transport the process serves on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Transport {
    Stdio,
    Http,
}

impl std::str::FromStr for Transport {
    type Err = ();
    fn from_str(s: &str) -> Result<Self, ()> {
        match s {
            "stdio" => Ok(Self::Stdio),
            "http" => Ok(Self::Http),
            _ => Err(()),
        }
    }
}

/// Everything the process reads from its environment, resolved once.
///
/// ! Resolved up front, ✗ read where needed. A process that discovers a missing
/// variable on its first request has already told its orchestrator it is
/// healthy; this way a misconfigured deployment dies at startup, where a
/// rollout can still see it.
#[derive(Debug)]
struct Settings {
    database_url: String,
    embed_endpoint: String,
    bm25_vocab: std::path::PathBuf,
    /// `DOMAINS_FILE`: the domains to serve, when more than the one `DATABASE_URL` names
    /// (`docs/operations/SCALING.md` §4). `None` serves exactly that one, as before.
    domains_file: Option<std::path::PathBuf>,
    /// `JURISDICTIONS_FILE`: the world's jurisdictions, one group of names each. A group
    /// no served domain names is foreign, and a query naming it is refused unless the text
    /// retrieved for it names it too (`docs/design/FAILURE_MODES.md` §4). `None`: no rule
    /// beyond what each corpus declares.
    jurisdictions_file: Option<std::path::PathBuf>,
    /// `CITATIONS_FILE`: how questions name an article, per language (`articles.rs`).
    /// `None`: only Indonesian citations are looked up, as before 2026-12-20.
    citations_file: Option<std::path::PathBuf>,
    /// `LANGUAGES_FILE`: how a query's language is told (`domains::Languages`).
    languages_file: Option<std::path::PathBuf>,
    /// `GUIDE_FILE`: how to work with what the engine returns, sent to every client as MCP
    /// `instructions` (`config/guide.md`). Read once at startup; a file that cannot be read
    /// or is empty fails startup. `None`: no instructions.
    guide_file: Option<std::path::PathBuf>,
    /// `DOMAIN_LANGUAGE_BONUS`: added to a domain's standing when it declares the query's
    /// language (`domains::gates`). 0: languages ignored, as before 2026-12-15.
    domain_language_bonus: f32,
    /// `DOMAIN_BASELINE_WEIGHT`: × each domain's declared `baseline`, taken off its
    /// standing (`domains::gates`). 0: raw nearest chunks, as before 2026-12-17.
    domain_baseline_weight: f32,
    /// `DOMAIN_NAMED_BONUS`: added to the dense cosine of a domain's results when merging,
    /// if the query names its jurisdiction (`domains::merge`). 0: naming is ignored by the
    /// merge, as before 2026-12-20.
    domain_named_bonus: f32,
    /// `DOMAIN_CHOICE`: whose words choose the domains (`domains::chooser`).
    domain_choice: domains::Choice,
    max_concurrency: usize,
    /// `READ_CONCURRENCY`: calls in flight that do not search (`searches`), beside
    /// `MAX_CONCURRENCY`.
    read_concurrency: usize,
    transport: Transport,
    http_addr: String,
    queue_wait: std::time::Duration,
    read_chunk_chars: usize,
    max_provenance_ids: usize,
    /// `DOMAIN_SELECT_LEXICAL`: with several domains, the lexical evidence below which a
    /// domain answers only if no other serves (`domains::gates`).
    domain_select_lexical: f32,
    /// `DOMAIN_LEXICAL_WEIGHT`: how much a domain's lexical evidence adds to its nearest
    /// chunk when domains are ranked and the margin is measured (`domains::gates`).
    domain_lexical_weight: f32,
    /// `DOMAINS_PER_QUERY`, `DOMAIN_MARGIN`: how many domains one query searches
    /// (`domains::select`). 1 is the winner alone, the engine before multi-domain search.
    selection: domains::Selection,
    /// `DOMAIN_MERGE`: `dense` (one list) or `grouped` (each domain's list whole).
    domain_merge: domains::Merge,
    /// `DOMAIN_CONCURRENCY`: how many of a query's domains are searched at once.
    domain_concurrency: usize,
    /// `GATE_CLUSTERS`, `GATE_FULL_DOMAINS` (`domains::Looks`).
    looks: domains::Looks,
    statement_timeout: u64,
    /// `DB_POOL_SIZE`: connections the engine may hold to one database, across every
    /// domain it serves there. `0` sizes it from the concurrency (`pool_size`).
    db_pool_size: usize,
    pipeline: Config,
}

impl Settings {
    /// The named-article lookup's limits (`NAMED_ARTICLE_*`, `articles.rs`) and the
    /// rewordings' weight, kept out of `from_env` only for its length.
    fn article_limits(p: &mut Config) -> Result<(), ConfigError> {
        p.named_article_cap = parsed("NAMED_ARTICLE_CAP", "positive integer", 20_000)?;
        p.named_article_pool = parsed("NAMED_ARTICLE_POOL", "positive integer", 30)?;
        p.named_article_chunks = parsed("NAMED_ARTICLE_CHUNKS", "positive integer", 2)?;
        p.cited_chunks = parsed("CITED_CHUNKS", "non-negative integer", p.cited_chunks)?;
        p.gate_shortlist = parsed("GATE_SHORTLIST", "non-negative integer", p.gate_shortlist)?;
        p.dense_shortlist = parsed("DENSE_SHORTLIST", "non-negative integer", p.dense_shortlist)?;
        p.rewording_weight = parsed("REWORDING_WEIGHT", "positive number", p.rewording_weight)?;
        let cosine = parsed("REWORDING_COSINE", "first or best", "best".to_owned())?;
        p.rewording_best_cosine = match cosine.as_str() {
            "first" => false,
            "best" => true,
            _ => {
                return Err(ConfigError::Invalid {
                    key: "REWORDING_COSINE",
                    value: cosine,
                    kind: "first or best",
                });
            }
        };
        Ok(())
    }

    fn from_env() -> Result<Self, ConfigError> {
        let d = Config::default();
        let mut s = Self {
            // ! No defaults. Each names something the process cannot guess, and
            // a wrong guess fails silently rather than loudly: the wrong
            // vocabulary compares unrelated sparse dimensions, and the wrong
            // database serves a corpus the operator did not intend.
            database_url: required("DATABASE_URL")?,
            embed_endpoint: required("EMBED_ENDPOINT")?,
            bm25_vocab: required("BM25_VOCAB")?.into(),
            domains_file: optional_path("DOMAINS_FILE"),
            jurisdictions_file: optional_path("JURISDICTIONS_FILE"),
            citations_file: optional_path("CITATIONS_FILE"),
            languages_file: optional_path("LANGUAGES_FILE"),
            guide_file: optional_path("GUIDE_FILE"),
            domain_language_bonus: parsed("DOMAIN_LANGUAGE_BONUS", "number", 0.0f32)?,
            domain_baseline_weight: parsed("DOMAIN_BASELINE_WEIGHT", "number", 0.0f32)?,
            domain_named_bonus: parsed("DOMAIN_NAMED_BONUS", "number", 0.0f32)?,
            domain_choice: domain_choice()?,

            max_concurrency: parsed("MAX_CONCURRENCY", "positive integer", 4usize)?,
            read_concurrency: parsed("READ_CONCURRENCY", "positive integer", 4usize)?,
            transport: parsed("TRANSPORT", "transport (stdio|http)", Transport::Stdio)?,
            http_addr: std::env::var("HTTP_ADDR").unwrap_or_else(|_| "0.0.0.0:8081".into()),
            queue_wait: millis("QUEUE_WAIT_MS", 2000)?,
            read_chunk_chars: parsed("READ_CHUNK_CHARS", "positive integer", 8000usize)?,
            max_provenance_ids: parsed("MAX_PROVENANCE_IDS", "positive integer", 50usize)?,
            domain_select_lexical: parsed("DOMAIN_SELECT_LEXICAL", "number", 0.2f32)?,
            domain_lexical_weight: parsed("DOMAIN_LEXICAL_WEIGHT", "number", 0.0f32)?,
            selection: domain_selection()?,
            domain_merge: domain_merge()?,
            domain_concurrency: parsed("DOMAIN_CONCURRENCY", "positive integer", 1usize)?,
            looks: gate_looks()?,
            // ! The third concurrency bound. The semaphore caps what runs and
            // QUEUE_WAIT_MS caps what waits; without this nothing caps how LONG
            // a request runs, and a slow query holds its permit for its whole
            // duration.
            statement_timeout: parsed(
                "STATEMENT_TIMEOUT_MS",
                "duration in milliseconds",
                15_000u64,
            )?,
            db_pool_size: parsed("DB_POOL_SIZE", "integer", 0usize)?,

            pipeline: Config {
                clusters_probed: parsed("CLUSTERS_PROBED", "positive integer", d.clusters_probed)?,
                // ! 0 is valid: one level, the routing measured before 2026-11-14.
                parents_probed: parsed("PARENTS_PROBED", "integer", d.parents_probed)?,
                two_level_from: parsed("TWO_LEVEL_FROM", "integer", d.two_level_from)?,
                named_chunks: parsed("NAMED_CHUNKS", "positive integer", d.named_chunks)?,
                // ! Config because §7.12 forbids a hardcoded limit, ✗ to trade memory for
                // speed: RSS is flat across it; it buys −182 ms (ARCHITECTURE.md §4).
                cluster_batch: parsed("CLUSTER_BATCH", "positive integer", d.cluster_batch)?,
                per_cluster_k: parsed("PER_CLUSTER_K", "positive integer", d.per_cluster_k)?,
                per_arm_k: parsed("PER_ARM_K", "positive integer", d.per_arm_k)?,
                top_k: parsed("TOP_K", "positive integer", d.top_k)?,
                // ! Metadata is fetched for this many candidates, not for
                // TOP_K. Raising TOP_K above it silently returns fewer
                // results than asked for, which validate() rejects.
                candidate_pool: parsed("CANDIDATE_POOL", "positive integer", d.candidate_pool)?,
                snippet_chars: parsed("SNIPPET_CHARS", "positive integer", d.snippet_chars)?,
                // Invariant 12: read from the environment, ✗ hardcoded. Both
                // bound how much a single `expand` walk may read.
                expand_seeds: parsed("EXPAND_SEEDS", "positive integer", d.expand_seeds)?,
                expand_per_seed: parsed("EXPAND_PER_SEED", "positive integer", d.expand_per_seed)?,
                // ! 0 is valid and means off: no `refers_to` on any result.
                refers_to_max: parsed("REFERS_TO_MAX", "integer", d.refers_to_max)?,
                // ! 0 is valid and means off: no `referred_to_by` on a read.
                referred_by_max: parsed("REFERRED_BY_MAX", "integer", d.referred_by_max)?,
                // ! 0 is valid and means off: the order every number before 2026-11-19
                // was measured with.
                dense_tail_from: parsed("DENSE_TAIL_FROM", "integer", d.dense_tail_from)?,
                rounds: parsed("ROUNDS", "positive integer", d.rounds)?,
                round_documents: parsed("ROUND_DOCUMENTS", "positive integer", d.round_documents)?,
                round_per_document: parsed(
                    "ROUND_PER_DOCUMENT",
                    "positive integer",
                    d.round_per_document,
                )?,
                round_scan: parsed("ROUND_SCAN", "positive integer", d.round_scan)?,
                // ! 0 is valid and turns rewordings off.
                max_rewordings: parsed("MAX_REWORDINGS", "integer", d.max_rewordings)?,
                // ! Arm weights are properties of the CORPUS, not of the engine,
                // and a corpus is re-chunked far more often than the engine is
                // rebuilt. Refitting must not require a release.
                dense_weight: parsed("DENSE_WEIGHT", "number", d.dense_weight)?,
                sparse_weight: parsed("SPARSE_WEIGHT", "number", d.sparse_weight)?,
                text_weight: parsed("TEXT_WEIGHT", "number", d.text_weight)?,
                rrf_k: parsed("RRF_K", "number", d.rrf_k)?,
                region_weight: parsed("REGION_WEIGHT", "number", d.region_weight)?,
                text_min_idf: parsed("TEXT_MIN_IDF", "number", d.text_min_idf)?,
                // ! Loosening the canary is a deliberate, visible act. There is
                // no code path that quietly skips it.
                canary_min_cosine: parsed("CANARY_MIN_COSINE", "number", d.canary_min_cosine)?,
                domain_floor: parsed("DOMAIN_FLOOR", "number", d.domain_floor)?,
                domain_lexical_floor: parsed(
                    "DOMAIN_LEXICAL_FLOOR",
                    "number",
                    d.domain_lexical_floor,
                )?,
                gate_sample: parsed("GATE_SAMPLE", "positive integer", d.gate_sample)?,
                // ! Declared by the corpus (`corpus_meta.gate.foreign`), ✗ configured.
                gate_foreign: d.gate_foreign,
                // ! Read from DOMAINS_FILE and JURISDICTIONS_FILE (`foreign_gate`).
                gate_served: d.gate_served,
                // ! Per domain, from DOMAINS_FILE (`build_domain`).
                country: None,
                // ! Fitted against the eval set, never chosen by hand
                // (`docs/design/SCORING.md` §4) -- and env-driven for the same reason
                // the arm weights are: they are properties of the CORPUS, and
                // refitting after a re-chunk must not require a release.
                factor_weights: engine::Weights {
                    // ! A floor, not a weight -- and the single most valuable
                    // dial measured (`docs/design/SCORING.md` §3).
                    relevance_floor: parsed(
                        "RELEVANCE_FLOOR",
                        "number",
                        d.factor_weights.relevance_floor,
                    )?,
                    authority: parsed("FACTOR_AUTHORITY", "number", d.factor_weights.authority)?,
                    structural: parsed("FACTOR_STRUCTURAL", "number", d.factor_weights.structural)?,
                    temporal: parsed("FACTOR_TEMPORAL", "number", d.factor_weights.temporal)?,
                    completeness: parsed(
                        "FACTOR_COMPLETENESS",
                        "number",
                        d.factor_weights.completeness,
                    )?,
                    topical: parsed("FACTOR_TOPICAL", "number", d.factor_weights.topical)?,
                },
                vocabulary: load_vocabulary()?,
                // `algorithms` replaced below, once the env weights above are known;
                // `article_forms` per domain, from CITATIONS_FILE (`open_domains`).
                ..d
            },
        };
        Self::article_limits(&mut s.pipeline)?;
        // ! After the struct, because the fallback registry is built FROM the
        // weights the environment just resolved. Reading ALGORITHMS_PATH first
        // would make `balanced` mean the compiled-in fit even where the
        // operator had overridden FACTOR_AUTHORITY.
        s.pipeline.algorithms = load_algorithms(&s.pipeline.factor_weights)?;
        s.validate()?;
        Ok(s)
    }

    /// Reject values that parse but cannot work.
    ///
    /// ! `MAX_CONCURRENCY=0` builds a semaphore that admits nobody: the server
    /// starts, reports healthy, and refuses every request. A parser cannot
    /// catch that; only a range check can.
    /// The multi-domain knobs (`DOMAINS_PER_QUERY`, `DOMAIN_MARGIN`, `DOMAIN_CONCURRENCY`).
    fn validate_domains(&self) -> Result<(), ConfigError> {
        if self.selection.max == 0 {
            return Err(ConfigError::Invalid {
                key: "DOMAINS_PER_QUERY",
                value: "0".into(),
                kind: "positive integer: a query searches at least the domain that answers it",
            });
        }
        if !(0.0..=1.0).contains(&self.selection.margin) {
            return Err(ConfigError::Invalid {
                key: "DOMAIN_MARGIN",
                value: self.selection.margin.to_string(),
                kind: "cosine from 0 to 1",
            });
        }
        if self.domain_concurrency == 0 {
            return Err(ConfigError::Invalid {
                key: "DOMAIN_CONCURRENCY",
                value: "0".into(),
                kind: "positive integer",
            });
        }
        // ! A cosine bonus: past 1 the language outweighs every cosine; without a file
        // there is no language to match, and a bonus would silently do nothing.
        if !(0.0..=1.0).contains(&self.domain_language_bonus) {
            return Err(ConfigError::Invalid {
                key: "DOMAIN_LANGUAGE_BONUS",
                value: self.domain_language_bonus.to_string(),
                kind: "number from 0 to 1",
            });
        }
        // ! A narrow look is a lower bound, and only `pick_by_evidence` leaves the domains it
        // stopped at out of the choice.
        if self.looks.clusters > 0 && !self.selection.by_evidence {
            return Err(ConfigError::Invalid {
                key: "GATE_CLUSTERS",
                value: self.looks.clusters.to_string(),
                kind: "0 unless DOMAIN_RANK=evidence",
            });
        }
        if self.looks.clusters > 0 && self.looks.full < self.selection.max {
            return Err(ConfigError::Invalid {
                key: "GATE_FULL_DOMAINS",
                value: self.looks.full.to_string(),
                kind: "number of at least DOMAINS_PER_QUERY",
            });
        }
        if !(0.0..=1.0).contains(&self.domain_baseline_weight) {
            return Err(ConfigError::Invalid {
                key: "DOMAIN_BASELINE_WEIGHT",
                value: self.domain_baseline_weight.to_string(),
                kind: "number from 0 to 1",
            });
        }
        // ! 0 or less looks every designation up and finds it too common every time.
        for (key, v) in [
            ("NAMED_ARTICLE_CAP", self.pipeline.named_article_cap),
            ("NAMED_ARTICLE_POOL", self.pipeline.named_article_pool),
        ] {
            if v <= 0 {
                return Err(ConfigError::Invalid {
                    key,
                    value: v.to_string(),
                    kind: "positive integer",
                });
            }
        }
        // ! A cosine bonus past 1 puts a named domain's worst result above every other
        // domain's best: the merge would be grouped, without saying so.
        if !(0.0..=1.0).contains(&self.domain_named_bonus) {
            return Err(ConfigError::Invalid {
                key: "DOMAIN_NAMED_BONUS",
                value: self.domain_named_bonus.to_string(),
                kind: "number from 0 to 1",
            });
        }
        if self.domain_language_bonus > 0.0 && self.languages_file.is_none() {
            return Err(ConfigError::Invalid {
                key: "DOMAIN_LANGUAGE_BONUS",
                value: self.domain_language_bonus.to_string(),
                kind: "0 unless LANGUAGES_FILE is set",
            });
        }
        Ok(())
    }

    fn validate(&self) -> Result<(), ConfigError> {
        let positive = [
            ("MAX_CONCURRENCY", self.max_concurrency),
            ("READ_CONCURRENCY", self.read_concurrency),
            ("READ_CHUNK_CHARS", self.read_chunk_chars),
            ("MAX_PROVENANCE_IDS", self.max_provenance_ids),
            ("CLUSTERS_PROBED", self.pipeline.clusters_probed),
            // ! 0 would chunk into empty windows and scan nothing, returning an
            // empty dense arm with no error — the same class of silent failure
            // MAX_CONCURRENCY=0 causes.
            ("CLUSTER_BATCH", self.pipeline.cluster_batch),
            ("TOP_K", self.pipeline.top_k),
            ("CANDIDATE_POOL", self.pipeline.candidate_pool),
            ("SNIPPET_CHARS", self.pipeline.snippet_chars),
            ("GATE_SAMPLE", self.pipeline.gate_sample),
            ("ROUNDS", self.pipeline.rounds),
            ("ROUND_DOCUMENTS", self.pipeline.round_documents),
            ("ROUND_PER_DOCUMENT", self.pipeline.round_per_document),
        ];
        for (key, value) in positive {
            if value == 0 {
                return Err(ConfigError::Invalid {
                    key,
                    value: "0".into(),
                    kind: "positive integer",
                });
            }
        }
        // ! 0 rows ranked per regulation makes every later round find nothing and stop,
        // which looks exactly like a round that had nothing to add.
        if self.pipeline.round_scan <= 0 {
            return Err(ConfigError::Invalid {
                key: "ROUND_SCAN",
                value: self.pipeline.round_scan.to_string(),
                kind: "positive integer",
            });
        }
        // ! A later round's chunks are placed by dense distance below DENSE_TAIL_FROM.
        // With it off they would have nowhere principled to go, and appending them
        // would be the merge the simulation measured as a loss (`rounds_sim.py`).
        if self.pipeline.rounds > 1 && self.pipeline.dense_tail_from == 0 {
            return Err(ConfigError::Invalid {
                key: "ROUNDS",
                value: self.pipeline.rounds.to_string(),
                kind: "1 unless DENSE_TAIL_FROM is set",
            });
        }
        // ! A pool smaller than the answer caps the reply below TOP_K without
        // saying so: the engine would return `candidate_pool` results and
        // report nothing unusual.
        if self.pipeline.candidate_pool < self.pipeline.top_k {
            return Err(ConfigError::Invalid {
                key: "CANDIDATE_POOL",
                value: self.pipeline.candidate_pool.to_string(),
                kind: "pool at least as large as TOP_K",
            });
        }
        // ! The "a weight the vocabulary cannot evaluate" check is NOT here. It
        // moved to `Pipeline::new`, which is the first place the corpus's own
        // declaration is known -- and the corpus's declaration is the one that
        // decides. Checking the fallback here would pass a config the corpus then
        // invalidates, which is a green startup check for the wrong thing.
        // ! Negative or NaN would read as "off" in `prune` and hide the typo.
        if self.pipeline.text_min_idf.is_nan() || self.pipeline.text_min_idf < 0.0 {
            return Err(ConfigError::Invalid {
                key: "TEXT_MIN_IDF",
                value: self.pipeline.text_min_idf.to_string(),
                kind: "non-negative number",
            });
        }
        // ! A share of the query: above 1 no domain could hold a question, and every
        // selection would fall back to similarity alone without saying so.
        self.validate_domains()?;
        if !(0.0..=1.0).contains(&self.domain_select_lexical) {
            return Err(ConfigError::Invalid {
                key: "DOMAIN_SELECT_LEXICAL",
                value: self.domain_select_lexical.to_string(),
                kind: "number from 0 to 1",
            });
        }
        // ! A cosine plus a weighted share: past 1 the share outweighs every cosine.
        if !(0.0..=1.0).contains(&self.domain_lexical_weight) {
            return Err(ConfigError::Invalid {
                key: "DOMAIN_LEXICAL_WEIGHT",
                value: self.domain_lexical_weight.to_string(),
                kind: "number from 0 to 1",
            });
        }
        // ! `k` ≤ 0 divides by zero at rank 1 or inverts the fusion; NaN ranks nothing.
        if !(self.pipeline.rrf_k.is_finite() && self.pipeline.rrf_k > 0.0) {
            return Err(ConfigError::Invalid {
                key: "RRF_K",
                value: self.pipeline.rrf_k.to_string(),
                kind: "positive number",
            });
        }
        // ! Negative would push the named region's chunks DOWN; NaN fuses nothing.
        if !(self.pipeline.region_weight.is_finite() && self.pipeline.region_weight >= 0.0) {
            return Err(ConfigError::Invalid {
                key: "REGION_WEIGHT",
                value: self.pipeline.region_weight.to_string(),
                kind: "non-negative number",
            });
        }
        // ! Zero would search each rewording and then ignore it; `MAX_REWORDINGS=0` is off.
        if !(self.pipeline.rewording_weight.is_finite() && self.pipeline.rewording_weight > 0.0) {
            return Err(ConfigError::Invalid {
                key: "REWORDING_WEIGHT",
                value: self.pipeline.rewording_weight.to_string(),
                kind: "positive number",
            });
        }
        // ! All three weights at zero fuses nothing and returns nothing, which
        // looks exactly like a corpus with no matches.
        let weights =
            self.pipeline.dense_weight + self.pipeline.sparse_weight + self.pipeline.text_weight;
        if weights <= 0.0 {
            return Err(ConfigError::Invalid {
                key: "DENSE_WEIGHT/SPARSE_WEIGHT/TEXT_WEIGHT",
                value: format!("{weights}"),
                kind: "set of weights with a positive sum",
            });
        }
        Ok(())
    }
}

#[tokio::main]
async fn main() {
    // ! Display, not Debug. A refusal to serve has to tell the operator what
    // went wrong and why; `CanaryFailed { got: 0.61, want: 0.98 }` makes them
    // go read the source, and the message already explains itself.
    if let Err(e) = run().await {
        log!("refusing to serve \u{b7} {e}");
        std::process::exit(1);
    }
}

async fn run() -> Result<(), Box<dyn std::error::Error>> {
    let s = Settings::from_env()?;

    // ! The connection string is never logged. It carries a password, and an
    // engine log is the one place an operator pastes into a ticket without
    // thinking about it.
    log!(
        "starting \u{b7} embed={} vocab={} transport={:?} \u{b7} statement timeout {}ms",
        s.embed_endpoint,
        s.bm25_vocab.display(),
        s.transport,
        s.statement_timeout
    );

    log!(
        "algorithms \u{b7} {} loaded, {} offered to the agent \u{b7} default `{}`",
        s.pipeline.algorithms.algorithms.len(),
        s.pipeline.algorithms.offered().len(),
        contract::DEFAULT_ALGORITHM
    );

    let (domain_list, registry) = open_domains(&s).await?;
    let domain_list = Arc::new(domain_list);

    // ! Bounded concurrency (`CLAUDE.md` \u{a7}7.6). Peak RAM is fixed costs plus
    // this ceiling times the per-request ceiling, and both terms are bounded.
    let permits = Arc::new(Semaphore::new(s.max_concurrency));
    let read_permits = Arc::new(Semaphore::new(s.read_concurrency));
    let limits = Limits {
        read_chunk_chars: s.read_chunk_chars,
        max_provenance_ids: s.max_provenance_ids,
        domain_select_lexical: s.domain_select_lexical,
        domain_lexical_weight: s.domain_lexical_weight,
        selection: s.selection,
        domain_merge: s.domain_merge,
        domain_concurrency: s.domain_concurrency,
        looks: s.looks,
        domain_language_bonus: s.domain_language_bonus,
        domain_baseline_weight: s.domain_baseline_weight,
        domain_named_bonus: s.domain_named_bonus,
        domain_choice: s.domain_choice,
    };
    let guide: Option<Arc<str>> = match &s.guide_file {
        None => None,
        Some(path) => {
            let body = std::fs::read_to_string(path)
                .map_err(|e| format!("GUIDE_FILE={} \u{b7} {e}", path.display()))?;
            if body.trim().is_empty() {
                return Err(format!("GUIDE_FILE={} is empty", path.display()).into());
            }
            log!(
                "guide \u{b7} {} chars sent as instructions",
                body.trim().chars().count()
            );
            Some(Arc::from(body.trim()))
        }
    };
    let languages = Arc::new(match &s.languages_file {
        None => domains::Languages::default(),
        Some(path) => {
            let body = std::fs::read_to_string(path)
                .map_err(|e| format!("LANGUAGES_FILE={} \u{b7} {e}", path.display()))?;
            let l = domains::Languages::parse(&body)
                .map_err(|e| format!("LANGUAGES_FILE={} \u{b7} {e}", path.display()))?;
            log!(
                "languages \u{b7} {} told \u{b7} bonus {}",
                l.len(),
                s.domain_language_bonus
            );
            l
        }
    });

    match s.transport {
        Transport::Http => {
            // ! A wait ceiling is the other half of invariant 6. A bounded
            // queue alone still lets a caller block indefinitely behind a full
            // one; the bound has to be on TIME as well as on depth, or
            // backpressure never actually reaches the client.
            let server = Arc::new(Server {
                domains: domain_list.clone(),
                registry,
                permits,
                read_permits,
                queue_wait: Some(s.queue_wait),
                limits,
                languages: languages.clone(),
                guide: guide.clone(),
            });
            log!(
                "transport http \u{b7} {} \u{b7} queue wait {}ms",
                s.http_addr,
                s.queue_wait.as_millis()
            );
            http::serve(server, &s.http_addr).await?;
            Ok(())
        }
        // ! stdio is serial: one line is read, handled, answered, and only then
        // is the next read. Nothing can queue, so there is nobody to refuse and
        // a wait ceiling could only ever fire against the request already being
        // served.
        Transport::Stdio => {
            let server = Arc::new(Server {
                domains: domain_list.clone(),
                registry,
                permits,
                read_permits,
                queue_wait: None,
                limits,
                languages: languages.clone(),
                guide: guide.clone(),
            });
            serve_stdio(&server).await
        }
    }
}

/// Every domain `DOMAINS_FILE` lists, or the one `DATABASE_URL` names when it is unset,
/// opened and checked; with the algorithms they offer between them.
async fn open_domains(
    s: &Settings,
) -> Result<(Vec<domains::Domain>, contract::Registry), Box<dyn std::error::Error>> {
    // ! One entry, ✗ a list, when no DOMAINS_FILE is set: the deployment that existed
    // before domains did, served by the same code path.
    let entries = match &s.domains_file {
        None => vec![domains::Entry {
            name: String::new(),
            schema: None,
            vocab: s.bm25_vocab.clone(),
            algorithms: None,
            dsn_env: "DATABASE_URL".to_owned(),
            jurisdiction: Vec::new(),
            country: None,
            collection: None,
            publisher: None,
            kind: None,
            coverage: None,
            languages: Vec::new(),
            baseline: None,
            chunk_floor: None,
            set_back: 0.0,
            names_countries: false,
            when_named: false,
            beside: Vec::new(),
            aside: false,
        }],
        Some(path) => {
            let body = std::fs::read_to_string(path)
                .map_err(|e| format!("DOMAINS_FILE={} \u{b7} {e}", path.display()))?;
            domains::parse(&body)
                .map_err(|e| format!("DOMAINS_FILE={} \u{b7} {e}", path.display()))?
        }
    };
    let mut opened: Vec<domains::Domain> = Vec::with_capacity(entries.len());
    let mut provider: Option<(Arc<embed::HttpProvider>, String, i32)> = None;
    let mut pools = Pools::new(s, &entries)?;
    let gate = foreign_gate(s, &entries)?;
    let citations = match &s.citations_file {
        Some(path) => Some(articles::Citations::load(path)?),
        None => None,
    };
    for entry in &entries {
        let forms = citations
            .as_ref()
            .and_then(|c| c.for_languages(&entry.languages));
        opened.push(open_domain(s, entry, &mut provider, &mut pools, &gate, forms).await?);
    }
    let registry = domains::merged_registry(&opened);
    Ok((opened, registry))
}

/// `(foreign, served)`: the names of the jurisdictions no domain serves
/// (`JURISDICTIONS_FILE`) and of those the domains do (`DOMAINS_FILE`), lowercased, for
/// every domain's gate (`pipeline::Config::gate_foreign`, `gate_served`).
fn foreign_gate(
    s: &Settings,
    entries: &[domains::Entry],
) -> Result<(Vec<String>, Vec<String>), String> {
    let mut served: Vec<String> = entries
        .iter()
        .flat_map(|e| e.jurisdiction.iter().map(|n| n.trim().to_lowercase()))
        .filter(|n| !n.is_empty())
        .collect();
    let Some(path) = &s.jurisdictions_file else {
        return Ok((Vec::new(), served));
    };
    let body = std::fs::read_to_string(path)
        .map_err(|e| format!("JURISDICTIONS_FILE={} \u{b7} {e}", path.display()))?;
    let world = domains::foreign(&body, &served)
        .map_err(|e| format!("JURISDICTIONS_FILE={} \u{b7} {e}", path.display()))?;
    log!(
        "jurisdictions \u{b7} {} not served \u{b7} {} names a query is refused for \
         unless the retrieved text names them too",
        world.groups,
        world.foreign.len()
    );
    for n in world.served {
        if !served.contains(&n) {
            served.push(n);
        }
    }
    Ok((world.foreign, served))
}

/// The connection string a domain reads, from the variable `DOMAINS_FILE` names for it.
fn dsn_of(s: &Settings, entry: &domains::Entry) -> Result<String, String> {
    if entry.dsn_env == "DATABASE_URL" {
        Ok(s.database_url.clone())
    } else {
        std::env::var(&entry.dsn_env)
            .map_err(|_| format!("{} is not set \u{b7} DOMAINS_FILE names it", entry.dsn_env))
    }
}

/// Connections the engine may hold to one database serving `domains` of its domains.
///
/// ! `MAX_CONCURRENCY` requests, each searching `DOMAIN_CONCURRENCY` domains at once, each
/// search holding its `ARM_FANOUT` arms; `READ_CONCURRENCY` reads, one each; +2 for the startup canary and health probes, which
/// must not wait behind a full queue. ✗ times the domains: a request gates its domains one
/// after another (`domains::gates`), so a database's domains share what its requests hold.
/// `DB_POOL_SIZE` overrides it.
fn pool_size(s: &Settings, domains: usize) -> usize {
    if s.db_pool_size > 0 {
        return s.db_pool_size;
    }
    let searches = if domains > 1 {
        s.max_concurrency * s.domain_concurrency.min(domains)
    } else {
        s.max_concurrency
    };
    searches * ARM_FANOUT + s.read_concurrency + 2
}

/// One pool per database, shared by the domains (schemas) it holds.
///
/// ! ✗ one pool per domain. Each kept the connections its busiest moment opened, so 16
/// domains of one database could hold 16 × (`MAX_CONCURRENCY` × 3 + 2) = 320: measured
/// 119 open, idle, of the server's 120, and a second engine on the database could not
/// connect (2026-12-09, `FAILURE_MODES.md` §5b).
struct Pools {
    /// Connection string -> its pool, and how many domains read it.
    by_dsn: std::collections::HashMap<String, (Option<store::Pool>, usize)>,
}

impl Pools {
    fn new(s: &Settings, entries: &[domains::Entry]) -> Result<Self, String> {
        let mut by_dsn = std::collections::HashMap::new();
        for entry in entries {
            by_dsn.entry(dsn_of(s, entry)?).or_insert((None, 0)).1 += 1;
        }
        Ok(Self { by_dsn })
    }

    /// The operations for `entry`: on a pool of its own when it is its database's only
    /// domain, its schema pinned on the connections as before; else on the database's
    /// shared pool, its schema set on each checkout (`SearchOps::in_schema`).
    async fn ops(
        &mut self,
        s: &Settings,
        entry: &domains::Entry,
    ) -> Result<store::SearchOps, Box<dyn std::error::Error>> {
        let dsn = dsn_of(s, entry)?;
        let (slot, domains) = self.by_dsn.get_mut(&dsn).ok_or("domain not counted")?;
        let size = pool_size(s, *domains);
        if *domains == 1 {
            let pool = store::connect_in(&dsn, entry.schema.as_deref(), size, s.statement_timeout)?;
            let ops = store::SearchOps::new(pool);
            check_capacity(&ops, size, 1).await?;
            return Ok(ops);
        }
        let first = slot.is_none();
        let pool = match slot {
            Some(p) => p.clone(),
            None => slot
                .insert(store::connect_in(&dsn, None, size, s.statement_timeout)?)
                .clone(),
        };
        let ops = store::SearchOps::in_schema(pool, entry.schema.as_deref())?;
        if first {
            check_capacity(&ops, size, *domains).await?;
        }
        Ok(ops)
    }
}

/// Refuse a pool the database cannot open: more connections than it accepts from
/// ordinary users (`max_connections` less the superuser reserve).
///
/// ! At startup, ✗ at the first busy minute, where it was a request failing at its pool
/// timeout with nothing to say why (`FAILURE_MODES.md` §5b). Other clients share the
/// server too; what they hold is logged, ✗ refused, since it changes as they come and go.
async fn check_capacity(
    ops: &store::SearchOps,
    size: usize,
    domains: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    let (accepts, open) = ops.connection_capacity().await?;
    log!(
        "pool \u{b7} {size} connections for {domains} domain(s) \u{b7} the database accepts \
         {accepts}, {open} open now"
    );
    if size > accepts {
        return Err(format!(
            "pool of {size} connections exceeds the {accepts} the database accepts \u{b7} \
             lower DB_POOL_SIZE or MAX_CONCURRENCY, or raise max_connections"
        )
        .into());
    }
    Ok(())
}

/// One domain: its operations (`Pools::ops`); its corpus's declaration; its canary.
async fn open_domain(
    s: &Settings,
    entry: &domains::Entry,
    provider: &mut Option<(Arc<embed::HttpProvider>, String, i32)>,
    pools: &mut Pools,
    (foreign, served): &(Vec<String>, Vec<String>),
    article_forms: Option<Arc<articles::ArticleForms>>,
) -> Result<domains::Domain, Box<dyn std::error::Error>> {
    let ops = pools.ops(s, entry).await?;

    // The corpus decides the vector space; the provider is built to match it.
    let meta = ops.corpus_meta().await?;
    log!(
        "corpus {}{} \u{b7} {} @ {}d \u{b7} {} pooling{}",
        meta.id,
        entry
            .schema
            .as_deref()
            .map(|x| format!(" (schema {x})"))
            .unwrap_or_default(),
        meta.dense_model,
        meta.dense_dim,
        meta.dense_pooling,
        if meta.dense_instruction.is_some() {
            " \u{b7} instruction-aware"
        } else {
            ""
        }
    );

    // ! One provider for every domain, because they must share one space: a second
    // space needs its own embedder, which `SCALING.md` §4 designs and this does not
    // build. Refused at startup, ✗ embedded with the wrong model (§7.7).
    let shared = if let Some((p, model, dim)) = provider.as_ref() {
        if *model != meta.dense_model || *dim != meta.dense_dim {
            return Err(format!(
                "domain {} declares {} @ {}d, the first declares {model} @ {dim}d \u{b7} \
                 one engine serves one vector space",
                meta.id, meta.dense_model, meta.dense_dim
            )
            .into());
        }
        p.clone()
    } else {
        let dim = usize::try_from(meta.dense_dim).unwrap_or(0);
        let p = Arc::new(embed::HttpProvider::new(
            &s.embed_endpoint,
            &meta.dense_model,
            dim,
        )?);
        *provider = Some((p.clone(), meta.dense_model.clone(), meta.dense_dim));
        p
    };
    let vectorizer = bm25::QueryVectorizer::load(&entry.vocab)?;
    let mut cfg = s.pipeline.clone();
    cfg.gate_foreign.clone_from(foreign);
    cfg.gate_served.clone_from(served);
    cfg.chunk_floor = entry.chunk_floor;
    cfg.names_countries = entry.names_countries;
    cfg.article_forms = article_forms;
    cfg.country = entry
        .country
        .clone()
        .or_else(|| entry.jurisdiction.first().cloned())
        .filter(|c| !c.trim().is_empty());
    if entry.algorithms.is_some() {
        cfg.algorithms = load_algorithms_from(entry.algorithms.as_deref(), &cfg.factor_weights)?;
    }
    let pipe =
        Arc::new(Pipeline::new(ops, shared, vectorizer, &meta.dense_model.clone(), cfg).await?);
    log!(
        "ready \u{b7} {} clusters, probing {} \u{b7} concurrency {}",
        pipe.cluster_count(),
        s.pipeline.clusters_probed,
        s.max_concurrency
    );
    let name = if entry.name.is_empty() {
        meta.id.clone()
    } else {
        entry.name.clone()
    };
    let names = entry
        .jurisdiction
        .iter()
        .map(|n| n.trim().to_lowercase())
        .collect();
    let languages = entry
        .languages
        .iter()
        .map(|n| n.trim().to_lowercase())
        .collect();
    let about = domains::About {
        domain: name.clone(),
        name: entry.collection.clone().filter(|c| !c.trim().is_empty()),
        publisher: entry.publisher.clone().filter(|c| !c.trim().is_empty()),
        kind: entry.kind.clone().filter(|c| !c.trim().is_empty()),
        jurisdiction: pipe.country().map(str::to_owned),
        coverage: entry.coverage.clone().filter(|c| !c.trim().is_empty()),
    };
    Ok(domains::Domain {
        name,
        pipe,
        names,
        languages,
        baseline: entry.baseline.unwrap_or(0.0),
        set_back: entry.set_back,
        when_named: entry.when_named,
        beside: entry.beside.clone(),
        aside: entry.aside,
        about,
    })
}
async fn serve_stdio(server: &Server) -> Result<(), Box<dyn std::error::Error>> {
    let mut lines = BufReader::new(tokio::io::stdin()).lines();
    let mut stdout = tokio::io::stdout();

    while let Some(line) = lines.next_line().await? {
        if line.trim().is_empty() {
            continue;
        }
        let Ok(req): Result<Value, _> = serde_json::from_str(&line) else {
            log!("dropping unparseable line ({} bytes)", line.len());
            continue;
        };

        if let Some(resp) = server.handle(&req).await {
            let mut bytes = serde_json::to_vec(&resp)?;
            bytes.push(b'\n');
            stdout.write_all(&bytes).await?;
            stdout.flush().await?;
        }
    }
    Ok(())
}

/// Tool dispatch, shared by every transport.
///
/// ! One implementation, ✗ one per transport. stdio and HTTP differ in exactly
/// one respect — what happens when the concurrency ceiling is already full —
/// and that difference is `queue_wait`. Everything else a client can observe
/// about a tool call is identical either way, which is the only reason an eval
/// harness driving stdio says anything about the HTTP deployment.
pub(crate) struct Server {
    /// What is served: one domain without `DOMAINS_FILE`, as many as it lists with it.
    pub(crate) domains: Arc<Vec<domains::Domain>>,
    /// Every domain's algorithms, merged: what `tools/list` advertises.
    pub(crate) registry: contract::Registry,
    pub(crate) permits: Arc<Semaphore>,
    /// What the calls that do not search wait on (`READ_CONCURRENCY`).
    pub(crate) read_permits: Arc<Semaphore>,
    /// How long a call may wait for a permit. `None` waits forever, which is
    /// correct only for a serial transport.
    pub(crate) queue_wait: Option<std::time::Duration>,
    pub(crate) limits: Limits,
    /// How a query's language is told (`LANGUAGES_FILE`); empty tells none.
    pub(crate) languages: Arc<domains::Languages>,
    /// What `initialize` sends as `instructions` (`GUIDE_FILE`).
    pub(crate) guide: Option<Arc<str>>,
}

/// Caps on what one response may contain.
///
/// ! Carried, \u{2717} compiled in. These bound the size of a reply, and the right
/// bound depends on the caller's context window and the corpus's chunk size,
/// neither of which this binary knows.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Limits {
    pub(crate) read_chunk_chars: usize,
    pub(crate) max_provenance_ids: usize,
    /// `DOMAIN_SELECT_LEXICAL` (`domains::gates`).
    pub(crate) domain_select_lexical: f32,
    /// `DOMAIN_LEXICAL_WEIGHT` (`domains::gates`).
    pub(crate) domain_lexical_weight: f32,
    /// `DOMAINS_PER_QUERY`, `DOMAIN_MARGIN` (`domains::select`).
    pub(crate) selection: domains::Selection,
    /// `DOMAIN_MERGE` (`domains::merge`).
    pub(crate) domain_merge: domains::Merge,
    /// `DOMAIN_CONCURRENCY` (`search_many`).
    pub(crate) domain_concurrency: usize,
    /// `GATE_CLUSTERS`, `GATE_FULL_DOMAINS` (`domains::Looks`).
    pub(crate) looks: domains::Looks,
    /// `DOMAIN_LANGUAGE_BONUS` (`domains::gates`).
    pub(crate) domain_language_bonus: f32,
    /// `DOMAIN_BASELINE_WEIGHT` (`domains::gates`).
    pub(crate) domain_baseline_weight: f32,
    /// `DOMAIN_NAMED_BONUS` (`domains::merge`).
    pub(crate) domain_named_bonus: f32,
    /// `DOMAIN_CHOICE` (`domains::chooser`).
    pub(crate) domain_choice: domains::Choice,
}

impl Server {
    /// Handle one JSON-RPC message. `None` means "notification, say nothing".
    pub(crate) async fn handle(&self, req: &Value) -> Option<Value> {
        let id = req.get("id").cloned();
        match protocol::route(req) {
            protocol::Route::Initialize => Some(protocol::ok(
                id.as_ref(),
                &protocol::initialize_result(self.guide.as_deref()),
            )),
            protocol::Route::ToolsList => Some(protocol::ok(
                id.as_ref(),
                &json!({ "tools": tools::definitions(&self.registry) }),
            )),
            protocol::Route::ToolsCall(params) => {
                // ! The permit is taken BEFORE dispatch and dropped after, so
                // the ceiling bounds work in flight rather than requests
                // accepted.
                let Some(permit) = self.admit(&params).await else {
                    return Some(protocol::busy(id.as_ref(), self.queue_wait));
                };
                let out = dispatch(
                    &self.domains,
                    &self.registry,
                    &params,
                    self.limits,
                    &self.languages,
                )
                .await;
                drop(permit);
                Some(protocol::ok(id.as_ref(), &protocol::tool_content(&out)))
            }
            // Notifications carry no id and must not be answered.
            protocol::Route::Notification => None,
            protocol::Route::Unknown(m) => Some(protocol::method_not_found(id.as_ref(), &m)),
        }
    }

    /// Take a concurrency permit, or refuse.
    ///
    /// ! Searches and the rest wait apart. Opening a passage is a few index reads; behind the
    /// searches of two agents it waited its whole 15 s and was refused, 8 of 224 times on
    /// 2 vCPU (2026-12-24, `HARDWARE.md` §2). Both queues are bounded, in depth and in time.
    async fn admit(&self, params: &Value) -> Option<OwnedSemaphorePermit> {
        let lane = if searches(params) {
            &self.permits
        } else {
            &self.read_permits
        };
        admit_within(lane, self.queue_wait).await
    }
}

/// Whether a call reads clusters. One no tool answers counts as a search: the narrower door.
fn searches(params: &Value) -> bool {
    !matches!(
        params.get("name").and_then(Value::as_str),
        Some("read_chunk" | "get_provenance" | "list_domains" | "list_algorithms")
    )
}

/// Take a permit, waiting at most `wait`.
///
/// `None` is a refusal, ✗ an error: nothing was attempted, so the caller can
/// retry safely. Free-standing so the ceiling can be tested without standing up
/// a corpus — a guarantee that needs a database to test is a guarantee nobody
/// tests.
async fn admit_within(
    permits: &Arc<Semaphore>,
    wait: Option<std::time::Duration>,
) -> Option<OwnedSemaphorePermit> {
    let sem = permits.clone();
    match wait {
        None => sem.acquire_owned().await.ok(),
        Some(d) => tokio::time::timeout(d, sem.acquire_owned())
            .await
            .ok()?
            .ok(),
    }
}

/// The gate of each of `domains` on `q`, ranked, under the engine's limits (`domains::gates`).
async fn verdicts_for<'a>(
    domains: &[&'a domains::Domain],
    question: &str,
    q: &str,
    limits: Limits,
    languages: &domains::Languages,
) -> Vec<domains::Verdict<'a>> {
    domains::gates(
        domains,
        (question, q),
        limits.domain_select_lexical,
        domains::Weights {
            lexical: limits.domain_lexical_weight,
            language_bonus: limits.domain_language_bonus,
            baseline: limits.domain_baseline_weight,
        },
        limits.domain_concurrency,
        limits.looks,
        languages.detect(q),
    )
    .await
}

/// The chosen domains as `search_many` searches them, none asking its own gate again.
fn ungated(
    chosen: &[&domains::Verdict<'_>],
    query_lower: &str,
    limits: Limits,
) -> Vec<(String, Arc<Pipeline>, bool, domains::Lean)> {
    chosen
        .iter()
        .map(|v| searched(v, query_lower, limits))
        .map(|(name, pipe, _, lean)| (name, pipe, false, lean))
        .collect()
}

/// One chosen domain as `search_many` searches it: its name, pipeline, whether its gate
/// served, and what moves its results in the merge: `DOMAIN_NAMED_BONUS` when the query names
/// it, and its own `set_back`.
fn searched(
    v: &domains::Verdict<'_>,
    query_lower: &str,
    limits: Limits,
) -> (String, Arc<Pipeline>, bool, domains::Lean) {
    let named = v
        .domain
        .names
        .iter()
        .any(|n| domains::names(query_lower, n));
    let bonus = if named {
        limits.domain_named_bonus
    } else {
        0.0
    };
    (
        v.domain.name.clone(),
        v.domain.pipe.clone(),
        v.serves,
        domains::Lean {
            bonus,
            set_back: v.domain.set_back,
        },
    )
}

async fn dispatch(
    domains: &[domains::Domain],
    registry: &contract::Registry,
    params: &Value,
    limits: Limits,
    languages: &domains::Languages,
) -> Value {
    let name = params.get("name").and_then(Value::as_str).unwrap_or("");
    let args = params.get("arguments").cloned().unwrap_or(json!({}));

    // ! One domain is the deployment that existed before domains did, and it is served
    // by exactly the code it was: no gate is asked twice, no reply is rewritten.
    if let [only] = domains {
        let pipe = &only.pipe;
        return match name {
            "list_domains" => list_domains(only),
            "list_algorithms" => list_algorithms(pipe.algorithms()),
            "search_knowledge" => {
                let mut out = search_knowledge(pipe, &args).await;
                domains::attribute(&mut out, domains, Some(&only.name));
                out
            }
            "read_chunk" => read_chunk(pipe, &args, limits).await,
            "get_provenance" => get_provenance(pipe, &args, limits).await,
            "explain_routing" => explain_routing(pipe, &args).await,
            other => unknown_tool(other),
        };
    }
    match name {
        "list_domains" => list_all_domains(domains),
        "list_algorithms" => list_algorithms(registry),
        "search_knowledge" => {
            let Some(q) = args.get("query").and_then(Value::as_str) else {
                return search_knowledge(&domains[0].pipe, &args).await;
            };
            let lower = q.to_lowercase();
            // ! Before the gates, selection and the refusal: a domain searched only when named
            // is, for a query that does not name it, not there at all (`Entry::when_named`).
            let asked = domains::asked(domains, q);
            let (verdicts, reworded) = choose(&asked, q, &args, limits, languages).await;
            let chosen = domains::select(&verdicts, q, limits.selection);
            // ! A query no domain serves is refused by the winner's own gate, as before,
            // unless `DOMAIN_NAMED=only` and a domain it names holds it.
            let legal = domains::legal(&verdicts, q, limits.selection);
            let mut alone = None;
            let mut out = if reworded {
                // ! The question's own centroids admitted it (`domains::chooser`): no gate is
                // asked again with words the choice was not made on.
                search_many(ungated(&chosen, &lower, limits), &args, limits).await
            } else if let [only] = chosen.as_slice()
                && (only.serves || !legal)
            {
                alone = Some(only.domain.name.as_str());
                search_knowledge(&only.domain.pipe, &args).await
            } else {
                // ! A domain chosen though its gate refuses was named by the query, or
                // ranked first by evidence while another domain's gate served
                // (`domains::select`): searched without asking that gate again.
                let pipes = chosen.iter().map(|v| searched(v, &lower, limits)).collect();
                search_many(pipes, &args, limits).await
            };
            domains::attribute(&mut out, domains, alone);
            note(&mut out, &verdicts);
            if reworded {
                say(&mut out, "domains chosen with the first rewording");
            }
            out
        }
        "explain_routing" => {
            let Some(q) = args.get("query").and_then(Value::as_str) else {
                return explain_routing(&domains[0].pipe, &args).await;
            };
            // ! Every gate, each read in full: this tool shows what a narrower look skips
            // (`dev_tools/eval/harness/looks.clusters.py` rests on it).
            let every: Vec<_> = domains.iter().collect();
            let mut full = limits;
            full.looks.clusters = 0;
            let verdicts = verdicts_for(&every, q, q, full, languages).await;
            let mut out = explain_routing(&verdicts[0].domain.pipe, &args).await;
            note(&mut out, &verdicts);
            if let Some(obj) = out.as_object_mut() {
                obj.insert("query_language".into(), json!(languages.detect(q)));
                obj.insert(
                    "domains".into(),
                    verdicts
                        .iter()
                        .map(|v| {
                            json!({
                                "domain": v.domain.name,
                                "centroid_similarity": v.similarity,
                                "nearest_chunk": v.nearest_chunk,
                                "lexical_evidence": v.lexical,
                                "holds_query": v.holds,
                                "would_serve": v.serves,
                                "gate_failed": v.failed,
                                "same_language": v.same_language,
                            })
                        })
                        .collect(),
                );
            }
            out
        }
        "read_chunk" => {
            let Some(id) = args.get("id").and_then(Value::as_str) else {
                return read_chunk(&domains[0].pipe, &args, limits).await;
            };
            match holder(domains, id).await {
                Ok(Some(d)) => read_chunk(&d.pipe, &args, limits).await,
                Ok(None) => read_chunk(&domains[0].pipe, &args, limits).await,
                Err(e) => e,
            }
        }
        "get_provenance" => get_provenance_all(domains, &args, limits).await,
        other => unknown_tool(other),
    }
}

fn unknown_tool(other: &str) -> Value {
    tools::error(
        "tools/call",
        &format!("unknown tool: {other}"),
        "call tools/list to see the available tools",
    )
}

/// Every asked domain's verdict, and whether it was made with the agent's rewording
/// (`DOMAIN_CHOICE`, `domains::chooser`) or on the question alone.
///
/// ! A rewording no domain serves chooses nothing: the question's own gates are asked.
async fn choose<'a>(
    asked: &[&'a domains::Domain],
    q: &str,
    args: &Value,
    limits: Limits,
    languages: &domains::Languages,
) -> (Vec<domains::Verdict<'a>>, bool) {
    if let Ok(rewordings) = parse_rewordings(args)
        && let Some(words) = domains::chooser(limits.domain_choice, asked, q, &rewordings).await
    {
        let verdicts = verdicts_for(asked, q, &words, limits, languages).await;
        if verdicts.iter().any(|v| v.serves && !v.failed) {
            return (verdicts, true);
        }
    }
    (verdicts_for(asked, q, q, limits, languages).await, false)
}

/// Put which domain answered, and how the others judged the query, first in `progress`.
fn note(out: &mut Value, verdicts: &[domains::Verdict<'_>]) {
    say(out, &domains::describe(verdicts));
}

/// Put `line` first in `progress`.
fn say(out: &mut Value, line: &str) {
    let line = Value::String(line.to_owned());
    if let Some(progress) = out.get_mut("progress").and_then(Value::as_array_mut) {
        progress.insert(0, line);
    } else if let Some(obj) = out.as_object_mut() {
        obj.insert("progress".into(), json!([line]));
    }
}

/// The one domain holding chunk `id`, if any.
///
/// ! Two is an error, ✗ the first: an id the engine cannot attribute to one source is a
/// provenance it would be guessing (`CLAUDE.md` §7.8).
async fn holder<'a>(
    domains: &'a [domains::Domain],
    id: &str,
) -> Result<Option<&'a domains::Domain>, Value> {
    let mut found = None;
    for d in domains {
        match d.pipe.provenance(&[id.to_owned()]).await {
            Ok(rows) if !rows.is_empty() => {
                if let Some(first) = found.replace(d) {
                    return Err(tools::error(
                        "read_chunk",
                        &format!("chunk {id} is in domains {} and {}", first.name, d.name),
                        "an id must name one source · report this corpus pair",
                    ));
                }
            }
            Ok(_) => {}
            Err(e) => {
                return Err(tools::error(
                    "read_chunk",
                    &e.to_string(),
                    "check the database",
                ));
            }
        }
    }
    Ok(found)
}

fn list_all_domains(domains: &[domains::Domain]) -> Value {
    let rows: Vec<Value> = domains
        .iter()
        .map(|d| {
            let m = d.pipe.corpus();
            json!({
                "id": d.name,
                "about": d.about,
                "description": format!(
                    "{} embedded with {} at {} dims · {} clusters",
                    m.id, m.dense_model, m.dense_dim, d.pipe.cluster_count()
                ),
            })
        })
        .collect();
    let n = rows.len();
    tools::sized(json!({
        "success": true,
        "op": "list_domains",
        "domains": rows,
        "progress": [format!("listed {n} domains")],
        "token_estimate": 0,
    }))
}

async fn get_provenance_all(domains: &[domains::Domain], args: &Value, limits: Limits) -> Value {
    let ids = provenance_ids(args, limits);
    if ids.is_empty() {
        return get_provenance(&domains[0].pipe, args, limits).await;
    }
    let mut rows = Vec::new();
    let mut seen: std::collections::BTreeMap<String, &str> = std::collections::BTreeMap::new();
    for d in domains {
        match d.pipe.provenance(&ids).await {
            Ok(found) => {
                for r in found {
                    if let Some(other) = seen.insert(r.id.clone(), &d.name) {
                        return tools::error(
                            "get_provenance",
                            &format!("chunk {} is in domains {other} and {}", r.id, d.name),
                            "an id must name one source · report this corpus pair",
                        );
                    }
                    rows.push(r);
                }
            }
            Err(e) => return tools::error("get_provenance", &e.to_string(), "check the database"),
        }
    }
    provenance_reply(&rows)
}

fn list_domains(d: &domains::Domain) -> Value {
    let pipe = &d.pipe;
    let m = pipe.corpus();
    tools::sized(json!({
        "success": true,
        "op": "list_domains",
        "domains": [{
            "id": m.id,
            "about": d.about,
            "description": format!(
                "{} embedded with {} at {} dims · {} clusters",
                m.id, m.dense_model, m.dense_dim, pipe.cluster_count()
            ),
        }],
        "progress": ["listed 1 domain"],
        "token_estimate": 0,
    }))
}

/// What each algorithm is for, and what it scored.
///
/// ! Lists the **unfitted** ones too, marked. `tools/list` offers only fitted
/// names because an offer is a recommendation; this is introspection, and
/// hiding an algorithm the engine will accept would leave a caller unable to
/// find out why a name it was told about works.
fn list_algorithms(reg: &contract::Registry) -> Value {
    let rows: Vec<Value> = reg
        .algorithms
        .iter()
        .map(|(name, a)| {
            json!({
                "name": name,
                "description": a.description,
                // The bound is the one number a caller can act on: it says how
                // far metadata may move a result away from the arms' own order.
                "prior_bound": a.prior_bound(),
                "relevance_floor": a.factors.relevance_floor,
                "expand": a.expand,
                "fitted": a.fitted,
                // ! Stated per row, ✗ inferred from `fitted` being null. An
                // agent should not have to know that rule to read this.
                "experimental": !a.is_fitted(),
            })
        })
        .collect();
    let n = rows.len();
    tools::sized(json!({
        "success": true,
        "op": "list_algorithms",
        "default": contract::DEFAULT_ALGORITHM,
        "algorithms": rows,
        "progress": [format!("listed {n} algorithms")],
        "token_estimate": 0,
    }))
}

/// Pull the option fields out of the tool's argument object.
///
/// ! `query` is removed first. It belongs to the tool, ✗ to the options, and
/// `SearchOptions` denies unknown fields so leaving it in would reject every
/// well-formed call.
fn parse_options(args: &Value) -> Result<contract::SearchOptions, serde_json::Error> {
    let mut obj = args.as_object().cloned().unwrap_or_default();
    obj.remove("query");
    obj.remove("rewordings");
    serde_json::from_value(Value::Object(obj))
}

/// The caller's rewordings of its question: an array of strings, or absent.
///
/// ! Anything else is an error, ✗ ignored: an agent that sends one string where a list
/// belongs would otherwise be served a single search and believe it was fused.
fn parse_rewordings(args: &Value) -> Result<Vec<String>, &'static str> {
    match args.get("rewordings") {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::Array(items)) => items
            .iter()
            .map(|v| {
                v.as_str()
                    .map(str::to_owned)
                    .ok_or("every rewording must be a string")
            })
            .collect(),
        Some(_) => Err("`rewordings` must be an array of strings"),
    }
}

/// One query searched in several domains, merged (`domains::merge`, `SCALING.md` §5).
///
/// ! At most `DOMAIN_CONCURRENCY` at once: each is a full search with its own connections,
/// and the request already holds one concurrency permit for all of them. The winner's
/// failure fails the request; another domain's failure is reported and left out.
async fn search_many(
    pipes: Vec<(String, Arc<Pipeline>, bool, domains::Lean)>,
    args: &Value,
    limits: Limits,
) -> Value {
    let (q, rewordings, opts) = match search_args(args) {
        Ok(parts) => parts,
        Err(e) => return e,
    };
    let permits = Arc::new(Semaphore::new(limits.domain_concurrency));
    let mut tasks = tokio::task::JoinSet::new();
    let leans: Vec<domains::Lean> = pipes.iter().map(|p| p.3).collect();
    for (i, (name, pipe, gated, _)) in pipes.into_iter().enumerate() {
        let (permits, q, rewordings, opts) =
            (permits.clone(), q.clone(), rewordings.clone(), opts.clone());
        tasks.spawn(async move {
            let _permit = permits.acquire_owned().await;
            let reply = pipe
                .search_reworded_gated(&q, &rewordings, &opts, gated)
                .await;
            (i, name, reply)
        });
    }
    let mut done = Vec::new();
    while let Some(joined) = tasks.join_next().await {
        if let Ok(x) = joined {
            done.push(x);
        }
    }
    done.sort_by_key(|(i, _, _)| *i);
    let mut replies = Vec::new();
    let mut failed = Vec::new();
    for (i, name, result) in done {
        match result {
            Ok(r) => replies.push((name, leans[i], r)),
            Err(e) if i == 0 => {
                return tools::error(
                    "search_knowledge",
                    &e.to_string(),
                    "check the embedding service and database are reachable",
                );
            }
            Err(e) => failed.push(format!("{name} failed: {e}")),
        }
    }
    if replies.is_empty() {
        return tools::error("search_knowledge", "no domain answered", "retry the query");
    }
    let replies = domains::settle(replies, limits.selection.margin);
    let mut merged = domains::merge(replies, limits.domain_merge);
    merged.progress.extend(failed);
    serde_json::to_value(merged).map_or_else(
        |e| tools::error("search_knowledge", &e.to_string(), "retry the query"),
        tools::sized,
    )
}

/// `query`, `rewordings` and the options of one `search_knowledge` call, or its error reply.
fn search_args(args: &Value) -> Result<(String, Vec<String>, contract::SearchOptions), Value> {
    let Some(q) = args.get("query").and_then(Value::as_str) else {
        return Err(tools::error(
            "search_knowledge",
            "missing `query`",
            "pass {\"query\": \"...\"} · this tool takes a query and nothing else",
        ));
    };
    if q.trim().is_empty() {
        return Err(tools::error(
            "search_knowledge",
            "empty `query`",
            "describe what you are looking for, or name a regulation",
        ));
    }
    let opts = parse_options(args).map_err(|e| {
        tools::error(
            "search_knowledge",
            &format!("invalid options · {e}"),
            "see the inputSchema · every option is optional and narrows the server's own limit",
        )
    })?;
    let rewordings = parse_rewordings(args).map_err(|e| {
        tools::error(
            "search_knowledge",
            &format!("invalid rewordings · {e}"),
            "pass {\"rewordings\": [\"...\", \"...\"]} · other wordings of the same question",
        )
    })?;
    Ok((q.to_owned(), rewordings, opts))
}

async fn search_knowledge(pipe: &Pipeline, args: &Value) -> Value {
    let Some(q) = args.get("query").and_then(Value::as_str) else {
        return tools::error(
            "search_knowledge",
            "missing `query`",
            "pass {\"query\": \"...\"} · this tool takes a query and nothing else",
        );
    };
    if q.trim().is_empty() {
        return tools::error(
            "search_knowledge",
            "empty `query`",
            "describe what you are looking for, or name a regulation",
        );
    }
    // ! Options are parsed from the SAME object as `query`, and an unknown key
    // is an error rather than a silently ignored default (`deny_unknown_fields`
    // on SearchOptions). An agent that misspells a knob and is served the
    // default has been given a wrong answer wearing a correct one's clothes.
    let opts = match parse_options(args) {
        Ok(o) => o,
        Err(e) => {
            return tools::error(
                "search_knowledge",
                &format!("invalid options · {e}"),
                "see the inputSchema · every option is optional and narrows the server's own limit",
            );
        }
    };
    let rewordings = match parse_rewordings(args) {
        Ok(r) => r,
        Err(e) => {
            return tools::error(
                "search_knowledge",
                &format!("invalid rewordings · {e}"),
                "pass {\"rewordings\": [\"...\", \"...\"]} · other wordings of the same question",
            );
        }
    };
    match pipe.search_reworded(q, &rewordings, &opts).await {
        Ok(r) => serde_json::to_value(r).unwrap_or_else(|e| {
            tools::error("search_knowledge", &e.to_string(), "retry the query")
        }),
        Err(e) => tools::error(
            "search_knowledge",
            &e.to_string(),
            "check the embedding service and database are reachable",
        ),
    }
}

async fn read_chunk(pipe: &Pipeline, args: &Value, limits: Limits) -> Value {
    let Some(id) = args.get("id").and_then(Value::as_str) else {
        return tools::error(
            "read_chunk",
            "missing `id`",
            "use an id from search_knowledge results",
        );
    };
    let cap = args
        .get("max_chars")
        .and_then(Value::as_u64)
        .and_then(|v| usize::try_from(v).ok())
        .map_or(limits.read_chunk_chars, |n| n.min(limits.read_chunk_chars));
    let offset = args
        .get("offset")
        .and_then(Value::as_u64)
        .and_then(|v| usize::try_from(v).ok())
        .unwrap_or(0);
    match pipe.read_chunk(id, offset, cap).await {
        Ok(Some(p)) => {
            let progress = match p.next_offset {
                Some(next) => format!(
                    "read characters {}-{} of {} · pass offset {next} for the rest",
                    p.offset, next, p.total_chars
                ),
                None if p.offset > 0 => format!(
                    "read characters {}-{} of {} · the end",
                    p.offset, p.total_chars, p.total_chars
                ),
                None => "read 1 chunk".to_owned(),
            };
            // ! On the first page only, and never the reason a read fails: the text is what
            // was asked for.
            let mut progress = vec![progress];
            let (referrers, total) = if p.offset > 0 {
                (Vec::new(), 0)
            } else {
                match pipe.referring(&p.row.id).await {
                    Ok(found) => found,
                    Err(e) => {
                        eprintln!("read_chunk \u{b7} referred_to_by \u{b7} {e}");
                        progress.push("`referred_to_by` could not be read".to_owned());
                        (Vec::new(), 0)
                    }
                }
            };
            if !referrers.is_empty() {
                progress.push(format!(
                    "{} of {total} passage(s) that refer to this one, in `referred_to_by`",
                    referrers.len()
                ));
            }
            // ! Only where this passage's own text ends: before that, `next_offset` is next.
            let next_part = if p.next_offset.is_some() {
                None
            } else {
                match pipe.next_part(&p.row.id).await {
                    Ok(next) => next,
                    Err(e) => {
                        eprintln!("read_chunk \u{b7} next_part \u{b7} {e}");
                        progress.push("whether the provision goes on could not be read".to_owned());
                        None
                    }
                }
            };
            if next_part.is_some() {
                progress.push(
                    "the provision goes on in another passage: read_chunk the id in `next_part`"
                        .to_owned(),
                );
            }
            let mut out = json!({
                "success": true,
                "op": "read_chunk",
                "id": p.row.id,
                "body": p.body,
                "offset": p.offset,
                "total_chars": p.total_chars,
                "next_offset": p.next_offset,
                "truncated": p.next_offset.is_some(),
                "truncated_at_source": p.row.truncated_at_source,
                "source": p.source(),
                "progress": progress,
                "token_estimate": 0,
            });
            if let Some(next) = next_part {
                out["next_part"] = json!(next);
            }
            if !referrers.is_empty() {
                out["referred_to_by"] = referrers.iter().map(referrer).collect();
            }
            tools::sized(out)
        }
        Ok(None) => tools::error(
            "read_chunk",
            &format!("no chunk {id}"),
            "ids come from search_knowledge · they are not guessable",
        ),
        Err(e) => tools::error("read_chunk", &e.to_string(), "check the database"),
    }
}

/// One entry of `referred_to_by`: what is not known is left out.
fn referrer(r: &store::Referrer) -> Value {
    let mut one = json!({ "id": r.id });
    if let Some(c) = &r.citation {
        one["citation"] = json!(c);
    }
    if let Some(h) = &r.heading {
        one["heading"] = json!(h);
    }
    one
}

/// The ids a `get_provenance` call asks for, capped.
///
/// ! Capped. An agent that pastes a whole result set back is the normal
/// case, and an uncapped IN-list is an unbounded query and an unbounded
/// reply — the one place a read-only server can still be made to allocate
/// without limit.
fn provenance_ids(args: &Value, limits: Limits) -> Vec<String> {
    args.get("ids")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(|v| v.as_str().map(str::to_owned))
                .take(limits.max_provenance_ids)
                .collect()
        })
        .unwrap_or_default()
}

fn provenance_reply(rows: &[store::ChunkRow]) -> Value {
    let incomplete = rows.iter().filter(|r| !r.provenance_complete()).count();
    tools::sized(json!({
        "success": true,
        "op": "get_provenance",
        "sources": rows.iter().map(|r| json!({
            "id": r.id,
            "title": r.source_title,
            "url": r.source_url,
            "chapter": r.chapter,
            "article": r.article,
            "truncated_at_source": r.truncated_at_source,
            "provenance_complete": r.provenance_complete(),
        })).collect::<Vec<_>>(),
        "progress": [format!("resolved {} ids", rows.len())],
        "token_estimate": 0,
        "hint": (incomplete > 0).then(|| format!(
            "{incomplete} of {} have no source_url · cite by title and locator",
            rows.len()
        )),
    }))
}

async fn get_provenance(pipe: &Pipeline, args: &Value, limits: Limits) -> Value {
    let ids = provenance_ids(args, limits);
    if ids.is_empty() {
        return tools::error(
            "get_provenance",
            "missing `ids`",
            "pass {\"ids\": [\"...\"]} from search_knowledge results",
        );
    }
    match pipe.provenance(&ids).await {
        Ok(rows) => provenance_reply(&rows),
        Err(e) => tools::error("get_provenance", &e.to_string(), "check the database"),
    }
}

async fn explain_routing(pipe: &Pipeline, args: &Value) -> Value {
    let Some(q) = args.get("query").and_then(Value::as_str) else {
        return tools::error("explain_routing", "missing `query`", "pass a query");
    };
    match pipe.explain(q).await {
        Ok(r) => tools::sized(json!({
            "success": true,
            "op": "explain_routing",
            // ! `null` when the gate would refuse — the same value
            // `search_knowledge` reports for this query.
            "detected_domain": r.domain,
            "would_refuse": r.would_refuse,
            // Both halves, with their thresholds, so a refusal can be
            // attributed rather than guessed at.
            "domain_gate": {
                "lexical_evidence": r.lexical_evidence,
                "lexical_floor": r.lexical_floor,
                "centroid_similarity": r.centroid_similarity,
                "centroid_floor": r.centroid_floor,
                "bypassed": r.gate_bypassed,
            },
            "clusters_probed": r.clusters_probed,
            "cluster_scores": r.cluster_scores.iter()
                .map(|(id, s)| json!({ "cluster": id, "similarity": s }))
                .collect::<Vec<_>>(),
            "total_clusters": r.total_clusters,
            "identifiers_detected": r.identifiers,
            "routing_bypass": !r.identifiers.is_empty(),
            "provider": r.provider,
            "progress": ["routed", if r.would_refuse {
                "domain gate: would REFUSE this query"
            } else {
                "domain gate: would serve this query"
            }],
            "token_estimate": 0,
        })),
        Err(e) => tools::error(
            "explain_routing",
            &e.to_string(),
            "check the embedding service",
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A settings value that is valid, so a test can change one field and
    /// assert that field alone is what rejects it.
    fn settings() -> Settings {
        Settings {
            database_url: "host=db dbname=vera".into(),
            embed_endpoint: "http://embed:80".into(),
            bm25_vocab: "/vocab/corpus.bm25.json".into(),
            domains_file: None,
            jurisdictions_file: None,
            citations_file: None,
            languages_file: None,
            guide_file: None,
            domain_language_bonus: 0.0,
            domain_baseline_weight: 0.0,
            domain_named_bonus: 0.0,
            domain_choice: domains::Choice::Question,
            max_concurrency: 4,
            read_concurrency: 4,
            transport: Transport::Http,
            http_addr: "0.0.0.0:8081".into(),
            queue_wait: std::time::Duration::from_secs(2),
            read_chunk_chars: 4000,
            max_provenance_ids: 50,
            domain_select_lexical: 0.2,
            domain_lexical_weight: 0.0,
            selection: domains::Selection {
                max: 1,
                margin: 0.0,
                by_evidence: false,
                named: domains::Named::Off,
                named_floor: 0.62,
            },
            domain_merge: domains::Merge::Dense,
            domain_concurrency: 1,
            looks: domains::Looks {
                clusters: 0,
                full: 6,
            },
            statement_timeout: 15_000,
            db_pool_size: 0,
            pipeline: Config::default(),
        }
    }

    #[test]
    fn a_database_of_many_domains_is_one_pool_of_one_requests_worth() {
        // ! ✗ times the domains: 16 domains of one database sized as 16 pools held 119 of
        // a server's 120 connections, and a second engine could not start (2026-12-09).
        let s = settings();
        let one = pool_size(&s, 1);
        assert_eq!(one, 4 * ARM_FANOUT + 4 + 2);
        assert_eq!(pool_size(&s, 16), one);
        let mut wide = settings();
        wide.domain_concurrency = 3;
        assert_eq!(pool_size(&wide, 16), 4 * 3 * ARM_FANOUT + 4 + 2);
        // A database of two domains cannot use more than two at once.
        assert_eq!(pool_size(&wide, 2), 4 * 2 * ARM_FANOUT + 4 + 2);
    }

    #[test]
    fn db_pool_size_overrides_the_sizing() {
        let mut s = settings();
        s.db_pool_size = 7;
        assert_eq!(pool_size(&s, 1), 7);
        assert_eq!(pool_size(&s, 16), 7);
    }

    #[test]
    fn the_shipped_defaults_are_a_valid_configuration() {
        // ! If this ever fails, a default was changed to something the server
        // would refuse to start on \u2014 which no operator would ever see, because
        // they would have set the variable.
        assert!(settings().validate().is_ok());
    }

    #[test]
    fn a_baseline_weight_past_one_is_refused() {
        // ! It would take more than a domain's whole noise off: the smallest corpus,
        // whose baseline is lowest, would answer everything.
        let mut s = settings();
        s.domain_baseline_weight = 1.5;
        let e = s.validate().unwrap_err();
        assert!(e.to_string().contains("DOMAIN_BASELINE_WEIGHT"), "{e}");
        s.domain_baseline_weight = 1.0;
        s.looks.clusters = 1;
        s.selection.by_evidence = false;
        assert!(
            s.validate().is_err(),
            "a narrow look needs DOMAIN_RANK=evidence"
        );
        s.selection.by_evidence = true;
        s.looks.full = s.selection.max - 1;
        assert!(
            s.validate().is_err(),
            "fewer read in full than are searched"
        );
        s.looks.full = 6;
        assert!(s.validate().is_ok());
    }

    #[test]
    fn a_named_article_cap_of_zero_is_refused() {
        let mut s = settings();
        s.pipeline.named_article_cap = 0;
        let e = s.validate().unwrap_err();
        assert!(e.to_string().contains("NAMED_ARTICLE_CAP"), "{e}");
    }

    #[test]
    fn a_named_bonus_past_one_is_refused() {
        let mut s = settings();
        s.domain_named_bonus = 1.5;
        let e = s.validate().unwrap_err();
        assert!(e.to_string().contains("DOMAIN_NAMED_BONUS"), "{e}");
        s.domain_named_bonus = 0.05;
        assert!(s.validate().is_ok());
    }

    #[test]
    fn a_ceiling_of_zero_is_refused_rather_than_served() {
        // ! It parses. A semaphore of 0 admits nobody, so the server would
        // start, report healthy, and refuse every request forever.
        let mut s = settings();
        s.max_concurrency = 0;
        let e = s.validate().unwrap_err();
        assert!(e.to_string().contains("MAX_CONCURRENCY"), "{e}");
        let mut s = settings();
        s.read_concurrency = 0;
        let e = s.validate().unwrap_err();
        assert!(e.to_string().contains("READ_CONCURRENCY"), "{e}");
    }

    #[test]
    fn a_read_does_not_wait_behind_searches_and_an_unknown_call_does() {
        let call = |name: &str| json!({ "name": name, "arguments": {} });
        for name in [
            "read_chunk",
            "get_provenance",
            "list_domains",
            "list_algorithms",
        ] {
            assert!(!searches(&call(name)), "{name}");
        }
        for name in ["search_knowledge", "explain_routing", "drop_tables"] {
            assert!(searches(&call(name)), "{name}");
        }
        assert!(searches(&json!({})), "a call without a name");
    }

    #[test]
    fn a_pool_smaller_than_the_answer_is_refused() {
        // ! It parses, and it would serve: the engine would return
        // CANDIDATE_POOL results while TOP_K said 10, and report nothing
        // unusual about the short reply.
        let mut s = settings();
        s.pipeline.top_k = 10;
        s.pipeline.candidate_pool = 5;
        let e = s.validate().unwrap_err();
        assert!(e.to_string().contains("CANDIDATE_POOL"), "{e}");
    }

    #[test]
    fn a_pool_equal_to_the_answer_is_allowed() {
        // Degenerate but coherent: no room for scoring to promote anything,
        // which is a choice an operator may make.
        let mut s = settings();
        s.pipeline.top_k = 10;
        s.pipeline.candidate_pool = 10;
        assert!(s.validate().is_ok());
    }

    #[test]
    fn the_default_pool_leaves_room_to_reorder() {
        // ! The point of the pool. If these were equal by default, factor
        // scoring could only ever re-rank the results that already won.
        let d = Config::default();
        assert!(
            d.candidate_pool > d.top_k,
            "pool {} must exceed top_k {}",
            d.candidate_pool,
            d.top_k
        );
    }

    #[test]
    fn probing_zero_clusters_is_refused() {
        let mut s = settings();
        s.pipeline.clusters_probed = 0;
        assert!(s.validate().is_err());
    }

    #[test]
    fn a_batch_of_zero_clusters_is_refused() {
        // ! `chunks(0)` panics, and guarding it with `.max(1)` in the hot loop
        // would silently serve a configuration the operator did not ask for.
        // Refusing at startup is the only honest reading of `CLUSTER_BATCH=0`.
        let mut s = settings();
        s.pipeline.cluster_batch = 0;
        assert!(s.validate().is_err());
    }

    #[test]
    fn the_default_batch_is_the_sequential_scan() {
        // ! Not a memory floor — engine RSS is flat across this knob. The
        // default is 1 because every published latency number was taken at it,
        // so a different default would silently invalidate the docs.
        assert_eq!(Config::default().cluster_batch, 1);
    }

    #[test]
    fn a_batch_wider_than_the_probe_is_harmless() {
        // ! `chunks` yields a short final window rather than padding, so a batch
        // larger than `clusters_probed` degenerates to one query over every
        // probed cluster — the fast end of the trade, not a misconfiguration.
        let mut s = settings();
        s.pipeline.cluster_batch = 64;
        assert!(s.validate().is_ok());
    }

    #[test]
    fn an_rrf_k_that_cannot_fuse_is_refused() {
        // ! 0 divides by zero at rank 1; a negative k inverts the arms' order.
        for k in [0.0, -1.0, f32::NAN] {
            let mut s = settings();
            s.pipeline.rrf_k = k;
            let e = s.validate().unwrap_err();
            assert!(e.to_string().contains("RRF_K"), "{e}");
        }
    }

    #[test]
    fn a_region_weight_that_cannot_fuse_is_refused() {
        for w in [-0.5, f32::NAN, f32::INFINITY] {
            let mut s = settings();
            s.pipeline.region_weight = w;
            let e = s.validate().unwrap_err();
            assert!(e.to_string().contains("REGION_WEIGHT"), "{e}");
        }
        let mut s = settings();
        s.pipeline.region_weight = 0.0;
        assert!(s.validate().is_ok());
    }

    #[test]
    fn rewordings_are_a_list_of_strings_or_absent() {
        assert!(parse_rewordings(&json!({"query": "q"})).unwrap().is_empty());
        assert!(
            parse_rewordings(&json!({"query": "q", "rewordings": null}))
                .unwrap()
                .is_empty()
        );
        assert_eq!(
            parse_rewordings(&json!({"rewordings": ["a", "b"]})).unwrap(),
            ["a", "b"]
        );
        assert!(parse_rewordings(&json!({"rewordings": "a"})).is_err());
        assert!(parse_rewordings(&json!({"rewordings": ["a", 1]})).is_err());
        // Not an option: the options parser never sees it, so it is not "unknown".
        assert!(parse_options(&json!({"query": "q", "rewordings": ["a"]})).is_ok());
    }

    #[test]
    fn later_rounds_need_the_dense_tail_and_a_scan() {
        let mut s = settings();
        s.pipeline.rounds = 2;
        let e = s.validate().unwrap_err();
        assert!(e.to_string().contains("ROUNDS"), "{e}");
        s.pipeline.dense_tail_from = 10;
        assert!(s.validate().is_ok());
        s.pipeline.round_scan = 0;
        let e = s.validate().unwrap_err();
        assert!(e.to_string().contains("ROUND_SCAN"), "{e}");
        let mut s = settings();
        s.pipeline.rounds = 0;
        assert!(s.validate().unwrap_err().to_string().contains("ROUNDS"));
    }

    #[test]
    fn weights_that_sum_to_nothing_are_refused() {
        // ! Every arm at zero fuses nothing and returns nothing, which is
        // indistinguishable from a corpus that simply has no match.
        let mut s = settings();
        s.pipeline.dense_weight = 0.0;
        s.pipeline.sparse_weight = 0.0;
        s.pipeline.text_weight = 0.0;
        let e = s.validate().unwrap_err();
        assert!(e.to_string().contains("WEIGHT"), "{e}");
    }

    #[test]
    fn a_rewording_weight_must_be_positive() {
        for bad in [0.0, -1.0, f32::NAN] {
            let mut s = settings();
            s.pipeline.rewording_weight = bad;
            let e = s.validate().unwrap_err();
            assert!(e.to_string().contains("REWORDING_WEIGHT"), "{e}");
        }
    }

    #[test]
    fn one_live_arm_is_enough() {
        // dense currently carries 0.0 weight and the server is expected to run.
        let mut s = settings();
        s.pipeline.dense_weight = 0.0;
        s.pipeline.text_weight = 0.0;
        assert!(s.validate().is_ok());
    }

    #[test]
    fn a_transport_it_cannot_serve_is_a_parse_failure() {
        assert_eq!("stdio".parse::<Transport>(), Ok(Transport::Stdio));
        assert_eq!("http".parse::<Transport>(), Ok(Transport::Http));
        assert!("grpc".parse::<Transport>().is_err());
        // ! Not case-folded. Accepting "HTTP" here would mean the documented
        // spelling and the accepted spellings drift apart over time.
        assert!("HTTP".parse::<Transport>().is_err());
    }

    #[test]
    fn a_missing_variable_names_itself_and_where_to_look() {
        let e = ConfigError::Missing("DATABASE_URL").to_string();
        assert!(e.contains("DATABASE_URL"), "{e}");
        assert!(e.contains(".env.example"), "{e}");
    }

    #[test]
    fn an_unparseable_value_is_quoted_back_at_the_operator() {
        // ! The bad value is echoed. "not a valid positive integer" without it
        // sends someone reading their own deployment manifest line by line.
        let e = ConfigError::Invalid {
            key: "MAX_CONCURRENCY",
            value: "four".into(),
            kind: "positive integer",
        }
        .to_string();
        assert!(e.contains("MAX_CONCURRENCY"), "{e}");
        assert!(e.contains("four"), "{e}");
    }

    fn ms(n: u64) -> std::time::Duration {
        std::time::Duration::from_millis(n)
    }

    #[tokio::test]
    async fn a_free_slot_is_granted_immediately() {
        let p = Arc::new(Semaphore::new(2));
        let a = admit_within(&p, Some(ms(50))).await;
        assert!(a.is_some(), "a server below its ceiling must serve");
        assert_eq!(p.available_permits(), 1);
    }

    #[tokio::test]
    async fn the_ceiling_is_a_ceiling() {
        let p = Arc::new(Semaphore::new(2));
        let _a = admit_within(&p, Some(ms(50))).await.expect("first");
        let _b = admit_within(&p, Some(ms(50))).await.expect("second");

        // ! This is the OOM guarantee (`CLAUDE.md` §5.4). Peak RAM is fixed
        // costs plus concurrency times the per-request ceiling; if a third
        // request could slip through, the second term is unbounded and so is
        // the total.
        assert!(
            admit_within(&p, Some(ms(50))).await.is_none(),
            "a third request must be refused, ✗ queued"
        );
    }

    #[tokio::test]
    async fn a_permit_returns_when_its_request_finishes() {
        let p = Arc::new(Semaphore::new(1));
        {
            let _held = admit_within(&p, Some(ms(50))).await.expect("first");
            assert!(admit_within(&p, Some(ms(20))).await.is_none());
        }
        assert!(
            admit_within(&p, Some(ms(50))).await.is_some(),
            "capacity must come back, or the server refuses forever after one burst"
        );
    }

    #[tokio::test]
    async fn waiting_is_bounded_by_the_wait_ceiling() {
        let p = Arc::new(Semaphore::new(1));
        let _held = admit_within(&p, Some(ms(50))).await.expect("first");

        // ! A bounded QUEUE alone still lets a caller block indefinitely behind
        // a full one. Invariant 6 needs the bound on time as well as on depth.
        let t0 = std::time::Instant::now();
        assert!(admit_within(&p, Some(ms(120))).await.is_none());
        let waited = t0.elapsed();
        assert!(waited >= ms(120), "returned too early: {waited:?}");
        assert!(waited < ms(2000), "did not honour the ceiling: {waited:?}");
    }

    #[test]
    fn a_refusal_says_it_is_retryable() {
        let v = protocol::busy(Some(&json!(7)), Some(ms(1500)));
        assert_eq!(v["error"]["code"], BUSY_CODE);
        assert_eq!(v["id"], 7, "a refusal must answer the id it refused");
        // ! The client has to be able to tell "never attempted" from "failed
        // halfway". Only the first is safe to retry.
        assert_eq!(v["error"]["data"]["retry"], true);
        assert!(
            v["error"]["message"].as_str().unwrap().contains("1500ms"),
            "say how long it waited, so an operator can tune the ceiling"
        );
    }
}
