//! ROUTE → SEARCH → FUSE · composing store, engine and embed into one answer.
//!
//! ! No LLM anywhere on this path (`CLAUDE.md` §7.1). The only outbound model
//! call is an *embedding* call. What comes back is evidence — snippets,
//! addresses, citations — and the calling agent writes the prose.

use std::sync::Arc;

use contract::{
    Citation, ComponentScores, Confidence, ExactMatch, Locator, SearchResponse, SearchResult,
    Source, SummaryPayload, citation_block,
};
use embed::EmbeddingProvider;
use engine::{
    Arm, Centroid, DEFAULT_K, Trust, reciprocal_rank_fusion, routing::cosine, select_clusters,
    trust_from,
};
use store::{CorpusMeta, SearchOps, sparse_literal};

use crate::bm25::QueryVectorizer;
use crate::identifier;

/// ! Refused, ✗ served without it: with `CITATIONS_FILE` set, a lookup against a function
/// the database does not have fails every query that names an article (`CLAUDE.md` §7.12).
async fn guard_article_key(ops: &SearchOps, cfg: &Config) -> Result<(), StartupError> {
    if cfg.article_forms.is_some() && !ops.has_article_key().await? {
        return Err(StartupError::CorpusVocabulary {
            why: "CITATIONS_FILE is set but this database has no public.vera_article_key: \
                  apply migrations/0008_article_key.sql to the schema"
                .to_owned(),
        });
    }
    Ok(())
}

/// `CITED_CHUNKS`, or 0 where the lookup cannot run.
///
/// ! Off, ✗ refused: an optional index (`migrations/0009_citation_index.sql`), and without it
/// the lookup would read the whole table for every question holding a number.
async fn citation_limit(ops: &SearchOps, cfg: &Config) -> Result<usize, StartupError> {
    if cfg.cited_chunks == 0 || ops.has_citation_index().await? {
        return Ok(cfg.cited_chunks);
    }
    eprintln!("[vera] word-for-word citations \u{b7} off, no chunks_citation_idx");
    Ok(0)
}

/// How `exact_matches.matched_on` begins for a provision the query cites word for word
/// (`Pipeline::cited`): `domains::merge` puts those first whatever corpus they come from.
pub(crate) const CITED: &str = "citation ";

/// Tunables. ! Config, ✗ constants (`CLAUDE.md` §7.12) — bigger hardware and
/// bigger corpora move these without touching code.
#[derive(Debug, Clone)]
pub struct Config {
    pub clusters_probed: usize,
    /// Parents searched first when the database carries a parent level (two-level
    /// routing, `docs/operations/SCALING.md` §2). `0` routes over every leaf even when it does.
    pub parents_probed: usize,
    /// Two levels only from this many leaf clusters. Below it every leaf is held and
    /// scanned: one level loses no routing recall, and its memory is small (846 leaves
    /// are ~3 MB, while two levels probing 8 of 29 parents cost 2.6 points of routing
    /// recall on the 1.7M corpus, `SCALING.md` §2).
    pub two_level_from: usize,
    /// Chunks a named reference contributes, ranked first (`exact_arm`). The named
    /// article's chunks, or the named regulation's best matches to the query.
    pub named_chunks: usize,
    /// How this domain's questions name an article (`CITATIONS_FILE`, `articles.rs`);
    /// `None`: only the Indonesian citations `identifier.rs` reads are looked up.
    pub article_forms: Option<Arc<crate::articles::ArticleForms>>,
    /// `NAMED_ARTICLE_CAP`: at most this many chunks carrying a named designation are
    /// scored on their title (`SearchOps::named_articles`).
    pub named_article_cap: i64,
    /// `NAMED_ARTICLE_POOL`: the best-titled of them ranked by meaning.
    pub named_article_pool: i64,
    /// `NAMED_ARTICLE_CHUNKS`: how many of those are put first. ! Fewer than
    /// `named_chunks`: several laws carry one title score, and each chunk put first
    /// pushes the rest down (2 vs 5, simulated: Recall@25 +7 vs +6 of 1,429, Norway's
    /// loss gone).
    pub named_article_chunks: usize,
    /// Chunks a citation written word for word as the corpus stores it may return, every
    /// part of a long provision among them (`CITED_CHUNKS`). `0` turns the lookup off.
    pub cited_chunks: usize,
    /// `GATE_SHORTLIST`: a gate reads the full vectors of this many chunks a cluster, the nearest
    /// by one bit a dimension (`migrations/0012_chunk_bits.sql`), ✗ of every chunk in them.
    /// `0`, or a corpus without `chunk_bits`: all of them.
    pub gate_shortlist: usize,
    /// `DENSE_SHORTLIST`: the same for the dense arm of a domain that is searched, which wants
    /// its best `per_arm_k` and so a longer shortlist than a gate. `0`: every full vector.
    pub dense_shortlist: usize,
    /// How many probed clusters go into one statement.
    ///
    /// ! A **latency** dial, ✗ a memory one. Measured engine peak RSS is flat
    /// across 1/2/5 (14/12/14 MB) because the store returns ranked ids, never
    /// vectors; `5` is worth −182 ms p50 and `2` is worth nothing.
    /// `ARCHITECTURE.md` §4 records what this was previously claimed to do and
    /// why the measurement refuted it. `1` is the default because every
    /// published number was taken at it.
    pub cluster_batch: usize,
    pub per_cluster_k: i64,
    pub per_arm_k: i64,
    pub top_k: usize,
    /// How many fused candidates carry through to scoring.
    ///
    /// ! Metadata is fetched for this many, ✗ for `top_k`. Ranking on
    /// anything beyond text similarity needs the candidate's `regulation_type`,
    /// `year`, `chapter` and `article`, and a candidate whose metadata was
    /// never loaded cannot be reordered — so cutting to `top_k` before the
    /// fetch would mean factors could only ever re-rank the results that
    /// already won (`docs/design/SCORING.md` §8).
    ///
    /// Bounds the fetch too: the fused union is at most `3 × per_arm_k`, and
    /// this caps it independently of that.
    pub candidate_pool: usize,
    pub snippet_chars: usize,
    pub dense_weight: f32,
    pub sparse_weight: f32,
    pub text_weight: f32,
    /// The `k` of reciprocal rank fusion: `weight / (k + rank)`.
    ///
    /// ! A property of the corpus, like the arm weights. A large `k` flattens the
    /// arms' ranks (rank 1 and rank 10 differ by 13% at 60) and leaves the ordering
    /// to the metadata prior; a small one lets each arm's own top ranks decide. On
    /// the regulation corpus `k` 2 and 60 rank within a point of each other through
    /// the engine, so 60 stands (`ROADMAP.md`).
    pub rrf_k: f32,
    /// Fusion weight of the region arm: BM25 within the region the question names
    /// (`region.rs`, migration 0007). `0.0` turns it off.
    ///
    /// ! Runs only when the question names a region the corpus holds and the database
    /// can filter on it; every other question is served exactly as without it.
    pub region_weight: f32,
    /// Corpus IDF below which a query term is withheld from the `text` arm.
    ///
    /// ! `0.0` (off) by default, so every published number stays reproducible. At
    /// 5.0M rows `2.0` took that arm from 6.2 s to 1.4 s with the hit rate
    /// unchanged on the 44 labelled queries (`docs/operations/HARDWARE.md` §4); it applies
    /// to the `text` arm ONLY -- `pg_search`'s cost does not depend on the terms.
    pub text_min_idf: f32,
    /// Minimum cosine for the startup canary round-trip.
    ///
    /// Vectors are stored as `halfvec`, so an exact round-trip through the
    /// same model lands around 0.999 rather than 1.0 — the gap is fp16
    /// rounding, not drift. A genuinely different model scores far below this,
    /// so the threshold separates "same space" from "different space" with
    /// room to spare.
    pub canary_min_cosine: f32,
    /// Below this nearest-centroid similarity, results carry a weak-match hint.
    ///
    /// ! A warning, ✗ the invariant-13 gate. It does not suppress results,
    /// because the measurement behind it does not separate cleanly enough to
    /// justify returning nothing — see `domain_confidence` in `assemble`.
    pub domain_floor: f32,
    /// How near the nearest chunk must lie for the gate to serve a query whose centroid does not
    /// reach `domain_floor`; `None`, the centroid alone decides.
    ///
    /// ! For a corpus of a few hundred chunks in one cluster: its centroid is the average of
    /// everything it holds and lies near no question. A question on the poll tax lay 0.377 from
    /// the US Constitution's and 0.621 from the amendment that answers it (`EVAL.md` §3,
    /// 2026-12-26). In a big corpus the nearest chunk separates worse than the centroid.
    pub chunk_floor: Option<f32>,
    /// Minimum IDF-mass of the query that the retrieved evidence must account
    /// for. The lexical half of the domain gate.
    pub domain_lexical_floor: f32,
    /// How many sparse hits the lexical evidence is pooled over.
    pub gate_sample: usize,
    /// Jurisdictions this corpus does not cover, as the corpus declares them
    /// (`corpus_meta.gate.foreign`), lowercased. A query naming one is refused unless
    /// the retrieved text names it too (`ROADMAP.md` Stage 1). Beside them, the names no
    /// served domain covers (`JURISDICTIONS_FILE`, `FAILURE_MODES.md` §4).
    pub gate_foreign: Vec<String>,
    /// The names of every jurisdiction the engine serves, lowercased (`DOMAINS_FILE`). A
    /// query naming one is not refused for naming a foreign one too: a comparison of the
    /// United Kingdom and Australia is half answerable, and half is the caller's to judge.
    pub gate_served: Vec<String>,
    /// This corpus's texts name other countries as a matter of course, so a text that names the
    /// foreign jurisdiction a query asks about does not answer for it. ! HMRC's treaty pages
    /// name every country with a tax treaty, and "how is inheritance taxed in South Korea" was
    /// answered from them (2026-12-26).
    pub names_countries: bool,
    /// The country this corpus's law is, as the domain registry declares it (`DOMAINS_FILE`
    /// `country`): stamped on every result as `source.jurisdiction`. `None`: unstated.
    pub country: Option<String>,
    /// How many top-ranked candidates sibling expansion walks from.
    ///
    /// ! Seeds, ✗ the whole pool. Expanding 60 candidates at up to 1,313
    /// chunks each is a different query; expanding the few that ranked is the
    /// bet that the right clause sits beside a chunk that already ranked.
    pub expand_seeds: usize,
    /// Sibling rows read per seed, before admission.
    pub expand_per_seed: i64,
    /// Articles of its own law listed beside each result (`refers_to`). `0` is off.
    pub refers_to_max: i64,
    /// Passages that refer to the one `read_chunk` opens, listed beside it
    /// (`referred_to_by`). `0` is off.
    pub referred_by_max: usize,
    /// Below this rank, the ranking is ordered by dense distance to the question. `0`
    /// is off: the order every number before 2026-11-19 was measured with.
    ///
    /// ! The ranking above it keeps its regulations slot by slot. The rules that hold
    /// inside one regulation run again afterwards, so a kept slot can take a better chunk
    /// of the same regulation, which moves Recall@5 by a case or two either way. Through
    /// the engine: `ROADMAP.md`.
    pub dense_tail_from: usize,
    /// Search rounds per question. `1` is the single search every number was measured
    /// with; each further round searches inside the next `round_documents`
    /// regulations of the current ranking, with the SAME query vector (no second
    /// embedding), and stops early when a round adds nothing.
    ///
    /// ! Needs `dense_tail_from`: a round's chunks are placed by dense distance, and
    /// with the tail in the engine's order there is nowhere principled to put them.
    /// ! Simulated over 6 rounds (`dev_tools/eval/studies/loop_sim.py`): only the second pays.
    pub rounds: usize,
    /// Regulations one later round searches inside.
    pub round_documents: usize,
    /// Chunks a later round keeps per regulation, operative text only.
    pub round_per_document: usize,
    /// Rows per regulation, per signal, a later round ranks before fusing.
    pub round_scan: i64,
    /// Rewordings of one question the caller may send (`search_reworded`); more are
    /// ignored and reported. `0` turns the feature off. Each costs one more embedding
    /// and one more search.
    pub max_rewordings: usize,
    /// A rewording's vote in the fusion against the question's own, which is 1. Below 1
    /// the person's words decide the top and the rewordings fill in behind them.
    pub rewording_weight: f32,
    /// A result several wordings found keeps its best dense cosine over them, ✗ the first
    /// wording's (`REWORDING_COSINE=best`): what `domains::merge` compares corpora by.
    pub rewording_best_cosine: bool,
    /// Relative influence of each metadata factor (`docs/design/SCORING.md` §2).
    ///
    /// ! `Weights::OFF` is exactly the identity on the fused order, so this
    /// layer can be disabled in production without a rebuild.
    pub factor_weights: engine::Weights,
    /// What the corpus's own labels mean · the tables `authority`,
    /// `structural` and the term splitter read (`engine::Vocabulary`).
    ///
    /// ! Data, ✗ constants. Vera is not a legal engine; Indonesian regulation
    /// is the corpus it was first built for, and these tables belong beside the
    /// corpus for the same reason the model width does (invariant 2).
    pub vocabulary: engine::Vocabulary,
    /// Every algorithm a caller may name (`contract::algorithms`).
    ///
    /// ! Held here rather than looked up per request. It is validated once, at
    /// startup, like every other limit (invariant 12) — an algorithm whose
    /// prior out-spans the pool must kill the process, ✗ fail the one request
    /// that happens to name it.
    pub algorithms: contract::Registry,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            clusters_probed: 5,
            parents_probed: 8,
            two_level_from: 8192,
            named_chunks: 5,
            article_forms: None,
            named_article_cap: 20_000,
            named_article_pool: 30,
            named_article_chunks: 2,
            cited_chunks: 10,
            gate_shortlist: 0,
            dense_shortlist: 0,
            cluster_batch: 1,
            per_cluster_k: 20,
            per_arm_k: 20,
            top_k: 10,
            candidate_pool: 60,
            snippet_chars: 280,
            // ! Measured, ✗ chosen — and re-measured after every re-chunk,
            // because these are properties of the CORPUS, not of the engine.
            //
            // Through the real server on spike-02, 44 retrievable cases:
            //
            //   dense=0 sparse=1 text=0    38.6% Recall@5   MRR 0.344
            //   dense=0 sparse=1 text=1    50.0%            MRR 0.360
            //   dense=1 sparse=1 text=1    50.0%            MRR 0.360
            //
            // ! The previous values (text 0.0) were fitted on spike-01, where
            // the text arm scored 0.0% because the corpus was unchunked and a
            // whole 32,000-character article was one tsvector. Chunking took
            // that arm to 40.9% on its own — the best of the three — and the
            // weights were never refitted, so the engine shipped at 38.6%
            // while the eval reported 50.0%. Stale weights are silent: every
            // arm still runs, the results still look reasonable.
            //
            // Recall@5 is flat for any text weight in 0.3..=1.0, and MRR wanders
            // 0.360..=0.383 with no trend, so that spread is noise on n=44.
            // Equal weight is the RRF paper's default and claims no precision
            // the measurement cannot support.
            //
            // dense stays 0.0: it adds nothing at any weight (row 3 above).
            dense_weight: 0.0,
            sparse_weight: 1.0,
            text_weight: 0.0,
            rrf_k: DEFAULT_K,
            // ! Fitted on train, scored once on the holdout (`ROADMAP.md`):
            // 0 / 0.5 / 1 / 2 / 3 / 4 / 6 gave train Recall@5 61.0 / 61.7 / 63.8 /
            // 65.8 / 65.6 / 65.1 / 64.0%; holdout 54.2 -> 57.7% at 2.
            region_weight: 2.0,
            text_min_idf: 0.0,
            canary_min_cosine: 0.98,
            // ! Measured on the 50-case set in dev_tools/eval/, not chosen. With
            // identifier queries exempt (invariant 4), this pair rejects 6 of
            // 6 out-of-domain queries and 0 of 39 real ones:
            //
            //   lexical   in-domain min 0.469 · worst junk caught 0.333
            //   centroid  in-domain min 0.570 · worst junk caught 0.437
            //
            // Both halves are load bearing. Centroid similarity alone cannot
            // reject "cara memperbaiki keran air yang bocor di dapur" (0.717,
            // above the in-domain mean) because it tracks language, not
            // subject. Lexical evidence alone cannot reject "what is the
            // capital of France" (0.789), because English function words do
            // occur in this corpus. Each covers the other's blind spot.
            domain_floor: 0.52,
            chunk_floor: None,
            domain_lexical_floor: 0.0,
            gate_sample: 5,
            gate_foreign: Vec::new(),
            gate_served: Vec::new(),
            names_countries: false,
            country: None,
            // ! p50 is 22 chunks per regulation and p95 is 210, so 5 seeds x 40
            // is the common case whole and the tail bounded. Measured cost of
            // the widest possible walk — siblings of 10 seeds drawn from the 10
            // largest regulations — is 11,750 rows in 24 ms (`SCORING.md` §7).
            expand_seeds: 5,
            expand_per_seed: 40,
            // ! A chunk names about three of its law's articles (`references_sim.py`, 1,553
            // from 455 results): five keeps the common case whole, at a few ids per result.
            refers_to_max: 5,
            // ! Of 279 provisions the human set is labelled with, half are referred to by three
            // or fewer and nine in ten by twelve or fewer (2026-12-24, `HUMAN.md` §12).
            referred_by_max: 12,
            dense_tail_from: 0,
            rounds: 1,
            // ! Chosen on train in `rounds_sim.py` (3 of 3/5/8, 2 of 2/3/5), holdout read
            // once: Recall@25 82.1 -> 86.3%.
            round_documents: 3,
            round_per_document: 2,
            round_scan: 30,
            max_rewordings: 3,
            // The equal weights every number before 2026-12-23 was measured with.
            rewording_weight: 1.0,
            rewording_best_cosine: true,
            // Fitted, ✗ chosen: dev_tools/eval/studies/fit_factors.py, +7.5 points
            // leave-one-out over the text arm.
            factor_weights: engine::Weights::FITTED,
            // ! Derived from `factor_weights` immediately above, ✗ a second
            // copy of the fitted numbers. Two literals that must agree are two
            // literals that will eventually disagree.
            vocabulary: engine::Vocabulary::id_regulation(),
            algorithms: contract::Registry::builtin(weights_to_contract(&engine::Weights::FITTED)),
        }
    }
}

/// What the arms return, in fusion order: dense, sparse, text, region.
type Arms = (
    Vec<store::Scored>,
    Vec<store::Scored>,
    Vec<store::Scored>,
    Vec<store::Scored>,
);

/// Everything the query path needs, assembled once at startup.
pub struct Pipeline {
    ops: SearchOps,
    provider: Arc<dyn EmbeddingProvider>,
    vectorizer: QueryVectorizer,
    /// Held hot: every leaf centroid (one level), or only the parents (two levels).
    centroids: Vec<Centroid>,
    /// Whether `centroids` are parents, and leaves are ranked in Postgres.
    two_level: bool,
    /// Leaf clusters in the database, whichever level is held.
    leaves: usize,
    /// The regions a question may name · empty when the corpus cannot be searched by one.
    regions: crate::region::Regions,
    meta: CorpusMeta,
    cfg: Config,
}

/// `corpus_meta.gate` as Ravel writes it (`Ravel/src/db/calibrate.py`). Only the fields
/// the engine acts on are read; the rest (AUC, what was refused) is for a reader.
#[derive(Debug, serde::Deserialize)]
struct Gate {
    centroid_floor: f32,
    lexical_floor: f32,
    clusters: usize,
    in_domain: usize,
    out_of_domain: usize,
    /// Jurisdictions the corpus does not cover ("malaysia", "gdpr"). Optional: a gate
    /// calibrated before Stage 1 has none, and then this rule is off.
    #[serde(default)]
    foreign: Vec<String>,
}

impl Gate {
    fn parse(raw: &str) -> Result<Self, String> {
        let g: Self = serde_json::from_str(raw).map_err(|e| e.to_string())?;
        if !(-1.0..=1.0).contains(&g.centroid_floor) || !(0.0..=1.0).contains(&g.lexical_floor) {
            return Err(format!(
                "floors out of range: centroid {}, lexical {}",
                g.centroid_floor, g.lexical_floor
            ));
        }
        Ok(g)
    }
}

/// Use the corpus's own gate floors when it declares them.
///
/// ! The CORPUS's when declared, the same rule as the scoring vocabulary: a floor in a
/// vector space belongs to that space and to the clusters it was measured on (`ravel db
/// calibrate`). One fitted on another corpus sat below the median OFF-topic question of
/// this one (`EVAL.md` §3). A calibration made against a different cluster count is
/// stale and is not used; startup says so rather than serving a floor nobody measured
/// on these clusters.
fn apply_corpus_gate(
    cfg: &mut Config,
    declared: Option<&str>,
    clusters: usize,
) -> Result<(), StartupError> {
    let parsed = declared.map(Gate::parse);
    // ! The jurisdiction list is a fact about the corpus, ✗ a floor measured on its
    // clusters, so a stale calibration still supplies it.
    // ! Added to, ✗ replacing, the names no served domain covers (`JURISDICTIONS_FILE`).
    if let Some(Ok(g)) = &parsed {
        for f in g.foreign.iter().map(|f| f.to_lowercase()) {
            if !cfg.gate_foreign.contains(&f) {
                cfg.gate_foreign.push(f);
            }
        }
    }
    let source = match parsed {
        Some(Ok(g)) if g.clusters == clusters => {
            cfg.domain_floor = g.centroid_floor;
            cfg.domain_lexical_floor = g.lexical_floor;
            format!(
                "corpus_meta (calibrated on {} + {} questions)",
                g.in_domain, g.out_of_domain
            )
        }
        Some(Ok(g)) => format!(
            "configuration · corpus_meta.gate is STALE: calibrated on {} clusters, {clusters} \
             loaded · re-run `ravel db calibrate`",
            g.clusters
        ),
        Some(Err(why)) => {
            return Err(StartupError::CorpusVocabulary {
                why: format!("corpus_meta.gate: {why}"),
            });
        }
        None => "configuration".to_owned(),
    };
    eprintln!(
        "[vera] domain gate · {source} · centroid ≥ {:.2}, lexical ≥ {:.2}, {} foreign jurisdictions",
        cfg.domain_floor,
        cfg.domain_lexical_floor,
        cfg.gate_foreign.len()
    );
    Ok(())
}

impl Config {
    /// Whether the vector half of the gate serves a query: its centroid reaches `domain_floor`,
    /// or its nearest chunk the corpus's `chunk_floor`.
    fn near(&self, centroid: f32, chunk: Option<f32>) -> bool {
        centroid >= self.domain_floor
            || matches!((self.chunk_floor, chunk), (Some(floor), Some(at)) if at >= floor)
    }
}

/// The first foreign jurisdiction the query names that no retrieved body names.
///
/// ! The bodies are the check that keeps this from refusing real questions: the corpus
/// holds Indonesia's treaties, so "perjanjian ekstradisi Indonesia dengan Australia" names
/// Australia and so does the treaty text retrieved for it. A question about Malaysian
/// marriage law names Malaysia and retrieves Indonesian marriage law, which does not.
///
/// ! A query that also names a served jurisdiction (`served`) is not refused here: it is
/// at least half a question this engine answers.
///
/// ! Matched as `domains::names` matches: a Latin name is a whole word or phrase, any
/// other script a substring (`澳洲` inside `在澳洲租房子`, which has no word breaks).
fn foreign_unanswered(
    query: &str,
    bodies: &[String],
    foreign: &[String],
    served: &[String],
) -> Option<String> {
    if foreign.is_empty() {
        return None;
    }
    let q = query.to_lowercase();
    if served.iter().any(|n| crate::domains::names(&q, n)) {
        return None;
    }
    let named: Vec<&String> = foreign
        .iter()
        .filter(|f| crate::domains::names(&q, f))
        .collect();
    if named.is_empty() {
        return None;
    }
    let text = bodies.join(" ").to_lowercase();
    named
        .into_iter()
        .find(|f| !crate::domains::names(&text, f))
        .cloned()
}

/// What the domain gate reads: the query, the sparse and dense arms' rows, the exact
/// matches, and the nearest centroid's similarity.
type GateEvidence<'a> = (
    &'a str,
    &'a [store::Scored],
    &'a [store::Scored],
    &'a [ExactMatch],
    f32,
);

/// The regions a question may name, when the region arm is weighted (migration 0007).
async fn load_regions(
    ops: &SearchOps,
    weight: f32,
) -> Result<crate::region::Regions, StartupError> {
    if weight <= 0.0 {
        return Ok(crate::region::Regions::default());
    }
    let regions = crate::region::Regions::new(ops.regions().await?);
    eprintln!(
        "[vera] region arm · {}",
        if regions.is_empty() {
            "off (no corpus_regions or no region field in chunks_bm25, migration 0007)"
        } else {
            "on"
        }
    );
    Ok(regions)
}

fn log_canary(chunk_id: &str, got: f32) {
    // stderr only · stdout is the MCP channel (invariant 10).
    eprintln!("[vera] canary ok · chunk {chunk_id} round-trip cosine {got:.5}");
}

/// The year an absolute-recency transform measures age against.
///
/// ! A constant, ✗ `SystemTime::now()`. `Transform::HalfLife` is the only factor
/// shape that can drift with the wall clock, and a scorer that returns different
/// numbers tomorrow for the same corpus makes every eval run unreproducible —
/// which is the property `EVAL.md` §3 spent the most effort recovering. Ravel
/// injects the same value for the factors it computes at ingest.
const CORPUS_NOW: i32 = 2026;

/// Enrichment keys a candidate row can supply · **empty**.
///
/// ! Empty is the honest value, ✗ a placeholder. Ravel computes enrichment at
/// ingest and no pipeline stage stores it, so `Facets::numbers` and
/// `Facets::strings` bind nothing. A composition weighting `number:<key>`
/// therefore refuses to start — which is the correct answer today and the line
/// that changes when the sidecar ships.
const ENRICHMENT_KEYS: &[&str] = &[];

/// Same-article rows read per explanation, before the operative ones are kept.
const EXPLAINED_FETCH: i64 = 8;
/// Operative chunks of an explained article placed above its explanation.
///
/// ! Two, as measured (`dev_tools/eval/studies/article_sim.py`): a long article is split, and its
/// first chunks carry the clause the explanation's "Ayat (1)" refers to.
const EXPLAINED_ARTICLE_CHUNKS: usize = 2;

/// Everything `assemble` needs to build the response.
///
/// A struct rather than eight positional arguments: at that width the compiler
/// stops catching a transposed pair, and two `usize` fields next to each other
/// is exactly the shape that silently swaps.
/// One candidate on its way to being ranked.
///
/// ! Exists because an expanded sibling has **no `Fused`** — no arm retrieved
/// it, so there is no rank to derive a score from. Pairing `(&Fused, &Row)`
/// made that unrepresentable, which is the right default and the wrong one
/// once expansion is admitted.
struct Candidate<'a> {
    /// ! `Cow`, ✗ a reference. A retrieved candidate borrows the row already
    /// fetched for the pool; an expanded one owns a row that was fetched
    /// afterwards and has nowhere older to live. Two vectors with two
    /// lifetimes is the same thing spelled worse.
    row: std::borrow::Cow<'a, store::ChunkRow>,
    /// The retrieval score the factor prior multiplies. For a retrieved
    /// candidate this is RRF's; for a sibling see `admit_siblings`.
    relevance: f32,
    /// `Some(seed id)` when this chunk was expanded rather than retrieved.
    expanded_from: Option<String>,
}

struct Assembly<'a> {
    query: &'a str,
    probed: usize,
    top_cluster: f32,
    results: Vec<SearchResult>,
    /// Candidates that survived scoring, before the cut to `top_k`.
    scored: usize,
    exact_matches: Vec<ExactMatch>,
    progress: Vec<String>,
    applied: contract::AppliedOptions,
}

/// Refuse to serve when any loaded algorithm weights a factor the live
/// vocabulary cannot evaluate.
///
/// ! Extracted from `Pipeline::new` because it grew past what one function
/// should hold, and because the check has to reason about BOTH scoring forms —
/// the five-term shorthand and an assembled composition. Guarding only the
/// shorthand is a green check for something that does not run.
fn guard_vocabulary(cfg: &Config, vocab_source: &'static str) -> Result<(), StartupError> {
    let mut unusable: Vec<String> = Vec::new();
    let mut blamed: Vec<&str> = Vec::new();
    for (name, algo) in &cfg.algorithms.algorithms {
        let missing: Vec<String> = algo.composition.as_ref().map_or_else(
            || {
                cfg.vocabulary
                    .missing_for(&weights_from_contract(&algo.factors))
                    .into_iter()
                    .map(str::to_owned)
                    .collect()
            },
            |entries| {
                composition_from_contract(algo.factors.relevance_floor, entries)
                    .missing_for(&cfg.vocabulary, ENRICHMENT_KEYS)
                    .into_iter()
                    .map(str::to_owned)
                    .collect()
            },
        );
        if !missing.is_empty() && !blamed.contains(&name.as_str()) {
            blamed.push(name);
        }
        for f in missing {
            if !unusable.contains(&f) {
                unusable.push(f);
            }
        }
    }
    if unusable.is_empty() {
        return Ok(());
    }
    // ! Names the ALGORITHMS as well as the factors. "authority is unusable"
    // sends an operator to the environment; "`balanced` weights authority"
    // sends them to the file that says so.
    Err(StartupError::FactorWithoutVocabulary {
        algorithms: blamed
            .iter()
            .map(|n| format!("`{n}`"))
            .collect::<Vec<_>>()
            .join(", "),
        factors: unusable
            .iter()
            .map(|f| format!("`{f}`"))
            .collect::<Vec<_>>()
            .join(", "),
        plural: if unusable.len() == 1 { "it" } else { "them" },
        from_where: vocab_source,
    })
}

/// A declared composition -> the engine's.
///
/// ! Two types again, for the third time and the same reason: `engine` carries
/// no serde and `contract` carries no logic. The mapping is dull on purpose —
/// everything that can be wrong about a composition was rejected at load
/// (`contract::algorithms::check_composition`), so this cannot fail.
fn composition_from_contract(floor: f32, entries: &[contract::FactorEntry]) -> engine::Composition {
    engine::Composition {
        relevance_floor: floor,
        factors: entries
            .iter()
            .map(|e| engine::FactorSpec {
                name: e.name.clone(),
                variable: variable_from(&e.variable),
                transform: transform_from(&e.transform),
                weight: e.weight,
            })
            .collect(),
    }
}

fn variable_from(v: &str) -> engine::Variable {
    let v = v.trim();
    if let Some(key) = v.strip_prefix("number:") {
        return engine::Variable::Number(key.to_owned());
    }
    if let Some(key) = v.strip_prefix("text:") {
        return engine::Variable::Text(key.to_owned());
    }
    match v {
        "article" => engine::Variable::Article,
        "chapter" => engine::Variable::Chapter,
        "about" => engine::Variable::About,
        "body" => engine::Variable::Body,
        "body_len" => engine::Variable::BodyLen,
        "year" => engine::Variable::Year,
        // ! `regulation_type` and anything else the loader already accepted.
        // A name that reaches here unknown was validated, so the fallback is
        // the commonest column rather than a panic on a checked invariant.
        _ => engine::Variable::RegulationType,
    }
}

fn transform_from(t: &contract::TransformSpec) -> engine::Transform {
    match *t {
        contract::TransformSpec::Authority => engine::Transform::Authority,
        contract::TransformSpec::Structural => engine::Transform::Structural,
        contract::TransformSpec::HalfLife { years } => engine::Transform::HalfLife { years },
        contract::TransformSpec::Range => engine::Transform::Range,
        contract::TransformSpec::Saturate { at } => engine::Transform::Saturate { at },
        contract::TransformSpec::MatchShare => engine::Transform::MatchShare,
        contract::TransformSpec::Present => engine::Transform::Present,
        contract::TransformSpec::AtLeast { min } => engine::Transform::AtLeast { min },
    }
}

/// `engine::Weights` -> the wire shape. Two types on purpose: `engine` holds
/// zero sibling dependencies, so it cannot name a `contract` type, and the wire
/// format is a compatibility surface that must be free to diverge from the
/// internal one.
fn weights_to_contract(w: &engine::Weights) -> contract::FactorWeights {
    contract::FactorWeights {
        relevance_floor: w.relevance_floor,
        authority: w.authority,
        structural: w.structural,
        temporal: w.temporal,
        completeness: w.completeness,
        topical: w.topical,
    }
}

/// The inverse. Caller-supplied weights arrive here.
fn weights_from_contract(w: &contract::FactorWeights) -> engine::Weights {
    engine::Weights {
        relevance_floor: w.relevance_floor,
        authority: w.authority,
        structural: w.structural,
        temporal: w.temporal,
        completeness: w.completeness,
        topical: w.topical,
    }
}

impl Pipeline {
    /// Wire the pipeline and verify the corpus agrees with the engine.
    ///
    /// # Errors
    /// A corpus whose declared vector space differs from the provider's.
    #[allow(clippy::too_many_lines)]
    pub async fn new(
        ops: SearchOps,
        provider: Arc<dyn EmbeddingProvider>,
        vectorizer: QueryVectorizer,
        model: &str,
        cfg: Config,
    ) -> Result<Self, StartupError> {
        let meta = ops.corpus_meta().await?;

        // ! The CORPUS decides, and the engine matches -- the same rule invariant 2
        // applies to the vector space, applied to the tables that rank. Ravel stamps
        // its profile's `scoring:` block into `corpus_meta.scoring_vocabulary`; when
        // it is there it wins outright, because a vocabulary that describes a
        // different corpus evaluates neutrally for every row and the operator's
        // weights then do nothing AT ALL, silently.
        //
        // `VOCABULARY_PATH` is consulted only when the corpus declares nothing --
        // for a corpus loaded before the column existed. A file that could override
        // a corpus's own declaration would reintroduce exactly the drift this
        // replaces; the two copies of the Indonesian ladder had already reached 27
        // entries in Ravel against 10 in the engine.
        let mut cfg = cfg;
        let mut vocab_source = if cfg.vocabulary.is_builtin() {
            "built-in id_regulation"
        } else {
            "VOCABULARY_PATH"
        };
        if let Some(declared) = meta.scoring_vocabulary.as_deref() {
            cfg.vocabulary = crate::vocabulary::CorpusVocabulary::load(declared)
                .map_err(|e| StartupError::CorpusVocabulary { why: e.to_string() })?;
            vocab_source = "corpus_meta (declared by the corpus)";
        }
        guard_article_key(&ops, &cfg).await?;
        cfg.cited_chunks = citation_limit(&ops, &cfg).await?;
        guard_vocabulary(&cfg, vocab_source)?;
        eprintln!(
            "[vera] scoring vocabulary \u{b7} {vocab_source} \u{b7} {} authority labels, \
             {} structural rules, {} stopwords",
            cfg.vocabulary.authority.len(),
            cfg.vocabulary.structural.len(),
            cfg.vocabulary.stopwords.len()
        );

        // ! Startup refuses rather than degrading. This is the check whose
        // absence let an unreproducible corpus serve confident nonsense.
        meta.ensure_compatible(model, usize::try_from(meta.dense_dim).unwrap_or(0))?;
        if meta.dense_model != model {
            return Err(store::StoreError::CorpusMismatch {
                corpus_model: meta.dense_model.clone(),
                corpus_dim: meta.dense_dim,
                engine_model: model.to_owned(),
                engine_dim: usize::try_from(meta.dense_dim).unwrap_or(0),
            }
            .into());
        }

        // ! The real canary. `ensure_compatible` above compares two strings;
        // this compares two vector spaces. Re-embed a chunk's own text through
        // the configured provider and check it lands where ingestion put it.
        // An endpoint quietly serving different weights under the same model
        // name gets caught here and nowhere else.
        //
        // ! A corpus that ships a reference (`corpus_canary`, written by
        // `dev_tools/deploy_bundle.py` from the bundle's `reference.txt` and
        // `reference.npy`) is checked against it, through the SAME path a real query
        // takes: the corpus's own query prefix, then the provider. A chunk body cannot
        // serve here for a corpus whose documents were embedded behind a header: the
        // body alone is a different text from the one that was embedded, so a correct
        // provider scores 0.84 against the stored vector and a wrong one 0.73. A bar
        // that cannot tell them apart is not a bar. A corpus with no reference keeps the
        // body check it always had.
        let (chunk_id, body, stored) = match ops.canary_reference().await? {
            Some((text, stored)) => {
                let probe = match meta.dense_instruction.as_deref() {
                    Some(prefix) => format!("{prefix}{text}"),
                    None => text,
                };
                ("bundle reference".to_owned(), probe, stored)
            }
            None => ops.canary_sample().await?,
        };
        match provider.embed_query(&body).await {
            Ok(fresh) => {
                let got = cosine(&fresh, &stored);
                if got < cfg.canary_min_cosine {
                    return Err(store::StoreError::CanaryFailed {
                        chunk_id,
                        got,
                        want: cfg.canary_min_cosine,
                    }
                    .into());
                }
                log_canary(&chunk_id, got);
            }
            Err(e) => {
                // Refuse rather than degrade: serving without having verified
                // the space is the failure mode invariant 2 exists to prevent.
                return Err(store::StoreError::Pool(format!(
                    "canary embed failed · cannot verify the vector space: {e}"
                ))
                .into());
            }
        }

        // ! Two levels when the database has them and the operator has not turned them
        // off: only the ~√k parents are held, so the resident set stops growing with the
        // corpus (184 MB of leaf centroids at 20.6M rows, `HARDWARE.md` §4).
        let leaf_count = ops.leaf_count().await?;
        let two_level =
            cfg.parents_probed > 0 && leaf_count >= cfg.two_level_from && ops.has_parents().await?;
        let held = if two_level {
            ops.parents().await?
        } else {
            ops.centroids().await?
        };
        let centroids: Vec<Centroid> = held
            .into_iter()
            .map(|(id, vector)| Centroid { id, vector })
            .collect();
        let leaves = if two_level {
            leaf_count
        } else {
            centroids.len()
        };
        if two_level {
            eprintln!(
                "[vera] routing · two levels · {} parents held, {leaves} leaves ranked in Postgres, {} parents probed",
                centroids.len(),
                cfg.parents_probed
            );
        }

        let mut cfg = cfg;
        apply_corpus_gate(&mut cfg, meta.gate.as_deref(), leaves)?;

        Ok(Self {
            regions: load_regions(&ops, cfg.region_weight).await?,
            ops,
            provider,
            vectorizer,
            centroids,
            two_level,
            leaves,
            meta,
            cfg,
        })
    }

    #[must_use]
    pub fn corpus(&self) -> &CorpusMeta {
        &self.meta
    }

    /// The country this corpus's law is (`Config::country`).
    #[must_use]
    pub fn country(&self) -> Option<&str> {
        self.cfg.country.as_deref()
    }

    #[must_use]
    pub fn cluster_count(&self) -> usize {
        self.leaves
    }

    /// The leaf clusters to scan, best first · one level or two.
    ///
    /// ! Two levels: the nearest `parents_probed` parents in memory, then the nearest
    /// `clusters_probed` leaves among their children, ranked by Postgres. A leaf under a
    /// parent that was not probed cannot be chosen: that is the recall this trades for
    /// an O(√k) resident set, measured in `docs/operations/SCALING.md` §2.
    async fn probe(&self, q: &[f32]) -> Result<Vec<(i32, f32)>, PipelineError> {
        if !self.two_level {
            return Ok(select_clusters(
                q,
                &self.centroids,
                self.cfg.clusters_probed,
            ));
        }
        let parents: Vec<i32> = select_clusters(q, &self.centroids, self.cfg.parents_probed)
            .into_iter()
            .map(|(id, _)| id)
            .collect();
        let k = i64::try_from(self.cfg.clusters_probed).unwrap_or(i64::MAX);
        Ok(self.ops.leaves_near(&parents, q, k).await?)
    }

    /// Embed a query the way the corpus was embedded.
    ///
    /// ! The instruction comes from `corpus_meta`, ✗ from a constant here.
    /// Qwen3-Embedding is instruction-aware, and an instruction applied to the
    /// query but not the documents (or the reverse) puts the two sides in
    /// different spaces — silently, since the vectors still normalize and the
    /// rankings still look plausible. Only the corpus knows which convention it
    /// was built under, so only the corpus gets to say.
    ///
    /// # Errors
    /// Whatever the provider returns.
    async fn embed_query(&self, query: &str) -> Result<Vec<f32>, PipelineError> {
        let v = match self.meta.dense_instruction.as_deref() {
            Some(prefix) => {
                self.provider
                    .embed_query(&format!("{prefix}{query}"))
                    .await?
            }
            None => self.provider.embed_query(query).await?,
        };
        Ok(v)
    }

    /// The provisions `query` cites word for word as this corpus writes them, which is how
    /// Vera itself prints them (`source.citation`), so how a follow-up asks for them back.
    ///
    /// # Errors
    /// Database failure.
    async fn cited(&self, query: &str) -> Result<Vec<store::ExactHit>, PipelineError> {
        let Some(forms) = &self.cfg.article_forms else {
            return Ok(Vec::new());
        };
        if self.cfg.cited_chunks == 0 {
            return Ok(Vec::new());
        }
        let phrases = forms.citation_phrases(query);
        let k = i64::try_from(self.cfg.cited_chunks).unwrap_or(i64::MAX);
        Ok(self.ops.cited(&phrases, k).await?)
    }

    /// The routing decision alone · backs `explain_routing`.
    ///
    /// # Errors
    /// Embedding or database failure.
    pub async fn explain(&self, query: &str) -> Result<RouteExplain, PipelineError> {
        self.explain_within(query, usize::MAX).await
    }

    /// [`Self::explain`], its nearest chunk looked for in the `width` nearest of the probed
    /// clusters alone (`GATE_CLUSTERS`); [`Self::nearest_in`] reads the rest.
    ///
    /// ! In all of them when the query names a jurisdiction nobody serves: whether a retrieved
    /// text names it decides a refusal, and a narrower look would refuse more.
    ///
    /// # Errors
    /// Embedding or database failure.
    pub async fn explain_within(
        &self,
        query: &str,
        width: usize,
    ) -> Result<RouteExplain, PipelineError> {
        let q = self.embed_query(query).await?;
        let scores = self.probe(&q).await?;
        let top_cluster = scores.first().map_or(0.0, |(_, s)| *s);
        let identifiers: Vec<String> = identifier::extract(query)
            .into_iter()
            .map(|i| format!("{}/{}", i.number, i.year.unwrap_or(0)))
            .collect();

        // ! This tool used to report `detected_domain: <corpus id>`
        // unconditionally, having never run the gate — so asked about a query
        // `search_knowledge` REFUSES, it reported a matched domain. The one
        // tool built to make routing falsifiable could not falsify the gate.
        //
        // ! The gate's lexical half needs the sparse arm, so this now costs a
        // real retrieval. A transparency tool that is cheaper than the thing it
        // explains is explaining something else.
        let cites = !self.cited(query).await.unwrap_or_default().is_empty();
        let exempt = cites || !identifiers.is_empty();
        // ! The nearest chunks in the probed clusters: the dense arm's own top rows under a
        // `LIMIT` (§7.5). The first compares across corpora where the centroid does not:
        // both are cosines in the one vector space every domain declares, but a centroid
        // is an average whose height depends on how its corpus was clustered, and a chunk
        // is a passage that could answer. Domain selection ranks by it (`domains::gates`).
        let probed: Vec<i32> = scores.iter().map(|(id, _)| *id).collect();
        let foreign_named =
            foreign_unanswered(query, &[], &self.cfg.gate_foreign, &self.cfg.gate_served).is_some();
        let scanned = if foreign_named {
            probed.len()
        } else {
            width.clamp(1, probed.len().max(1)).min(probed.len())
        };
        let nearest = self
            .ops
            .nearest_in_clusters(
                &probed[..scanned],
                &q,
                i64::try_from(self.cfg.gate_sample.max(1)).unwrap_or(i64::MAX),
                // ! A query naming a foreign jurisdiction is judged on the texts of the sample,
                // ✗ on its best chunk alone: those are the full vectors' own.
                if foreign_named {
                    0
                } else {
                    self.gate_shortlist()
                },
            )
            .await?;
        let nearest_chunk = nearest.first().map_or(0.0, |s| s.score);
        // ! The refusal `domain_gate` makes, here too, so selection across domains
        // (`domains::gates`) sees it: ✗ only the winner's own search.
        let foreign = if exempt {
            None
        } else {
            self.foreign_unanswered_in(query, &nearest).await?
        };
        let lexical = if exempt {
            1.0
        } else {
            let sparse = self
                .ops
                .sparse(
                    query,
                    &sparse_literal(&self.vectorizer.query(query), self.vectorizer.dim()),
                    i64::try_from(self.cfg.gate_sample).unwrap_or(i64::MAX),
                )
                .await?;
            let ids: Vec<String> = sparse.iter().map(|s| s.id.clone()).collect();
            let bodies: Vec<String> = self
                .ops
                .chunks_by_id(&ids)
                .await?
                .into_iter()
                .map(|r| r.body)
                .collect();
            self.vectorizer.evidence(query, &bodies)
        };
        let passes = exempt
            || (foreign.is_none()
                && lexical >= self.cfg.domain_lexical_floor
                && self.cfg.near(top_cluster, Some(nearest_chunk)));

        Ok(RouteExplain {
            // ! `None` when the gate would refuse, matching what
            // `search_knowledge` puts on the wire for the same query.
            domain: passes.then(|| self.meta.id.clone()),
            clusters_probed: probed,
            clusters_scanned: scanned,
            cluster_scores: scores,
            total_clusters: self.leaves,
            lexical_evidence: lexical,
            centroid_similarity: top_cluster,
            nearest_chunk,
            lexical_floor: self.cfg.domain_lexical_floor,
            centroid_floor: self.cfg.domain_floor,
            would_refuse: !passes,
            gate_bypassed: exempt,
            cites,
            identifiers,
            provider: self.provider.describe(),
        })
    }

    /// Whether this corpus's gate serves `query`, from its centroids alone, which are in memory:
    /// what a choice by rewording asks of the question itself (`DOMAIN_CHOICE=rewording`). Where
    /// the corpus has a `chunk_floor`, its few chunks are read too.
    ///
    /// ! `None` when a centroid does not decide it: the query names a regulation, a citation or a
    /// jurisdiction nobody serves, or the gate has a lexical floor. The question's own gates are
    /// asked then, as without a rewording.
    ///
    /// # Errors
    /// Embedding or database failure.
    pub async fn admits(&self, query: &str) -> Result<Option<bool>, PipelineError> {
        if self.cfg.domain_lexical_floor > 0.0
            || !identifier::extract(query).is_empty()
            || foreign_unanswered(query, &[], &self.cfg.gate_foreign, &self.cfg.gate_served)
                .is_some()
            || !self.cited(query).await?.is_empty()
        {
            return Ok(None);
        }
        let q = self.embed_query(query).await?;
        let scores = self.probe(&q).await?;
        let top = scores.first().map_or(0.0, |(_, s)| *s);
        if self.cfg.chunk_floor.is_none() || self.cfg.near(top, None) {
            return Ok(Some(self.cfg.near(top, None)));
        }
        let probed: Vec<i32> = scores.iter().map(|(id, _)| *id).collect();
        let nearest = self.nearest_in(query, &probed).await?;
        Ok(Some(self.cfg.near(top, nearest)))
    }

    /// How near `query`'s nearest chunk lies in `clusters`: the second look of a two-step gate
    /// (`GATE_FULL_DOMAINS`), in the clusters the first one left out. `None` without a chunk.
    ///
    /// # Errors
    /// Embedding or database failure.
    pub async fn nearest_in(
        &self,
        query: &str,
        clusters: &[i32],
    ) -> Result<Option<f32>, PipelineError> {
        let q = self.embed_query(query).await?;
        let found = self
            .ops
            .nearest_in_clusters(clusters, &q, 1, self.gate_shortlist())
            .await?;
        Ok(found.first().map(|s| s.score))
    }

    fn gate_shortlist(&self) -> i64 {
        i64::try_from(self.cfg.gate_shortlist).unwrap_or(i64::MAX)
    }

    /// The algorithms this engine will accept, for the tool schema and for
    /// `list_algorithms`.
    #[must_use]
    pub const fn algorithms(&self) -> &contract::Registry {
        &self.cfg.algorithms
    }

    /// The server's ceilings · what a caller may narrow toward, never past.
    fn ceilings(&self) -> contract::Ceilings {
        contract::Ceilings {
            top_k: self.cfg.top_k,
            candidate_pool: self.cfg.candidate_pool,
        }
    }

    /// RRF over the three arms' ranked ids.
    ///
    /// ! Extracted so `search_with` stays inside the line budget the workspace's
    /// pedantic lints enforce. The budget is not arbitrary: `search_with` is the
    /// one function that has to be readable end to end, because every invariant
    /// about ordering -- gate before fuse, fetch before score, cut after score --
    /// is visible only in its sequence.
    fn fuse(
        &self,
        mode: contract::Mode,
        [dense, sparse, text, region]: [&[store::Scored]; 4],
    ) -> Vec<engine::Fused> {
        let (w_dense, w_sparse, w_text) = self.arm_weights(mode);
        let ids = |arm: &[store::Scored]| arm.iter().map(|s| s.id.clone()).collect::<Vec<_>>();
        let (dense_ids, sparse_ids, text_ids, region_ids) =
            (ids(dense), ids(sparse), ids(text), ids(region));
        reciprocal_rank_fusion(
            &[
                Arm {
                    name: "dense",
                    ids: &dense_ids,
                    weight: w_dense,
                },
                Arm {
                    name: "sparse",
                    ids: &sparse_ids,
                    weight: w_sparse,
                },
                Arm {
                    name: "text",
                    ids: &text_ids,
                    weight: w_text,
                },
                Arm {
                    name: "region",
                    ids: &region_ids,
                    weight: self.cfg.region_weight,
                },
            ],
            self.cfg.rrf_k,
        )
    }

    /// The workhorse · search under caller-supplied options
    /// (`docs/design/TOOL_SURFACE.md`).
    ///
    /// ! Options **narrow**, never widen. `resolve` clamps every numeric field
    /// to the configured ceiling and records each clamp, so a caller that asks
    /// for 500 results and receives 10 can see why without reading the
    /// server's configuration. `SearchOptions::default()` is exactly the
    /// behaviour `EVAL.md` scored.
    ///
    /// # Errors
    /// Embedding or database failure.
    pub async fn search_with(
        &self,
        query: &str,
        opts: &contract::SearchOptions,
    ) -> Result<SearchResponse, PipelineError> {
        self.search_to(query, opts, None, true).await
    }

    /// [`Self::search_with`], cut at `depth` instead of `top_k` when given: the
    /// whole scored pool, for fusing several wordings of one question.
    ///
    /// `gated: false` skips the domain gate: the query named this corpus's jurisdiction
    /// and the engine searches it beside the domain that answers (`domains::select`).
    async fn search_to(
        &self,
        query: &str,
        opts: &contract::SearchOptions,
        depth: Option<usize>,
        gated: bool,
    ) -> Result<SearchResponse, PipelineError> {
        let applied = opts.resolve(self.ceilings(), &self.cfg.algorithms)?;
        let mut progress = Vec::new();
        for line in &applied.clamped {
            progress.push(format!("clamped: {line}"));
        }

        let qvec = self.embed_query(query).await?;
        progress.push(format!("embedded query ({} dims)", qvec.len()));

        let probed = self.probe(&qvec).await?;
        progress.push(format!(
            "probed {} of {} clusters",
            probed.len(),
            self.leaves
        ));

        let (dense, sparse, text, region) = self
            .arms(query, &qvec, &probed, applied.mode, &mut progress)
            .await?;

        let exact_matches = self.exact_arm(query, &qvec, &mut progress).await?;

        let top_cluster = probed.first().map_or(0.0, |(_, s)| *s);
        let gate = (query, &*sparse, &*dense, &*exact_matches, top_cluster);
        if let Some(refused) = self.gate_unless_named(gated, gate, &mut progress).await? {
            return Ok(refused);
        }

        let fused = self.fuse(applied.mode, [&dense, &sparse, &text, &region]);
        // ! The pool, ✗ the answer. Cutting to `top_k` here is what made the
        // metadata fetch below useless for ranking: a candidate at rank 15
        // carrying the governing law could never be promoted, because nothing
        // about it was ever loaded. The cut moves after scoring.
        let pool: Vec<_> = fused.into_iter().take(applied.candidate_pool).collect();
        progress.push(format!("fused to {} candidates", pool.len()));

        if pool.is_empty() {
            return Ok(self.nothing_matched(
                query,
                top_cluster,
                probed.len(),
                exact_matches,
                progress,
            ));
        }

        let ids: Vec<String> = pool.iter().map(|f| f.id.clone()).collect();
        let rows = self.ops.chunks_by_id(&ids).await?;

        // Pair each candidate with its metadata, preserving fused order. A
        // candidate whose row is missing is dropped rather than ranked blind.
        let mut ranked: Vec<Candidate<'_>> = pool
            .iter()
            .filter_map(|f| {
                rows.iter().find(|r| r.id == f.id).map(|row| Candidate {
                    row: std::borrow::Cow::Borrowed(row),
                    relevance: f.score,
                    expanded_from: None,
                })
            })
            .collect();

        // ! The floor is skipped for a named regulation, exactly as the
        // domain gate is. See `apply_factors`.
        let apply_floor = exact_matches.is_empty();
        let vocab = &self.cfg.vocabulary;
        Self::apply_factors(
            &mut ranked,
            query,
            &applied,
            apply_floor,
            &mut progress,
            vocab,
        );
        // ! And only when ranking is on, for the same reason as currency below.
        let ranking_on = Self::ranking_on(&applied);
        if ranking_on {
            self.order_within_documents(&mut ranked, query, &mut progress)
                .await?;
        }

        // ! Expansion runs AFTER ranking, ✗ before. Its seeds are the
        // candidates that actually ranked; walking the whole pool would be a
        // different and much larger query (`SCORING.md` §7).
        if applied.expand.contains(&contract::Expansion::Siblings) {
            self.expand_pool(query, &mut ranked, &applied, apply_floor, &mut progress)
                .await?;
        }

        // ! Before currency, so a named chunk fetched from outside the pool is labelled.
        self.promote_named(&mut ranked, &exact_matches, &mut progress)
            .await?;

        // ! After every ordering rule that reads the engine's own order, before currency,
        // so a chunk a later round adds is labelled and held below its revoker like any
        // other. Only when ranking is on: "factors off" is the fused order, exactly.
        let distance = if ranking_on && self.cfg.dense_tail_from > 0 {
            self.later_rounds(&mut ranked, query, &qvec, &mut progress)
                .await?
        } else {
            std::collections::HashMap::new()
        };

        // ! Currency is read for everything that ranked, expanded siblings included, and
        // only ORDERS when the query does not name a regulation: someone who typed
        // "PP 26 tahun 2009" asked for that instrument, revoked or not.
        let currency = self
            .ops
            .currency(&ranked.iter().map(|c| c.row.id.clone()).collect::<Vec<_>>())
            .await?;
        // ! And only when ranking is on. "Factors off" has to mean exactly the order fusion
        // produced (`zeroed_factor_weights_are_the_identity_on_the_fused_order`): an
        // ordering rule that ignored the switch would be a second ranking layer nobody
        // could turn off. The labels stay either way.
        if apply_floor && ranking_on && !currency.is_empty() {
            Self::order_by_currency(&mut ranked, &currency, &mut progress);
        }

        // ! Counted BEFORE the cut. `truncated` is the only signal a caller
        // has that raising `top_k` would return something it has not seen, and
        // after `truncate` the number that would have said so is gone.
        let scored = ranked.len();
        ranked.truncate(depth.unwrap_or(applied.top_k));
        // ! Of `scored`, ✗ the pool: `expand: siblings` adds candidates after the pool is
        // built, and the line read "returning 200 of 39 candidates" (agent pilot, 2026-12-17).
        progress.push(format!("returning {} of {scored} candidates", ranked.len()));
        let refs = self.references_of(&ranked).await?;
        let mut results = self.to_results(&ranked, &dense, &sparse, &currency, &refs);
        measured(&mut results, &distance);

        Ok(self.assemble(Assembly {
            query,
            probed: probed.len(),
            top_cluster,
            results,
            scored,
            exact_matches,
            progress,
            applied,
        }))
    }

    /// Search a question and the caller's own rewordings of it, and fuse the replies.
    ///
    /// ! The engine still calls no model. A rewording is the AGENT's work (`CLAUDE.md`
    /// §2); what the engine adds is searching each to the whole pool and fusing the
    /// lists by RRF, `rrf_k`, each rewording voting `rewording_weight`. Measured with rewordings written from the
    /// question alone (`ROADMAP.md`): holdout Recall@5 65.5 -> 75.6%, Recall@10
    /// 77.4 -> 83.3%, MRR 0.539 -> 0.581.
    /// ! The original decides. Its domain gate and its exact matches stand: a refused
    /// question stays refused whatever a rewording would admit, and a rewording that is
    /// refused contributes nothing.
    /// ! One after another, ✗ concurrently: the embedder is the bottleneck on two cores,
    /// so overlap would buy little, and each wording costs one more embedding.
    ///
    /// # Errors
    /// Embedding or database failure on the original. A rewording that fails is
    /// reported in `progress` and left out.
    pub async fn search_reworded(
        &self,
        query: &str,
        rewordings: &[String],
        opts: &contract::SearchOptions,
    ) -> Result<SearchResponse, PipelineError> {
        self.search_reworded_gated(query, rewordings, opts, true)
            .await
    }

    /// [`Self::search_reworded`], with the domain gate asked or not (`search_to`).
    ///
    /// # Errors
    /// Embedding or database failure.
    pub async fn search_reworded_gated(
        &self,
        query: &str,
        rewordings: &[String],
        opts: &contract::SearchOptions,
        gated: bool,
    ) -> Result<SearchResponse, PipelineError> {
        let used: Vec<&String> = rewordings
            .iter()
            .filter(|w| !w.trim().is_empty() && w.as_str() != query)
            .take(self.cfg.max_rewordings)
            .collect();
        if used.is_empty() {
            let mut r = if gated {
                self.search_with(query, opts).await?
            } else {
                self.search_to(query, opts, None, false).await?
            };
            if !rewordings.is_empty() {
                r.progress.push(format!(
                    "rewordings: {} given, none used (MAX_REWORDINGS {})",
                    rewordings.len(),
                    self.cfg.max_rewordings
                ));
            }
            return Ok(r);
        }
        let applied = opts.resolve(self.ceilings(), &self.cfg.algorithms)?;
        let depth = Some(applied.candidate_pool);
        let base = self.search_to(query, opts, depth, gated).await?;
        if base.results.is_empty() {
            return Ok(base);
        }
        let mut lists: Vec<Vec<SearchResult>> = vec![base.results.clone()];
        let mut progress = base.progress.clone();
        for (n, w) in used.iter().enumerate() {
            match self.search_to(w, opts, depth, gated).await {
                Ok(r) => {
                    progress.push(format!("rewording {}: {} results", n + 1, r.results.len()));
                    lists.push(r.results);
                }
                Err(e) => progress.push(format!("rewording {}: failed · {e}", n + 1)),
            }
        }
        let fused = fuse_results(
            &lists,
            self.cfg.rrf_k,
            self.cfg.rewording_weight,
            self.cfg.rewording_best_cosine,
        );
        let fused = named_first(fused, query, &base);
        let scored = fused.len();
        progress.push(format!(
            "fused {} wordings by RRF (k {}, rewordings weigh {}) · {} given, {} used",
            lists.len(),
            self.cfg.rrf_k,
            self.cfg.rewording_weight,
            rewordings.len(),
            used.len()
        ));
        let mut results = fused;
        results.truncate(applied.top_k);
        Ok(self.assemble(Assembly {
            query,
            probed: base.clusters_probed,
            top_cluster: base.domain_confidence,
            results,
            scored,
            exact_matches: base.exact_matches,
            progress,
            applied,
        }))
    }

    /// Run the three arms, concurrently.
    ///
    /// ! Only `dense` is routed. `sparse` and `text` scan globally, which is
    /// what makes a routing miss a latency cost rather than a zero-recall one
    /// (`FAILURE_MODES.md` §1) — so this takes the probed clusters and uses
    /// them for exactly one of the three.
    ///
    /// ! Concurrent, ✗ three awaits in a row. The arms are independent read-only
    /// queries and `HARDWARE.md` §4 measured sparse and text at 99% of the time
    /// at scale, so the total was their SUM where it can be their MAX. Results are
    /// unchanged: each arm is deterministic (`settle`), and `try_join!` returns
    /// them in the order written. It needs connections to match: the pool is
    /// sized `ARM_FANOUT` per permitted search, see `main.rs`.
    ///
    /// ! On a box with fewer cores than arms the gain is I/O overlap only, and a
    /// query that used to hold one connection holds up to three. That is why the
    /// pool grew with it.
    ///
    /// ! An arm whose fusion weight is zero is **not run**. RRF already ignores
    /// it (`fusion.rs`), so its rows could only cost time, and on two cores the
    /// time is CPU the other arms are waiting for: measured on the 1.7M corpus,
    /// the text arm is 2.1 s of a 3.2 s query and moves Recall@5 by one case of
    /// 42 (`HARDWARE.md` §4). The **sparse** arm always runs, whatever its
    /// weight, because the domain gate reads its top hits (`domain_gate`), and a
    /// gate that silently lost its lexical half would admit what it refuses now.
    async fn arms(
        &self,
        query: &str,
        qvec: &[f32],
        probed: &[(i32, f32)],
        mode: contract::Mode,
        progress: &mut Vec<String>,
    ) -> Result<Arms, PipelineError> {
        let (w_dense, _w_sparse, w_text) = self.arm_weights(mode);
        let scope = self.region_scope(query, mode);
        let scope = scope.as_ref();
        let sparse_lit = sparse_literal(&self.vectorizer.query(query), self.vectorizer.dim());
        // ! Pruned for the text arm only. The sparse arm's query vector is built
        // from the vocabulary, and `pg_search` does not get slower with fewer terms.
        let text_query = self.vectorizer.prune(query, self.cfg.text_min_idf);
        let sparse_k = self.cfg.per_arm_k;
        let (dense, sparse, text, region) = tokio::try_join!(
            async {
                if w_dense > 0.0 {
                    self.dense_arm(qvec, probed).await
                } else {
                    Ok(Vec::new())
                }
            },
            async {
                self.ops
                    .sparse(query, &sparse_lit, sparse_k)
                    .await
                    .map_err(PipelineError::from)
            },
            async {
                if w_text > 0.0 {
                    self.ops
                        .text(&text_query, sparse_k)
                        .await
                        .map_err(PipelineError::from)
                } else {
                    Ok(Vec::new())
                }
            },
            self.region_arm(scope),
        )?;
        let shown = |w: f32, n: usize| {
            if w > 0.0 {
                format!("{n} candidates")
            } else {
                "skipped (weight 0)".to_owned()
            }
        };
        progress.push(format!("dense: {}", shown(w_dense, dense.len())));
        progress.push(format!("sparse: {} candidates", sparse.len()));
        progress.push(format!("text: {}", shown(w_text, text.len())));
        if let Some(s) = scope {
            progress.push(format!(
                "region: {} candidates within {}",
                region.len(),
                s.bodies.join(", ")
            ));
        }
        Ok((dense, sparse, text, region))
    }

    /// The region the question names, when the region arm can run for it.
    ///
    /// ! Lexical, so not in `semantic` mode, and never when the arm is weighted 0
    /// or the corpus has no regions: then no question is scoped and none changes.
    fn region_scope(&self, query: &str, mode: contract::Mode) -> Option<crate::region::Scope> {
        if self.cfg.region_weight <= 0.0 || matches!(mode, contract::Mode::Semantic) {
            return None;
        }
        self.regions.detect(query)
    }

    /// BM25 within the named region (`store::SearchOps::sparse_in_regions`).
    ///
    /// ! Fused as a fourth arm, ✗ a filter on the others. A wrong scope (a national
    /// law about a region, "pembentukan Kabupaten Pringsewu") then adds candidates
    /// and removes none, so the global arms still answer it.
    async fn region_arm(
        &self,
        scope: Option<&crate::region::Scope>,
    ) -> Result<Vec<store::Scored>, PipelineError> {
        let Some(s) = scope else {
            return Ok(Vec::new());
        };
        self.ops
            .sparse_in_regions(&s.text, &s.bodies, self.cfg.per_arm_k)
            .await
            .map_err(PipelineError::from)
    }

    /// Admit siblings into the pool, then rank the whole thing again.
    ///
    /// ! Re-ranked as ONE pool. An expanded chunk earns its place against the
    /// same weights as a retrieved one, or it does not get one — appending it
    /// below the retrieved results would make expansion cosmetic.
    async fn expand_pool(
        &self,
        query: &str,
        ranked: &mut Vec<Candidate<'_>>,
        applied: &contract::AppliedOptions,
        apply_floor: bool,
        progress: &mut Vec<String>,
    ) -> Result<(), PipelineError> {
        // ! The REQUEST's floor, ✗ the server's. Admission and rescoring have
        // to use one threshold: an algorithm declaring 0.5 that admitted its
        // siblings at the server's 0.3 would let in candidates its own rescore
        // then drops, paying for a walk whose results cannot survive it.
        let floor = applied.factor_weights.relevance_floor;
        let admitted = self.admit_siblings(query, ranked, floor, progress).await?;
        if admitted.is_empty() {
            return Ok(());
        }
        ranked.extend(admitted);
        Self::apply_factors(
            ranked,
            query,
            applied,
            apply_floor,
            progress,
            &self.cfg.vocabulary,
        );
        Ok(())
    }

    /// Pull in other chunks of the regulations that ranked, and admit the ones
    /// that are relevant on their own evidence.
    ///
    /// `docs/design/SCORING.md` §7. In 10% of labelled cases the engine held the right
    /// regulation and returned the wrong clause of it; the right clause was
    /// never a candidate, so no amount of re-weighting reaches it.
    ///
    /// ! Admitted, ✗ merged. A sibling arrives with **no retrieval score** —
    /// nothing matched it — and the score it is given here is derived from two
    /// measured quantities and nothing else:
    ///
    /// ```text
    /// relevance(sibling) = seed.relevance × (evidence(sibling) / evidence(seed))
    /// ```
    ///
    /// capped at the best relevance in the pool. A sibling that accounts for
    /// the query's IDF mass as well as its seed did inherits the seed's
    /// standing; one that accounts for half of it gets half. It **may outrank
    /// its seed** — that is the entire point, since the seed is the wrong
    /// clause — but it may not outrank the best thing retrieval actually
    /// found, because it was not found.
    ///
    /// ! Admission is the §3 relevance gate reused, on `bm25::evidence`: one
    /// definition of "relevant to this query" for the whole engine.
    async fn admit_siblings(
        &self,
        query: &str,
        ranked: &[Candidate<'_>],
        floor: f32,
        progress: &mut Vec<String>,
    ) -> Result<Vec<Candidate<'static>>, PipelineError> {
        let seen: Vec<String> = ranked.iter().map(|c| c.row.id.clone()).collect();
        let ceiling = ranked.iter().map(|c| c.relevance).fold(0.0_f32, f32::max);

        // Seeds, de-duplicated by regulation: two chunks of one law walk to the
        // same siblings, and doing it twice costs twice and admits duplicates.
        let mut walked: Vec<store::SiblingKey<'_>> = Vec::new();
        let mut seeds: Vec<(store::SiblingKey<'_>, String, f32, f32)> = Vec::new();
        for c in ranked.iter().take(self.cfg.expand_seeds) {
            let Some(key) = store::SiblingKey::of(&c.row) else {
                continue;
            };
            if walked.contains(&key) {
                continue;
            }
            walked.push(key);
            let evidence = self
                .vectorizer
                .evidence(query, std::slice::from_ref(&c.row.body));
            // ! A seed accounting for none of the query cannot scale anything —
            // the ratio is undefined — so it does not get to sponsor siblings.
            if evidence > 0.0 {
                seeds.push((key, c.row.id.clone(), evidence, c.relevance));
            }
        }

        let mut admitted = Vec::new();
        let mut read = 0;
        for (key, seed_id, seed_evidence, seed_relevance) in seeds {
            let found = self
                .ops
                .siblings(&key, &seen, self.cfg.expand_per_seed)
                .await?;
            read += found.len();
            for row in found {
                let evidence = self
                    .vectorizer
                    .evidence(query, std::slice::from_ref(&row.body));
                if evidence < floor {
                    continue;
                }
                let relevance = (seed_relevance * (evidence / seed_evidence)).min(ceiling);
                admitted.push(Candidate {
                    row: std::borrow::Cow::Owned(row),
                    relevance,
                    expanded_from: Some(seed_id.clone()),
                });
            }
        }
        progress.push(format!(
            "expansion: read {read} siblings of {} regulations, admitted {} at evidence >= {floor:.2}",
            walked.len(),
            admitted.len()
        ));
        Ok(admitted)
    }

    /// The domain matched and retrieval came back empty.
    ///
    /// ! ✗ `no_matching_domain`. The gate has already passed by the time this
    /// is reachable, so reporting a null domain would tell the agent the
    /// corpus does not cover the subject — the one answer that makes it stop
    /// asking (`FAILURE_MODES.md` §11).
    fn nothing_matched(
        &self,
        query: &str,
        top_cluster: f32,
        probed: usize,
        exact_matches: Vec<ExactMatch>,
        progress: Vec<String>,
    ) -> SearchResponse {
        let mut empty = SearchResponse::no_match_in_domain(
            query,
            self.meta.id.clone(),
            top_cluster,
            probed,
            progress,
        );
        empty.exact_matches = exact_matches;
        empty.token_estimate = empty.estimate_tokens();
        empty
    }

    /// Arm weights for a requested mode.
    ///
    /// ! Mode selects arms by ZEROING weights, ✗ by skipping retrieval. RRF
    /// already treats a zero-weight arm as absent (`fusion.rs`), so one code
    /// path serves every mode and there is no second fusion to keep in step.
    fn arm_weights(&self, mode: contract::Mode) -> (f32, f32, f32) {
        match mode {
            contract::Mode::Hybrid => (
                self.cfg.dense_weight,
                self.cfg.sparse_weight,
                self.cfg.text_weight,
            ),
            contract::Mode::Keyword => (0.0, self.cfg.sparse_weight, self.cfg.text_weight),
            contract::Mode::Semantic => (self.cfg.dense_weight.max(1.0), 0.0, 0.0),
        }
    }

    /// Reorder a pool on its metadata (`docs/design/SCORING.md` §2).
    ///
    /// ! `apply_floor` is false when the query named a regulation, and the
    /// floor is then skipped entirely — the same exemption the domain gate
    /// makes, for the same reason. "PP 26 tahun 2009" reduces to the content
    /// terms `{tahun, 2009}`, which the clause bodies do not contain, so the
    /// floor would drop the whole pool. Measured on the fixture: **19 of 21
    /// candidates dropped, `results` collapsing from ten to two.** Invariant 4
    /// survived — `exact_matches` is a separate channel — but a result list
    /// that quietly empties for the queries users are most confident about is
    /// its own defect. An identifier IS the relevance signal.
    ///
    /// ! The relevance gate of §3 is **structural here, ✗ a threshold**: the
    /// prior MULTIPLIES the fused score, so a candidate no arm ranked has
    /// nothing for its pedigree to multiply. Pool membership is the floor, and
    /// every member earned it from an arm.
    ///
    /// A promotion is recorded in `progress` — a reordering the caller cannot
    /// see is one they cannot check.
    fn apply_factors(
        ranked: &mut Vec<Candidate<'_>>,
        query: &str,
        applied: &contract::AppliedOptions,
        apply_floor: bool,
        progress: &mut Vec<String>,
        vocab: &engine::Vocabulary,
    ) {
        let before = ranked.first().map(|c| c.row.id.clone());
        // ! `content_terms`, ✗ `bm25::tokenize`. The relevance floor was fitted
        // against the former — words longer than three characters with function
        // words removed — and the two tokenisers disagree on short words, so
        // the wrong one applies a threshold nothing measured.
        let terms = engine::factors::content_terms(query, vocab);
        let term_refs: Vec<&str> = terms.iter().map(String::as_str).collect();

        let scored_len_before = ranked.len();
        let mut scored: Vec<(f32, engine::Facets<'_>, usize)> = ranked
            .iter()
            .enumerate()
            .map(|(i, c)| (c.relevance, Self::facets_of(&c.row), i))
            .collect();
        let mut composition =
            composition_from_contract(applied.factor_weights.relevance_floor, &applied.composition);
        if !apply_floor {
            composition.relevance_floor = 0.0;
            progress.push("relevance floor skipped · the query names a regulation".into());
        }
        // ! `now` is injected, ✗ read from the clock inside the transform. A
        // half-life that drifts with wall time makes the same corpus score
        // differently on two days and no eval run is reproducible. The pool's
        // own span for `range` is recomputed inside, over the survivors.
        let cx = engine::Context {
            vocabulary: vocab,
            query_terms: &term_refs,
            oldest: 0,
            newest: 0,
            now: CORPUS_NOW,
        };
        let demoted = engine::rescore_composed(&mut scored, &composition, &cx);

        let order: Vec<usize> = scored.iter().map(|(_, _, i)| *i).collect();
        let mut taken: Vec<Option<Candidate<'_>>> = ranked.drain(..).map(Some).collect();
        *ranked = order.into_iter().filter_map(|i| taken[i].take()).collect();

        if demoted > 0 {
            progress.push(format!(
                "relevance floor ranked {demoted} of {scored_len_before} candidates last"
            ));
        }
        if let (Some(was), Some(now)) = (before, ranked.first())
            && now.row.id != was
        {
            progress.push(format!("factors promoted {} over {was}", now.row.id));
        }
    }

    /// A regulation that was revoked never outranks the one that revoked it.
    ///
    /// Only a FULL revocation orders (`status == "revoked"`): a partially revoked
    /// regulation is partly in force, and its amender has no claim to outrank it. Nothing
    /// is removed, no score changes, and a revoked regulation whose revoker is not among the
    /// candidates keeps its place (`docs/design/SCORING.md` §11).
    /// Is any ranking applied? "Factors off" must mean exactly the fused order, so the
    /// ordering rules (structure, currency) run only when this is true.
    fn ranking_on(applied: &contract::AppliedOptions) -> bool {
        !composition_from_contract(applied.factor_weights.relevance_floor, &applied.composition)
            .is_inert()
    }

    /// An explanation never above the article it explains (`engine::structure`).
    /// The orderings inside one regulation, when ranking is on (`ROADMAP.md`).
    ///
    /// 1. An explanation never above its own article (both retrieved).
    /// 2. An explanation in the pool pulls in its article's operative text, fetched if
    ///    absent, directly above it.
    /// 3. Within each regulation, its operative chunks take its slots first; when the
    ///    corpus declares its definitions provision, that goes after the law's other
    ///    operative text unless the question asks what something means.
    ///
    /// ! Measured offline over the engine's own pool (`dev_tools/eval/studies/article_sim.py`):
    /// 2 and 3 together win 16 cases and lose 2 (holdout 9 and 0); the definitions rule
    /// another 10 and 3 (`definition_sim.py`, holdout 2 and 0). None has a weight to fit,
    /// so nothing here was tuned on the eval set.
    async fn order_within_documents(
        &self,
        ranked: &mut Vec<Candidate<'_>>,
        query: &str,
        progress: &mut Vec<String>,
    ) -> Result<(), PipelineError> {
        let vocab = &self.cfg.vocabulary;
        Self::rank_articles_above_explanations(ranked, vocab, progress);
        self.pull_in_explained_articles(ranked, progress).await?;
        self.operative_first(ranked, query, progress);
        Ok(())
    }

    /// Step 3 of [`Self::order_within_documents`]: within each regulation, operative
    /// text takes its slots first, its definitions provision after it unless asked.
    fn operative_first(
        &self,
        ranked: &mut [Candidate<'_>],
        query: &str,
        progress: &mut Vec<String>,
    ) {
        let vocab = &self.cfg.vocabulary;
        let top = vocab.operative_score();
        let asked = vocab.definitions.as_ref().is_some_and(|d| d.asked(query));
        let moved = engine::tiered_within(
            ranked,
            |c| Some(c.row.doc_id.clone()).filter(|d| !d.is_empty()),
            |c| {
                if engine::factors::structural(&Self::facets_of(&c.row), vocab) < top {
                    return 2;
                }
                let defines = vocab
                    .definitions
                    .as_ref()
                    .is_some_and(|d| d.opens(&c.row.body));
                u8::from(defines != asked)
            },
        );
        if moved > 0 {
            progress.push(format!(
                "structure: {moved} slot(s) reordered within a regulation (operative text \
                 first; its definitions {})",
                if asked { "first, as asked" } else { "after it" }
            ));
        }
    }

    /// Order the ranking below `dense_tail_from` by dense distance, and run the later
    /// search rounds (`rounds`), each inside the next regulations that ranking points to.
    ///
    /// ! Admitted, ✗ merged. A round's chunk is ranked inside its own regulation by RRF
    /// over its dense and text ranks, only the best `round_per_document` of operative
    /// text are kept, and each then takes the place its dense distance earns below the
    /// kept top, against round 1's candidates on the same measure. It is marked
    /// `expanded_from` the best-ranked chunk of its regulation, as any expansion is.
    /// ! The ordering rules that hold inside a regulation are applied again after, so
    /// an explanation still never sits above its own article.
    async fn later_rounds(
        &self,
        ranked: &mut Vec<Candidate<'_>>,
        query: &str,
        qvec: &[f32],
        progress: &mut Vec<String>,
    ) -> Result<std::collections::HashMap<String, f32>, PipelineError> {
        let keep = self.cfg.dense_tail_from;
        let vocab = &self.cfg.vocabulary;
        let ids: Vec<String> = ranked.iter().map(|c| c.row.id.clone()).collect();
        let mut distance: std::collections::HashMap<String, f32> =
            self.ops.distances(&ids, qvec).await?.into_iter().collect();
        let mut searched: Vec<String> = Vec::new();
        let mut added_total = 0usize;
        // ! Round 2 reads the regulations in the engine's own order, as simulated; each
        // later round reads them in the order the previous round left.
        for round in 2..=self.cfg.rounds {
            let mut docs: Vec<String> = Vec::new();
            for c in ranked.iter() {
                let d = &c.row.doc_id;
                if !d.is_empty() && !searched.contains(d) && !docs.contains(d) {
                    docs.push(d.clone());
                    if docs.len() == self.cfg.round_documents {
                        break;
                    }
                }
            }
            if docs.is_empty() {
                break;
            }
            searched.extend(docs.iter().cloned());
            // ! A failed round (a statement timeout on a law of thousands of passages, on a busy
            // box) drops the round, ✗ the search: what round 1 found already answers.
            let hits = match self
                .ops
                .within_documents(&docs, qvec, query, self.cfg.round_scan)
                .await
            {
                Ok(h) => h,
                Err(e) => {
                    progress.push(format!("round {round}: skipped, {e}"));
                    break;
                }
            };
            let chosen = self.pick_in_documents(&docs, &hits, &distance);
            if chosen.is_empty() {
                progress.push(format!(
                    "round {round}: searched {} regulation(s), nothing new · stopped",
                    docs.len()
                ));
                break;
            }
            let rows = self
                .ops
                .chunks_by_id(&chosen.iter().map(|(i, _, _)| i.clone()).collect::<Vec<_>>())
                .await?;
            let mut added = 0usize;
            for (id, doc, dist) in chosen {
                let Some(row) = rows.iter().find(|r| r.id == id) else {
                    continue;
                };
                let sponsor = ranked.iter().find(|c| c.row.doc_id == doc);
                let (relevance, from) =
                    sponsor.map_or((0.0, None), |s| (s.relevance, Some(s.row.id.clone())));
                distance.insert(id, dist);
                ranked.push(Candidate {
                    row: std::borrow::Cow::Owned(row.clone()),
                    relevance,
                    expanded_from: from,
                });
                added += 1;
            }
            added_total += added;
            progress.push(format!(
                "round {round}: searched {} regulation(s), added {added} chunk(s)",
                docs.len()
            ));
            Self::order_tail(ranked, keep, &distance);
        }
        Self::order_tail(ranked, keep, &distance);

        Self::rank_articles_above_explanations(ranked, vocab, progress);
        self.operative_first(ranked, query, progress);
        progress.push(format!(
            "tail: below rank {keep} ordered by dense distance{}",
            if added_total > 0 {
                format!(", {added_total} chunk(s) from later rounds")
            } else {
                String::new()
            }
        ));
        Ok(distance)
    }

    /// A later round's choice inside each regulation: RRF over its dense and text ranks,
    /// operative text only, the best `round_per_document`, minus what is already ranked.
    fn pick_in_documents(
        &self,
        docs: &[String],
        hits: &[store::DocHit],
        seen: &std::collections::HashMap<String, f32>,
    ) -> Vec<(String, String, f32)> {
        let vocab = &self.cfg.vocabulary;
        let top = vocab.operative_score();
        let rrf = self.cfg.rrf_k;
        let mut chosen: Vec<(String, String, f32)> = Vec::new();
        for doc in docs {
            let mut mine: Vec<(f32, &store::DocHit)> = hits
                .iter()
                .filter(|h| &h.doc_id == doc)
                .filter(|h| {
                    let f = engine::Facets {
                        regulation_type: None,
                        article: h.article.as_deref(),
                        chapter: h.chapter.as_deref(),
                        year: None,
                        about: None,
                        body: None,
                        body_len: 0,
                        numbers: &[],
                        strings: &[],
                    };
                    engine::factors::structural(&f, vocab) >= top
                })
                .map(|h| {
                    #[allow(clippy::cast_precision_loss)]
                    let fused =
                        1.0 / (rrf + h.dense_rank as f32) + 1.0 / (rrf + h.text_rank as f32);
                    (fused, h)
                })
                .collect();
            mine.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
            for (_, h) in mine.into_iter().take(self.cfg.round_per_document) {
                if !seen.contains_key(&h.id) {
                    chosen.push((h.id.clone(), h.doc_id.clone(), h.distance));
                }
            }
        }
        chosen
    }

    /// Below `keep`, order by dense distance; a candidate without one goes last, in
    /// the order it had.
    fn order_tail(
        ranked: &mut [Candidate<'_>],
        keep: usize,
        distance: &std::collections::HashMap<String, f32>,
    ) {
        if ranked.len() <= keep {
            return;
        }
        ranked[keep..].sort_by(|a, b| {
            let da = distance.get(&a.row.id).copied().unwrap_or(f32::INFINITY);
            let db = distance.get(&b.row.id).copied().unwrap_or(f32::INFINITY);
            da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
        });
    }

    /// Step 2 of [`Self::order_within_documents`].
    ///
    /// ! A pulled-in chunk no arm retrieved is marked `expanded_from` its explanation, as
    /// any expansion is: it is a different kind of result and the caller can see it. One
    /// already in the pool keeps its own score and is only moved.
    async fn pull_in_explained_articles(
        &self,
        ranked: &mut Vec<Candidate<'_>>,
        progress: &mut Vec<String>,
    ) -> Result<(), PipelineError> {
        let vocab = &self.cfg.vocabulary;
        let top = vocab.operative_score();
        let below =
            |row: &store::ChunkRow| engine::factors::structural(&Self::facets_of(row), vocab) < top;
        let anchors: Vec<String> = ranked
            .iter()
            .filter(|c| c.row.article.is_some() && below(&c.row))
            .map(|c| c.row.id.clone())
            .collect();
        let fetched = self.ops.same_article(&anchors, EXPLAINED_FETCH).await?;
        let mut additions: Vec<(String, Vec<Candidate<'_>>)> = Vec::new();
        for (anchor, row) in fetched {
            if below(&row) {
                continue;
            }
            let Some(seed) = ranked.iter().find(|c| c.row.id == anchor) else {
                continue;
            };
            let at = if let Some(at) = additions.iter().position(|(a, _)| *a == anchor) {
                at
            } else {
                additions.push((anchor.clone(), Vec::new()));
                additions.len() - 1
            };
            if additions[at].1.len() >= EXPLAINED_ARTICLE_CHUNKS {
                continue;
            }
            let existing = ranked.iter().find(|c| c.row.id == row.id);
            additions[at].1.push(Candidate {
                relevance: existing.map_or(seed.relevance, |c| c.relevance),
                expanded_from: existing.map_or(Some(anchor.clone()), |c| c.expanded_from.clone()),
                row: existing.map_or(std::borrow::Cow::Owned(row), |c| c.row.clone()),
            });
        }
        let placed = engine::place_above(ranked, additions, |c| c.row.id.clone());
        if placed > 0 {
            progress.push(format!(
                "structure: {placed} article chunk(s) placed above the explanation citing them"
            ));
        }
        Ok(())
    }

    fn rank_articles_above_explanations(
        ranked: &mut Vec<Candidate<'_>>,
        vocab: &engine::Vocabulary,
        progress: &mut Vec<String>,
    ) {
        let moved = engine::operative_above_annex(
            ranked,
            |c| {
                c.row
                    .article
                    .as_ref()
                    .map(|a| (c.row.doc_id.clone(), a.clone()))
            },
            |c| engine::factors::structural(&Self::facets_of(&c.row), vocab),
        );
        if moved > 0 {
            progress.push(format!(
                "structure: {moved} article(s) placed above their own explanation"
            ));
        }
    }

    /// A revoked regulation never above the one that revoked it.
    ///
    /// ! The revoker is LIFTED to just above what it revoked, ✗ the revoked chunk held
    /// down. Both keep the rule; they differ in which one moves. Holding down dropped the
    /// answer whenever the revoker ranked low: questions are often worded like the older
    /// text, so the revoked chunk is what matched. Lifting instead, all 604 [holdout]:
    /// Recall@5 67.2 -> 68.5% [64.9 -> 65.5%], Recall@10 75.8 -> 78.5% [72.0 -> 75.6%],
    /// 23 wins and 7 losses at 10 (`ROADMAP.md`).
    fn order_by_currency(
        ranked: &mut Vec<Candidate<'_>>,
        currency: &std::collections::HashMap<String, store::Currency>,
        progress: &mut Vec<String>,
    ) {
        Self::lift_revokers(ranked, currency, progress);
        Self::rank_revoked_below_revokers(ranked, currency, progress);
    }

    /// Move each revoker's chunks to just above the first chunk it revoked, when they
    /// rank below it. Afterwards [`Self::rank_revoked_below_revokers`] has nothing to
    /// hold, except in a cycle, which it breaks as before.
    ///
    /// ! Each chunk is lifted at most once, so a cycle of revocations cannot loop.
    fn lift_revokers(
        ranked: &mut Vec<Candidate<'_>>,
        currency: &std::collections::HashMap<String, store::Currency>,
        progress: &mut Vec<String>,
    ) {
        let doc = |c: &Candidate<'_>| currency.get(&c.row.id).map(|x| x.doc_id.clone());
        let revoked_by = |c: &Candidate<'_>, other: &str| {
            currency.get(&c.row.id).is_some_and(|x| {
                x.status == "revoked" && x.revoked_by.iter().any(|r| r.doc_id == other)
            })
        };
        let mut lifted: std::collections::HashSet<String> = std::collections::HashSet::new();
        let mut moved = 0usize;
        let mut i = 0;
        while i < ranked.len() {
            let Some(me) = doc(&ranked[i]).filter(|d| !d.is_empty()) else {
                i += 1;
                continue;
            };
            let below: Vec<usize> = (i + 1..ranked.len())
                .filter(|&j| {
                    doc(&ranked[j]).is_some_and(|theirs| {
                        !theirs.is_empty()
                            && theirs != me
                            && revoked_by(&ranked[i], &theirs)
                            && !revoked_by(&ranked[j], &me)
                    }) && !lifted.contains(&ranked[j].row.id)
                })
                .collect();
            if below.is_empty() {
                i += 1;
                continue;
            }
            // Removed from the bottom up so the earlier positions stay valid, then put
            // back in their own order directly above the revoked chunk.
            let mut taken: Vec<Candidate<'_>> =
                below.iter().rev().map(|&j| ranked.remove(j)).collect();
            taken.reverse();
            for (k, c) in taken.into_iter().enumerate() {
                lifted.insert(c.row.id.clone());
                ranked.insert(i + k, c);
                moved += 1;
            }
            // ! Not advanced: the first lifted chunk is now at `i`, and it may itself have
            // a revoker further down.
        }
        if moved > 0 {
            progress.push(format!(
                "currency: {moved} chunk(s) of a revoking regulation lifted above what it revoked"
            ));
        }
    }

    fn rank_revoked_below_revokers(
        ranked: &mut Vec<Candidate<'_>>,
        currency: &std::collections::HashMap<String, store::Currency>,
        progress: &mut Vec<String>,
    ) {
        let held = engine::rank_below_revokers(
            ranked,
            |c| currency.get(&c.row.id).map_or("", |x| x.doc_id.as_str()),
            |c, other| {
                currency.get(&c.row.id).is_some_and(|x| {
                    x.status == "revoked" && x.revoked_by.iter().any(|r| r.doc_id == other)
                })
            },
        );
        if held > 0 {
            progress.push(format!(
                "currency: {held} candidate(s) held below the regulation that revoked them"
            ));
        }
    }

    /// Map a stored row onto the scoring facets.
    ///
    /// ! Borrowed, so scoring a pool of 60 clones nothing. Lives here rather
    /// than in `engine` because `engine` holds zero sibling dependencies by
    /// design and must not learn about `store`.
    fn facets_of(row: &store::ChunkRow) -> engine::Facets<'_> {
        engine::Facets {
            regulation_type: row.regulation_type.as_deref(),
            article: row.article.as_deref(),
            chapter: row.chapter.as_deref(),
            year: row.year,
            about: row.about.as_deref(),
            body: Some(&row.body),
            body_len: row.body.len(),
            // ! Empty, and the emptiness is load bearing. Ravel computes
            // enrichment at ingest and no pipeline stage stores it, so there is
            // nothing to bind yet -- and a composition weighting `number:<key>`
            // is REFUSED AT STARTUP rather than scoring 0.0 on every row
            // (`engine::Composition::missing_for`). When Ravel ships the
            // sidecar, this is the one line that changes.
            numbers: &[],
            strings: &[],
        }
    }

    /// The foreign jurisdiction the query names that none of the `nearest` chunks (the
    /// first `GATE_SAMPLE`) names, if any (`foreign_unanswered`).
    ///
    /// ! The DENSE arm's chunks, ✗ the sparse arm's. A foreign name is the rarest word in
    /// the question, so BM25 ranks first the few chunks that contain it, whatever they are
    /// about: "minimum wage in Australia" drew a tariff schedule naming Australia, and was
    /// answered (2026-12-09, vera-std). The dense arm ranks by what the question asks.
    /// ! The bodies are read only when the query names a foreign jurisdiction at all.
    async fn foreign_unanswered_in(
        &self,
        query: &str,
        nearest: &[store::Scored],
    ) -> Result<Option<String>, PipelineError> {
        let named = foreign_unanswered(query, &[], &self.cfg.gate_foreign, &self.cfg.gate_served);
        if named.is_none() || self.cfg.names_countries {
            return Ok(named);
        }
        let ids: Vec<String> = nearest
            .iter()
            .take(self.cfg.gate_sample.max(1))
            .map(|s| s.id.clone())
            .collect();
        let bodies: Vec<String> = self
            .ops
            .chunks_by_id(&ids)
            .await?
            .into_iter()
            .map(|r| r.body)
            .collect();
        Ok(foreign_unanswered(
            query,
            &bodies,
            &self.cfg.gate_foreign,
            &self.cfg.gate_served,
        ))
    }

    /// [`Self::domain_gate`], or not asked when the query named this corpus
    /// (`gated: false`, `domains::select`).
    async fn gate_unless_named(
        &self,
        gated: bool,
        (query, sparse, dense, exact_matches, top_cluster): GateEvidence<'_>,
        progress: &mut Vec<String>,
    ) -> Result<Option<SearchResponse>, PipelineError> {
        if gated {
            return self
                .domain_gate(query, (sparse, dense), exact_matches, top_cluster, progress)
                .await;
        }
        progress.push("domain gate: not asked, the query names this corpus".to_owned());
        Ok(None)
    }

    /// The domain gate · does this corpus hold anything that accounts for the
    /// question? `Some(response)` is a refusal.
    ///
    /// ! Gated on the evidence actually retrieved, ✗ on a judgement about the
    /// query. The corpus is asked whether it holds anything that accounts for
    /// the question, which is the only question that matters.
    ///
    /// ! Identifier queries are NEVER gated. Invariant 4 says a named
    /// regulation must not be lost, and it outranks this check: a bare
    /// "PP 26 tahun 2009" carries almost no semantic or lexical signal and
    /// would be rejected here on both halves.
    async fn domain_gate(
        &self,
        query: &str,
        (sparse, dense): (&[store::Scored], &[store::Scored]),
        exact_matches: &[ExactMatch],
        top_cluster: f32,
        progress: &mut Vec<String>,
    ) -> Result<Option<SearchResponse>, PipelineError> {
        if !exact_matches.is_empty() {
            return Ok(None);
        }
        let sample: Vec<String> = sparse
            .iter()
            .take(self.cfg.gate_sample)
            .map(|s| s.id.clone())
            .collect();
        let bodies: Vec<String> = self
            .ops
            .chunks_by_id(&sample)
            .await?
            .into_iter()
            .map(|r| r.body)
            .collect();
        if let Some(name) = self.foreign_unanswered_in(query, dense).await? {
            progress.push(format!(
                "domain gate: the query names {name}, and no retrieved text does"
            ));
            let mut empty = SearchResponse::no_matching_domain(query, std::mem::take(progress));
            empty.hint = Some(format!(
                "the question names {name}, a jurisdiction this corpus does not cover · check list_domains for what this engine covers"
            ));
            empty.token_estimate = empty.estimate_tokens();
            return Ok(Some(empty));
        }
        let lexical = self.vectorizer.evidence(query, &bodies);
        progress.push(format!(
            "domain gate: lexical {lexical:.3} (floor {:.2}), centroid {top_cluster:.3} (floor {:.2})",
            self.cfg.domain_lexical_floor, self.cfg.domain_floor
        ));
        let nearest = dense.iter().map(|s| s.score).reduce(f32::max);
        if let (Some(floor), Some(at)) = (self.cfg.chunk_floor, nearest) {
            progress.push(format!(
                "domain gate: nearest chunk {at:.3} (floor {floor:.2})"
            ));
        }
        if lexical >= self.cfg.domain_lexical_floor && self.cfg.near(top_cluster, nearest) {
            return Ok(None);
        }
        let mut empty = SearchResponse::no_matching_domain(query, std::mem::take(progress));
        // One literal · a `\` + newline only folds cleanly with LF endings,
        // and this message is read by a person.
        // ! The half that failed, ✗ always the lexical one: a question whose terms the
        // documents held at 68% was refused for its centroid (0.519 under 0.52), and the
        // hint said "only 68%" (hk014, 2026-12-09).
        let why = if lexical < self.cfg.domain_lexical_floor {
            format!(
                "the best matching documents account for only {:.0}% of its distinctive terms",
                lexical * 100.0
            )
        } else {
            format!(
                "its nearest topic cluster lies at {top_cluster:.3}, under this corpus's floor of {:.2}",
                self.cfg.domain_floor
            )
        };
        // ! Says what to do next: the gate reads `query` alone, and agents answered a refusal by
        // sending the same query again (6 of 7, 2026-12-23) while the rewording beside it,
        // sent as the query, was served with the labelled provision in the top 10 every time.
        empty.hint = Some(format!(
            "this corpus does not appear to cover the question · {why} · the same query is refused again: if the question is about law, send a sentence in the words the law would use as `query` (a rewording), else check list_domains for what this engine covers"
        ));
        empty.token_estimate = empty.estimate_tokens();
        Ok(Some(empty))
    }

    /// Scan the probed clusters in batches of `CLUSTER_BATCH`.
    ///
    /// ! This loop is **not** the OOM guarantee, though it was documented as one.
    /// The store returns `(id, score)` rows under a `LIMIT`, so no shape of this
    /// loop puts a cluster in this process — measured peak RSS is flat across
    /// `cluster_batch` (`docs/operations/HARDWARE.md` §5). What the loop decides is how
    /// many round trips the dense arm costs.
    ///
    /// ! `cluster_batch` is validated at startup, so the chunk size here cannot
    /// be zero and the loop cannot spin.
    async fn dense_arm(
        &self,
        qvec: &[f32],
        probed: &[(i32, f32)],
    ) -> Result<Vec<store::Scored>, PipelineError> {
        let batch = self.cfg.cluster_batch.max(1);
        let ids: Vec<i32> = probed.iter().map(|(id, _)| *id).collect();
        // ! One call over every probed cluster: a shortlist is a share of them together, and
        // read apart, the nearest clusters would get no more of it than the farthest.
        if self.cfg.dense_shortlist > 0 {
            let per_cluster = i64::try_from(self.cfg.dense_shortlist).unwrap_or(i64::MAX);
            return Ok(self
                .ops
                .nearest_in_clusters(&ids, qvec, self.cfg.per_arm_k, per_cluster)
                .await?);
        }
        let mut dense: Vec<store::Scored> = Vec::new();
        for window in ids.chunks(batch) {
            // ! per_cluster_k × the window, ✗ per_cluster_k. The store applies
            // ONE limit across the whole window, so the per-cluster figure
            // would make a batch of 5 yield a fifth of the rows five separate
            // calls yield.
            //
            // ! At the shipped defaults that is invisible — per_arm_k equals
            // per_cluster_k, so both spellings truncate to the same true top 20
            // (verified against the corpus: identical ids and scores). It bites
            // the moment PER_ARM_K > PER_CLUSTER_K, where the unscaled version
            // hands back fewer candidates than per_arm_k asked for and a memory
            // knob silently becomes a recall knob. Scaling is also strictly
            // better than the sequential loop there: one window returns the true
            // top k×m, where five separate calls return a per-cluster quota.
            let k = self.cfg.per_cluster_k * i64::try_from(window.len()).unwrap_or(1);
            dense.extend(self.ops.dense_in_clusters(window, qvec, k).await?);
        }
        dense.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        dense.truncate(usize::try_from(self.cfg.per_arm_k).unwrap_or(20));
        Ok(dense)
    }

    /// Global identifier lookup · never gated by cluster selection.
    ///
    /// ! Returns the chunks the query NAMED (`ROADMAP.md` Stage 1): the article when
    /// one is named, else the named regulation's chunks best matching the query, each
    /// narrowed by the tier and region the user typed (`SearchOps::named`). Until
    /// v0.1.0 this returned the regulation's first five chunks, its preamble, and kept
    /// them out of the ranking: a query naming Pasal 14 was ranked on meaning alone,
    /// and its article came first 31% of the time.
    #[allow(clippy::too_many_lines)]
    async fn exact_arm(
        &self,
        query: &str,
        qvec: &[f32],
        progress: &mut Vec<String>,
    ) -> Result<Vec<ExactMatch>, PipelineError> {
        let mut out: Vec<ExactMatch> = Vec::new();
        for id in identifier::extract(query) {
            let types = id
                .reg_type
                .map(identifier::type_variants)
                .unwrap_or_default();
            let named = store::NamedRef {
                types: &types,
                number: &id.number,
                year: id.year,
                region: &id.region,
                article: id.article.as_deref(),
            };
            let k = i64::try_from(self.cfg.named_chunks).unwrap_or(5);
            let mut hits = self.ops.named(&named, qvec, k).await?;
            // ! Operative text before an annex of the same article, by the corpus's own
            // structural ladder; stable, so distance to the query orders within each.
            // The explanation of `Pasal 6` is also stored as `Pasal 6`, and was the chunk
            // promoted to rank 1 for 2 of 51 named-article queries (`ROADMAP.md`).
            let vocab = &self.cfg.vocabulary;
            let structural = |h: &store::ExactHit| {
                engine::factors::structural(
                    &engine::Facets {
                        article: h.article.as_deref(),
                        chapter: h.chapter.as_deref(),
                        ..engine::Facets::default()
                    },
                    vocab,
                )
            };
            hits.sort_by(|a, b| structural(b).total_cmp(&structural(a)));
            if let Some(first) = hits.first() {
                progress.push(format!(
                    "named {}: {} chunks (routing bypassed)",
                    first.matched_on,
                    hits.len()
                ));
            }
            for h in hits {
                if !out.iter().any(|e| e.id == h.id) {
                    out.push(ExactMatch {
                        id: h.id,
                        matched_on: h.matched_on,
                    });
                }
            }
        }
        // Every other language's named article (`articles.rs`): looked up by its
        // designation, nearest the query first, after the regulations named above.
        match self.cited(query).await {
            Ok(hits) if !hits.is_empty() => {
                progress.push(format!(
                    "cited {}: {} chunks (routing bypassed)",
                    hits[0].matched_on,
                    hits.len()
                ));
                for h in hits {
                    if !out.iter().any(|e| e.id == h.id) {
                        out.push(ExactMatch {
                            id: h.id,
                            matched_on: format!("{CITED}{}", h.matched_on),
                        });
                    }
                }
            }
            Ok(_) => {}
            Err(e) => progress.push(format!("citation lookup: skipped, {e}")),
        }
        if let Some(forms) = &self.cfg.article_forms {
            let keys = forms.designations(query);
            if !keys.is_empty() {
                let k = i64::try_from(self.cfg.named_article_chunks).unwrap_or(2);
                // ! A failed lookup (a statement timeout on a cold disk) drops the lookup,
                // ✗ the search: the arms below still answer the question on its meaning.
                let (words, cjk) = crate::articles::title_terms(query);
                let hits = match self
                    .ops
                    .named_articles(
                        &keys,
                        &words,
                        &cjk,
                        qvec,
                        k,
                        self.cfg.named_article_pool,
                        self.cfg.named_article_cap,
                    )
                    .await
                {
                    Ok(h) => h,
                    Err(e) => {
                        progress.push(format!("named article {}: skipped, {e}", keys.join(", ")));
                        Vec::new()
                    }
                };
                progress.push(if hits.is_empty() {
                    format!(
                        "named article {}: none under a matching title",
                        keys.join(", ")
                    )
                } else {
                    format!(
                        "named article {}: {} chunks (routing bypassed)",
                        keys.join(", "),
                        hits.len()
                    )
                });
                for h in hits {
                    if !out.iter().any(|e| e.id == h.id) {
                        out.push(ExactMatch {
                            id: h.id,
                            matched_on: h.matched_on,
                        });
                    }
                }
            }
        }
        Ok(out)
    }

    /// Put the chunks the query named first, in the order `exact_arm` ranked them.
    ///
    /// ! A user who typed "Pasal 14 PP 26/2009" asked for that clause. Ranking it on
    /// meaning, as one candidate among sixty, is how it came back fourth. A named chunk
    /// the arms never retrieved is fetched and placed with the pool's top relevance.
    async fn promote_named<'a>(
        &self,
        ranked: &mut Vec<Candidate<'a>>,
        named: &[ExactMatch],
        progress: &mut Vec<String>,
    ) -> Result<(), PipelineError> {
        if named.is_empty() {
            return Ok(());
        }
        let missing: Vec<String> = named
            .iter()
            .filter(|n| !ranked.iter().any(|c| c.row.id == n.id))
            .map(|n| n.id.clone())
            .collect();
        let fetched = if missing.is_empty() {
            Vec::new()
        } else {
            self.ops.chunks_by_id(&missing).await?
        };
        let top = ranked.first().map_or(1.0, |c| c.relevance);
        let mut front: Vec<Candidate<'a>> = Vec::new();
        for n in named {
            if let Some(pos) = ranked.iter().position(|c| c.row.id == n.id) {
                front.push(ranked.remove(pos));
            } else if let Some(row) = fetched.iter().find(|r| r.id == n.id) {
                front.push(Candidate {
                    row: std::borrow::Cow::Owned(row.clone()),
                    relevance: top,
                    expanded_from: None,
                });
            }
        }
        progress.push(format!(
            "named reference: {} chunks ranked first",
            front.len()
        ));
        front.append(ranked);
        *ranked = front;
        Ok(())
    }

    /// The articles of its own law each ranked chunk names (`refers_to`), up to the knob.
    async fn references_of(
        &self,
        ranked: &[Candidate<'_>],
    ) -> Result<std::collections::HashMap<String, Vec<(String, Option<String>)>>, PipelineError>
    {
        let ids: Vec<String> = ranked.iter().map(|c| c.row.id.clone()).collect();
        Ok(self.ops.references(&ids, self.cfg.refers_to_max).await?)
    }

    /// Render the surviving candidates as the wire contract.
    ///
    /// ! Takes candidates already paired with their metadata and already cut
    /// to `top_k`. Building a `SearchResult` for the whole pool would compute
    /// a snippet for every candidate and throw most of them away.
    fn to_results(
        &self,
        ranked: &[Candidate<'_>],
        dense: &[store::Scored],
        sparse: &[store::Scored],
        currency: &std::collections::HashMap<String, store::Currency>,
        refs: &std::collections::HashMap<String, Vec<(String, Option<String>)>>,
    ) -> Vec<SearchResult> {
        let score_in = |arm: &[store::Scored], id: &str| {
            arm.iter().find(|s| s.id == id).map_or(0.0, |s| s.score)
        };
        // ! The document once, on its first result: 51 results to a query
        // repeated it for 1,250 of its 2,600 tokens (2026-12-19, 30 advisory questions).
        let mut described = std::collections::HashSet::new();
        ranked
            .iter()
            .map(|c| {
                let row = &c.row;
                let first_of_its_law = described.insert(row.doc_id.as_str());
                SearchResult {
                    id: row.id.clone(),
                    snippet: snippet(&row.body, self.cfg.snippet_chars),
                    score: c.relevance,
                    scores: ComponentScores {
                        dense: score_in(dense, &row.id),
                        bm25: score_in(sparse, &row.id),
                    },
                    source: Source {
                        title: title_of(row),
                        jurisdiction: self.cfg.country.clone(),
                        document: if first_of_its_law {
                            document_of(row)
                        } else {
                            None
                        },
                        citation: row.identifier.clone().filter(|i| !i.trim().is_empty()),
                        page: row.page.clone(),
                        // ! Straight from ingest. Never synthesised (invariant 8).
                        url: row.source_url.clone(),
                        locator: Locator {
                            page: None,
                            section: locator_of(row),
                        },
                    },
                    expanded_from: c.expanded_from.clone(),
                    currency: currency
                        .get(&row.id)
                        .filter(|x| x.is_noteworthy())
                        .map(|x| {
                            contract::Currency::capped(
                                x.status.clone(),
                                x.revoked_by.iter().map(|d| d.title.clone()).collect(),
                                x.amended_by.iter().map(|d| d.title.clone()).collect(),
                            )
                            .with_read(
                                x.revoked_by
                                    .iter()
                                    .chain(&x.amended_by)
                                    .filter_map(|d| {
                                        d.read.as_ref().map(|id| contract::Reference {
                                            id: id.clone(),
                                            citation: Some(d.doc_id.clone()),
                                        })
                                    })
                                    .collect(),
                            )
                        }),
                    // Set by the multi-domain merge (`domains::merge`), ✗ here.
                    domain: None,
                    refers_to: refs
                        .get(&row.id)
                        .map(|v| {
                            v.iter()
                                .map(|(id, citation)| contract::Reference {
                                    id: id.clone(),
                                    citation: citation.clone(),
                                })
                                .collect()
                        })
                        .unwrap_or_default(),
                }
            })
            .collect()
    }

    fn assemble(&self, parts: Assembly<'_>) -> SearchResponse {
        let Assembly {
            query,
            probed,
            top_cluster,
            results,
            scored,
            exact_matches,
            progress,
            applied,
        } = parts;
        let citations: Vec<Citation> = citation_block(&results);
        let incomplete = results.iter().filter(|r| r.source.url.is_none()).count();
        let summary_payload = SummaryPayload {
            snippets: results.iter().map(|r| r.snippet.clone()).collect(),
            sources: citations.iter().map(|c| c.text.clone()).collect(),
            coverage: format!(
                "{} results from {probed} of {} clusters",
                results.len(),
                self.leaves
            ),
        };
        let results_len = results.len();
        let top_score = results.first().map_or(0.0, |r| r.score);
        let confidence = match trust_from(true, results.len(), top_score) {
            Trust::High => Confidence::High,
            Trust::Medium => Confidence::Medium,
            Trust::Low => Confidence::Low,
            Trust::None => Confidence::None,
        };
        // ! Not said of a corpus with a `chunk_floor`: its centroid lies far from every question.
        let weak = self.cfg.chunk_floor.is_none() && !self.cfg.near(top_cluster, None);
        let mut notes: Vec<String> = Vec::new();
        // ! The caller asked for an arm this corpus measures at 0.0%. Serve it
        // and say so -- silently returning weak results from a mode we know is
        // empty would be the dishonest option (`TOOL_SURFACE.md` §3).
        if applied.mode.is_measured_empty() {
            notes.push(
                "mode=semantic uses the dense arm alone, which scores 0.0% Recall@5 on                  this corpus and ships at weight 0.0 · use hybrid or keyword for results                  that reflect what was measured"
                    .into(),
            );
        }
        if applied.experimental {
            notes.push(
                "experimental: factor_weights were supplied by the caller rather than                  fitted · the effective weights are in `applied` so this ranking can be                  reproduced"
                    .into(),
            );
        }
        if weak {
            notes.push(format!(
                "weak domain match ({top_cluster:.3}) · the corpus may not cover \
                 this question · check the citations before relying on these results"
            ));
        }
        if incomplete > 0 {
            notes.push(format!(
                "{incomplete} of {} results have no source_url · this corpus was \
                     ingested without one · cite by title and locator, and treat the \
                     link as unavailable",
                results.len()
            ));
        }
        let hint = (!notes.is_empty()).then(|| notes.join(" · "));

        let mut resp = SearchResponse {
            success: true,
            op: "search_knowledge",
            query: query.to_owned(),
            detected_domain: Some(self.meta.id.clone()),
            // ! Measured, not asserted. This used to be a hardcoded 1.0, which
            // meant the engine reported total confidence in its domain for
            // "chocolate chip cookie recipe" as readily as for a real legal
            // question. It is now the similarity to the nearest probed
            // centroid — a number that is actually about this query.
            //
            // ! It is NOT yet the gate invariant 13 asks for, and pretending
            // otherwise would be worse than the honest gap. Measured over the
            // 50-case set in dev_tools/eval/, nearest-centroid similarity does not
            // separate in-domain from out-of-domain: "cara memperbaiki keran
            // air yang bocor di dapur" scores 0.7163, above the in-domain mean
            // of 0.6993, while the exact_ref query "PP 60/2014" sits at 0.4178.
            // The signal separates LANGUAGE, not domain. Until a gate exists
            // that actually discriminates, the engine reports what it knows
            // and flags a weak match rather than silently guessing.
            domain_confidence: top_cluster,
            clusters_probed: probed,
            results,
            citation_block: citations,
            summary_payload,
            exact_matches,
            confidence,
            progress,
            token_estimate: 0,
            // ! Was hardcoded `false` while `top_k` dropped candidates
            // silently, so a caller could not tell a complete answer from the
            // visible tenth of one.
            truncated: scored > results_len,
            applied: Some(applied),
            hint,
        };
        resp.token_estimate = resp.estimate_tokens();
        resp
    }

    /// Bounded read of one chunk · `read_chunk`: at most `max_chars` characters from
    /// character `offset`, and the chunk's length, so a reader can page on.
    ///
    /// ! A page, ✗ a raised cap. An agent read § 105 `ArbVG`, IRPR s. 2 and Cap. 112 s. 12
    /// up to the cap and no further, and the deciding sentence lay past it (the advisory
    /// pilot, 2026-12-17, `HUMAN.md` §6). Each call is still bounded; the agent asks for
    /// the next page only when it needs it.
    ///
    /// # Errors
    /// Database failure.
    pub async fn read_chunk(
        &self,
        id: &str,
        offset: usize,
        max_chars: usize,
    ) -> Result<Option<ChunkPage>, PipelineError> {
        let rows = self.ops.chunks_by_id(&[id.to_owned()]).await?;
        Ok(rows
            .into_iter()
            .next()
            .map(|row| page(row, offset, max_chars)))
    }

    /// The passage the provision of chunk `id` goes on in (`next_part`), if any.
    ///
    /// # Errors
    /// Database failure.
    pub async fn next_part(&self, id: &str) -> Result<Option<String>, PipelineError> {
        Ok(self.ops.next_part(id).await?)
    }

    /// The passages that refer to chunk `id` (`referred_to_by`), and how many do in all.
    ///
    /// # Errors
    /// Database failure.
    pub async fn referring(&self, id: &str) -> Result<(Vec<store::Referrer>, i64), PipelineError> {
        Ok(self.ops.referring(id, self.cfg.referred_by_max).await?)
    }

    /// Provenance bundle for result ids · `get_provenance`.
    ///
    /// # Errors
    /// Database failure.
    pub async fn provenance(&self, ids: &[String]) -> Result<Vec<store::ChunkRow>, PipelineError> {
        Ok(self.ops.chunks_by_id(ids).await?)
    }
}

/// One page of a chunk's text (`Pipeline::read_chunk`).
#[derive(Debug, Clone)]
pub struct ChunkPage {
    pub row: store::ChunkRow,
    /// The page: at most the cap, from `offset`.
    pub body: String,
    /// The character the page starts at.
    pub offset: usize,
    /// The chunk's whole length, in characters.
    pub total_chars: usize,
    /// Where the next page starts; `None` when this page reaches the end.
    pub next_offset: Option<usize>,
}

impl ChunkPage {
    /// Where the passage is from, as `read_chunk` says it: a result's `citation` and `page`
    /// beside the title and the link.
    ///
    /// ! An agent cites what it has read. Without the citation it had to remember which id
    /// was which: 133 of 133 reads in 60 messages carried none (`HUMAN.md` §11).
    #[must_use]
    pub fn source(&self) -> serde_json::Value {
        let mut source = serde_json::json!({
            "title": self.row.source_title,
            "url": self.row.source_url,
        });
        let given = |v: &Option<String>| v.clone().filter(|x| !x.trim().is_empty());
        // Absent, ✗ null, where ingestion recorded none (invariant 8).
        for (key, value) in [
            ("citation", given(&self.row.identifier)),
            ("page", given(&self.row.page)),
        ] {
            if let Some(v) = value {
                source[key] = v.into();
            }
        }
        source
    }
}

/// `max_chars` characters of `row.body` from character `offset`.
fn page(row: store::ChunkRow, offset: usize, max_chars: usize) -> ChunkPage {
    let total_chars = row.body.chars().count();
    let offset = offset.min(total_chars);
    let body: String = row.body.chars().skip(offset).take(max_chars).collect();
    let end = offset + body.chars().count();
    ChunkPage {
        row,
        body,
        offset,
        total_chars,
        next_offset: (end < total_chars).then_some(end),
    }
}

/// What routing decided, for `explain_routing`.
#[derive(Debug, Clone)]
pub struct RouteExplain {
    /// `None` when the gate would refuse · the same value `search_knowledge`
    /// reports for this query, ✗ the corpus id unconditionally.
    pub domain: Option<String>,
    pub clusters_probed: Vec<i32>,
    /// How many of them, nearest first, `nearest_chunk` was looked for in.
    pub clusters_scanned: usize,
    pub cluster_scores: Vec<(i32, f32)>,
    pub total_clusters: usize,
    /// Both halves of the gate, with the thresholds they were compared to, so
    /// a refusal can be attributed to one of them rather than guessed at.
    pub lexical_evidence: f32,
    pub centroid_similarity: f32,
    /// The cosine of the nearest chunk in the probed clusters: what domain selection
    /// compares across corpora (`domains::gates`).
    pub nearest_chunk: f32,
    pub lexical_floor: f32,
    pub centroid_floor: f32,
    pub would_refuse: bool,
    /// The query holds one of this corpus's citations word for word (`Pipeline::cited`).
    pub cites: bool,
    /// The query names a regulation, so the gate is skipped (invariant 4).
    pub gate_bypassed: bool,
    pub identifiers: Vec<String>,
    pub provider: String,
}

#[derive(Debug, thiserror::Error)]
pub enum PipelineError {
    #[error(transparent)]
    Store(#[from] store::StoreError),

    #[error(transparent)]
    Embed(#[from] embed::EmbedError),

    /// The caller named an algorithm this engine does not serve.
    ///
    /// ! A request error, ✗ a startup one: the registry was valid, the name was
    /// not. It carries the full list so the `hint` can tell the agent what it
    /// may name instead.
    #[error(transparent)]
    Options(#[from] contract::ResolveError),
}

/// Why the engine would not start.
///
/// ! A separate type from [`store::StoreError`], and it exists because reusing
/// `CorpusMismatch` for a configuration fault produced the message
///
/// ```text
/// corpus was embedded with 'a corpus declaring no table for: authority,
/// structural' at 0 dims but this engine ... at 0 dims
/// ```
///
/// which is not what happened and sends the reader to the wrong file. A refusal
/// is the one message an operator reads under time pressure; `docs/operations/OPERATIONS.md`
/// asks every one of them to name the variable and the value.
#[derive(Debug, thiserror::Error)]
pub enum StartupError {
    #[error(transparent)]
    Store(#[from] store::StoreError),

    /// `corpus_meta.scoring_vocabulary` holds something this engine cannot score
    /// with.
    #[error(
        "the corpus declares a scoring vocabulary this engine cannot use \u{b7} {why} \u{b7} \
         it was written by Ravel from its profile, so the profile is where to fix it"
    )]
    CorpusVocabulary { why: String },

    /// A weight asks for a factor the live vocabulary has no table for.
    ///
    /// ! Fatal, and this is the whole reason a vocabulary is declared. A weight of
    /// 0.5 on a factor whose table is empty is not a small effect -- it is NO
    /// effect, and it is indistinguishable from a weight that was measured and
    /// found not to help. This project shipped that bug once already, with
    /// `topical` fitted at 0.25 against a column the engine never selected.
    #[error(
        "algorithm(s) {algorithms} weight {factors}, but the scoring vocabulary in use \
         ({from_where}) declares no table for {plural} \u{b7} every candidate would score 0.0 \
         and the weight would do nothing at all. Either set those weights to 0, or \
         declare the table -- in the corpus profile if Ravel built this corpus, \
         otherwise in VOCABULARY_PATH"
    )]
    FactorWithoutVocabulary {
        algorithms: String,
        factors: String,
        plural: &'static str,
        // ! Named `from_where`, ✗ `source`. thiserror treats a field called
        // `source` as the error's CAUSE and requires it to implement Error, so
        // the obvious name silently changes what the type means.
        from_where: &'static str,
    },
}

/// The most precise locator ingest recorded · never a placeholder.
fn locator_of(row: &store::ChunkRow) -> Option<String> {
    match (row.chapter.as_deref(), row.article.as_deref()) {
        (Some(c), Some(a)) if c != "N/A" && !c.is_empty() => Some(format!("{c} / {a}")),
        (_, Some(a)) if !a.is_empty() => Some(a.to_owned()),
        _ => None,
    }
}

/// The article the question names, first again after its rewordings voted.
///
/// ! `promote_named` puts it there in the question's own search, and a rewording seldom repeats
/// the number: "Menurut Pasal 116 Perda Ketapang Nomor 11 Tahun 2015 …" had the article 1st
/// alone and 6th with its rewording, behind five other regencies' copies (2026-12-26).
/// ! An article, ✗ a regulation named without one: which of its articles answers is what a
/// rewording is for.
fn named_first(
    mut fused: Vec<SearchResult>,
    query: &str,
    base: &SearchResponse,
) -> Vec<SearchResult> {
    let article = identifier::extract(query)
        .iter()
        .any(|i| i.article.is_some());
    let named = |id: &str| {
        base.exact_matches
            .iter()
            .any(|e| e.id == id && (article || e.matched_on.starts_with(CITED)))
    };
    let front: Vec<&str> = base
        .results
        .iter()
        .map(|r| r.id.as_str())
        .take_while(|id| named(id))
        .collect();
    // Stable: the others keep their order.
    fused.sort_by_key(|r| {
        front
            .iter()
            .position(|id| *id == r.id)
            .unwrap_or(front.len())
    });
    fused
}

/// Bounded preview · whitespace collapsed, cut on a word break, multibyte-safe.
/// Reciprocal rank fusion over whole replies: each list votes `1 / (k + rank)` for
/// every result it holds, the first list (the question itself) at full weight and each
/// later one (a rewording) times `later`. A result keeps the object of the first list
/// that returned it, so its snippet, scores and provenance are the original's when the
/// original found it.
///
/// `best_cosine`: that object's dense cosine becomes the highest any list gave it. A
/// person's words lie further from the law than a rewording does, so without it a chunk
/// both found carries a lower cosine than one only the rewording found.
///
/// ! Ties keep first-seen order, so the fused order is deterministic.
fn fuse_results(
    lists: &[Vec<SearchResult>],
    k: f32,
    later: f32,
    best_cosine: bool,
) -> Vec<SearchResult> {
    let mut order: Vec<SearchResult> = Vec::new();
    let mut score: Vec<f32> = Vec::new();
    for (n, list) in lists.iter().enumerate() {
        let weight = if n == 0 { 1.0 } else { later };
        for (rank, r) in list.iter().enumerate() {
            #[allow(clippy::cast_precision_loss)]
            let vote = weight / (k + (rank + 1) as f32);
            if let Some(at) = order.iter().position(|x| x.id == r.id) {
                score[at] += vote;
                if best_cosine {
                    order[at].scores.dense = order[at].scores.dense.max(r.scores.dense);
                }
            } else {
                order.push(r.clone());
                score.push(vote);
            }
        }
    }
    let mut idx: Vec<usize> = (0..order.len()).collect();
    idx.sort_by(|&a, &b| {
        score[b]
            .partial_cmp(&score[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    idx.into_iter().map(|i| order[i].clone()).collect()
}

/// The cosine of every result the dense arm did not return, from the distances the later
/// rounds read to order the tail (`Pipeline::later_rounds`).
///
/// ! 0 said "farthest of all" where it meant "never measured", and the merge of several
/// corpora believes it (`domains::merge`): since a corpus's own order is kept, one keyword
/// match held back every result behind it, near or not. Japan's Diet minutes at 0.755 came
/// after place 20, behind statutes at 0.56 (2026-12-25, `studies/merge_sim.py`).
/// ! Without later rounds (`DENSE_TAIL_FROM=0`) no distance is read, and 0 stays.
fn measured(results: &mut [SearchResult], distance: &std::collections::HashMap<String, f32>) {
    for r in results.iter_mut().filter(|r| r.scores.dense <= 0.0) {
        if let Some(d) = distance.get(&r.id) {
            r.scores.dense = 1.0 - d;
        }
    }
}

/// A result's title: `source_title` when it is one, else the law's own citation.
///
/// ! A `source_title` with no word in it is a file name or an edition timestamp
/// (`20261126T094539Z`, `es_boe`), ✗ a title; the same rule names a currency label's acts
/// (`store::SearchOps::currency`).
fn title_of(row: &store::ChunkRow) -> String {
    let wordy = row
        .source_title
        .chars()
        .collect::<Vec<_>>()
        .windows(3)
        .any(|w| w.iter().all(|c| c.is_alphabetic()));
    if wordy {
        return row.source_title.clone();
    }
    let cite = [
        row.regulation_type.as_deref(),
        row.regulation_number.as_deref(),
    ]
    .into_iter()
    .flatten()
    .collect::<Vec<_>>()
    .join(" ");
    if cite.trim().is_empty() {
        row.source_title.clone()
    } else {
        cite
    }
}

/// The document a row belongs to, each field as ingested; `None` when none was recorded.
fn document_of(row: &store::ChunkRow) -> Option<contract::Document> {
    let text = |v: &Option<String>| {
        v.as_ref()
            .map(|x| x.trim())
            .filter(|x| !x.is_empty())
            .map(str::to_owned)
    };
    contract::Document {
        title: text(&row.about),
        kind: text(&row.regulation_type),
        number: text(&row.regulation_number),
        year: row.year,
        issuer: text(&row.issuer),
        date: text(&row.effective_date),
    }
    .or_none()
}

fn snippet(body: &str, max_chars: usize) -> String {
    let flat = body.split_whitespace().collect::<Vec<_>>().join(" ");
    if flat.chars().count() <= max_chars {
        return flat;
    }
    let cut: String = flat.chars().take(max_chars).collect();
    let keep = match cut.rfind(char::is_whitespace) {
        Some(i) if i >= max_chars.saturating_mul(3) / 4 => &cut[..i],
        _ => cut.as_str(),
    };
    format!("{}…", keep.trim_end())
}

#[cfg(test)]
mod tests {
    use super::*;

    const GATE: &str = r#"{"centroid_floor": 0.52, "lexical_floor": 0.0, "margin": 0.02,
        "in_domain": 193, "out_of_domain": 46, "lowest_in_domain": 0.543,
        "off_topic_refused": 35, "auc": 0.987, "clusters": 846,
        "queries_sha256": "x", "calibrated_at": "2026-11-14T00:00:00+00:00"}"#;

    fn configured() -> Config {
        Config {
            domain_floor: 0.39,
            domain_lexical_floor: 0.40,
            ..Config::default()
        }
    }

    #[test]
    fn a_near_chunk_serves_only_where_the_corpus_has_a_floor_for_it() {
        // The poll tax: 0.377 from the Constitution's one centroid, 0.621 from the amendment.
        let mut cfg = Config::default();
        assert!(!cfg.near(0.377, Some(0.621)));
        cfg.chunk_floor = Some(0.55);
        assert!(cfg.near(0.377, Some(0.621)));
        assert!(!cfg.near(0.377, Some(0.549)));
        assert!(!cfg.near(0.377, None));
        assert!(cfg.near(0.52, None), "the centroid still serves alone");
    }

    #[test]
    fn a_corpus_calibrated_gate_replaces_the_configured_floors() {
        let mut cfg = configured();
        apply_corpus_gate(&mut cfg, Some(GATE), 846).expect("valid gate");
        assert!((cfg.domain_floor - 0.52).abs() < 1e-6);
        assert!(cfg.domain_lexical_floor.abs() < 1e-6);
    }

    #[test]
    fn a_gate_calibrated_on_other_clusters_is_not_used() {
        // ! The floor belongs to the clusters it was measured on. After a re-cluster it
        // is stale, and the configured floors serve until it is measured again.
        let mut cfg = configured();
        apply_corpus_gate(&mut cfg, Some(GATE), 2538).expect("stale is not an error");
        assert!((cfg.domain_floor - 0.39).abs() < 1e-6);
        assert!((cfg.domain_lexical_floor - 0.40).abs() < 1e-6);
    }

    #[test]
    fn a_corpus_without_a_gate_keeps_the_configuration() {
        let mut cfg = configured();
        apply_corpus_gate(&mut cfg, None, 846).expect("absent is supported");
        assert!((cfg.domain_floor - 0.39).abs() < 1e-6);
    }

    #[test]
    fn a_malformed_gate_stops_startup() {
        // ! Fatal, ✗ ignored: a declaration the engine cannot read is the same defect
        // class as a typo in configuration that silently does nothing.
        let mut cfg = configured();
        assert!(apply_corpus_gate(&mut cfg, Some(r#"{"centroid_floor": "high"}"#), 846).is_err());
        let bad = GATE.replace("0.52", "3.5");
        assert!(apply_corpus_gate(&mut cfg, Some(&bad), 846).is_err());
    }

    #[test]
    fn a_declared_jurisdiction_list_is_read_even_from_a_stale_gate() {
        let with = GATE.replacen('{', r#"{"foreign": ["Malaysia", "GDPR"], "#, 1);
        let mut cfg = configured();
        apply_corpus_gate(&mut cfg, Some(&with), 2538).expect("stale is not an error");
        assert_eq!(cfg.gate_foreign, vec!["malaysia", "gdpr"]);
    }

    #[test]
    fn a_foreign_jurisdiction_is_refused_only_when_no_retrieved_text_names_it() {
        let foreign = vec!["malaysia".to_owned(), "australia".to_owned()];
        let marriage =
            vec!["Perkawinan hanya diizinkan bila pria dan wanita berumur 19 tahun.".to_owned()];
        assert_eq!(
            foreign_unanswered("batas usia menikah di Malaysia", &marriage, &foreign, &[])
                .as_deref(),
            Some("malaysia")
        );
        // A treaty question: the corpus holds the treaty, and the treaty names the country.
        let treaty =
            vec!["Persetujuan Ekstradisi antara Republik Indonesia dan Australia".to_owned()];
        assert_eq!(
            foreign_unanswered(
                "ekstradisi Indonesia dengan Australia",
                &treaty,
                &foreign,
                &[]
            ),
            None
        );
        // Whole words only: "malaysian" is not "malaysia", and no list means no rule.
        assert_eq!(
            foreign_unanswered("hukum malaysian", &marriage, &foreign, &[]),
            None
        );
        assert_eq!(
            foreign_unanswered("hukum Malaysia", &marriage, &[], &[]),
            None
        );
    }

    #[test]
    fn a_name_without_word_breaks_is_found_and_a_served_one_lets_the_question_through() {
        let foreign = vec![
            "澳洲".to_owned(),
            "australia".to_owned(),
            "new zealand".to_owned(),
        ];
        let rent = vec!["出租人應於租賃關係存續中保持租賃物合於約定使用之狀態".to_owned()];
        assert_eq!(
            foreign_unanswered("在澳洲租房子,房東可以隨時漲房租嗎?", &rent, &foreign, &[])
                .as_deref(),
            Some("澳洲")
        );
        // A phrase is matched whole.
        assert_eq!(
            foreign_unanswered("work visa in New Zealand", &rent, &foreign, &[]).as_deref(),
            Some("new zealand")
        );
        // A comparison with a served jurisdiction is half answerable: not refused here.
        let served = vec!["united kingdom".to_owned(), "uk".to_owned()];
        assert_eq!(
            foreign_unanswered(
                "minimum wage in the UK and Australia",
                &rent,
                &foreign,
                &served
            ),
            None
        );
    }

    #[test]
    fn snippets_collapse_whitespace_and_stay_within_budget() {
        let s = snippet("Menimbang :\n\n  Mengingat :\n Menetapkan", 200);
        assert_eq!(s, "Menimbang : Mengingat : Menetapkan");
    }

    #[test]
    fn long_bodies_are_cut_on_a_word_break() {
        let body = "Wajib Pajak yang terlambat menyampaikan laporan dikenai sanksi";
        let s = snippet(body, 20);
        assert!(s.ends_with('…'), "{s}");
        assert!(s.starts_with("Wajib Pajak"), "{s}");
    }

    #[test]
    fn snippets_never_split_a_multibyte_character() {
        let body = "pératuran émbedding ünicode ✓ 日本語のテキスト";
        for n in 1..40 {
            let s = snippet(body, n);
            assert!(s.is_char_boundary(s.len()));
        }
    }

    #[test]
    fn the_tail_is_ordered_by_distance_and_the_top_is_kept() {
        let mk = |id: &str| Candidate {
            row: std::borrow::Cow::Owned(store::ChunkRow {
                id: id.into(),
                ..row(None, None)
            }),
            relevance: 0.0,
            expanded_from: None,
        };
        let mut ranked = vec![mk("a"), mk("b"), mk("c"), mk("d"), mk("e"), mk("f")];
        // `a` is far but kept; `d` and `f` have no distance and go last, in order.
        let distance: std::collections::HashMap<String, f32> = [
            ("a".to_owned(), 0.9),
            ("b".to_owned(), 0.8),
            ("c".to_owned(), 0.5),
            ("e".to_owned(), 0.2),
        ]
        .into_iter()
        .collect();
        Pipeline::order_tail(&mut ranked, 2, &distance);
        let ids: Vec<&str> = ranked.iter().map(|c| c.row.id.as_str()).collect();
        assert_eq!(ids, ["a", "b", "e", "c", "d", "f"]);
        // Nothing to order when the ranking is no longer than what is kept.
        Pipeline::order_tail(&mut ranked[..2], 2, &distance);
    }

    fn result(id: &str, snippet: &str) -> SearchResult {
        SearchResult {
            id: id.into(),
            snippet: snippet.into(),
            score: 0.0,
            scores: ComponentScores {
                dense: 0.0,
                bm25: 0.0,
            },
            source: Source {
                title: "t".into(),
                citation: None,
                jurisdiction: None,
                document: None,
                page: None,
                url: None,
                locator: Locator {
                    page: None,
                    section: None,
                },
            },
            expanded_from: None,
            currency: None,
            domain: None,
            refers_to: Vec::new(),
        }
    }

    #[test]
    fn a_result_only_the_words_found_reports_its_real_cosine() {
        let mut found = vec![
            result("words", "w"),
            result("near", "n"),
            result("none", "x"),
        ];
        found[1].scores.dense = 0.7;
        let distance = [("words".to_owned(), 0.4), ("near".to_owned(), 0.9)]
            .into_iter()
            .collect();
        measured(&mut found, &distance);
        let got: Vec<f32> = found.iter().map(|r| r.scores.dense).collect();
        // The dense arm's own score stands; one with no vector stays at 0.
        assert!((got[0] - 0.6).abs() < 1e-6 && (got[1] - 0.7).abs() < 1e-6);
        assert!(got[2].abs() < 1e-6);
    }

    #[test]
    fn rewordings_fuse_by_rank_and_agreement_wins() {
        let r = result;
        // `b` is second in both lists and first nowhere; agreement puts it first.
        let original = vec![r("a", "from the original"), r("b", "b"), r("c", "c")];
        let reworded = vec![r("d", "d"), r("b", "b again"), r("e", "e")];
        let lists = [original, reworded];
        let fused = fuse_results(&lists, 60.0, 1.0, false);
        let ids: Vec<&str> = fused.iter().map(|x| x.id.as_str()).collect();
        // `a` and `d` tie, as do `c` and `e`: first seen stays first.
        assert_eq!(ids, ["b", "a", "d", "c", "e"]);
        // The object kept is the first list's: the original's snippet survives.
        assert_eq!(fused[1].snippet, "from the original");
        // At half weight the question's own order leads and agreement still counts.
        let halved = fuse_results(&lists, 60.0, 0.5, false);
        let ids: Vec<&str> = halved.iter().map(|x| x.id.as_str()).collect();
        assert_eq!(ids, ["b", "a", "c", "d", "e"]);
        assert!(fuse_results(&[], 60.0, 1.0, false).is_empty());
        // The best cosine is kept only when asked, and never changes the order.
        let mut near = lists.clone();
        near[0][1].scores.dense = 0.4;
        near[1][1].scores.dense = 0.7;
        for (best, want) in [(false, 0.4), (true, 0.7)] {
            let f = fuse_results(&near, 60.0, 1.0, best);
            assert_eq!(f[0].id, "b");
            assert!((f[0].scores.dense - want).abs() < 1e-6);
        }
    }

    #[test]
    fn an_article_the_question_names_stays_first_after_its_rewordings() {
        let r = result;
        let mut base = SearchResponse::no_matching_domain("q", Vec::new());
        base.results = vec![r("pasal116", "p"), r("copy1", "c"), r("copy2", "c")];
        let exact = |on: &str| {
            vec![ExactMatch {
                id: "pasal116".into(),
                matched_on: on.to_owned(),
            }]
        };
        base.exact_matches = exact("PERATURAN DAERAH KABUPATEN 11/2015 Pasal 116");
        let first = |query: &str, base: &SearchResponse| {
            let fused = vec![r("copy1", "c"), r("copy2", "c"), r("pasal116", "p")];
            let ids: Vec<String> = named_first(fused, query, base)
                .into_iter()
                .map(|x| x.id)
                .collect();
            ids
        };
        let named = "Menurut Pasal 116 Perda Ketapang Nomor 11 Tahun 2015, apa itu pembongkaran?";
        assert_eq!(first(named, &base), ["pasal116", "copy1", "copy2"]);
        // A regulation without an article: the rewordings order its articles.
        let whole = "Apa isi Perda Ketapang Nomor 11 Tahun 2015?";
        assert_eq!(first(whole, &base)[0], "copy1");
        // A citation of any other country.
        base.exact_matches = exact(&format!("{CITED}Cap. 571 s. 270"));
        assert_eq!(first("what does Cap. 571 s. 270 say", &base)[0], "pasal116");
    }

    #[test]
    fn a_revoker_is_lifted_above_what_it_revoked_and_a_cycle_ends() {
        let mk = |id: &str| Candidate {
            row: std::borrow::Cow::Owned(store::ChunkRow {
                id: id.into(),
                ..row(None, None)
            }),
            relevance: 0.0,
            expanded_from: None,
        };
        let cur = |doc: &str, by: &[&str]| store::Currency {
            doc_id: doc.into(),
            status: if by.is_empty() {
                "none_known"
            } else {
                "revoked"
            }
            .into(),
            revoked_by: by
                .iter()
                .map(|d| store::Cited {
                    doc_id: (*d).into(),
                    title: String::new(),
                    read: None,
                })
                .collect(),
            amended_by: Vec::new(),
        };
        // old (revoked by mid, revoked by new) ranks first; both revokers sank.
        let currency: std::collections::HashMap<String, store::Currency> = [
            ("old".to_owned(), cur("D_old", &["D_mid"])),
            ("x".to_owned(), cur("D_x", &[])),
            ("mid".to_owned(), cur("D_mid", &["D_new"])),
            ("new".to_owned(), cur("D_new", &[])),
        ]
        .into_iter()
        .collect();
        let mut ranked = vec![mk("old"), mk("x"), mk("mid"), mk("new")];
        let mut progress = Vec::new();
        Pipeline::lift_revokers(&mut ranked, &currency, &mut progress);
        let ids: Vec<&str> = ranked.iter().map(|c| c.row.id.as_str()).collect();
        assert_eq!(
            ids,
            ["new", "mid", "old", "x"],
            "the whole chain, nothing dropped"
        );

        // A cycle (a revokes b revokes a is excluded as mutual; a 3-cycle is not) ends.
        let cycle: std::collections::HashMap<String, store::Currency> = [
            ("a".to_owned(), cur("A", &["B"])),
            ("b".to_owned(), cur("B", &["C"])),
            ("c".to_owned(), cur("C", &["A"])),
        ]
        .into_iter()
        .collect();
        let mut ranked = vec![mk("a"), mk("b"), mk("c")];
        Pipeline::lift_revokers(&mut ranked, &cycle, &mut progress);
        assert_eq!(ranked.len(), 3);
    }

    #[test]
    fn a_long_chunk_reads_in_pages_that_join_back_to_the_whole() {
        let mut r = row(None, None);
        r.body = "abcdefghij".repeat(3) + "ü";
        let first = page(r.clone(), 0, 12);
        assert_eq!(
            (first.body.as_str(), first.next_offset),
            ("abcdefghijab", Some(12))
        );
        assert_eq!(first.total_chars, 31);
        let second = page(r.clone(), 12, 12);
        let last = page(r.clone(), 24, 12);
        assert_eq!(last.next_offset, None, "the last page says it is the last");
        assert_eq!(first.body + &second.body + &last.body, r.body);
        // ! Past the end is an empty page, ✗ an error: an agent may ask once too often.
        let past = page(r, 99, 12);
        assert_eq!(
            (past.body.as_str(), past.offset, past.next_offset),
            ("", 31, None)
        );
    }

    #[test]
    fn a_read_names_the_provision_and_omits_what_was_not_recorded() {
        let read = page(
            store::ChunkRow {
                identifier: Some("§ 39 Gewerbeordnung 1994".into()),
                page: Some("https://ris.example/39".into()),
                source_url: Some("https://ris.example/39.xml".into()),
                ..row(None, None)
            },
            0,
            100,
        );
        assert_eq!(
            read.source(),
            serde_json::json!({
                "title": "t",
                "citation": "§ 39 Gewerbeordnung 1994",
                "page": "https://ris.example/39",
                "url": "https://ris.example/39.xml",
            })
        );
        let bare = page(row(None, None), 0, 100).source();
        assert!(bare.get("citation").is_none() && bare.get("page").is_none());
    }

    fn row(chapter: Option<&str>, article: Option<&str>) -> store::ChunkRow {
        store::ChunkRow {
            id: "c1".into(),
            body: "x".into(),
            source_title: "t".into(),
            source_url: None,
            chapter: chapter.map(Into::into),
            article: article.map(Into::into),
            regulation_type: None,
            regulation_number: None,
            year: None,
            about: None,
            truncated_at_source: false,
            cluster_id: None,
            doc_id: "d".into(),
            identifier: None,
            page: None,
            issuer: None,
            effective_date: None,
        }
    }

    #[test]
    fn locators_prefer_chapter_and_article_together() {
        assert_eq!(
            locator_of(&row(Some("BAB I"), Some("Pasal 1"))).as_deref(),
            Some("BAB I / Pasal 1")
        );
    }

    #[test]
    fn the_placeholder_chapter_is_not_treated_as_a_locator() {
        // ! 45,000 rows in this corpus have chapter = 'N/A'. Rendering that as
        // provenance would be inventing an address that does not exist.
        assert_eq!(
            locator_of(&row(Some("N/A"), Some("Pembukaan"))).as_deref(),
            Some("Pembukaan")
        );
    }

    #[test]
    fn a_row_with_nothing_recorded_has_no_locator() {
        assert!(locator_of(&row(None, None)).is_none());
        assert!(locator_of(&row(Some("N/A"), Some(""))).is_none());
    }
}

// ---------------------------------------------------------------------------
// Live pipeline tests · the whole engine, no embedding server, no GPU.
//
// ! These need the FIXTURE corpus, not the real one:
//
//     DATABASE_URL="host=... dbname=vera_fx ..." python dev_tools/fixtures/seed.py
//     VERA_FX_DSN="host=... dbname=vera_fx ..." cargo test -p vera-mcp -- --ignored
//
// The fixture's dense vectors are a pure function of (theme, body)
// (`dev_tools/fixtures/seed.py`), so `FixtureProvider` below reproduces them
// exactly and the STARTUP CANARY PASSES FOR REAL rather than being bypassed. A
// test constructor that skipped the canary would be a hole in invariant 3, and
// these tests exist partly to prove the canary works.
//
// ! What these do NOT test is retrieval quality. The vectors are derived from
// hashes and say nothing about meaning; `dev_tools/eval/harness/e2e.py` is the only
// thing that scores that. These test MECHANICS -- that options are honoured,
// that the pool is built and cut in the right order, that factors reorder
// rather than filter, and that the contract comes back whole.
// ---------------------------------------------------------------------------
#[cfg(test)]
mod live {
    use super::*;
    use std::collections::HashMap;

    const DIM: usize = 1024;
    const FIXTURE_MODEL: &str = "qwen/qwen3-embedding-0.6b";

    fn dsn() -> String {
        std::env::var("VERA_FX_DSN").expect("set VERA_FX_DSN to the fixture database")
    }

    /// Reproduces `dev_tools/fixtures/seed.py::dense_for`.
    ///
    /// ! Pinned to the Python by `the_provider_reproduces_the_stored_vectors`,
    /// which is the canary in miniature. Two implementations of one formula
    /// drift silently otherwise.
    struct FixtureProvider {
        /// body text -> theme, read from `seed.dense.json`.
        themes: HashMap<String, String>,
        theme_share: f32,
    }

    impl FixtureProvider {
        fn load() -> Self {
            let path = concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../dev_tools/fixtures/seed.dense.json"
            );
            let raw = std::fs::read_to_string(path)
                .unwrap_or_else(|e| panic!("run dev_tools/fixtures/seed.py first · {path}: {e}"));
            let v: serde_json::Value = serde_json::from_str(&raw).expect("seed.dense.json");
            let themes = v["bodies"]
                .as_object()
                .expect("bodies")
                .iter()
                .map(|(k, t)| (k.clone(), t.as_str().unwrap_or_default().to_owned()))
                .collect();
            #[allow(clippy::cast_possible_truncation)]
            let theme_share = v["theme_share"].as_f64().unwrap_or(0.95) as f32;
            Self {
                themes,
                theme_share,
            }
        }

        fn unit_of(text: &str) -> Vec<f32> {
            Self::normalize(embed::StubProvider::vector_for(text, DIM))
        }

        fn normalize(mut v: Vec<f32>) -> Vec<f32> {
            let n = v
                .iter()
                .map(|x| x * x)
                .sum::<f32>()
                .sqrt()
                .max(f32::EPSILON);
            for x in &mut v {
                *x /= n;
            }
            v
        }

        /// The vector for a known body · exactly what ingestion stored.
        fn dense_for(&self, theme: &str, body: &str) -> Vec<f32> {
            let t = Self::unit_of(theme);
            let b = Self::unit_of(body);
            let s = self.theme_share;
            Self::normalize(
                t.iter()
                    .zip(&b)
                    .map(|(ti, bi)| s * ti + (1.0 - s) * bi)
                    .collect(),
            )
        }

        /// The themes this fixture holds, so a test can aim at a cluster.
        fn theme_names(&self) -> Vec<String> {
            let mut t: Vec<String> = self.themes.values().cloned().collect();
            t.sort();
            t.dedup();
            t
        }
    }

    #[async_trait::async_trait]
    impl embed::EmbeddingProvider for FixtureProvider {
        async fn embed_query(&self, text: &str) -> Result<Vec<f32>, embed::EmbedError> {
            // A stored body: reproduce ingestion exactly. This is the path the
            // startup canary takes.
            if let Some(theme) = self.themes.get(text) {
                return Ok(self.dense_for(theme, text));
            }
            // A query: route by a theme word when one is present, so a test can
            // aim at a cluster deliberately. Otherwise an arbitrary direction,
            // which is honest -- a hash-based fixture has no semantics.
            for theme in self.theme_names() {
                if text.to_lowercase().contains(&theme) {
                    return Ok(Self::unit_of(&theme));
                }
            }
            Ok(Self::unit_of(text))
        }

        fn describe(&self) -> String {
            format!("fixture(dim={DIM}, bodies={})", self.themes.len())
        }
    }

    async fn pipeline(cfg: Config) -> Pipeline {
        let ops = SearchOps::new(store::connect(&dsn(), 4, 15_000).expect("pool"));
        let vocab = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../dev_tools/fixtures/seed.bm25.json"
        );
        let vectorizer = QueryVectorizer::load(std::path::Path::new(vocab)).expect("vocab");
        Pipeline::new(
            ops,
            Arc::new(FixtureProvider::load()),
            vectorizer,
            FIXTURE_MODEL,
            cfg,
        )
        .await
        .expect("pipeline · did the canary fail?")
    }

    /// Floors off, so the domain gate cannot swallow a mechanics test. The gate
    /// has its own tests below, which use the real floors.
    fn open_cfg() -> Config {
        Config {
            domain_floor: -1.0,
            domain_lexical_floor: -1.0,
            ..Config::default()
        }
    }

    fn no_factors() -> contract::FactorWeights {
        contract::FactorWeights {
            relevance_floor: 0.0,
            authority: 0.0,
            structural: 0.0,
            temporal: 0.0,
            completeness: 0.0,
            topical: 0.0,
        }
    }

    #[tokio::test]
    #[ignore = "needs the fixture corpus · VERA_FX_DSN"]
    async fn domains_sharing_one_connection_each_read_their_own_schema() {
        // ! One connection, two schemas, read in turn: a checkout that did not set its
        // path would answer from the schema the connection last served. The second
        // schema holds an empty `corpus_meta`, so reading the wrong one is visible.
        let admin = store::connect(&dsn(), 1, 0).expect("pool");
        admin
            .get()
            .await
            .expect("connection")
            .batch_execute(
                "CREATE SCHEMA IF NOT EXISTS fx_other;
                 CREATE TABLE IF NOT EXISTS fx_other.corpus_meta (LIKE public.corpus_meta)",
            )
            .await
            .expect("second schema");
        let pool = store::connect(&dsn(), 1, 15_000).expect("pool");
        let home = SearchOps::in_schema(pool.clone(), None).expect("home");
        let other = SearchOps::in_schema(pool, Some("fx_other")).expect("other");
        for _ in 0..2 {
            assert!(home.corpus_meta().await.is_ok(), "the fixture's own schema");
            assert!(
                matches!(other.corpus_meta().await, Err(store::StoreError::NoCorpus)),
                "the empty schema, ✗ the one the connection served before"
            );
        }
        assert!(
            SearchOps::in_schema(store::connect(&dsn(), 1, 0).expect("pool"), Some("a b")).is_err()
        );
    }

    #[tokio::test]
    #[ignore = "needs the fixture corpus · VERA_FX_DSN"]
    async fn the_provider_reproduces_the_stored_vectors() {
        // ! The canary in miniature, and the reason every test below can run
        // without a GPU. If seed.py's formula and FixtureProvider's ever
        // diverge, this fails first and names the drift.
        let ops = SearchOps::new(store::connect(&dsn(), 2, 15_000).expect("pool"));
        let (id, body, stored) = ops.canary_sample().await.expect("canary sample");
        let p = FixtureProvider::load();
        let fresh = embed::EmbeddingProvider::embed_query(&p, &body)
            .await
            .expect("embed");
        let got = cosine(&fresh, &stored);
        assert!(got >= 0.999, "chunk {id} round-tripped at {got:.6}");
    }

    #[tokio::test]
    #[ignore = "needs the fixture corpus · VERA_FX_DSN"]
    async fn a_search_returns_a_whole_contract() {
        let p = pipeline(open_cfg()).await;
        let r = p
            .search_with("kelas jalan", &contract::SearchOptions::default())
            .await
            .expect("search");

        assert!(r.success);
        assert_eq!(r.op, "search_knowledge");
        assert!(!r.results.is_empty(), "fixture should match 'kelas jalan'");
        assert!(r.token_estimate > 0, "an unset estimate is a broken budget");
        assert!(
            !r.progress.is_empty(),
            "progress is how routing is auditable"
        );
        for res in &r.results {
            assert!(!res.id.is_empty(), "a result must be addressable");
            assert!(!res.snippet.is_empty(), "a result must be quotable");
        }
    }

    #[tokio::test]
    #[ignore = "needs the fixture corpus · VERA_FX_DSN"]
    async fn the_applied_options_come_back_even_when_none_were_sent() {
        // "The defaults were used" is itself the reproducibility record.
        let p = pipeline(open_cfg()).await;
        let r = p
            .search_with("retribusi", &contract::SearchOptions::default())
            .await
            .expect("search");
        let a = r.applied.expect("applied must always be present");
        assert_eq!(a.mode, contract::Mode::Hybrid);
        assert_eq!(a.top_k, Config::default().top_k);
        assert!(!a.experimental);
        assert!(a.clamped.is_empty());
    }

    #[tokio::test]
    #[ignore = "needs the fixture corpus · VERA_FX_DSN"]
    async fn top_k_narrows_the_answer() {
        let p = pipeline(open_cfg()).await;
        let r = p
            .search_with(
                "jalan",
                &contract::SearchOptions {
                    top_k: Some(2),
                    ..contract::SearchOptions::default()
                },
            )
            .await
            .expect("search");
        assert!(r.results.len() <= 2, "got {}", r.results.len());
        assert_eq!(r.applied.expect("applied").top_k, 2);
    }

    #[tokio::test]
    #[ignore = "needs the fixture corpus · VERA_FX_DSN"]
    async fn a_caller_cannot_widen_past_the_server_ceiling() {
        let p = pipeline(open_cfg()).await;
        let r = p
            .search_with(
                "jalan",
                &contract::SearchOptions {
                    top_k: Some(9_999),
                    ..contract::SearchOptions::default()
                },
            )
            .await
            .expect("search");
        let a = r.applied.clone().expect("applied");
        assert_eq!(a.top_k, Config::default().top_k);
        assert!(!a.clamped.is_empty(), "the clamp must be reported");
        // And visible without reading the server's configuration.
        assert!(
            r.progress.iter().any(|l| l.contains("clamped")),
            "{:?}",
            r.progress
        );
    }

    #[tokio::test]
    #[ignore = "needs the fixture corpus · VERA_FX_DSN"]
    async fn keyword_mode_still_answers_without_the_dense_arm() {
        let p = pipeline(open_cfg()).await;
        let r = p
            .search_with(
                "kelas jalan",
                &contract::SearchOptions {
                    mode: Some(contract::Mode::Keyword),
                    ..contract::SearchOptions::default()
                },
            )
            .await
            .expect("search");
        assert!(!r.results.is_empty(), "the lexical arms carry this corpus");
        assert_eq!(r.applied.expect("applied").mode, contract::Mode::Keyword);
    }

    #[tokio::test]
    #[ignore = "needs the fixture corpus · VERA_FX_DSN"]
    async fn semantic_mode_is_served_and_labelled() {
        // Dense scores 0.0% on the real corpus. Serving it silently would be
        // the dishonest option; the hint is the contract.
        let p = pipeline(open_cfg()).await;
        let r = p
            .search_with(
                "energi",
                &contract::SearchOptions {
                    mode: Some(contract::Mode::Semantic),
                    ..contract::SearchOptions::default()
                },
            )
            .await
            .expect("search");
        let hint = r.hint.unwrap_or_default();
        assert!(hint.contains("semantic"), "hint was {hint:?}");
    }

    #[tokio::test]
    #[ignore = "needs the fixture corpus · VERA_FX_DSN"]
    async fn caller_supplied_weights_are_marked_and_echoed() {
        let p = pipeline(open_cfg()).await;
        let mine = contract::FactorWeights {
            authority: 1.5,
            ..no_factors()
        };
        let r = p
            .search_with(
                "jalan",
                &contract::SearchOptions {
                    factor_weights: Some(mine),
                    ..contract::SearchOptions::default()
                },
            )
            .await
            .expect("search");
        let a = r.applied.expect("applied");
        assert!(a.experimental);
        assert_eq!(a.factor_weights, mine, "the ranking must be reproducible");
    }

    #[tokio::test]
    #[ignore = "needs the fixture corpus · VERA_FX_DSN"]
    async fn weights_without_a_floor_reorder_but_never_filter() {
        // ! With the floor OFF the layer is pure ordering, and that must stay
        // true: a weight that silently dropped a candidate would make a recall
        // change impossible to attribute to either half of the layer.
        //
        // ! `candidate_pool == top_k` is what makes the claim testable, ✗ a
        // convenience. A response only carries `top_k`, so against a wider pool
        // reordering legitimately changes WHICH candidates clear the cut — that
        // is ranking working, not filtering, and an earlier version of this
        // test read the difference as a failure. Pinning the pool to the answer
        // fixes membership at fusion and leaves order as the only free variable.
        let p = pipeline(open_cfg()).await;
        let pinned = |w: contract::FactorWeights| contract::SearchOptions {
            factor_weights: Some(w),
            top_k: Some(10),
            candidate_pool: Some(10),
            ..contract::SearchOptions::default()
        };
        let ordering_only = contract::FactorWeights {
            relevance_floor: 0.0,
            ..weights_to_contract(&engine::Weights::FITTED)
        };
        let base = p
            .search_with("bangunan gedung", &pinned(no_factors()))
            .await
            .expect("search");
        let scored = p
            .search_with("bangunan gedung", &pinned(ordering_only))
            .await
            .expect("search");
        assert_eq!(
            base.results.len(),
            scored.results.len(),
            "weights alone must reorder, not filter"
        );
        let mut a: Vec<&str> = base.results.iter().map(|r| r.id.as_str()).collect();
        let mut b: Vec<&str> = scored.results.iter().map(|r| r.id.as_str()).collect();
        a.sort_unstable();
        b.sort_unstable();
        assert_eq!(a, b, "the same candidates, in a different order");
    }

    #[tokio::test]
    #[ignore = "needs the fixture corpus · VERA_FX_DSN"]
    async fn the_relevance_floor_accounts_for_what_it_drops() {
        // ! The floor is the one part of scoring that REMOVES candidates, and
        // it is where most of the measured gain is (+12.5 of +17.5 points).
        // Whatever it drops it must report: a silent filter is unauditable, and
        // the progress line is the only place a caller can see it happened.
        let p = pipeline(open_cfg()).await;
        let r = p
            .search_with(
                "kelas jalan provinsi ditetapkan gubernur",
                &contract::SearchOptions::default(),
            )
            .await
            .expect("search");
        if r.results.len() < Config::default().top_k {
            assert!(
                r.progress.iter().any(|l| l.contains("relevance floor")),
                "a filter that leaves no trace is unauditable: {:?}",
                r.progress
            );
        }
    }

    #[tokio::test]
    #[ignore = "needs the fixture corpus · VERA_FX_DSN"]
    async fn the_floor_never_turns_a_match_into_a_refusal() {
        // ! "This corpus cannot answer the question" is the DOMAIN GATE's
        // answer (invariant 13). If the floor could empty the pool, two
        // components would be refusing for different reasons and a caller could
        // not tell which one declined.
        let p = pipeline(open_cfg()).await;
        for q in ["jalan", "energi", "bangunan gedung", "retribusi pasar"] {
            let r = p
                .search_with(q, &contract::SearchOptions::default())
                .await
                .expect("search");
            assert!(!r.results.is_empty(), "floor emptied the answer for {q:?}");
        }
    }

    #[tokio::test]
    #[ignore = "needs the fixture corpus · VERA_FX_DSN"]
    async fn zeroed_factor_weights_are_the_identity_on_the_fused_order() {
        // The layer must be switchable off in production without a rebuild,
        // and "off" has to mean exactly the order fusion produced.
        let p = pipeline(open_cfg()).await;
        let r = p
            .search_with(
                "jalan",
                &contract::SearchOptions {
                    factor_weights: Some(no_factors()),
                    ..contract::SearchOptions::default()
                },
            )
            .await
            .expect("search");
        let scores: Vec<f32> = r.results.iter().map(|x| x.score).collect();
        assert!(
            scores.windows(2).all(|w| w[0] >= w[1]),
            "fused order must be monotonic when factors are off: {scores:?}"
        );
    }

    #[tokio::test]
    #[ignore = "needs the fixture corpus · VERA_FX_DSN"]
    async fn truncated_says_whether_raising_top_k_would_show_more() {
        // ! It was hardcoded `false`. A caller cannot tell a complete answer
        // from the visible tenth of one, and the only way to find out was to
        // re-ask with a bigger `top_k` and compare — which is the work this
        // field exists to save.
        let p = pipeline(open_cfg()).await;
        let narrow = p
            .search_with(
                "bangunan gedung",
                &contract::SearchOptions {
                    top_k: Some(1),
                    ..contract::SearchOptions::default()
                },
            )
            .await
            .expect("search");
        assert_eq!(narrow.results.len(), 1);
        assert!(
            narrow.truncated,
            "one result out of a 60-candidate pool is a cut, and must say so"
        );

        // And the converse: a pool that fits must NOT claim it was cut.
        let whole = p
            .search_with(
                "bangunan gedung",
                &contract::SearchOptions {
                    top_k: Some(10),
                    candidate_pool: Some(1),
                    ..contract::SearchOptions::default()
                },
            )
            .await
            .expect("search");
        assert!(
            !whole.truncated,
            "nothing was dropped · {} results",
            whole.results.len()
        );
    }

    #[tokio::test]
    #[ignore = "needs the fixture corpus · VERA_FX_DSN"]
    async fn explain_routing_agrees_with_what_search_would_do() {
        // ! `explain_routing` reported the corpus id unconditionally — it
        // never ran the gate. Asked about a query `search_knowledge` refuses,
        // the transparency tool said the domain matched, so the one tool built
        // to make routing falsifiable could not falsify the gate.
        let p = pipeline(Config::default()).await;
        for q in [
            "bangunan gedung",
            "what is the capital of France",
            "cara memperbaiki keran air yang bocor di dapur",
            "PP 26 tahun 2009",
        ] {
            let explained = p.explain(q).await.expect("explain");
            let searched = p
                .search_with(q, &contract::SearchOptions::default())
                .await
                .expect("search");
            assert_eq!(
                explained.domain, searched.detected_domain,
                "the two tools disagree about {q:?}"
            );
            assert_eq!(
                explained.would_refuse,
                searched.detected_domain.is_none(),
                "would_refuse must mean what it says for {q:?}"
            );
        }
    }

    #[tokio::test]
    #[ignore = "needs the fixture corpus · VERA_FX_DSN"]
    async fn the_gate_reports_which_half_refused() {
        // A refusal the caller cannot attribute is a refusal they cannot act
        // on: widening the wording and picking a different engine are
        // different responses to the two halves.
        let p = pipeline(Config::default()).await;
        let r = p
            .explain("what is the capital of France")
            .await
            .expect("explain");
        assert!(r.would_refuse, "junk must not clear the gate");
        assert!(
            r.lexical_evidence < r.lexical_floor || r.centroid_similarity < r.centroid_floor,
            "would_refuse with both halves passing is incoherent: {r:?}"
        );
    }

    #[tokio::test]
    #[ignore = "needs the fixture corpus · VERA_FX_DSN"]
    async fn an_identifier_bypasses_the_gate_in_both_tools() {
        // Invariant 4, asserted on the explanation as well as the answer.
        let p = pipeline(Config::default()).await;
        let r = p.explain("PP 26 tahun 2009").await.expect("explain");
        assert!(r.gate_bypassed, "a named regulation skips the gate");
        assert!(!r.would_refuse);
        assert!(r.domain.is_some());
    }

    /// ! A NARROW pool, deliberately. The fixture holds 32 indexable chunks
    /// and at most 4 per regulation, so the default 60-candidate pool contains
    /// the entire corpus — every sibling is already retrieved, `exclude`
    /// removes all of them, and expansion is unexercisable. Narrowing the pool
    /// is what puts chunks outside it for the walk to find.
    ///
    /// `candidate_pool` is floored at `top_k` by `resolve`, so both move.
    fn siblings() -> contract::SearchOptions {
        contract::SearchOptions {
            expand: Some(vec![contract::Expansion::Siblings]),
            top_k: Some(3),
            candidate_pool: Some(3),
            ..contract::SearchOptions::default()
        }
    }

    fn narrow() -> contract::SearchOptions {
        contract::SearchOptions {
            expand: None,
            ..siblings()
        }
    }

    #[tokio::test]
    #[ignore = "needs the fixture corpus · VERA_FX_DSN"]
    async fn rewordings_are_searched_and_fused_and_the_original_decides() {
        let p = pipeline(open_cfg()).await;
        let opts = contract::SearchOptions::default();
        let words = vec![
            "peraturan tentang bangunan gedung".to_owned(),
            "bangunan gedung".to_owned(), // the question itself: ignored
            String::new(),                // empty: ignored
        ];
        let r = p
            .search_reworded("bangunan gedung", &words, &opts)
            .await
            .expect("search");
        assert!(!r.results.is_empty());
        assert!(r.results.len() <= Config::default().top_k);
        assert!(
            r.progress
                .iter()
                .any(|l| l.starts_with("fused 2 wordings") && l.ends_with("1 used")),
            "{:?}",
            r.progress
        );
        assert_eq!(r.query, "bangunan gedung", "the original stays the query");

        // None usable: a plain search, and the reply says the rewordings were not used.
        let plain = p
            .search_reworded("bangunan gedung", &["bangunan gedung".to_owned()], &opts)
            .await
            .expect("search");
        assert!(
            plain.progress.iter().any(|l| l.contains("none used")),
            "{:?}",
            plain.progress
        );
    }

    #[tokio::test]
    #[ignore = "needs the fixture corpus · VERA_FX_DSN"]
    async fn later_rounds_keep_the_top_and_mark_what_they_add() {
        // ! The rounds are opt-in and may only change the ranking below what they keep;
        // a chunk no arm retrieved must say where it came from.
        let wide = Config {
            top_k: 60,
            ..open_cfg()
        };
        let opts = contract::SearchOptions {
            top_k: Some(60),
            ..contract::SearchOptions::default()
        };
        let one = pipeline(wide.clone())
            .await
            .search_with("bangunan gedung", &opts)
            .await
            .expect("search");
        assert!(
            !one.progress.iter().any(|l| l.starts_with("tail:")),
            "off by default: {:?}",
            one.progress
        );
        let two = pipeline(Config {
            dense_tail_from: 3,
            rounds: 2,
            ..wide
        })
        .await
        .search_with("bangunan gedung", &opts)
        .await
        .expect("search");
        let ids = |r: &SearchResponse| r.results.iter().map(|x| x.id.clone()).collect::<Vec<_>>();
        // ! The kept top keeps its regulations, slot by slot. The rules that hold inside
        // one regulation run again after the rounds, so a kept slot may take a better
        // chunk of the SAME regulation (operative text above its explanation), never
        // another regulation's.
        for (a, b) in one.results.iter().zip(&two.results).take(3) {
            assert_eq!(a.source.title, b.source.title, "{} -> {}", a.id, b.id);
        }
        assert!(
            two.progress.iter().any(|l| l.starts_with("round 2:")),
            "{:?}",
            two.progress
        );
        let retrieved = ids(&one);
        for x in &two.results {
            if !retrieved.contains(&x.id) {
                assert!(x.expanded_from.is_some(), "{} was added unmarked", x.id);
            }
        }
    }

    #[tokio::test]
    #[ignore = "needs the fixture corpus · VERA_FX_DSN"]
    async fn expansion_is_off_unless_asked_for() {
        // ! An expansion admits chunks NO ARM RETRIEVED. Doing that silently
        // would change what "the engine found this" means for every caller
        // that never opted in.
        let p = pipeline(open_cfg()).await;
        let r = p
            .search_with("bangunan gedung", &contract::SearchOptions::default())
            .await
            .expect("search");
        assert!(
            r.results.iter().all(|x| x.expanded_from.is_none()),
            "nothing may be expanded without `expand`"
        );
        assert!(
            !r.progress.iter().any(|l| l.contains("expansion")),
            "and the walk must not run: {:?}",
            r.progress
        );
    }

    #[tokio::test]
    #[ignore = "needs the fixture corpus · VERA_FX_DSN"]
    async fn an_expanded_chunk_says_which_result_it_came_from() {
        // ! The provenance is the point. A sibling was admitted on its own
        // evidence, not retrieved, and a caller weighing it as a hit is
        // drawing a stronger conclusion than the evidence supports.
        let p = pipeline(open_cfg()).await;
        let r = p
            .search_with("bangunan gedung", &siblings())
            .await
            .expect("search");
        assert!(
            r.progress.iter().any(|l| l.contains("expansion")),
            "the walk must report what it read and admitted: {:?}",
            r.progress
        );
        let ids: Vec<&str> = r.results.iter().map(|x| x.id.as_str()).collect();
        for x in &r.results {
            if let Some(seed) = &x.expanded_from {
                assert_ne!(seed, &x.id, "a chunk cannot be its own seed");
                assert!(
                    ids.iter().filter(|i| **i == x.id).nth(1).is_none(),
                    "an expanded chunk must not also appear as a retrieved one"
                );
            }
        }
    }

    #[tokio::test]
    #[ignore = "needs the fixture corpus · VERA_FX_DSN"]
    async fn expansion_actually_admits_something_on_the_fixture() {
        // ! Without this the three tests around it pass vacuously: every
        // assertion about expanded chunks holds trivially when none exist.
        let p = pipeline(open_cfg()).await;
        let mut seen = 0;
        for q in ["bangunan gedung", "jalan", "retribusi", "izin lingkungan"] {
            let r = p.search_with(q, &siblings()).await.expect("search");
            seen += r
                .results
                .iter()
                .filter(|x| x.expanded_from.is_some())
                .count();
        }
        assert!(seen > 0, "the walk admitted nothing across four queries");
    }

    #[tokio::test]
    #[ignore = "needs the fixture corpus · VERA_FX_DSN"]
    async fn expansion_only_ever_adds_candidates() {
        // ! Expansion widens the pool; it must not cost a retrieved result its
        // place by some accounting slip. Ranking may reorder freely, but every
        // id the un-expanded search returned must still be somewhere in the
        // expanded pool's answer or have been outranked by a real candidate.
        let p = pipeline(open_cfg()).await;
        let plain = p
            .search_with("bangunan gedung", &narrow())
            .await
            .expect("search");
        let grown = p
            .search_with("bangunan gedung", &siblings())
            .await
            .expect("search");
        assert!(
            grown.results.len() >= plain.results.len(),
            "expansion returned fewer results: {} -> {}",
            plain.results.len(),
            grown.results.len()
        );
    }

    #[tokio::test]
    #[ignore = "needs the fixture corpus · VERA_FX_DSN"]
    async fn an_expanded_chunk_belongs_to_a_regulation_that_ranked() {
        // ! The walk is keyed on (type, number, year), all three. Number and
        // year alone match 12 regulations on the live corpus, so a two-part key
        // would pull in clauses of a different law and label them siblings.
        let p = pipeline(open_cfg()).await;
        let r = p
            .search_with("bangunan gedung", &siblings())
            .await
            .expect("search");
        let seeds: Vec<&str> = r
            .results
            .iter()
            .filter(|x| x.expanded_from.is_none())
            .map(|x| x.id.as_str())
            .collect();
        for x in &r.results {
            if let Some(seed) = &x.expanded_from {
                assert!(
                    seeds.contains(&seed.as_str()) || r.results.iter().any(|o| &o.id == seed),
                    "{} claims a seed that is not in the answer: {seed}",
                    x.id
                );
            }
        }
    }

    #[tokio::test]
    #[ignore = "needs the fixture corpus · VERA_FX_DSN"]
    async fn the_same_query_returns_the_same_answer() {
        // ! CLAUDE.md §2 calls this a deterministic retrieval function, and it
        // was not one. `ORDER BY <distance> LIMIT k` hands back an arbitrary
        // member of any tie group straddling the limit, so 7 of 44 eval
        // queries moved between runs of ONE process and two identical
        // evaluations of one binary scored 52.3% and 54.5%.
        //
        // ! Asserted on the ORDER, ✗ on the set. Membership was stable in most
        // of the observed cases; what moved was which of two tied candidates
        // came first, and that is enough to change every RRF rank downstream.
        let p = pipeline(open_cfg()).await;
        for q in ["bangunan gedung", "jalan", "izin lingkungan", "retribusi"] {
            let first: Vec<String> = p
                .search_with(q, &contract::SearchOptions::default())
                .await
                .expect("search")
                .results
                .into_iter()
                .map(|r| r.id)
                .collect();
            for round in 1..4 {
                let again: Vec<String> = p
                    .search_with(q, &contract::SearchOptions::default())
                    .await
                    .expect("search")
                    .results
                    .into_iter()
                    .map(|r| r.id)
                    .collect();
                assert_eq!(first, again, "{q:?} moved on round {round}");
            }
        }
    }

    #[tokio::test]
    #[ignore = "needs the fixture corpus · VERA_FX_DSN"]
    async fn an_identifier_query_finds_the_named_regulation() {
        // Invariant 4: the exact path is never gated by routing. Run it with
        // the REAL floors, which is the condition that matters.
        let p = pipeline(Config::default()).await;
        let r = p
            .search_with(
                "PERATURAN PEMERINTAH 26 tahun 2009",
                &contract::SearchOptions::default(),
            )
            .await
            .expect("search");
        assert!(
            !r.exact_matches.is_empty(),
            "identifier path returned nothing · progress: {:?}",
            r.progress
        );
    }

    #[tokio::test]
    #[ignore = "needs the fixture corpus · VERA_FX_DSN"]
    async fn a_named_article_is_ranked_first() {
        // ! `ROADMAP.md` Stage 1. Until v0.1.0 the identifier path returned the
        // regulation's first chunks and kept them out of `results`, so a query naming
        // an article was ranked on meaning alone: its article came first 31% of the time.
        let p = pipeline(Config::default()).await;
        let r = p
            .search_with(
                "menurut Pasal 20 UU 22/2009, siapa yang menetapkan kelas jalan",
                &contract::SearchOptions::default(),
            )
            .await
            .expect("search");
        let first = r.results.first().expect("a result");
        assert!(
            r.exact_matches
                .first()
                .is_some_and(|m| m.matched_on.ends_with("Pasal 20")),
            "{:?}",
            r.exact_matches
        );
        assert_eq!(first.id, r.exact_matches[0].id, "{:?}", r.progress);
    }

    #[tokio::test]
    #[ignore = "needs the fixture corpus · VERA_FX_DSN"]
    async fn an_identifier_query_still_returns_a_usable_result_list() {
        // ! An identifier query carries almost no CONTENT terms -- "PP 26 tahun
        // 2009" reduces to {tahun, 2009}, and the clause bodies contain
        // neither. The relevance floor would therefore drop the entire pool and
        // fall back to a single candidate, so the caller would get one result
        // where a normal query gets ten.
        //
        // Invariant 4 is not violated -- `exact_matches` is a separate channel
        // and carries the named regulation regardless -- but a `results` list
        // that silently collapses for exactly the queries users are most
        // confident about is its own defect.
        let p = pipeline(Config::default()).await;
        let r = p
            .search_with(
                "PERATURAN PEMERINTAH 26 tahun 2009",
                &contract::SearchOptions::default(),
            )
            .await
            .expect("search");
        assert!(!r.exact_matches.is_empty(), "invariant 4");
        assert!(
            r.progress
                .iter()
                .any(|l| l.contains("relevance floor skipped")),
            "the exemption must be stated, not silent: {:?}",
            r.progress
        );
        // Before the exemption this returned 2 of a possible 10.
        assert!(
            r.results.len() >= 5,
            "the floor collapsed the result list: {} results · {:?}",
            r.results.len(),
            r.progress
        );
    }

    #[tokio::test]
    #[ignore = "needs the fixture corpus · VERA_FX_DSN"]
    async fn a_question_this_corpus_cannot_answer_is_refused_not_guessed() {
        // Invariant 13, through the whole pipeline, with the real floors.
        let p = pipeline(Config::default()).await;
        let r = p
            .search_with(
                "resep kue coklat untuk ulang tahun anak",
                &contract::SearchOptions::default(),
            )
            .await
            .expect("search");
        assert!(r.success, "a refusal is an answer, not an error");
        assert!(r.results.is_empty(), "{:?}", r.results);
        assert!(r.hint.is_some(), "a refusal must say why");
    }

    #[tokio::test]
    #[ignore = "needs the fixture corpus · VERA_FX_DSN"]
    async fn results_never_carry_a_synthesised_source_url() {
        // Invariant 8. This fixture genuinely has no URLs, so every result must
        // report None rather than inventing one.
        let p = pipeline(open_cfg()).await;
        let r = p
            .search_with("jalan", &contract::SearchOptions::default())
            .await
            .expect("search");
        assert!(!r.results.is_empty());
        for res in &r.results {
            assert!(res.source.url.is_none(), "invented {:?}", res.source.url);
        }
    }

    #[tokio::test]
    #[ignore = "needs the fixture corpus · VERA_FX_DSN"]
    async fn an_unindexable_chunk_never_reaches_a_result() {
        // seed.py marks one chunk unindexable on purpose. Every arm filters on
        // `indexable`, and this is the test that would catch one that stopped.
        const HIDDEN: &str = "fx-PE-26-2009-99-lampiran";
        let p = pipeline(open_cfg()).await;

        // Its own words, so if any arm stopped filtering this is what surfaces.
        for q in [
            "sanksi administrasi denda cukai lampiran tabel",
            "jalan",
            "energi",
            "bangunan",
            "rapat",
        ] {
            let r = p
                .search_with(q, &contract::SearchOptions::default())
                .await
                .expect("search");
            assert!(
                r.results.iter().all(|res| res.id != HIDDEN),
                "unindexable chunk surfaced for {q:?}"
            );
        }
    }

    /// Positions of results whose source title starts with `prefix`. By title, ✗ by id:
    /// `fx-PE-79-2013` is a prefix of a Peraturan Bupati as well as the Peraturan Pemerintah.
    fn positions(r: &SearchResponse, prefix: &str) -> Vec<usize> {
        r.results
            .iter()
            .enumerate()
            .filter(|(_, x)| x.source.title.starts_with(prefix))
            .map(|(i, _)| i)
            .collect()
    }

    #[tokio::test]
    #[ignore = "needs the fixture corpus · VERA_FX_DSN"]
    async fn a_revoked_regulation_is_labelled_and_never_outranks_its_revoker() {
        // The fixture marks UU 22/2009 as revoked by PP 79/2013 (synthetic: this tests the
        // ordering and the label, ✗ the law). Both are about road traffic, so a query for
        // it retrieves chunks of each.
        let p = pipeline(open_cfg()).await;
        let r = p
            .search_with(
                "lalu lintas dan angkutan jalan",
                &contract::SearchOptions::default(),
            )
            .await
            .expect("search");
        let old_law: Vec<usize> = positions(&r, "UNDANG-UNDANG Nomor 22 Tahun 2009");
        let new_law: Vec<usize> = positions(&r, "PERATURAN PEMERINTAH Nomor 79 Tahun 2013");
        assert!(
            !old_law.is_empty() && !new_law.is_empty(),
            "the query must retrieve both, or this proves nothing · {:?}",
            r.results.iter().map(|x| &x.id).collect::<Vec<_>>()
        );
        // ! Non-vacuous: relevance alone put the revoked chunk first, and the rule moved it.
        // Without this a fixture that happened to rank them correctly would pass for nothing.
        assert!(
            r.progress.iter().any(|l| l.starts_with("currency:")),
            "the rule never fired · {:?}",
            r.progress
        );
        let last_new_law = *new_law.iter().max().unwrap();
        assert!(
            old_law.iter().all(|&i| i > last_new_law),
            "a revoked chunk ranks above its revoker: old {old_law:?} new {new_law:?}"
        );

        // Labelled, with a title a reader can cite, never an invented one.
        for &i in &old_law {
            let c = r.results[i]
                .currency
                .as_ref()
                .expect("a revoked result says so");
            assert_eq!(c.status, "revoked");
            assert!(
                c.revoked_by
                    .iter()
                    .any(|t| t.contains("JARINGAN LALU LINTAS")),
                "{:?}",
                c.revoked_by
            );
        }
        // ! The revoker is not labelled: `none_known` is the absence of a finding.
        for &i in &new_law {
            assert!(r.results[i].currency.is_none());
        }
    }

    #[tokio::test]
    #[ignore = "needs the fixture corpus · VERA_FX_DSN"]
    async fn naming_a_revoked_regulation_does_not_reorder_it() {
        // Someone who typed the identifier asked for THAT instrument, revoked or not.
        let p = pipeline(Config::default()).await;
        let r = p
            .search_with(
                "UNDANG-UNDANG 22 tahun 2009",
                &contract::SearchOptions::default(),
            )
            .await
            .expect("search");
        assert!(!r.exact_matches.is_empty(), "{:?}", r.progress);
        assert!(
            !r.progress.iter().any(|l| l.starts_with("currency:")),
            "{:?}",
            r.progress
        );
        // Still labelled, so the answer is honest about what it returned.
        assert!(
            r.results
                .iter()
                .filter(|x| x
                    .source
                    .title
                    .starts_with("UNDANG-UNDANG Nomor 22 Tahun 2009"))
                .all(|x| x.currency.is_some())
        );
    }

    #[tokio::test]
    #[ignore = "needs the fixture corpus · VERA_FX_DSN"]
    async fn the_response_serialises_with_success_first() {
        // ! serde_json runs with preserve_order. Without it keys sort
        // alphabetically and the contract's "success first" rule silently stops
        // holding (`docs/design/OUTPUT_CONTRACT.md` §3).
        let p = pipeline(open_cfg()).await;
        let r = p
            .search_with("jalan", &contract::SearchOptions::default())
            .await
            .expect("search");
        let s = serde_json::to_string(&r).expect("serialize");
        assert!(s.starts_with("{\"success\":"), "{}", &s[..40.min(s.len())]);
    }

    #[tokio::test]
    #[ignore = "needs the fixture corpus · VERA_FX_DSN"]
    async fn a_narrower_pool_cannot_cap_the_answer_below_top_k() {
        // A pool smaller than the answer is a wrong answer, not a slow one.
        let p = pipeline(open_cfg()).await;
        let r = p
            .search_with(
                "jalan",
                &contract::SearchOptions {
                    top_k: Some(5),
                    candidate_pool: Some(1),
                    ..contract::SearchOptions::default()
                },
            )
            .await
            .expect("search");
        let a = r.applied.expect("applied");
        assert!(a.candidate_pool >= a.top_k, "{a:?}");
    }
}
