//! Integration tests against a live, ingested corpus.
//!
//! ! All `#[ignore]`d, so `cargo test` stays hermetic on a machine with no
//! database. They run two ways, and every assertion here must hold for BOTH:
//!
//!     docker compose up -d && cargo test -p store -- --ignored   # real corpus
//!     python dev_tools/fixtures/seed.py && cargo test -p store -- --ignored # ~30 rows
//!
//! The fixture is what CI runs. It carries the same regulations these tests
//! name, so a test that passes locally against 181K rows passes there too —
//! and a test that needs a specific row must be given one in the fixture
//! rather than assuming the spike corpus.
//!
//! ! `#[ignore]` here means "needs a database", ✗ "known flaky". A test that
//! fails intermittently gets fixed or deleted the same day.

use store::{SearchOps, connect, sparse_literal};

const DEFAULT_PG: &str = "host=localhost port=5432 dbname=vera user=vera password=vera";

fn ops() -> SearchOps {
    let url = std::env::var("DATABASE_URL").unwrap_or_else(|_| DEFAULT_PG.to_owned());
    SearchOps::new(connect(&url, 4, 15_000).expect("pool"))
}

#[tokio::test]
#[ignore = "needs a live corpus"]
async fn corpus_meta_declares_the_recipe_that_produced_the_vectors() {
    let meta = ops().corpus_meta().await.expect("corpus_meta");
    println!(
        "corpus {} · {} @ {}d · {} pooling · sparse {} @ {}d",
        meta.id,
        meta.dense_model,
        meta.dense_dim,
        meta.dense_pooling,
        meta.sparse_scheme,
        meta.sparse_dim
    );

    assert!(!meta.dense_model.is_empty(), "a corpus must name its model");
    assert!(meta.dense_dim > 0);
    assert!(
        !meta.sparse_vocab_sha256.is_empty(),
        "a sparse vocabulary that is not recorded cannot score a query"
    );

    // The engine this corpus was built for.
    meta.ensure_compatible("qwen/qwen3-embedding-0.6b", 1024)
        .expect("engine and corpus must agree");

    // ! And the pin the project will eventually move to must be REFUSED until
    // the corpus is re-embedded for it.
    assert!(
        meta.ensure_compatible("qwen/qwen3-embedding-8b", 4096)
            .is_err()
    );
}

#[tokio::test]
#[ignore = "needs a live corpus"]
async fn centroids_load_at_the_declared_width() {
    let store = ops();
    let meta = store.corpus_meta().await.expect("corpus_meta");
    let centroids = store.centroids().await.expect("centroids");

    println!("{} centroids", centroids.len());
    assert!(centroids.len() > 1, "routing needs more than one cluster");
    for (id, v) in &centroids {
        assert_eq!(
            v.len(),
            usize::try_from(meta.dense_dim).unwrap(),
            "cluster {id} centroid is the wrong width"
        );
    }
}

/// Batching clusters must change WHEN rows are read, never WHICH rows win.
///
/// ! This is the test that makes `CLUSTER_BATCH` a memory knob rather than a
/// recall knob. One `LIMIT` covers the whole window, so a batched call asking
/// for the per-cluster budget returns a fraction of what the same clusters
/// yield one at a time; the pipeline scales `k` by the window size to stop
/// that, and this is what would catch it being removed.
#[tokio::test]
#[ignore = "needs a live corpus"]
async fn batching_clusters_does_not_change_which_rows_win() {
    let store = ops();
    let centroids = store.centroids().await.expect("centroids");
    assert!(centroids.len() >= 2, "need two clusters to batch");
    let (a, qvec) = &centroids[0];
    let b = centroids[1].0;
    let k = 5usize;
    let ki = i64::try_from(k).expect("k fits");

    let mut apart = store.dense_in_cluster(*a, qvec, ki).await.expect("a");
    apart.extend(store.dense_in_cluster(b, qvec, ki).await.expect("b"));
    // ! The same order `settle` imposes — total_cmp, then id. Sorting here with
    // a bare `partial_cmp` would leave ties in arrival order and make the
    // comparison below depend on which cluster was read first, which is the
    // flakiness this file refuses to carry.
    apart.sort_by(|x, y| y.score.total_cmp(&x.score).then_with(|| x.id.cmp(&y.id)));

    // ! k × the window, which is what the pipeline passes. Asking for plain `k`
    // here is the bug this test exists for.
    let together = store
        .dense_in_clusters(&[*a, b], qvec, ki * 2)
        .await
        .expect("batched");

    let want: Vec<(&str, f32)> = apart
        .iter()
        .take(k)
        .map(|s| (s.id.as_str(), s.score))
        .collect();
    let got: Vec<(&str, f32)> = together
        .iter()
        .take(k)
        .map(|s| (s.id.as_str(), s.score))
        .collect();
    assert_eq!(want.len(), k, "clusters {a}+{b} hold fewer than {k} rows");
    assert_eq!(want, got, "batching changed the top {k}");
    println!("clusters {a}+{b} · top {k} identical batched and apart");
}

#[tokio::test]
#[ignore = "needs a live corpus"]
async fn an_empty_window_is_not_a_query() {
    // ! `cluster_id = ANY('{}')` matches nothing but still plans a scan. The
    // early return is what keeps a short final window from costing a round trip.
    let hits = ops()
        .dense_in_clusters(&[], &[0.0; 8], 5)
        .await
        .expect("empty");
    assert!(hits.is_empty());
}

#[tokio::test]
#[ignore = "needs a live corpus"]
async fn a_cluster_scan_returns_ranked_hits_from_that_cluster_only() {
    let store = ops();
    let meta = store.corpus_meta().await.expect("corpus_meta");
    let centroids = store.centroids().await.expect("centroids");
    let (cluster_id, centroid) = &centroids[0];

    // Querying with a cluster's own centroid must surface its members.
    let hits = store
        .dense_in_cluster(*cluster_id, centroid, 5)
        .await
        .expect("dense scan");
    assert!(!hits.is_empty(), "cluster {cluster_id} returned nothing");

    // Scores are descending similarity.
    for w in hits.windows(2) {
        assert!(w[0].score >= w[1].score, "not ranked: {hits:?}");
    }

    // ! Every hit really is in the probed cluster · this is the pruning
    // guarantee, and a leak here would mean the OOM bound is fiction.
    let ids: Vec<String> = hits.iter().map(|h| h.id.clone()).collect();
    for row in store.chunks_by_id(&ids).await.expect("fetch") {
        assert_eq!(row.cluster_id, Some(*cluster_id));
    }
    println!(
        "cluster {cluster_id} ({}d) -> {} hits",
        meta.dense_dim,
        hits.len()
    );
}

#[tokio::test]
#[ignore = "needs a live corpus"]
async fn the_text_arm_finds_indonesian_legal_phrasing() {
    let hits = ops()
        .text("sanksi administrasi berupa denda", 10)
        .await
        .expect("text search");
    assert!(!hits.is_empty(), "stemmed lexical search returned nothing");
    for w in hits.windows(2) {
        assert!(w[0].score >= w[1].score);
    }
}

#[tokio::test]
#[ignore = "needs a live corpus"]
async fn a_natural_question_is_not_anded_into_zero_results() {
    // ! Regression. The text arm used `plainto_tsquery`, which ANDs every
    // term: this question demands one chunk containing all six lexemes and
    // matched NOTHING, in a corpus that answers it plainly. The bug survived
    // because the only lexical test used a four-word phrase lifted from the
    // corpus, where co-occurrence is guaranteed. A question a person would
    // actually ask is the shape that catches it.
    let hits = ops()
        .text("siapa yang berwenang menetapkan kelas jalan provinsi", 10)
        .await
        .expect("text search");
    assert!(
        !hits.is_empty(),
        "a natural question returned nothing · the text arm is ANDing terms"
    );
}

#[tokio::test]
#[ignore = "needs a live corpus"]
async fn a_question_about_nothing_in_the_corpus_returns_empty_not_everything() {
    // The other side of OR semantics: loosening the query must not turn the
    // arm into "return whatever you have". Nonsense has no lexemes in common
    // with the corpus, so it must match nothing at all.
    let hits = ops()
        .text("zxqwmb plkjhgf vbnmqwe", 10)
        .await
        .expect("text search");
    assert!(hits.is_empty(), "nonsense matched {} chunks", hits.len());
}

#[tokio::test]
#[ignore = "needs a live corpus"]
async fn the_sparse_arm_accepts_a_pgvector_literal() {
    let store = ops();
    let meta = store.corpus_meta().await.expect("corpus_meta");
    let dim = u32::try_from(meta.sparse_dim).unwrap();

    // An empty query vector is legal and simply matches nothing meaningful;
    // it must not error, because a query of pure stopwords produces one.
    //
    // ! Empty on BOTH paths. `pg_search` takes the raw text, so the empty case
    // there is an empty string, and Tantivy must treat that as "no match"
    // rather than as a parse error -- the same contract the zero vector has.
    let empty = store.sparse("", &sparse_literal(&[], dim), 5).await;
    assert!(
        empty.is_ok(),
        "empty sparse query must not error: {empty:?}"
    );

    let some = store
        .sparse("pajak", &sparse_literal(&[(10, 1.0), (500, 1.0)], dim), 5)
        .await
        .expect("sparse search");
    println!("sparse returned {} hits", some.len());
}

#[tokio::test]
#[ignore = "needs a live corpus"]
async fn exact_identifier_search_bypasses_routing_entirely() {
    // ! Invariant 4, the highest-value guard in the suite. Routing measured
    // 95.0% recall, so ~5% of the time the right document is in a cluster that
    // was never probed. This path must find it anyway.
    let store = ops();
    let hits = store
        .exact_identifier("26", Some(2009), None, 10)
        .await
        .expect("exact");
    assert!(
        !hits.is_empty(),
        "PP 26/2009 is in the corpus and must be findable"
    );

    for h in &hits {
        assert!(h.matched_on.contains("26"), "{h:?}");
    }

    // Never gated by cluster selection: the hits come from wherever they live.
    let ids: Vec<String> = hits.iter().map(|h| h.id.clone()).collect();
    let rows = store.chunks_by_id(&ids).await.expect("fetch");
    assert_eq!(rows.len(), ids.len());
    println!(
        "exact match -> {} chunks, e.g. {}",
        rows.len(),
        hits[0].matched_on
    );
}

#[tokio::test]
#[ignore = "needs a live corpus"]
async fn a_nonexistent_identifier_returns_empty_rather_than_erroring() {
    let hits = ops()
        .exact_identifier("99999", Some(1800), None, 10)
        .await
        .expect("must succeed with no results");
    assert!(hits.is_empty());
}

#[tokio::test]
#[ignore = "needs a live corpus"]
async fn this_corpus_reports_incomplete_provenance_rather_than_faking_it() {
    // ! The spike corpus genuinely has no source_url. The honest behaviour is
    // to say so (invariant 8); a synthesised link would look verifiable and
    // lead a human nowhere.
    let store = ops();
    let hits = store.text("peraturan", 3).await.expect("text");
    let ids: Vec<String> = hits.iter().map(|h| h.id.clone()).collect();
    for row in store.chunks_by_id(&ids).await.expect("fetch") {
        assert!(!row.source_title.is_empty(), "a citation needs a title");
        if !row.provenance_complete() {
            assert!(
                row.source_url.is_none(),
                "incomplete means absent, not blank"
            );
        }
    }
}

#[tokio::test]
#[ignore = "needs a live corpus"]
async fn the_identifier_path_honours_the_tier_the_user_named() {
    // ! Regression, invariant 4. Number and year are NOT a unique reference:
    // in the spike corpus 12 regulations share 60/2014, nine of them
    // PERATURAN BUPATI. The engine used to discard the tier, so "PP 60/2014"
    // answered with a regency rule — confidently, and about a different law.
    let store = ops();

    let unfiltered = store
        .exact_identifier("79", Some(2013), None, 50)
        .await
        .expect("exact");
    let filtered = store
        .exact_identifier("79", Some(2013), Some("PERATURAN PEMERINTAH"), 50)
        .await
        .expect("exact");

    assert!(!filtered.is_empty(), "PP 79/2013 must still be findable");
    for h in &filtered {
        assert!(
            h.matched_on.starts_with("PERATURAN PEMERINTAH"),
            "tier filter leaked: {h:?}"
        );
    }
    assert!(
        unfiltered.len() >= filtered.len(),
        "filtering cannot widen the result set"
    );

    // And a tier that exists for no such number returns nothing rather than
    // falling back to whatever else shares the number.
    let absent = store
        .exact_identifier("79", Some(2013), Some("INSTRUKSI PRESIDEN"), 50)
        .await
        .expect("exact");
    assert!(absent.is_empty(), "fell back to the wrong tier: {absent:?}");
}

#[tokio::test]
#[ignore = "needs a live corpus"]
async fn a_canary_sample_is_available_at_the_declared_width() {
    // The startup canary re-embeds this chunk's own text and compares against
    // the stored vector — the only check that can catch a provider serving
    // different weights under the same model name (invariant 2). If the corpus
    // cannot supply a sample, the engine refuses to start, so this is load
    // bearing rather than incidental.
    let store = ops();
    let meta = store.corpus_meta().await.expect("corpus_meta");
    let (id, body, vector) = store.canary_sample().await.expect("canary sample");

    assert!(!body.is_empty(), "a canary needs text to re-embed");
    assert_eq!(
        vector.len(),
        usize::try_from(meta.dense_dim).unwrap(),
        "canary vector is not the corpus's width"
    );
    assert!(
        vector.iter().any(|v| v.abs() > f32::EPSILON),
        "canary vector is all zeros · nothing to compare against"
    );

    // Deterministic: the same corpus must yield the same canary every start,
    // or a passing check says nothing about the next one.
    let (again, _, _) = store.canary_sample().await.expect("canary sample");
    assert_eq!(id, again);
    println!("canary chunk {id} · {} dims", vector.len());
}

/// a runaway query is killed rather than holding its permit
///
/// ! The third concurrency bound (`docs/design/FAILURE_MODES.md` §12). Without it a
/// slow query holds its semaphore permit for as long as it runs, and four of
/// those wedge the server at `permits_available: 0` forever. Reachable, ✗
/// theoretical: the text arm ORs every lexeme of its input, and a query built
/// from a whole chunk body was measured at 48 seconds over 98.7% of the corpus.
#[tokio::test]
#[ignore = "needs a live corpus"]
async fn a_runaway_query_is_killed_rather_than_held() {
    let url = std::env::var("DATABASE_URL").unwrap_or_else(|_| DEFAULT_PG.to_owned());
    // 250ms, so the test does not have to be slow to prove a bound exists.
    let pool = connect(&url, 2, 250).expect("pool");
    let client = pool.get().await.expect("checkout");

    let started = std::time::Instant::now();
    let err = client
        .query("SELECT pg_sleep(10)", &[])
        .await
        .expect_err("a 10s sleep under a 250ms timeout must fail");
    let elapsed = started.elapsed();

    assert!(
        elapsed < std::time::Duration::from_secs(5),
        "cancelled after {elapsed:?} · the timeout did not apply"
    );
    // ! Assert on the SQLSTATE, ✗ the message. tokio-postgres renders a server
    // error as the bare string "db error"; 57014 query_canceled is what
    // Postgres actually reports when statement_timeout fires, and it does not
    // depend on the server's locale or version.
    let code = err.as_db_error().map(|e| e.code().code().to_owned());
    assert_eq!(
        code.as_deref(),
        Some("57014"),
        "expected 57014 query_canceled, got {err} ({code:?})"
    );
}

/// the timeout is off when set to zero, and does not clobber operator options
#[tokio::test]
#[ignore = "needs a live corpus"]
async fn zero_disables_the_timeout() {
    let url = std::env::var("DATABASE_URL").unwrap_or_else(|_| DEFAULT_PG.to_owned());
    let pool = connect(&url, 2, 0).expect("pool");
    let client = pool.get().await.expect("checkout");
    let row = client
        .query_one("SHOW statement_timeout", &[])
        .await
        .expect("show");
    let v: String = row.get(0);
    assert_eq!(v, "0", "no timeout should be set when disabled");
}

#[tokio::test]
#[ignore = "needs a live corpus"]
async fn a_corpus_without_ravels_sidecar_serves_with_no_currency() {
    // ! Holds for BOTH corpora: the 181K spike has no `doc_status` and must keep serving,
    // and the fixture has one. In the first case the answer is an empty map, ✗ an error.
    let ops = ops();
    let ids: Vec<String> = ops
        .text("lalu lintas", 20)
        .await
        .expect("text")
        .into_iter()
        .map(|s| s.id)
        .collect();
    let currency = ops
        .currency(&ids)
        .await
        .expect("currency never errors on absence");
    println!(
        "{} of {} candidates carry a document",
        currency.len(),
        ids.len()
    );
    for (id, c) in &currency {
        assert!(ids.contains(id));
        assert!(
            !c.doc_id.is_empty(),
            "a status needs a document to attach to"
        );
        assert!(
            ["revoked", "partially_revoked", "amended", "none_known"].contains(&c.status.as_str()),
            "{}",
            c.status
        );
    }
    assert!(ops.currency(&[]).await.expect("empty").is_empty());
}

#[tokio::test]
#[ignore = "needs a live corpus"]
async fn what_refers_to_a_passage_is_bounded_and_never_the_passage_itself() {
    // ! Holds for BOTH corpora: without `chunk_refs` nothing refers to anything, ✗ an error.
    let ops = ops();
    let hits = ops.text("lalu lintas", 5).await.expect("text");
    for h in &hits {
        let (found, total) = ops.referring(&h.id, 3).await.expect("referring");
        assert!(found.len() <= 3);
        assert!(i64::try_from(found.len()).expect("small") <= total);
        assert!(found.iter().all(|r| r.id != h.id));
        assert_eq!(ops.referring(&h.id, 0).await.expect("off").0, []);
        let next = ops.next_part(&h.id).await.expect("next_part");
        assert_ne!(next.as_deref(), Some(h.id.as_str()));
    }
}
