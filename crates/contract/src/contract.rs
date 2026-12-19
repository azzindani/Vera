//! The `search_knowledge` response contract · `docs/design/OUTPUT_CONTRACT.md` §2.
//!
//! ! Vera returns **evidence**, the agent writes the prose. Nothing here holds a
//! summary field, and nothing here may ever hold one: summarizing needs an LLM,
//! and putting one in the engine breaks statelessness and adds a model
//! dependency the design exists to avoid (`docs/design/OUTPUT_CONTRACT.md` §1).

use serde::{Deserialize, Serialize};

/// How much the engine trusts this result set · `docs/design/OUTPUT_CONTRACT.md` §4.
///
/// `None` is not "an error" — it is the honest answer when no domain anchor
/// matched. A confidently wrong domain is worse than "nothing matched".
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Confidence {
    High,
    Medium,
    Low,
    None,
}

/// Where a result came from, precisely enough for a human to check it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Source {
    pub title: String,
    /// The country (or union) whose law this is, as the domain registry declares it
    /// (`DOMAINS_FILE` `country`): `United Kingdom`, `European Union`. An answer comparing
    /// or naming jurisdictions reads it here, ✗ from a domain id.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub jurisdiction: Option<String>,
    /// The document the passage belongs to (in law, the instrument), from its own metadata.
    ///
    /// ! Given on the first result of each document in a list; a later result of the same
    /// law omits it (its citation names the same law). The domain's `collection` is in
    /// `list_domains`, ✗ here: the same on every result, it cost 778 tokens a query.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub document: Option<Document>,
    /// How the publisher cites the provision (`Real Decreto Legislativo 2/2015, Artículo
    /// 53`), as ingested: what an answer should name. Absent for a corpus that has none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub citation: Option<String>,
    /// The publisher's own page for the document, where a person reads it (`doc_pages`):
    /// what an answer links. `url` stays the provenance. Absent where none was built.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub page: Option<String>,
    /// ! The **original** source a human clicks · ✗ an internal path.
    ///
    /// `None` when ingestion recorded no URL. That is an honest admission,
    /// ✗ a defect: this corpus genuinely has none, and an empty string would
    /// render as a link that leads nowhere (invariant 8).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    pub locator: Locator,
}

/// The document a passage belongs to, as ingested: in law, the instrument ("which regulation").
///
/// ! Each field as the publisher gave it, ✗ normalised across corpora: `title` is an Act's
/// name in one corpus and a CFR part's heading in another, `date` an ISO date in
/// one and `29 Agustus 1947` in another. Absent fields were not recorded.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Document {
    /// Its title or subject line (`about`): `Corporation Tax Act 2010`, `Preclearance in
    /// Canada Regulations`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    /// Its kind within the collection: `Public General Act`, `Real Decreto`, `SOR`.
    #[serde(default, rename = "type", skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
    /// Its number or reference as the publisher writes it: `2010 c. 4`, `377/2003`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub number: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub year: Option<i32>,
    /// Who issued or wrote it: `Ministerio de Sanidad y Consumo`, `DEPARTMENT OF LABOR`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub issuer: Option<String>,
    /// Its date as the publisher gives it: the version in force, the edition, or the
    /// publication date, whichever the collection records.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub date: Option<String>,
}

impl Document {
    /// `None` when nothing was recorded, so an empty object never reaches the wire.
    #[must_use]
    pub fn or_none(self) -> Option<Self> {
        (self != Self::default()).then_some(self)
    }
}

/// The most precise address available · clause > section > page.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Locator {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub page: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub section: Option<String>,
}

impl Locator {
    /// Human-readable tail of a citation line, e.g. `Pasal 9 ayat (3), p.14`.
    /// Empty when ingest recorded neither — ✗ a fabricated placeholder.
    #[must_use]
    pub fn render(&self) -> String {
        match (&self.section, self.page) {
            (Some(s), Some(p)) => format!("{s}, p.{p}"),
            (Some(s), None) => s.clone(),
            (None, Some(p)) => format!("p.{p}"),
            (None, None) => String::new(),
        }
    }
}

/// Per-modality scores, published so the agent can see *why* something ranked.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ComponentScores {
    pub dense: f32,
    pub bm25: f32,
}

/// Whether another regulation ended or changed the one a result comes from.
///
/// Read from Ravel's `doc_status`, which derives it from the verb beside each citation
/// (`revokes`, `replaces`, `amends`) and from nothing else. Present only when something is
/// known, so its absence means "no revocation was found", ✗ "in force": the regulation that
/// revoked this one may not be in the corpus at all.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Currency {
    /// `revoked`, `partially_revoked` or `amended`.
    pub status: String,
    /// Titles of the regulations that revoked or replaced this one, as ingested.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub revoked_by: Vec<String>,
    /// Titles of the regulations that amended this one.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub amended_by: Vec<String>,
    /// How many revoked it, when `revoked_by` names only the first `CURRENCY_NAMES`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revoked_total: Option<usize>,
    /// How many amended it, when `amended_by` names only the first `CURRENCY_NAMES`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub amended_total: Option<usize>,
    /// The changing documents the agent can `read_chunk`, newest first, at most
    /// `CURRENCY_NAMES`: a later Federal Register rule on a CFR part. ! A name alone was not
    /// read: an agent saw 29 CFR 531.56 labelled amended by 89 FR 101884 and still applied the
    /// text that rule removed (`HUMAN.md`, 2026-12-19).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub read: Vec<Reference>,
}

/// Names a currency label carries per list. ! A consolidated law amended 41 times listed all
/// 41 on every result from it (`es_boe`, 2026-12-19): the label is a warning, ✗ the history,
/// which `get_provenance` and the publisher hold.
pub const CURRENCY_NAMES: usize = 3;

impl Currency {
    /// The label for `status` and the full lists, each cut to `CURRENCY_NAMES` with its
    /// total kept when it was cut.
    #[must_use]
    pub fn capped(status: String, revoked_by: Vec<String>, amended_by: Vec<String>) -> Self {
        let cut = |mut v: Vec<String>| {
            let n = v.len();
            v.truncate(CURRENCY_NAMES);
            let total = (n > CURRENCY_NAMES).then_some(n);
            (v, total)
        };
        let (revoked_by, revoked_total) = cut(revoked_by);
        let (amended_by, amended_total) = cut(amended_by);
        Self {
            status,
            revoked_by,
            amended_by,
            revoked_total,
            amended_total,
            read: Vec::new(),
        }
    }

    /// With the documents a reader can open, cut to `CURRENCY_NAMES` like the names.
    #[must_use]
    pub fn with_read(mut self, mut read: Vec<Reference>) -> Self {
        read.truncate(CURRENCY_NAMES);
        self.read = read;
        self
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchResult {
    pub id: String,
    /// Bounded preview · ✗ the full body. Full text comes from `read_chunk`.
    pub snippet: String,
    /// Fused RRF score.
    ///
    /// ! The RETRIEVAL score, ✗ the number the results are ordered by. Ranking
    /// multiplies it by a metadata prior (`docs/design/SCORING.md` §2), so a result
    /// list ordered by rank is deliberately not sorted by this field. Reporting
    /// the product instead would hide how much of the order is retrieval and
    /// how much is metadata, which is the one thing a caller auditing a
    /// ranking needs to separate.
    pub score: f32,
    pub scores: ComponentScores,
    pub source: Source,
    /// The result this one was expanded from · `docs/design/SCORING.md` §7.
    ///
    /// ! Present only on an expanded chunk. **No arm retrieved it** — it came
    /// in as a sibling of a candidate that was retrieved, and was admitted by
    /// the relevance gate rather than by matching the query. A caller that
    /// treats "the engine found this" and "the engine reasoned its way to
    /// this" identically is drawing a stronger conclusion than the evidence
    /// supports, so the distinction is on the wire.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expanded_from: Option<String>,
    /// Whether a later regulation revoked or amended this one · `docs/design/SCORING.md` §11.
    ///
    /// ! A label, ✗ a filter. A revoked regulation is still a correct answer to "what did
    /// the 2008 rule say", so it stays in the list, marked, and ranks below the regulation
    /// that revoked it when both are present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub currency: Option<Currency>,
    /// The domain (collection) this result was searched in · `docs/operations/SCALING.md` §5.
    ///
    /// ! On every result the server returns, filled in after the search: the reply's
    /// `collections` describes each once (name, publisher, kind, jurisdiction). A comparison
    /// across collections is read by grouping on it; an id alone does not say whose a passage is.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub domain: Option<String>,
    /// Articles of the same law this result names (`§ 17`, `section 13`), resolved in its
    /// document by Ravel (`chunk_refs`, Ravel `REFERENCES.md`): what the agent may
    /// `read_chunk` next.
    ///
    /// ! Pointers, ✗ results. Ranked in, they were zero-sum (`HUMAN.md` §7, 2026-12-19): a
    /// result names about three and one in a hundred is a missing answer.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub refers_to: Vec<Reference>,
}

/// An article a result names, by id, and how its publisher cites it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Reference {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub citation: Option<String>,
}

/// A hit from the global exact-identifier path that bypasses routing.
///
/// Reported separately so the agent can tell "this exact regulation exists"
/// from "semantic routing surfaced this".
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExactMatch {
    pub id: String,
    pub matched_on: String,
}

/// A ready-to-render citation line, numbered from 1.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Citation {
    pub index: usize,
    pub text: String,
}

/// Compact, de-duplicated material the agent uses to write its summary.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct SummaryPayload {
    pub snippets: Vec<String>,
    pub sources: Vec<String>,
    pub coverage: String,
}

/// The full `search_knowledge` response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchResponse {
    pub success: bool,
    pub op: &'static str,
    pub query: String,
    /// `None` when no anchor matched above threshold · ✗ a guessed domain.
    pub detected_domain: Option<String>,
    pub domain_confidence: f32,
    pub clusters_probed: usize,
    pub results: Vec<SearchResult>,
    pub citation_block: Vec<Citation>,
    pub summary_payload: SummaryPayload,
    pub exact_matches: Vec<ExactMatch>,
    pub confidence: Confidence,
    pub progress: Vec<String>,
    pub token_estimate: usize,
    pub truncated: bool,
    /// What the engine actually used · `docs/design/TOOL_SURFACE.md` §2.
    ///
    /// ! Present even when the caller passed no options. "The defaults were
    /// used" is itself the reproducibility record, and a field that appears
    /// only sometimes is one a client learns to ignore.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub applied: Option<crate::options::AppliedOptions>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hint: Option<String>,
}

impl SearchResponse {
    /// The honest empty answer: no domain anchor matched above threshold.
    ///
    /// ! `success: true` — the engine worked correctly and found nothing. This
    /// is deliberately distinct from an error (`docs/design/OUTPUT_CONTRACT.md` §4).
    #[must_use]
    pub fn no_matching_domain(query: impl Into<String>, progress: Vec<String>) -> Self {
        let mut out = Self {
            success: true,
            op: "search_knowledge",
            query: query.into(),
            detected_domain: None,
            domain_confidence: 0.0,
            clusters_probed: 0,
            results: Vec::new(),
            citation_block: Vec::new(),
            summary_payload: SummaryPayload::default(),
            exact_matches: Vec::new(),
            confidence: Confidence::None,
            progress,
            token_estimate: 0,
            truncated: false,
            // A refusal has no ranking to reproduce; the caller's options are
            // attached by the pipeline when there is one.
            applied: None,
            hint: Some(
                "query matched no known knowledge base · widen the query, or check \
                 list_domains for what this engine covers"
                    .into(),
            ),
        };
        out.token_estimate = out.estimate_tokens();
        out
    }

    /// The domain matched and retrieval still found nothing.
    ///
    /// ! Distinct from [`Self::no_matching_domain`], and the distinction is the
    /// point. Both return zero results, and an agent told `detected_domain:
    /// null` stops asking — correctly, if the corpus does not cover the
    /// subject, and wrongly if it does and the phrasing simply missed. The
    /// engine knows which of the two happened; until this existed it reported
    /// only the discouraging one.
    #[must_use]
    pub fn no_match_in_domain(
        query: impl Into<String>,
        domain: impl Into<String>,
        domain_confidence: f32,
        clusters_probed: usize,
        progress: Vec<String>,
    ) -> Self {
        let mut out = Self {
            success: true,
            op: "search_knowledge",
            query: query.into(),
            detected_domain: Some(domain.into()),
            domain_confidence,
            clusters_probed,
            results: Vec::new(),
            citation_block: Vec::new(),
            summary_payload: SummaryPayload::default(),
            exact_matches: Vec::new(),
            confidence: Confidence::None,
            progress,
            token_estimate: 0,
            truncated: false,
            applied: None,
            hint: Some(
                "this corpus covers the subject but no passage matched the wording ·                  rephrase with the terms the source would use, or name the regulation                  directly"
                    .into(),
            ),
        };
        out.token_estimate = out.estimate_tokens();
        out
    }

    /// `len(str(response)) / 4` · the agent budgets its own context with this.
    #[must_use]
    pub fn estimate_tokens(&self) -> usize {
        serde_json::to_string(self).map_or(0, |s| s.len() / 4)
    }
}

/// Build the numbered citation block from ranked results.
///
/// One entry per result, in rank order, so `[1]` in `summary_payload.sources`
/// always addresses `results[0]`.
#[must_use]
pub fn citation_block(results: &[SearchResult]) -> Vec<Citation> {
    results
        .iter()
        .enumerate()
        .map(|(i, r)| {
            let locator = r.source.locator.render();
            let middle = if locator.is_empty() {
                String::new()
            } else {
                format!(", {locator}")
            };
            // A citation with no URL still names the document precisely enough
            // for a human to find it; it simply does not pretend to be a link.
            // The page a person reads before the provenance a machine checks.
            let tail = r
                .source
                .page
                .as_ref()
                .or(r.source.url.as_ref())
                .map_or_else(String::new, |u| format!(" — {u}"));
            // ! The publisher's citation, when ingested, names law and provision both:
            // `Real Decreto Legislativo 2/2015, Artículo 53` where the title was the
            // edition timestamp `20261126T094539Z` (es_boe, 2026-12-19).
            let named = r
                .source
                .citation
                .as_ref()
                .map_or_else(|| format!("{}{middle}", r.source.title), Clone::clone);
            // The country first: a list mixing jurisdictions reads as one otherwise.
            let place = r
                .source
                .jurisdiction
                .as_ref()
                .map_or_else(String::new, |j| format!("{j} \u{b7} "));
            Citation {
                index: i + 1,
                text: format!("[{}] {place}{named}{tail}", i + 1),
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn result(title: &str, page: Option<i32>, section: Option<&str>) -> SearchResult {
        SearchResult {
            id: "c1".into(),
            snippet: "Wajib Pajak…".into(),
            score: 0.871,
            scores: ComponentScores {
                dense: 0.83,
                bm25: 0.61,
            },
            source: Source {
                title: title.into(),
                citation: None,
                jurisdiction: None,
                document: None,
                page: None,
                url: Some("https://peraturan.example/uu-28-2007.pdf".into()),
                locator: Locator {
                    page,
                    section: section.map(Into::into),
                },
            },
            expanded_from: None,
            currency: None,
            domain: None,
            refers_to: Vec::new(),
        }
    }

    #[test]
    fn the_citation_line_names_the_country_and_the_document_its_parts() {
        let mut r = result("data", None, None);
        r.source.citation = Some("Employment Rights Act 1996 s. 111".into());
        r.source.jurisdiction = Some("United Kingdom".into());
        r.source.document = Document {
            title: Some("Employment Rights Act 1996".into()),
            kind: Some("Public General Act".into()),
            number: Some("1996 c. 18".into()),
            year: Some(1996),
            ..Document::default()
        }
        .or_none();
        let line = &citation_block(&[r.clone()])[0].text;
        assert!(line.starts_with("[1] United Kingdom \u{b7} Employment Rights Act 1996 s. 111"));
        let v = serde_json::to_value(&r.source).expect("json");
        assert_eq!(v["document"]["type"], "Public General Act");
        assert_eq!(v["document"]["year"], 1996);
        assert!(v["document"].get("issuer").is_none());
        assert!(Document::default().or_none().is_none());
    }

    #[test]
    fn a_retrieved_result_carries_no_expansion_marker() {
        // ! `expanded_from` is absent, ✗ null, on a retrieved result. A client
        // reading it as "was this found or reasoned to" should not have to
        // distinguish null from missing on every single hit.
        let json = serde_json::to_string(&result("UU 28/2007", Some(14), None)).unwrap();
        assert!(
            !json.contains("expanded_from"),
            "the common case must not pay for the rare one: {json}"
        );
    }

    #[test]
    fn an_expanded_result_says_what_it_was_expanded_from() {
        let mut r = result("UU 28/2007", Some(14), None);
        r.expanded_from = Some("c9".into());
        let json = serde_json::to_string(&r).unwrap();
        assert!(json.contains(r#""expanded_from":"c9""#), "{json}");
    }

    #[test]
    fn locator_prefers_the_most_precise_address_available() {
        assert_eq!(
            Locator {
                page: Some(14),
                section: Some("Pasal 9 ayat (3)".into())
            }
            .render(),
            "Pasal 9 ayat (3), p.14"
        );
        assert_eq!(
            Locator {
                page: Some(14),
                section: None
            }
            .render(),
            "p.14"
        );
        // ! Nothing recorded → empty, ✗ a placeholder like "p.?" that would
        // read as provenance a human could act on.
        assert_eq!(Locator::default().render(), "");
    }

    #[test]
    fn citations_are_numbered_from_one_in_rank_order() {
        let block = citation_block(&[
            result("UU No. 28 Tahun 2007", Some(14), Some("Pasal 9 ayat (3)")),
            result("PP No. 74 Tahun 2011", Some(3), None),
        ]);
        assert_eq!(block[0].index, 1);
        assert!(
            block[0]
                .text
                .starts_with("[1] UU No. 28 Tahun 2007, Pasal 9 ayat (3), p.14 — https://")
        );
        assert_eq!(block[1].index, 2);
        assert!(block[1].text.contains("[2] PP No. 74 Tahun 2011, p.3 — "));
    }

    #[test]
    fn the_publishers_citation_names_the_result_when_ingested() {
        // ! es_boe's title is the edition timestamp: the citation is what a person reads.
        let mut r = result("20261126T094539Z", None, Some("Artículo 53"));
        r.source.citation = Some("Real Decreto Legislativo 2/2015, Artículo 53".into());
        let block = citation_block(&[r]);
        assert_eq!(
            block[0].text,
            "[1] Real Decreto Legislativo 2/2015, Artículo 53 — https://peraturan.example/uu-28-2007.pdf"
        );
    }

    #[test]
    fn the_publishers_page_is_linked_before_the_provenance_url() {
        let mut r = result("x", None, None);
        r.source.citation = Some("§ 573 BGB".into());
        r.source.page = Some("https://www.gesetze-im-internet.de/bgb/".into());
        let block = citation_block(&[r]);
        assert_eq!(
            block[0].text,
            "[1] § 573 BGB — https://www.gesetze-im-internet.de/bgb/"
        );
    }

    #[test]
    fn a_citation_without_a_locator_still_renders_a_usable_line() {
        let block = citation_block(&[result("Untitled Source", None, None)]);
        assert_eq!(
            block[0].text,
            "[1] Untitled Source — https://peraturan.example/uu-28-2007.pdf"
        );
    }

    #[test]
    fn a_citation_without_a_url_names_the_document_instead_of_faking_a_link() {
        // ! The spike corpus has no source_url at all. The citation must still
        // be usable, and must not end in a dangling em dash or an empty link.
        let mut r = result("UU No. 28 Tahun 2007", Some(14), Some("Pasal 9"));
        r.source.url = None;
        let block = citation_block(&[r]);
        assert_eq!(block[0].text, "[1] UU No. 28 Tahun 2007, Pasal 9, p.14");
        assert!(!block[0].text.contains('—'), "no dangling separator");
    }

    #[test]
    fn the_two_empty_answers_are_distinguishable() {
        // ! They mean opposite things to a calling agent: one says stop asking
        // this engine, the other says ask it differently. Returning the same
        // shape for both is why this test exists.
        let gate = SearchResponse::no_matching_domain("q", vec![]);
        let miss = SearchResponse::no_match_in_domain("q", "id-regulations", 0.71, 5, vec![]);
        assert!(gate.results.is_empty() && miss.results.is_empty());
        assert!(gate.success && miss.success, "neither is an error");
        assert!(gate.detected_domain.is_none(), "no domain cleared the gate");
        assert_eq!(
            miss.detected_domain.as_deref(),
            Some("id-regulations"),
            "the domain DID match · saying otherwise sends the agent away"
        );
        assert_ne!(gate.hint, miss.hint, "the same hint would undo the split");
        assert_eq!(miss.clusters_probed, 5, "routing happened · report it");
    }

    #[test]
    fn no_matching_domain_succeeds_with_nothing_rather_than_guessing() {
        let r = SearchResponse::no_matching_domain("ketentuan sanksi", vec!["embed".into()]);
        assert!(
            r.success,
            "engine worked correctly · it simply found nothing"
        );
        assert!(r.detected_domain.is_none());
        assert_eq!(r.confidence, Confidence::None);
        assert!(r.results.is_empty());
        assert!(r.hint.is_some(), "must tell the agent what to do next");
        assert!(r.token_estimate > 0);
    }

    #[test]
    fn the_response_carries_no_summary_field() {
        // ! Guards the core invariant: Vera returns evidence, the agent writes
        // prose. A `summary` on the wire would mean an LLM crept into the engine.
        let json = serde_json::to_string(&SearchResponse::no_matching_domain("q", vec![])).unwrap();
        for banned in ["\"summary\":", "\"answer\":", "\"completion\":"] {
            assert!(!json.contains(banned), "{banned} must never be serialized");
        }
    }
}

#[cfg(test)]
mod currency_label {
    use super::*;

    #[test]
    fn a_long_history_is_cut_to_a_few_names_and_its_total() {
        let names = |n: usize| (0..n).map(|i| format!("Ley {i}/2020")).collect::<Vec<_>>();
        let c = Currency::capped("partially_revoked".into(), names(1), names(41));
        assert_eq!(c.revoked_by.len(), 1);
        assert_eq!(
            c.revoked_total, None,
            "a list that was not cut carries no total"
        );
        assert_eq!(c.amended_by.len(), CURRENCY_NAMES);
        assert_eq!(c.amended_total, Some(41));
        let json = serde_json::to_value(&c).expect("serializes");
        assert!(json.get("revoked_total").is_none());
        assert_eq!(json["amended_total"], 41);
        assert!(json.get("read").is_none(), "nothing to read is not sent");
    }

    #[test]
    fn a_changing_document_to_read_is_sent_by_id_and_cut_like_the_names() {
        let read = (0..5)
            .map(|i| Reference {
                id: format!("fr{i}"),
                citation: Some(format!("89 FR {i}")),
            })
            .collect();
        let c =
            Currency::capped("amended".into(), Vec::new(), vec!["89 FR 0".into()]).with_read(read);
        assert_eq!(c.read.len(), CURRENCY_NAMES);
        let json = serde_json::to_value(&c).expect("serializes");
        assert_eq!(json["read"][0]["id"], "fr0");
        assert_eq!(json["read"][0]["citation"], "89 FR 0");
    }
}
