//! Several domains, one engine (`docs/operations/SCALING.md` §4).
//!
//! ! A domain is `(database, schema)`. **Separated** is a database per corpus, for
//! production, where corpora live and are replaced apart; **unified** is one database
//! with a schema per corpus, for one box. One list, `DOMAINS_FILE`, configures both, and
//! a mix. Without it the engine serves the one database `DATABASE_URL` names, exactly as
//! before: one domain, no selection.
//!
//! ! The agent still never names a domain (`CLAUDE.md` §7.13). Each domain's own gate
//! judges the query, and the best domain that would serve it answers ([`gates`]).

use std::collections::{BTreeMap, BTreeSet, HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::Arc;

use contract::{SearchResponse, SearchResult, SummaryPayload};
use serde::Deserialize;

use crate::pipeline::Pipeline;

/// One `DOMAINS_FILE` entry.
///
/// ! It names the variable that holds the connection string, ✗ the string: a DSN carries
/// a password (`CLAUDE.md` §7.14), and this file is meant to live in git.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Entry {
    /// What `list_domains` calls it: `id_reg`, `ca_laws`.
    pub(crate) name: String,
    /// The schema the corpus lives in, in a database that holds several. Absent: `public`.
    #[serde(default)]
    pub(crate) schema: Option<String>,
    /// The corpus's BM25 vocabulary, the file Ravel wrote beside its bundle.
    pub(crate) vocab: PathBuf,
    /// The algorithms file this corpus is ranked by. Absent: `ALGORITHMS_PATH`'s.
    #[serde(default)]
    pub(crate) algorithms: Option<String>,
    /// The environment variable holding the connection string.
    #[serde(default = "default_dsn_env")]
    pub(crate) dsn_env: String,
    /// The names a query gives this corpus's jurisdiction: `Japan`, `日本`, `Japanese`.
    /// A query naming one is searched here too, beside the domain that answers it
    /// (`select`), up to `DOMAINS_PER_QUERY`. Absent: never named.
    #[serde(default)]
    pub(crate) jurisdiction: Vec<String>,
    /// The country (or union) whose law the corpus is, as a person names it: `United
    /// Kingdom`. Stamped on every result (`source.jurisdiction`). Absent: the first
    /// `jurisdiction` name.
    #[serde(default)]
    pub(crate) country: Option<String>,
    /// What the collection is, as a person names it: `UK Acts of Parliament`. Absent: none.
    #[serde(default)]
    pub(crate) collection: Option<String>,
    /// Who publishes the documents, where a person finds them: `legislation.gov.uk`.
    #[serde(default)]
    pub(crate) publisher: Option<String>,
    /// What kind of documents they are: `legislation`, `case law`, `papers`, `manuals`.
    #[serde(default)]
    pub(crate) kind: Option<String>,
    /// What the collection does NOT hold, measured in the database, so an agent can warn
    /// rather than present an old rule as current: `national laws to 2017; none later`.
    #[serde(default)]
    pub(crate) coverage: Option<String>,
    /// The languages its documents are written in, as `LANGUAGES_FILE` names them (`de`,
    /// `ja`). A query detected in one of them adds `DOMAIN_LANGUAGE_BONUS` to this domain's
    /// standing (`gates`). Absent: no language, never the bonus.
    #[serde(default)]
    pub(crate) languages: Vec<String>,
    /// How near its nearest chunk lies to a question that is NOT its own: the 99th
    /// percentile over questions drafted from the other corpora (`domain_baselines.py`).
    /// `DOMAIN_BASELINE_WEIGHT` × it is taken off this domain's standing (`gates`).
    /// Absent: 0, never corrected.
    #[serde(default)]
    pub(crate) baseline: Option<f32>,
    /// How near this domain's nearest chunk must lie for its gate to serve a question that its
    /// centroid does not (`pipeline::Config::chunk_floor`): for a collection of a few hundred
    /// chunks, whose one centroid is the average of all it holds. Absent: the centroid alone.
    #[serde(default)]
    pub(crate) chunk_floor: Option<f32>,
    /// How much farther than it lies each of this domain's results is taken when several
    /// domains' lists are merged (`settle`), where another domain lies about as near. For
    /// official guidance: it answers in plainer words than the law it explains, lies nearer,
    /// and filled the first places (`EVAL.md` §3, 2026-12-26). The scores reported are
    /// unchanged. Absent: 0.
    #[serde(default)]
    pub(crate) set_back: f32,
    /// Its texts name other countries as a matter of course (a tax authority's treaty
    /// pages), so one that names the country a question asks about is no sign that the
    /// question is answered here (`pipeline::Config::names_countries`). Absent: false.
    #[serde(default)]
    pub(crate) names_countries: bool,
    /// Searched only when the query names it (`jurisdiction`): `true` for a collection of
    /// another kind than the question usually wants, which would otherwise answer it.
    /// ! Measured 2026-12-20 (`EVAL.md` §3): French and EU case law served like any domain
    /// took statute questions from the statutes, EU legislation 84.1 → 80.7 @25 and French
    /// law 66.4 → 65.6, ✗ gaining anywhere. A person who wants a court's reading says so.
    /// Absent: false, searched whenever its gate ranks it.
    #[serde(default)]
    pub(crate) when_named: bool,
    /// The domains this one is searched beside: chosen one of them, this one is searched too,
    /// past `DOMAINS_PER_QUERY`. For a country whose statutes and regulations are two corpora:
    /// one answers with the rule and the other with its detail, and whichever lay nearer left
    /// the other unsearched (`EVAL.md` §3, 2026-12-25).
    #[serde(default)]
    pub(crate) beside: Vec<String>,
    /// Searched beside the domains chosen, ✗ instead of one: for a small collection on one
    /// subject, one country's (`"country"`) or any country's (`"world"`), see `Aside`. It takes no place of `DOMAINS_PER_QUERY` and sets no bar for the others
    /// (`pick`); the nearest one whose own gate serves is searched too. Absent: chosen like any.
    /// ! Four of 1,300 to 4,700 chunks, chosen like any domain, ranked first by their low
    /// `baseline` and left the law outside `DOMAIN_MARGIN`: 8 questions of 2,175 lost it
    /// (`EVAL.md` §3, 2026-12-26).
    #[serde(default)]
    pub(crate) aside: Option<Aside>,
    /// What the collection itself is called ("WTO", "Hague Convention"), ✗ its country. A
    /// query that says one is searched here whatever this gate says, where the law serves,
    /// and its `set_back` is waived: the asker chose. ! "A country lost its case at the WTO
    /// and ignores the ruling" was answered from EU and US law alone (`wto08`, 2026-12-27).
    /// Absent: none.
    #[serde(default)]
    pub(crate) own_names: Vec<String>,
    /// How much nearer than it lies a merge takes its results where the query says one of
    /// `own_names`. A treaty's words lie farther from a person's than a statute's: named and
    /// searched, the WTO's rules still came after 34 of the EU's (`wto07`, 2026-12-27). The
    /// scores reported are unchanged. Absent: 0.
    #[serde(default)]
    pub(crate) lead: f32,
}

/// Whose questions a collection searched aside answers (`Entry::aside`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Aside {
    /// One country's: ✗ searched where the query names another country served, and not this
    /// one. ! The UK's visa rules took places from Norway's own law on a welder hired in
    /// Stavanger (`no_w04`, 20th → 27th, 2026-12-26).
    Country,
    /// Any country's: a convention on children taken abroad is asked about by naming two
    /// other countries.
    World,
}

fn default_dsn_env() -> String {
    "DATABASE_URL".to_owned()
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct File {
    /// The file's own notes, ignored.
    #[serde(default, rename = "_doc")]
    _doc: Option<serde_json::Value>,
    domains: Vec<Entry>,
}

/// Parse and check a `DOMAINS_FILE`.
///
/// # Errors
/// Malformed JSON, an unknown key, no domain, a domain without a name, or a name twice.
pub(crate) fn parse(body: &str) -> Result<Vec<Entry>, String> {
    let file: File = serde_json::from_str(body).map_err(|e| e.to_string())?;
    if file.domains.is_empty() {
        return Err("no domains listed".to_owned());
    }
    let mut seen = BTreeSet::new();
    for e in &file.domains {
        if e.name.trim().is_empty() {
            return Err("a domain with no name".to_owned());
        }
        if !seen.insert(e.name.as_str()) {
            return Err(format!("domain {:?} listed twice", e.name));
        }
    }
    for e in &file.domains {
        if let Some(f) = e.chunk_floor.filter(|f| !(0.0..=1.0).contains(f)) {
            return Err(format!("domain {:?} chunk_floor {f}: not in 0..1", e.name));
        }
        if !(0.0..=1.0).contains(&e.set_back) {
            return Err(format!(
                "domain {:?} set_back {}: not in 0..1",
                e.name, e.set_back
            ));
        }
        if !(0.0..=1.0).contains(&e.lead) {
            return Err(format!("domain {:?} lead {}: not in 0..1", e.name, e.lead));
        }
        for b in &e.beside {
            if b == &e.name || !seen.contains(b.as_str()) {
                return Err(format!("domain {:?} beside {b:?}: no other domain", e.name));
            }
        }
    }
    Ok(file.domains)
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Jurisdictions {
    /// The file's own notes, ignored.
    #[serde(default, rename = "_doc")]
    _doc: Option<serde_json::Value>,
    /// One group per jurisdiction: every name a query may give it, in any language.
    jurisdictions: Vec<Vec<String>>,
}

/// What a `JURISDICTIONS_FILE` says against the names the domains serve.
#[derive(Debug, Default, PartialEq)]
pub(crate) struct World {
    /// The names of the groups none of whose names is served, lowercased.
    pub(crate) foreign: Vec<String>,
    /// How many groups those are.
    pub(crate) groups: usize,
    /// Every name of the groups that ARE served, lowercased: `印度尼西亚` is Indonesia
    /// though `DOMAINS_FILE` lists it only as `Indonesia`.
    pub(crate) served: Vec<String>,
}

/// Parse a `JURISDICTIONS_FILE` and split its groups by whether a domain serves them.
///
/// ! A group is foreign as a whole or not at all: `Australia` and `澳洲` are one
/// jurisdiction, and serving it under one name serves it under all of them. A served name
/// is matched exactly, ✗ contained, so a served `United Kingdom` does not serve a group
/// that merely mentions it.
/// ! A served group's names are served names: without them `印度尼西亚` (Indonesia)
/// would be refused for containing `印度` (India).
///
/// # Errors
/// Malformed JSON, an unknown key, or an empty group or name.
pub(crate) fn foreign(body: &str, served: &[String]) -> Result<World, String> {
    let file: Jurisdictions = serde_json::from_str(body).map_err(|e| e.to_string())?;
    let mut world = World::default();
    for group in &file.jurisdictions {
        let lower: Vec<String> = group.iter().map(|n| n.trim().to_lowercase()).collect();
        if lower.is_empty() || lower.iter().any(String::is_empty) {
            return Err(format!("an empty group or name: {group:?}"));
        }
        let into = if lower.iter().any(|n| served.contains(n)) {
            &mut world.served
        } else {
            world.groups += 1;
            &mut world.foreign
        };
        for n in lower {
            if !into.contains(&n) {
                into.push(n);
            }
        }
    }
    Ok(world)
}

/// A domain being served: its name and the pipeline over its corpus.
pub(crate) struct Domain {
    pub(crate) name: String,
    pub(crate) pipe: Arc<Pipeline>,
    /// Its jurisdiction's names, lowercased (`Entry::jurisdiction`).
    pub(crate) names: Vec<String>,
    /// Its documents' languages, lowercased (`Entry::languages`).
    pub(crate) languages: Vec<String>,
    /// Its off-topic nearest chunk (`Entry::baseline`), 0 when undeclared.
    pub(crate) baseline: f32,
    /// How much farther than it lies a merge takes its results (`Entry::set_back`).
    pub(crate) set_back: f32,
    /// Searched only when the query names it (`Entry::when_named`).
    pub(crate) when_named: bool,
    /// The domains it is searched beside (`Entry::beside`).
    pub(crate) beside: Vec<String>,
    /// Searched beside the chosen, ✗ instead of one (`Entry::aside`).
    pub(crate) aside: Option<Aside>,
    /// What the collection itself is called (`Entry::own_names`).
    pub(crate) own_names: Vec<String>,
    /// How much nearer a merge takes it when called by name (`Entry::lead`).
    pub(crate) lead: f32,
    /// What the collection is and where it comes from, as a reply's `collections` gives it.
    pub(crate) about: About,
}

impl Domain {
    /// Whether the query, in lower case, says this collection's own name.
    pub(crate) fn called(&self, query_lower: &str) -> bool {
        self.own_names.iter().any(|n| names(query_lower, n))
    }

    /// What moves its results in a merge: `named_bonus` when the query names it or its
    /// country, and `lead` when it says the collection's own name, which waives `set_back`.
    pub(crate) fn lean(&self, query_lower: &str, named_bonus: f32) -> Lean {
        let named = self.names.iter().any(|n| names(query_lower, n));
        lean(
            named.then_some(named_bonus),
            self.called(query_lower).then_some(self.lead),
            self.set_back,
        )
    }
}

/// `Domain::lean` on its facts: the bonus and the lead that apply, and the declared set-back.
fn lean(named: Option<f32>, called: Option<f32>, set_back: f32) -> Lean {
    Lean {
        bonus: named.unwrap_or(0.0) + called.unwrap_or(0.0),
        set_back: if called.is_some() { 0.0 } else { set_back },
    }
}

/// Names as `names` compares them: in lower case, as the query is.
/// ! Kept as declared, "WTO" was never found in a question that says it (2026-12-27).
pub(crate) fn lowered(declared: &[String]) -> Vec<String> {
    declared.iter().map(|n| n.trim().to_lowercase()).collect()
}

/// A collection described for a person: what it is, who publishes it, what kind of
/// documents, and whose they are. Each field as the registry declares it, omitted if not.
///
/// ! Once per reply (`collections`), ✗ on every result: the same on every result of a
/// domain, it cost 778 tokens a query (2026-12-19).
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize)]
pub(crate) struct About {
    pub(crate) domain: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) publisher: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) kind: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) jurisdiction: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) coverage: Option<String>,
}

/// Name every result's domain, and describe once each collection the results come from.
///
/// ! `alone`: the domain a single-domain search ran in, whose results carry no `domain`.
pub(crate) fn attribute(out: &mut serde_json::Value, domains: &[Domain], alone: Option<&str>) {
    let about: Vec<&About> = domains.iter().map(|d| &d.about).collect();
    attribute_with(out, &about, alone);
}

fn attribute_with(out: &mut serde_json::Value, described: &[&About], alone: Option<&str>) {
    let Some(results) = out
        .get_mut("results")
        .and_then(serde_json::Value::as_array_mut)
    else {
        return;
    };
    let mut used: Vec<String> = Vec::new();
    for r in results.iter_mut() {
        let name = r
            .get("domain")
            .and_then(serde_json::Value::as_str)
            .map(str::to_owned)
            .or_else(|| alone.map(str::to_owned));
        if let Some(n) = name {
            if r.get("domain").is_none() {
                r["domain"] = serde_json::Value::String(n.clone());
            }
            if !used.contains(&n) {
                used.push(n);
            }
        }
    }
    let about: Vec<&About> = used
        .iter()
        .filter_map(|n| described.iter().find(|a| &a.domain == n).copied())
        .collect();
    if !about.is_empty() {
        out["collections"] = serde_json::json!(about);
    }
}

/// What a domain's standing is made of besides its nearest chunk (`gates`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct Weights {
    /// `DOMAIN_LEXICAL_WEIGHT`: × the gate's lexical evidence.
    pub(crate) lexical: f32,
    /// `DOMAIN_LANGUAGE_BONUS`: added when the domain declares the query's language.
    pub(crate) language_bonus: f32,
    /// `DOMAIN_BASELINE_WEIGHT`: × the domain's `baseline`, taken off.
    pub(crate) baseline: f32,
}

/// How far a gate looks (`gates`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Looks {
    /// `GATE_CLUSTERS`: of the clusters a gate probes, how many its first look reads. 0: all,
    /// and there is no second look.
    pub(crate) clusters: usize,
    /// `GATE_FULL_DOMAINS`: how many domains, best first by that look, are then read in full.
    pub(crate) full: usize,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct LanguagesFile {
    /// The file's own notes, ignored.
    #[serde(default, rename = "_doc")]
    _doc: Option<serde_json::Value>,
    /// Tried first, in order: a query holding any character of a range is in that language.
    #[serde(default)]
    scripts: Vec<ScriptEntry>,
    /// Then the language whose words the query holds most of; a tie is no language.
    #[serde(default)]
    stopwords: BTreeMap<String, Vec<String>>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ScriptEntry {
    language: String,
    /// Code point ranges, `"3040-30FF"`, hexadecimal, inclusive.
    ranges: Vec<String>,
}

/// How a query's language is told (`LANGUAGES_FILE`, `DOMAIN_LANGUAGE_BONUS`).
///
/// ! Declared, ✗ compiled in: which scripts and words mark a language is data about the
/// languages served, as the jurisdictions are. Deliberately coarse: a script decides
/// Japanese and Chinese, the most frequent function words the Latin-script languages; a
/// query with none of them, or a tie, has no language and earns no domain the bonus.
///
/// ! Why it exists. With one vector space for every language, a German question about
/// household insurance lay nearer English policy text in the US Federal Register (0.631)
/// than the German insurance law (0.577), and `us_fr` answered it (2026-12-15,
/// `HUMAN.md` §6). Replayed over the recorded verdicts, a bonus of 0.05 for the domain in
/// the question's language put the right country first in 129 of 181 human questions
/// (120 without) and 2,097 of 2,480 article and issue questions (2,086); a bonus that
/// decides alone (1.0) lost the article sets (1,990): EU and English corpora answer
/// questions asked in other languages.
#[derive(Debug, Default)]
pub(crate) struct Languages {
    scripts: Vec<(String, Vec<(u32, u32)>)>,
    stopwords: Vec<(String, HashSet<String>)>,
}

impl Languages {
    /// Parse a `LANGUAGES_FILE`.
    ///
    /// # Errors
    /// Malformed JSON, an unknown key, an empty language, or a range that is not `HEX-HEX`
    /// in order.
    pub(crate) fn parse(body: &str) -> Result<Self, String> {
        let file: LanguagesFile = serde_json::from_str(body).map_err(|e| e.to_string())?;
        let mut out = Self::default();
        for s in file.scripts {
            let lang = s.language.trim().to_lowercase();
            if lang.is_empty() {
                return Err("a script with no language".to_owned());
            }
            let mut ranges = Vec::new();
            for r in &s.ranges {
                let bad = || format!("{lang}: range {r:?} is not HEX-HEX in order");
                let (a, b) = r.split_once('-').ok_or_else(bad)?;
                let a = u32::from_str_radix(a.trim(), 16).map_err(|_| bad())?;
                let b = u32::from_str_radix(b.trim(), 16).map_err(|_| bad())?;
                if a > b {
                    return Err(bad());
                }
                ranges.push((a, b));
            }
            out.scripts.push((lang, ranges));
        }
        for (lang, words) in file.stopwords {
            let lang = lang.trim().to_lowercase();
            if lang.is_empty() {
                return Err("stopwords with no language".to_owned());
            }
            let set = words
                .iter()
                .map(|w| w.trim().to_lowercase())
                .filter(|w| !w.is_empty());
            out.stopwords.push((lang, set.collect()));
        }
        Ok(out)
    }

    /// How many languages it can tell.
    pub(crate) fn len(&self) -> usize {
        self.scripts.len() + self.stopwords.len()
    }

    /// The query's language, or `None` when nothing marks one or two tie.
    pub(crate) fn detect(&self, query: &str) -> Option<&str> {
        for (lang, ranges) in &self.scripts {
            let held = |c: char| ranges.iter().any(|&(a, b)| (a..=b).contains(&u32::from(c)));
            if query.chars().any(held) {
                return Some(lang);
            }
        }
        let lower = query.to_lowercase();
        let words: Vec<&str> = lower
            .split(|c: char| !c.is_alphanumeric())
            .filter(|w| !w.is_empty())
            .collect();
        let mut best: Option<(&str, usize)> = None;
        let mut tie = false;
        for (lang, set) in &self.stopwords {
            let n = words.iter().filter(|w| set.contains(**w)).count();
            match best {
                _ if n == 0 => {}
                Some((_, m)) if n == m => tie = true,
                Some((_, m)) if n < m => {}
                _ => {
                    best = Some((lang, n));
                    tie = false;
                }
            }
        }
        if tie { None } else { best.map(|(l, _)| l) }
    }
}

/// How many domains one query searches, and which (`DOMAINS_PER_QUERY`, `DOMAIN_MARGIN`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Selection {
    /// At most this many domains. 1 is the engine before multi-domain search: the winner.
    pub(crate) max: usize,
    /// A domain that serves the query and whose nearest chunk is within this cosine of the
    /// winner's is searched too. 0 searches only ties; 1 every domain that serves.
    pub(crate) margin: f32,
    /// `DOMAIN_RANK=evidence`: rank by the evidence alone (`holds`, then `standing`), and let a
    /// domain's own gate decide only whether the query is legal at all (`pick_by_evidence`).
    /// `false` (`serves`) is the engine every number before 2026-12-14 was measured on.
    pub(crate) by_evidence: bool,
    /// `DOMAIN_NAMED` (`Named`).
    pub(crate) named: Named,
    /// `DOMAIN_NAMED_FLOOR`: under `Named::Legal`, how near the named domain's nearest chunk
    /// must lie for a query no gate serves to be searched there.
    pub(crate) named_floor: f32,
}

/// What naming a served jurisdiction does (`DOMAIN_NAMED`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Named {
    /// The named domain is searched after the winner, as every number before 2026-12-20 was
    /// measured on.
    Off,
    /// The named domains alone, and the query legal when one of them holds it
    /// (`named_alone`). Measured 2026-12-20: 89.4 → 88.7 @25 on 13 sets (`EVAL.md` §3).
    Only,
    /// Only a query no gate serves changes: legal when a named domain holds it and its
    /// nearest chunk reaches `named_floor`, and then searched in the named domains
    /// (`named_alone`). Every query a gate serves is selected as under `Off`.
    /// ! The floor, ✗ holding alone: "Who won the Tour de France in 2019?" names France and
    /// French law holds 0.68 of its words; its nearest chunk lies at 0.553, the cannabis
    /// question's in Canada's law at 0.674 (2026-12-20, `EVAL.md` §3).
    Legal,
}

/// The domains whose gate a search of `query` asks: those that may search it (`may_search`).
///
/// ! Before the gates, ✗ after: a gate reads the vectors of every cluster it probes, nine
/// tenths of what a search reads (`HARDWARE.md` §2), and until 2026-12-24 two of `std`'s 20
/// were asked on every query only for their verdicts to be dropped. The choice is the same.
pub(crate) fn asked<'a>(domains: &'a [Domain], query: &str) -> Vec<&'a Domain> {
    let lower = query.to_lowercase();
    domains
        .iter()
        .filter(|d| may_search(d.when_named, &d.names, &lower))
        .collect()
}

/// `DOMAIN_CHOICE`: whose words choose the domains, when the agent sent a rewording.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Choice {
    /// The person's, as before 2026-12-25.
    Question,
    /// The agent's first rewording alone.
    Rewording,
    /// The question and the first rewording, as one text.
    Both,
}

impl Choice {
    /// `None` for a name that is no choice.
    pub(crate) fn parse(s: &str) -> Option<Self> {
        match s {
            "question" => Some(Self::Question),
            "rewording" => Some(Self::Rewording),
            "both" => Some(Self::Both),
            _ => None,
        }
    }

    /// The text the domains are compared on; `None` where the question chooses alone.
    fn words(self, question: &str, rewordings: &[String]) -> Option<String> {
        let first = rewordings
            .iter()
            .map(|w| w.trim())
            .find(|w| !w.is_empty())?;
        match self {
            Self::Question => None,
            Self::Rewording => Some(first.to_owned()),
            Self::Both => Some(format!("{}\n{first}", question.trim())),
        }
    }
}

/// The words the corpora are chosen by, when the question's own centroids admit it to some
/// corpus and nothing in it needs its own gates (`Pipeline::admits`). `None`: the question.
///
/// ! An agent words the rule it expects, and that lies nearer the law than a person's account
/// of a day at work: on 237 human questions the right corpus came first for 212 by the
/// rewording and 163 by the question (`EVAL.md` §3). ! But a rewording drops what the question
/// names (`Canada`, `HHS`), so alone it sent statute questions elsewhere: `both` keeps the two.
/// ! Whether a query is legal at all is still the question's to say: a rewording of an
/// off-topic question reads like law.
pub(crate) async fn chooser(
    choice: Choice,
    domains: &[&Domain],
    question: &str,
    rewordings: &[String],
) -> Option<String> {
    let words = choice.words(question, rewordings)?;
    let mut said = Vec::with_capacity(domains.len());
    for d in domains {
        // A corpus that fails to answer is left to its gate, which reports the failure.
        if let Ok(verdict) = d.pipe.admits(question).await {
            said.push(verdict);
        }
    }
    admitted(&said).then_some(words)
}

/// Whether the question may leave the choice to a rewording, from what each corpus says of it
/// (`Pipeline::admits`): some corpus admits it, and none needs its own gate asked.
fn admitted(said: &[Option<bool>]) -> bool {
    said.iter().all(Option::is_some) && said.contains(&Some(true))
}

/// Whether a domain may search `query_lower`: always, unless it is searched only when named
/// (`Entry::when_named`) and the query names none of its names.
pub(crate) fn may_search(when_named: bool, names_of: &[String], query_lower: &str) -> bool {
    !when_named || names_of.iter().any(|n| names(query_lower, n))
}

/// Whether `query` names this jurisdiction. A Latin name is a whole word (`Japan` ✗ in
/// `Japanese`, which is its own name); any other script, a substring (`日本`).
///
/// ! `Intia*` is a word that begins so: Finnish puts its prepositions on the end of a name,
/// and "miten avioero haetaan Intiassa" named no country (2026-12-26).
pub(crate) fn names(query_lower: &str, name: &str) -> bool {
    let (name, open) = name.strip_suffix('*').map_or((name, false), |n| (n, true));
    if name.is_empty() {
        return false;
    }
    if !name.is_ascii() {
        return query_lower.contains(name);
    }
    let word = |c: char| c.is_alphanumeric();
    query_lower.match_indices(name).any(|(at, _)| {
        let before = query_lower[..at].chars().next_back();
        let after = query_lower[at + name.len()..].chars().next();
        !before.is_some_and(word) && (open || !after.is_some_and(word))
    })
}

/// The domains one query is searched in, best first: the winner, then the domains the query
/// names, then those whose nearest chunk is within `margin` of the winner's, at most `max`.
///
/// ! Only when the winner serves. A query no domain serves is refused as before, by the
/// winner's own gate: naming a country does not make an off-topic question a legal one.
/// ! A named domain is searched even if its own gate would refuse: an English question
/// about Japanese law can lie below Japan's floor (0.60, measured on Japanese questions)
/// and still be the question the caller asked. A gate that FAILED is never searched.
/// ! Ties go to the order `gates` ranked them in, so the selection is deterministic.
pub(crate) fn select<'a, 'v>(
    verdicts: &'v [Verdict<'a>],
    query: &str,
    sel: Selection,
) -> Vec<&'v Verdict<'a>> {
    let lower = query.to_lowercase();
    let seen: Vec<Seen> = verdicts
        .iter()
        .map(|v| Seen {
            serves: v.serves,
            holds: v.holds,
            failed: v.failed,
            standing: v.standing,
            named: v.domain.names.iter().any(|n| names(&lower, n)),
            cites: v.cites,
            narrow: v.narrow,
            nearest_chunk: v.nearest_chunk,
            aside: v.domain.aside,
            called: v.domain.called(&lower),
        })
        .collect();
    let mut chosen = pick(&seen, sel);
    // ! ✗ beside a refusal: the one domain `pick` gives then is there to refuse.
    if sel.max > 1 && legal(verdicts, query, sel) {
        let all: Vec<_> = verdicts
            .iter()
            .map(|v| (v.domain.name.as_str(), v.domain.beside.as_slice(), v.failed))
            .collect();
        chosen.extend(partners(&all, &chosen));
    }
    chosen.into_iter().map(|i| &verdicts[i]).collect()
}

/// The domains searched beside the `chosen` ones, of `(name, beside, failed)` (`Entry::beside`).
/// ! Partners of the chosen alone, ✗ of each other: two corpora declared beside each other
/// bring one another, not a chain.
fn partners(all: &[(&str, &[String], bool)], chosen: &[usize]) -> Vec<usize> {
    (0..all.len())
        .filter(|i| !chosen.contains(i) && !all[*i].2)
        .filter(|&i| {
            chosen
                .iter()
                .any(|&c| all[i].1.iter().any(|b| b == all[c].0))
        })
        .collect()
}

/// What selection reads of one domain's verdict.
#[derive(Debug, Clone, Copy)]
// ! Four independent facts of one verdict, ✗ states of one machine.
#[allow(clippy::struct_excessive_bools)]
struct Seen {
    serves: bool,
    holds: bool,
    failed: bool,
    standing: f32,
    named: bool,
    cites: bool,
    narrow: bool,
    nearest_chunk: f32,
    aside: Option<Aside>,
    /// The query says the collection's own name (`Entry::own_names`).
    called: bool,
}

/// `pick_among` the domains that are not `aside`, then the nearest of those that are whose
/// gate serves. Where only collections searched aside serve, they are chosen like any other.
fn pick(seen: &[Seen], sel: Selection) -> Vec<usize> {
    let law = |v: &Seen| v.aside.is_none();
    let abroad = seen.iter().any(|v| law(v) && v.named && !v.failed);
    let fits = |v: &Seen| v.aside != Some(Aside::Country) || v.named || !abroad;
    let among = |keep: &dyn Fn(&Seen) -> bool| -> Vec<usize> {
        let at: Vec<usize> = (0..seen.len()).filter(|&i| keep(&seen[i])).collect();
        let kept: Vec<Seen> = at.iter().map(|&i| seen[i]).collect();
        let picked = pick_among(&kept, sel);
        picked.into_iter().map(|i| at[i]).collect()
    };
    if !seen.iter().any(|v| law(v) && v.serves && !v.failed) {
        return among(&fits);
    }
    let mut out = among(&law);
    if sel.max > 1 {
        let serving = |i: &usize| {
            let v = &seen[*i];
            !law(v) && (v.serves || v.called) && !v.failed && fits(v)
        };
        out.extend((0..seen.len()).filter(serving).reduce(|a, b| {
            let rank = |i: usize| (seen[i].called, seen[i].standing);
            if rank(b) > rank(a) { b } else { a }
        }));
    }
    out
}

/// `select` over verdicts as `gates` ranked them: the indices searched, in order.
///
/// ! A corpus the query cites word for word comes first, whatever its cosines: "Quote
/// `Cap. 571 s. 270`" names one provision of one corpus, and a citation lies near nothing.
fn pick_among(seen: &[Seen], sel: Selection) -> Vec<usize> {
    let mut out: Vec<usize> = (0..seen.len())
        .filter(|&i| seen[i].cites && !seen[i].failed)
        .collect();
    if out.is_empty() {
        return pick_uncited(seen, sel);
    }
    for i in pick_uncited(seen, sel) {
        if !out.contains(&i) && seen[i].serves {
            out.push(i);
        }
    }
    out.truncate(sel.max.max(1));
    out
}

fn pick_uncited(seen: &[Seen], sel: Selection) -> Vec<usize> {
    let refused = !seen.iter().any(|v| v.serves && !v.failed);
    let near = seen
        .iter()
        .any(|v| v.named && v.holds && !v.failed && v.nearest_chunk >= sel.named_floor);
    if (sel.named == Named::Only || (sel.named == Named::Legal && refused && near))
        && let Some(named) = named_alone(seen, sel)
    {
        return named;
    }
    if sel.by_evidence {
        return pick_by_evidence(seen, sel);
    }
    let Some(first) = seen.first() else {
        return Vec::new();
    };
    let mut out = vec![0];
    if !first.serves || sel.max <= 1 {
        return out;
    }
    let near = |v: &Seen| v.serves && v.standing >= first.standing - sel.margin;
    let named: Vec<usize> = (1..seen.len())
        .filter(|&i| !seen[i].failed && seen[i].named)
        .collect();
    let close: Vec<usize> = (1..seen.len())
        .filter(|&i| !seen[i].failed && !seen[i].named && near(&seen[i]))
        .collect();
    out.extend(named.into_iter().chain(close).take(sel.max - 1));
    out
}

/// `pick` under `DOMAIN_NAMED=only`: the domains the query names, those that hold it first,
/// then by standing, at most `max`; `None` when it names none, or none of those named holds it
/// or serves it.
///
/// ! Found by the plain agent on the 181 human questions (`HUMAN.md` §8): "Under Canadian law,
/// how many cannabis plants may an adult grow at home?" was refused, though Canada's Cannabis
/// Act holds the answer, because no gate served; "…I live in Canada" was answered from
/// Germany's `KCanG`, ranked above the named domain by its nearer chunk. A person who names the
/// country has said whose law they want.
/// ! Holding the question, ✗ only naming the country: "what is the capital of Canada" names
/// it too, and stays refused unless Canada's own documents hold it.
fn named_alone(seen: &[Seen], sel: Selection) -> Option<Vec<usize>> {
    let mut named: Vec<usize> = (0..seen.len())
        .filter(|&i| seen[i].named && !seen[i].failed)
        .collect();
    if !named.iter().any(|&i| seen[i].holds || seen[i].serves) {
        return None;
    }
    // ! Stable: ties keep the order `gates` ranked them in.
    named.sort_by(|&a, &b| {
        seen[b]
            .holds
            .cmp(&seen[a].holds)
            .then(seen[b].standing.total_cmp(&seen[a].standing))
    });
    named.truncate(sel.max.max(1));
    Some(named)
}

/// Whether a query is searched at all: some domain's gate serves it, or, under
/// `DOMAIN_NAMED=only`, a domain it names holds it (`named_alone`).
pub(crate) fn legal(verdicts: &[Verdict<'_>], query: &str, sel: Selection) -> bool {
    if verdicts.iter().any(|v| v.serves && !v.failed) {
        return true;
    }
    if sel.named == Named::Off {
        return false;
    }
    let lower = query.to_lowercase();
    let floor = if sel.named == Named::Legal {
        sel.named_floor
    } else {
        f32::NEG_INFINITY
    };
    verdicts.iter().any(|v| {
        !v.failed
            && v.holds
            && v.nearest_chunk >= floor
            && v.domain.names.iter().any(|n| names(&lower, n))
    })
}

/// `pick` under `DOMAIN_RANK=evidence`.
///
/// ! Whether a corpus's own gate serves is a floor measured on that corpus's own questions
/// (its centroids), ✗ evidence that it answers better than another. Measured on the human
/// sets (2026-12-14, `HUMAN.md` §6): in 10 of the 64 questions another country answered, the
/// right corpus's gate refused though its nearest chunk lay nearest of all (a Spanish
/// tenant, 0.702 against the French gazette's 0.591), so `serves` first sent the question to
/// whichever corpus served. Here the gates decide only that the query is legal (some domain
/// serves; none, and it is refused by the winner's gate as before); which domains search it
/// is the evidence: the ones whose documents hold it, then the nearest chunk with its
/// lexical weight. A chosen domain whose gate refused is searched without asking again, as
/// a named one is.
fn pick_by_evidence(seen: &[Seen], sel: Selection) -> Vec<usize> {
    if seen.is_empty() {
        return Vec::new();
    }
    if !seen.iter().any(|v| v.serves && !v.failed) {
        return vec![0];
    }
    // ! ✗ a domain only looked at narrowly: its nearest chunk is a lower bound, and it does
    // not compare with one read in full (`GATE_CLUSTERS`).
    let mut order: Vec<usize> = (0..seen.len())
        .filter(|&i| !seen[i].failed && !seen[i].narrow)
        .collect();
    if order.is_empty() {
        return vec![0];
    }
    // ! Stable: ties keep the order `gates` ranked them in.
    order.sort_by(|&a, &b| {
        seen[b]
            .holds
            .cmp(&seen[a].holds)
            .then(seen[b].standing.total_cmp(&seen[a].standing))
    });
    let first = order[0];
    let mut out = vec![first];
    if sel.max <= 1 {
        return out;
    }
    let rest = || order.iter().copied().skip(1);
    let named = rest().filter(|&i| seen[i].named);
    let close =
        rest().filter(|&i| !seen[i].named && seen[i].standing >= seen[first].standing - sel.margin);
    out.extend(named.chain(close).take(sel.max - 1));
    out
}

/// One domain's gate on one query.
// ! Independent facts of one verdict, ✗ states of one machine.
#[allow(clippy::struct_excessive_bools)]
pub(crate) struct Verdict<'a> {
    pub(crate) domain: &'a Domain,
    pub(crate) serves: bool,
    pub(crate) similarity: f32,
    /// The cosine of the nearest chunk in the probed clusters: what selection ranks by.
    pub(crate) nearest_chunk: f32,
    /// The share of the query, by IDF mass, this corpus's own top documents hold (the
    /// gate's lexical half, `bm25::Vectorizer::evidence`).
    pub(crate) lexical: f32,
    /// `lexical` reaches `DOMAIN_SELECT_LEXICAL`: this corpus's documents hold the question.
    pub(crate) holds: bool,
    /// The query holds one of this corpus's citations word for word (`RouteExplain::cites`).
    pub(crate) cites: bool,
    /// The gate could not be asked (the embedder or the database failed).
    pub(crate) failed: bool,
    /// Its nearest chunk was looked for in the first `GATE_CLUSTERS` clusters alone.
    pub(crate) narrow: bool,
    /// The domain declares the language the query was detected in (`Languages`).
    pub(crate) same_language: bool,
    /// What ranks domains that serve and hold the query alike, and what `DOMAIN_MARGIN` is
    /// measured on: `nearest_chunk + DOMAIN_LEXICAL_WEIGHT × lexical`. At weight 0 it is the
    /// nearest chunk, as every number before 2026-12-12 was measured.
    pub(crate) standing: f32,
}

/// Every domain's gate on `query`, best first: the domains that would serve; of those, the
/// ones whose documents hold the question (`lexical >= min_lexical`); then the nearest
/// chunk in each one's probed clusters.
///
/// ! The nearest chunk, ✗ the nearest centroid. Both are cosines in the one vector space
/// every domain declares, but a centroid is an average whose height depends on how its
/// corpus was clustered, and it does not compare across corpora. Measured with six domains
/// loaded (2026-11-28, `SCALING.md` §4): by centroid, 37 of 114 Canadian
/// questions went to another domain, 26 of them to US CFR, whose centroids lay nearer
/// though its passages did not (ca024: US 0.657 against Canada 0.573 by centroid, Canada
/// 0.707 against US 0.669 by chunk). Chosen on the training questions of all six sets
/// (1297): by centroid 1259 selected correctly, by nearest chunk 1291, Canada 49 → 66 of
/// 66; checked once on the holdout (398): 372 → 394, Canada 33 → 51 of 53.
///
/// ! The lexical floor came first, with two domains. Measured on the Indonesian fresh set,
/// an Indonesian question on marine pollution (s462) lay nearer a Canadian centroid
/// (0.656) than an Indonesian one (0.644), and Canada answered it, though only 9% of the question's IDF mass was in Canada's own
/// top documents. ✗ similarity × lexical evidence: lexical evidence is lopsided across
/// languages (English Canadian questions score 0.4-0.7 against the Indonesian corpus, which
/// holds English words), and the product sent two Canadian questions to Indonesia. As a
/// floor it only demotes a corpus that plainly does not hold the question. The floor was
/// chosen on the training questions (`queries.json`, Canada's calibration set): 0.20-0.30
/// all selected every one of 670 correctly, and the lowest a right domain scored was 0.24.
///
/// ! A big corpus finds a near chunk for anything. The nearest chunk is a maximum, and a
/// maximum over 2.6 million chunks (`fr_jorf`) lies higher than one over 47 thousand
/// (`fi_finlex`) for the same unrelated question: a Norwegian question on hiring a welder
/// (`no_w04`) lay 0.661 from the French gazette, 0.575 from Norway's own law. So each
/// domain may declare `baseline`, how near its nearest chunk lies to questions that are
/// not its own, and `weights.baseline` × it is taken off: what ranks is how far a domain
/// rises above its own noise (`EVAL.md` §3, 2026-12-17).
///
/// ! The first domain alone, then the rest `concurrency` at a time (`DOMAIN_CONCURRENCY`):
/// each asks the embedder for the same text, and after the first the embedder's query
/// cache answers (`EMBEDDING.md`, `QUERY_CACHE`), so what is left per domain is its
/// centroids, one lexical probe and one dense probe of the probed clusters, `LIMIT 1`.
/// At 1 they run one after another, as every number before 2026-12-11 was measured; the
/// verdicts and their order are the same at any number.
///
/// ! In two steps with `GATE_CLUSTERS`: the nearest cluster or two everywhere, then all of
/// them in the `GATE_FULL_DOMAINS` domains that look ranks first and in those the query names
/// or whose language it is in.
/// Twenty gates reading twelve clusters each are nine tenths of what a search reads, for one
/// number a domain, and at most three are searched (`HARDWARE.md` §2). Every gate still says
/// whether it serves: that rests on the centroid and the words, ✗ on the nearest chunk.
///
/// ! `question` is what the person wrote, `query` what the corpora are compared on: the same,
/// or under `DOMAIN_CHOICE=rewording` the agent's rewording. A place is named in the question.
pub(crate) async fn gates<'a>(
    domains: &[&'a Domain],
    (question, query): (&str, &str),
    min_lexical: f32,
    weights: Weights,
    concurrency: usize,
    looks: Looks,
    language: Option<&str>,
) -> Vec<Verdict<'a>> {
    let width = if looks.clusters == 0 {
        usize::MAX
    } else {
        looks.clusters
    };
    let mut replies: Vec<Option<Result<_, _>>> = Vec::with_capacity(domains.len());
    replies.resize_with(domains.len(), || None);
    if let Some(first) = domains.first() {
        replies[0] = Some(first.pipe.explain_within(query, width).await);
    }
    let permits = Arc::new(tokio::sync::Semaphore::new(concurrency.max(1)));
    let mut tasks = tokio::task::JoinSet::new();
    for (i, domain) in domains.iter().enumerate().skip(1) {
        let (permits, pipe, query) = (permits.clone(), domain.pipe.clone(), query.to_owned());
        tasks.spawn(async move {
            let _permit = permits.acquire_owned().await;
            (i, pipe.explain_within(&query, width).await)
        });
    }
    while let Some(joined) = tasks.join_next().await {
        if let Ok((i, reply)) = joined {
            replies[i] = Some(reply);
        }
    }
    // What the first look left unread, by domain.
    let unread: Vec<Vec<i32>> = replies
        .iter()
        .map(|r| match r {
            Some(Ok(r)) => r.clusters_probed[r.clusters_scanned..].to_vec(),
            _ => Vec::new(),
        })
        .collect();
    let mut out: Vec<Verdict<'a>> = domains
        .iter()
        .zip(replies)
        .map(|(&domain, reply)| {
            let same_language = language.is_some_and(|l| domain.languages.iter().any(|d| d == l));
            let bonus = if same_language {
                weights.language_bonus
            } else {
                0.0
            } - weights.baseline * domain.baseline;
            match reply {
                Some(Ok(r)) => Verdict {
                    domain,
                    serves: !r.would_refuse,
                    similarity: r.centroid_similarity,
                    nearest_chunk: r.nearest_chunk,
                    lexical: r.lexical_evidence,
                    holds: r.lexical_evidence >= min_lexical,
                    cites: r.cites,
                    failed: false,
                    narrow: r.clusters_scanned < r.clusters_probed.len(),
                    same_language,
                    standing: standing(r.nearest_chunk, r.lexical_evidence, weights.lexical)
                        + bonus,
                },
                Some(Err(_)) | None => Verdict {
                    domain,
                    serves: false,
                    similarity: f32::NEG_INFINITY,
                    nearest_chunk: f32::NEG_INFINITY,
                    lexical: 0.0,
                    holds: false,
                    cites: false,
                    failed: true,
                    narrow: false,
                    same_language,
                    standing: f32::NEG_INFINITY,
                },
            }
        })
        .collect();
    look_again(&mut out, &unread, (question, query), looks.full, &permits).await;
    rank(&mut out);
    out
}

/// The second look of a two-step gate: the clusters the first one left `unread`, in the
/// domains `read_in_full` picks. `verdicts` still in the order of the domains asked.
async fn look_again(
    verdicts: &mut [Verdict<'_>],
    unread: &[Vec<i32>],
    (question, query): (&str, &str),
    full: usize,
    permits: &Arc<tokio::sync::Semaphore>,
) {
    let lower = question.to_lowercase();
    let looks: Vec<Look> = verdicts
        .iter()
        .map(|v| Look {
            failed: v.failed,
            holds: v.holds,
            standing: v.standing,
            always: v.same_language || v.domain.names.iter().any(|n| names(&lower, n)),
        })
        .collect();
    let mut again = tokio::task::JoinSet::new();
    for i in read_in_full(&looks, full) {
        if !unread[i].is_empty() {
            let (permits, pipe) = (permits.clone(), verdicts[i].domain.pipe.clone());
            let (query, clusters) = (query.to_owned(), unread[i].clone());
            again.spawn(async move {
                let _permit = permits.acquire_owned().await;
                (i, pipe.nearest_in(&query, &clusters).await)
            });
        }
    }
    while let Some(joined) = again.join_next().await {
        match joined {
            Ok((i, Ok(found))) => verdicts[i].widen(found),
            Ok((i, Err(_))) => verdicts[i].failed = true,
            Err(_) => {}
        }
    }
}

impl Verdict<'_> {
    /// Take in the nearest chunk of the clusters the first look left out.
    fn widen(&mut self, found: Option<f32>) {
        let nearer = found.map_or(0.0, |f| (f - self.nearest_chunk).max(0.0));
        self.nearest_chunk += nearer;
        self.standing += nearer;
        self.narrow = false;
    }
}

/// What the choice of domains to read in full rests on (`read_in_full`).
#[derive(Debug, Clone, Copy)]
struct Look {
    failed: bool,
    holds: bool,
    standing: f32,
    /// The query names it, or is in its language.
    always: bool,
}

/// The domains a two-step gate reads in full: the `full` best by the first look, ordered as
/// `pick_by_evidence` orders them, and wherever it ranks every one the query names or whose
/// language it is in.
///
/// ! The named too: they are searched before the merely close, and a Canadian question naming
/// its province was sent elsewhere without them (`ca_w07`, replayed 2026-12-24). ! And those of
/// its language: the nearest chunk may lie in a far cluster, and after one cluster the law of
/// the asker's own country ranked 8th and 13th of 18 (`de_w03`, first with every gate read in
/// full and lost without; `fr_w11`).
fn read_in_full(looks: &[Look], full: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..looks.len()).filter(|&i| !looks[i].failed).collect();
    order.sort_by(|&a, &b| {
        looks[b]
            .holds
            .cmp(&looks[a].holds)
            .then(looks[b].standing.total_cmp(&looks[a].standing))
    });
    let rest = order.split_off(full.min(order.len()));
    order.extend(rest.into_iter().filter(|&i| looks[i].always));
    order
}

/// `nearest_chunk + weight × lexical` (`Verdict::standing`).
fn standing(nearest_chunk: f32, lexical: f32, weight: f32) -> f32 {
    nearest_chunk + weight * lexical
}

fn rank(verdicts: &mut [Verdict<'_>]) {
    verdicts.sort_by(|a, b| {
        order(
            (a.serves, a.holds, a.standing),
            (b.serves, b.holds, b.standing),
        )
    });
}

/// `(serves, holds, standing)`, best first.
fn order(a: (bool, bool, f32), b: (bool, bool, f32)) -> std::cmp::Ordering {
    b.0.cmp(&a.0).then(b.1.cmp(&a.1)).then(b.2.total_cmp(&a.2))
}

/// The progress line that says which domain answered and why the others did not.
pub(crate) fn describe(verdicts: &[Verdict<'_>]) -> String {
    let parts: Vec<String> = verdicts
        .iter()
        .map(|v| {
            if v.failed {
                format!("{} gate failed", v.domain.name)
            } else {
                let verdict = if v.serves { "serves" } else { "refuses" };
                format!(
                    "{} {:.3} lexical {:.2} chunk {:.3} {verdict}",
                    v.domain.name, v.similarity, v.lexical, v.nearest_chunk
                )
            }
        })
        .collect();
    format!("domains \u{b7} {}", parts.join(" \u{b7} "))
}

/// How several domains' results become one reply (`DOMAIN_MERGE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Merge {
    /// One list of `top_k`: each domain's own order kept, the next result taken from the
    /// domain whose next result lies nearest the query by dense cosine, the one score every
    /// domain measures in the same space (one declared vector space, `CLAUDE.md` §5.2).
    Dense,
    /// Each domain's list whole, one after another, winner first: a comparison across
    /// jurisdictions reads every country's answer, ✗ only the nearest country's.
    Grouped,
    /// One list of `top_k`, the domains taking turns, winner first: rank against rank, ✗
    /// cosine against cosine, so no corpus is held back for lying further from the query.
    Ranks,
}

impl Merge {
    pub(crate) fn parse(s: &str) -> Option<Self> {
        match s {
            "dense" => Some(Self::Dense),
            "grouped" => Some(Self::Grouped),
            "ranks" => Some(Self::Ranks),
            _ => None,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Dense => "dense",
            Self::Grouped => "grouped",
            Self::Ranks => "ranks",
        }
    }
}

/// What moves one domain's results in a merge.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Lean {
    /// `DOMAIN_NAMED_BONUS`, when the query names the domain.
    pub(crate) bonus: f32,
    /// `Entry::set_back`.
    pub(crate) set_back: f32,
}

/// Each reply with the bonus `merge` compares it by: its own, less its `set_back` where a
/// domain without one lies about as near, its best result less than `margin` farther.
///
/// ! Guidance that lies clearly nearer keeps its place: it alone holds the answer then. Set
/// back always, HMRC's manuals lost 11 of 58 tax questions @25 on the way to the same gain for
/// the Acts, ✗ 7 (`studies/merge_sim.py`, 2026-12-26).
pub(crate) fn settle(
    replies: Vec<(String, Lean, SearchResponse)>,
    margin: f32,
) -> Vec<(String, f32, SearchResponse)> {
    let best = |r: &SearchResponse| r.results.iter().map(|x| x.scores.dense).reduce(f32::max);
    let law = replies
        .iter()
        .filter(|(_, lean, _)| lean.set_back <= 0.0)
        .filter_map(|(_, _, r)| best(r))
        .reduce(f32::max);
    replies
        .into_iter()
        .map(|(name, lean, r)| {
            let near = matches!((best(&r), law), (Some(at), Some(law)) if at - law < margin);
            let back = if near { lean.set_back } else { 0.0 };
            (name, lean.bonus - back, r)
        })
        .collect()
}

/// Several domains' replies to one query as one reply, the first domain's (the winner's)
/// fields kept. Every result is tagged with its domain.
///
/// ! Fused and factor scores are ranks within one corpus and do not compare across
/// corpora; only the dense cosine does. So `Dense` never reorders a domain's own list, it
/// only decides which domain's next result comes next.
///
/// Each reply carries a bonus added to its results' cosines when `Dense` compares them
/// (`DOMAIN_NAMED_BONUS`, given to the domains the query names, less what `settle` takes
/// off): a person who names the place has said whose law they want. The scores reported are the cosines, unchanged.
pub(crate) fn merge(replies: Vec<(String, f32, SearchResponse)>, how: Merge) -> SearchResponse {
    let bonus: Vec<f32> = replies.iter().map(|r| r.1).collect();
    let mut replies = replies.into_iter().map(|(n, _, r)| (n, r));
    let Some((first_name, mut out)) = replies.next() else {
        return SearchResponse::no_matching_domain("", Vec::new());
    };
    let top_k = out.applied.as_ref().map_or(out.results.len(), |a| a.top_k);
    let mut exact = std::mem::take(&mut out.exact_matches);
    let mut also: Vec<String> = Vec::new();
    let mut lists: Vec<(String, Vec<SearchResult>)> =
        vec![(first_name, std::mem::take(&mut out.results))];
    for (name, reply) in replies {
        also.push(format!("{name} {}", reply.results.len()));
        out.clusters_probed += reply.clusters_probed;
        out.truncated |= reply.truncated;
        for e in reply.exact_matches {
            if !exact.iter().any(|x| x.id == e.id) {
                exact.push(e);
            }
        }
        lists.push((name, reply.results));
    }
    for (name, list) in &mut lists {
        for r in list.iter_mut() {
            r.domain = Some(name.clone());
        }
    }
    let n_domains = lists.len();
    let mut seen = BTreeSet::new();
    let mut results = take_cited(&mut lists, &exact);
    seen.extend(results.iter().map(|r| r.id.clone()));
    match how {
        Merge::Grouped => {
            for (_, list) in lists {
                results.extend(list.into_iter().filter(|r| seen.insert(r.id.clone())));
            }
        }
        Merge::Ranks => {
            let depth = lists.iter().map(|(_, l)| l.len()).max().unwrap_or(0);
            let mut turns: Vec<_> = lists.into_iter().map(|(_, l)| l.into_iter()).collect();
            for _ in 0..depth {
                results.extend(
                    turns
                        .iter_mut()
                        .filter_map(Iterator::next)
                        .filter(|r| seen.insert(r.id.clone())),
                );
            }
            results.truncate(top_k);
        }
        Merge::Dense => {
            let mut heads: Vec<VecDeque<SearchResult>> =
                lists.into_iter().map(|(_, l)| l.into()).collect();
            while results.len() < top_k {
                // The domain whose next result is nearest; the earlier domain on a tie.
                let mut best: Option<(usize, f32)> = None;
                for (i, h) in heads.iter().enumerate() {
                    if let Some(r) = h.front() {
                        let at = r.scores.dense + bonus[i];
                        if best.is_none_or(|(_, d)| at > d) {
                            best = Some((i, at));
                        }
                    }
                }
                let Some((i, _)) = best else { break };
                if let Some(r) = heads[i].pop_front() {
                    if seen.insert(r.id.clone()) {
                        results.push(r);
                    }
                }
            }
        }
    }
    out.citation_block = contract::citation_block(&results);
    out.summary_payload = SummaryPayload {
        snippets: results.iter().map(|r| r.snippet.clone()).collect(),
        sources: out.citation_block.iter().map(|c| c.text.clone()).collect(),
        coverage: format!("{} results from {n_domains} domains", results.len()),
    };
    out.exact_matches = exact;
    out.progress.insert(
        0,
        format!(
            "searched {n_domains} domains, merged {} \u{b7} also {}",
            how.name(),
            also.join(", ")
        ),
    );
    out.results = results;
    out
}

/// The provisions the query cites word for word (`pipeline::CITED`), taken out of every
/// domain's list to stand before the merge of the rest.
///
/// ! Whatever their cosines: a citation is a name, near nothing in the vector space, so the
/// merge would leave the provision asked for behind every other corpus's nearest guess.
fn take_cited(
    lists: &mut [(String, Vec<SearchResult>)],
    exact: &[contract::ExactMatch],
) -> Vec<SearchResult> {
    let cited: BTreeSet<&str> = exact
        .iter()
        .filter(|e| e.matched_on.starts_with(crate::pipeline::CITED))
        .map(|e| e.id.as_str())
        .collect();
    let mut front = Vec::new();
    for (_, list) in lists {
        let (first, rest): (Vec<_>, Vec<_>) = std::mem::take(list)
            .into_iter()
            .partition(|r| cited.contains(r.id.as_str()));
        front.extend(first);
        *list = rest;
    }
    front
}

/// The algorithms every domain offers, merged by name: what `tools/list` advertises.
///
/// ! The first domain's definition of a name wins, and the domain a search lands in
/// validates the request again, so a name only one corpus can serve is refused there
/// with that corpus's reason, ✗ silently replaced.
pub(crate) fn merged_registry(domains: &[Domain]) -> contract::Registry {
    let mut merged = domains[0].pipe.algorithms().clone();
    for d in &domains[1..] {
        for (name, a) in &d.pipe.algorithms().algorithms {
            merged
                .algorithms
                .entry(name.clone())
                .or_insert_with(|| a.clone());
        }
    }
    merged
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_corpus_that_holds_the_question_answers_it_over_a_nearer_centroid() {
        use std::cmp::Ordering::{Greater, Less};
        // s462, measured: Canada's documents hold 9% of the question (below the floor);
        // Indonesia's hold it, so Indonesia answers whatever the cosines.
        assert_eq!(order((true, true, 0.60), (true, false, 0.80)), Less);
        // ca024, measured: both hold it (0.86, 0.91), so the nearer chunk decides: Canada's
        // 0.707 over US CFR's 0.669, though US CFR's centroid was nearer.
        assert_eq!(order((true, true, 0.707), (true, true, 0.669)), Less);
        // A domain that would refuse never outranks one that serves.
        assert_eq!(order((false, true, 0.9), (true, false, 0.5)), Greater);
    }

    #[test]
    fn lexical_weight_breaks_a_near_tie_for_the_corpus_that_holds_the_question() {
        // At 0 the nearer chunk wins, as before the weight existed.
        assert!(standing(0.62, 0.10, 0.0) > standing(0.61, 0.60, 0.0));
        // At 0.05, a corpus holding 60% of the question beats one 0.01 nearer holding 10%.
        assert!(standing(0.62, 0.10, 0.05) < standing(0.61, 0.60, 0.05));
        // It never lifts a corpus past one clearly nearer: 0.05 × 1.0 is the most it adds.
        assert!(standing(0.70, 0.0, 0.05) > standing(0.64, 1.0, 0.05));
    }

    fn seen(serves: bool, standing: f32, named: bool) -> Seen {
        Seen {
            serves,
            holds: true,
            failed: false,
            standing,
            named,
            cites: false,
            narrow: false,
            nearest_chunk: standing,
            aside: None,
            called: false,
        }
    }

    /// `DOMAINS_PER_QUERY=3`, `DOMAIN_MARGIN=0.05`, `DOMAIN_RANK=evidence`, as served.
    const AS_SERVED: Selection = Selection {
        max: 3,
        margin: 0.05,
        by_evidence: true,
        named: Named::Off,
        named_floor: 0.0,
    };

    fn aside(serves: bool, standing: f32) -> Seen {
        Seen {
            aside: Some(Aside::World),
            ..seen(serves, standing, false)
        }
    }

    #[test]
    fn a_collection_searched_aside_takes_no_place_and_sets_no_bar() {
        // It stands far above the law, and the law is chosen as if it were not there.
        let law = [seen(true, 0.21, false), seen(true, 0.19, false)];
        let with = [aside(true, 0.33), law[0], law[1], aside(true, 0.30)];
        assert_eq!(pick(&law, AS_SERVED), [0, 1]);
        assert_eq!(pick(&with, AS_SERVED), [1, 2, 0]);
        // One whose gate refuses is not searched.
        assert_eq!(pick(&[aside(false, 0.33), law[0]], AS_SERVED), [1]);
        // Alone in serving, it answers.
        let alone = [aside(true, 0.33), seen(false, 0.20, false)];
        assert_eq!(pick(&alone, AS_SERVED)[0], 0);
    }

    #[test]
    fn one_countrys_collection_stays_out_of_a_question_that_names_another() {
        let visas = Seen {
            aside: Some(Aside::Country),
            ..seen(true, 0.33, false)
        };
        let norway = seen(true, 0.20, true);
        assert_eq!(pick(&[visas, norway], AS_SERVED), [1]);
        // A convention between countries is asked about by naming them.
        assert_eq!(pick(&[aside(true, 0.33), norway], AS_SERVED), [1, 0]);
        // Named too, or nobody named: it is searched.
        let both = [
            Seen {
                named: true,
                ..visas
            },
            norway,
        ];
        assert_eq!(pick(&both, AS_SERVED), [1, 0]);
        assert_eq!(pick(&[visas, seen(true, 0.20, false)], AS_SERVED), [1, 0]);
        // The other country's gate refuses: still its question, ✗ this collection's.
        assert_eq!(pick(&[visas, seen(false, 0.20, true)], AS_SERVED), [1]);
    }

    #[test]
    fn a_collection_called_by_name_leads_and_is_not_set_back() {
        let called = lean(Some(0.0), Some(0.1), 0.06);
        assert!((called.bonus - 0.1).abs() < 1e-6 && called.set_back.abs() < 1e-6);
        let not = lean(Some(0.0), None, 0.06);
        assert!(not.bonus.abs() < 1e-6 && (not.set_back - 0.06).abs() < 1e-6);
        let bad = r#"{"domains": [{"name": "a", "vocab": "/v", "lead": 1.5}]}"#;
        assert!(parse(bad).is_err());
    }

    #[test]
    fn a_collections_own_name_is_found_however_it_is_written() {
        let own = lowered(&["WTO".to_owned(), "Hague Convention".to_owned()]);
        let called = |q: &str| own.iter().any(|n| names(&q.to_lowercase(), n));
        assert!(called("A country lost its case at the WTO."));
        assert!(called("Does the hague convention apply?"));
        assert!(!called("Two of us went to town"));
    }

    #[test]
    fn a_collection_the_query_calls_by_name_is_searched_beside_the_law_though_its_gate_refuses() {
        let law = seen(true, 0.20, false);
        let wto = Seen {
            called: true,
            ..aside(false, 0.10)
        };
        assert_eq!(pick(&[law, wto], AS_SERVED), [0, 1]);
        // Over a nearer one nobody called; and ✗ where no law serves: a refusal stays one.
        assert_eq!(pick(&[law, aside(true, 0.33), wto], AS_SERVED), [0, 2]);
        assert_eq!(pick(&[seen(false, 0.20, false), wto], AS_SERVED), [0]);
    }

    #[test]
    fn a_corpus_the_query_cites_word_for_word_is_searched_first() {
        // `Cap. 571 s. 270` lies near nothing: another corpus stands far higher, and one
        // that refuses is not brought along.
        let sel = Selection {
            max: 3,
            margin: 0.05,
            by_evidence: true,
            named: Named::Off,
            named_floor: 0.62,
        };
        let mut v = [
            seen(true, 0.70, false),
            seen(false, 0.69, false),
            seen(true, 0.30, false),
        ];
        assert_eq!(pick(&v, sel), vec![0, 1]);
        v[2].cites = true;
        assert_eq!(pick(&v, sel), vec![2, 0]);
        // With no other corpus serving, the cited one is searched alone.
        v[0].serves = false;
        assert_eq!(pick(&v, sel), vec![2]);
        // A gate that failed is never searched.
        v[2].failed = true;
        assert_ne!(pick(&v, sel), vec![2]);
    }

    #[test]
    fn a_citation_is_matched_as_whole_words() {
        assert!(names("quote cap. 571 s. 270 please", "cap. 571 s. 270"));
        assert!(!names("quote cap. 571 s. 270a", "cap. 571 s. 270"));
        assert!(!names("12 cfr 200.1", "2 cfr 200.1"));
    }

    #[test]
    fn one_domain_per_query_is_the_winner_alone() {
        let v = [seen(true, 0.70, false), seen(true, 0.70, true)];
        assert_eq!(
            pick(
                &v,
                Selection {
                    max: 1,
                    margin: 1.0,
                    by_evidence: false,
                    named: Named::Off,
                    named_floor: 0.62,
                }
            ),
            vec![0]
        );
    }

    #[test]
    fn a_jurisdiction_served_under_any_name_is_not_foreign() {
        let body = r#"{"_doc": "x", "jurisdictions": [
            ["Australia", "Australian", "澳洲"],
            ["United Kingdom", "Britain"],
            ["New Zealand"]
        ]}"#;
        let served = vec!["united kingdom".to_owned(), "uk".to_owned()];
        let world = foreign(body, &served).expect("valid");
        assert_eq!(world.groups, 2);
        assert_eq!(
            world.foreign,
            vec!["australia", "australian", "澳洲", "new zealand"]
        );
        assert_eq!(world.served, vec!["united kingdom", "britain"]);
        assert!(foreign(r#"{"jurisdictions": [[]]}"#, &served).is_err());
        assert!(foreign(r#"{"jurisdictions": [[" "]]}"#, &served).is_err());
        assert!(foreign(r#"{"countries": []}"#, &served).is_err());
    }

    #[test]
    fn a_collection_that_stops_short_says_so_and_one_that_does_not_says_nothing() {
        let body = r#"{"domains": [{"name": "id", "schema": "id", "vocab": "v", "coverage": "laws to 2017"}, {"name": "jp", "schema": "jp", "vocab": "v"}]}"#;
        let e = parse(body).unwrap();
        assert_eq!(e[0].coverage.as_deref(), Some("laws to 2017"));
        let about = |c: Option<&str>| About {
            domain: "x".into(),
            coverage: c.map(str::to_owned),
            ..About::default()
        };
        assert_eq!(
            serde_json::to_value(about(Some("laws to 2017"))).unwrap()["coverage"],
            "laws to 2017"
        );
        assert!(
            serde_json::to_value(about(None))
                .unwrap()
                .get("coverage")
                .is_none()
        );
        assert!(e[1].coverage.is_none());
    }

    #[test]
    fn every_result_names_its_domain_and_each_collection_is_described_once() {
        let about = |n: &str| About {
            domain: n.into(),
            name: Some(format!("{n} docs")),
            ..About::default()
        };
        let mut out =
            serde_json::json!({"results": [{"id": "1"}, {"id": "2"}, {"id": "3", "domain": "b"}]});
        let table = [about("a"), about("b"), about("c")];
        let described: Vec<&About> = table.iter().collect();
        attribute_with(&mut out, &described, Some("a"));
        let r = &out["results"];
        assert_eq!(r[0]["domain"], "a");
        assert_eq!(r[2]["domain"], "b");
        assert_eq!(
            out["collections"],
            serde_json::json!([{"domain": "a", "name": "a docs"}, {"domain": "b", "name": "b docs"}])
        );
    }

    #[test]
    fn every_std_domain_declares_its_country_and_what_it_holds() {
        let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../config/");
        let body = std::fs::read_to_string(format!("{root}domains.std.json")).expect("file");
        for e in parse(&body).expect("parses") {
            assert!(
                e.country.as_deref().is_some_and(|c| !c.trim().is_empty()),
                "{}",
                e.name
            );
            for f in [&e.collection, &e.publisher, &e.kind] {
                assert!(
                    f.as_deref().is_some_and(|c| !c.trim().is_empty()),
                    "{}",
                    e.name
                );
            }
        }
    }

    #[test]
    fn the_shipped_jurisdictions_file_parses_and_serves_what_the_std_domains_name() {
        let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../config/");
        let world = std::fs::read_to_string(format!("{root}jurisdictions.json")).expect("file");
        let std = std::fs::read_to_string(format!("{root}domains.std.json")).expect("file");
        let served: Vec<String> = parse(&std)
            .expect("domains")
            .iter()
            .flat_map(|e| e.jurisdiction.iter().map(|n| n.to_lowercase()))
            .collect();
        let w = foreign(&world, &served).expect("valid");
        for kept in [
            "japan",
            "canada",
            "austria",
            "hong kong",
            "臺灣",
            "日本",
            "印度尼西亚",
        ] {
            assert!(!w.foreign.iter().any(|n| n == kept), "{kept} is served");
        }
        assert!(w.served.iter().any(|n| n == "印度尼西亚"));
        for gone in ["australia", "new zealand", "澳洲", "singapore", "印度"] {
            assert!(w.foreign.iter().any(|n| n == gone), "{gone} is foreign");
        }
    }

    #[test]
    fn a_domain_may_declare_its_baseline_and_absent_is_none() {
        let e = parse(
            r#"{"domains": [{"name": "a", "vocab": "/v", "baseline": 0.61}, {"name": "b", "vocab": "/v"}]}"#,
        )
        .expect("valid");
        assert_eq!(e[0].baseline, Some(0.61));
        assert_eq!(e[1].baseline, None);
    }

    #[test]
    fn a_domain_may_declare_a_chunk_floor_that_is_a_cosine() {
        let e = parse(
            r#"{"domains": [{"name": "a", "vocab": "/v", "chunk_floor": 0.55}, {"name": "b", "vocab": "/v"}]}"#,
        )
        .expect("valid");
        assert_eq!(e[0].chunk_floor, Some(0.55));
        assert_eq!(e[1].chunk_floor, None);
        for bad in ["1.5", "-0.1"] {
            let file =
                format!(r#"{{"domains": [{{"name": "a", "vocab": "/v", "chunk_floor": {bad}}}]}}"#);
            assert!(parse(&file).is_err(), "{bad}");
        }
    }

    #[test]
    fn a_name_with_a_star_is_a_word_that_begins_so() {
        assert!(names("miten avioero haetaan intiassa?", "intia*"));
        assert!(names("intia", "intia*"));
        assert!(!names("kaukointiassa", "intia*"), "✗ inside a word");
        assert!(!names("miten avioero haetaan intiassa?", "intia"));
        assert!(!names("anything", "*"));
    }

    #[test]
    fn a_domain_may_declare_a_set_back_and_absent_is_none() {
        let e = parse(
            r#"{"domains": [{"name": "a", "vocab": "/v", "set_back": 0.04}, {"name": "b", "vocab": "/v"}]}"#,
        )
        .expect("valid");
        assert!((e[0].set_back - 0.04).abs() < 1e-6);
        assert!(e[1].set_back.abs() < 1e-6);
        assert!(
            parse(r#"{"domains": [{"name": "a", "vocab": "/v", "set_back": -0.1}]}"#).is_err(),
            "a negative one would lift it"
        );
    }

    #[test]
    fn the_shipped_languages_file_tells_every_language_the_std_domains_declare() {
        let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../config/");
        let body = std::fs::read_to_string(format!("{root}languages.json")).expect("file");
        let l = Languages::parse(&body).expect("valid");
        let std = std::fs::read_to_string(format!("{root}domains.std.json")).expect("file");
        let told: Vec<&str> = l
            .scripts
            .iter()
            .map(|(x, _)| x.as_str())
            .chain(l.stopwords.iter().map(|(x, _)| x.as_str()))
            .collect();
        for e in parse(&std).expect("domains") {
            assert!(!e.languages.is_empty(), "{} declares no language", e.name);
            for lang in &e.languages {
                assert!(
                    told.contains(&lang.as_str()),
                    "{}: {lang} is not told",
                    e.name
                );
            }
        }
        assert_eq!(l.detect("我的房東不退押金"), Some("zh"));
        assert_eq!(
            l.detect("Saya mau membeli rumah dengan sertifikat"),
            Some("id")
        );
    }

    #[test]
    fn named_jurisdictions_come_first_then_the_near_ones_up_to_the_cap() {
        // Japan wins; the query names Germany, which its gate refuses (an English question
        // below the floor), and France and Spain lie near.
        let v = [
            seen(true, 0.70, false),
            seen(true, 0.69, false),
            seen(false, 0.50, true),
            seen(true, 0.60, false),
        ];
        let sel = Selection {
            max: 3,
            margin: 0.02,
            by_evidence: false,
            named: Named::Off,
            named_floor: 0.62,
        };
        assert_eq!(pick(&v, sel), vec![0, 2, 1]);
        // A margin of 1 takes every domain that serves; a refusing one only when named.
        assert_eq!(
            pick(
                &v,
                Selection {
                    max: 9,
                    margin: 1.0,
                    by_evidence: false,
                    named: Named::Off,
                    named_floor: 0.62,
                }
            ),
            vec![0, 2, 1, 3]
        );
    }

    #[test]
    fn a_named_jurisdiction_that_holds_the_question_is_searched_alone() {
        let sel = |max| Selection {
            max,
            margin: 1.0,
            by_evidence: true,
            named: Named::Only,
            named_floor: 0.62,
        };
        let at = |serves, standing, named, holds| Seen {
            holds,
            ..seen(serves, standing, named)
        };
        // Germany serves and lies nearer; the query names Canada, whose gate refuses but
        // whose documents hold it: Canada alone.
        let v = [at(true, 0.70, false, true), at(false, 0.50, true, true)];
        assert_eq!(pick(&v, sel(3)), vec![1]);
        // Two named: the one that holds first, then by standing, up to the cap.
        let two = [
            at(true, 0.70, false, true),
            at(true, 0.65, true, false),
            at(false, 0.50, true, true),
        ];
        assert_eq!(pick(&two, sel(3)), vec![2, 1]);
        assert_eq!(pick(&two, sel(1)), vec![2]);
        // Named but holding nothing and serving nothing: selection as before.
        let idle = [at(true, 0.70, false, true), at(false, 0.50, true, false)];
        assert_eq!(
            pick(&idle, sel(3)),
            pick(
                &idle,
                Selection {
                    named: Named::Off,
                    named_floor: 0.62,
                    ..sel(3)
                }
            )
        );
        // Off: the named domain is searched after the winner, as measured before.
        assert_eq!(
            pick(
                &v,
                Selection {
                    named: Named::Off,
                    named_floor: 0.62,
                    ..sel(3)
                }
            ),
            vec![0, 1]
        );
    }

    #[test]
    fn legal_changes_only_a_query_no_gate_serves() {
        let sel = |named| Selection {
            max: 3,
            margin: 1.0,
            by_evidence: true,
            named,
            named_floor: 0.62,
        };
        let at = |serves, standing, named, holds| Seen {
            holds,
            ..seen(serves, standing, named)
        };
        // A gate serves: the selection is Off's, the named domain after the winner.
        let served = [at(true, 0.70, false, true), at(false, 0.50, true, true)];
        assert_eq!(
            pick(&served, sel(Named::Legal)),
            pick(&served, sel(Named::Off))
        );
        // No gate serves; Canada is named, holds it, and its nearest chunk reaches the floor
        // (`seen` sets it to the standing): Canada.
        let refused = [at(false, 0.45, false, true), at(false, 0.67, true, true)];
        assert_eq!(pick(&refused, sel(Named::Legal)), vec![1]);
        // Named and holding, but its nearest chunk below the floor (the Tour de France):
        // refused as before.
        let far = [at(false, 0.45, false, true), at(false, 0.55, true, true)];
        assert_eq!(pick(&far, sel(Named::Legal)), vec![0]);
        // Named but holding nothing: refused as before.
        let idle = [at(false, 0.45, false, true), at(false, 0.42, true, false)];
        assert_eq!(pick(&idle, sel(Named::Legal)), vec![0]);
    }

    #[test]
    fn a_refused_query_searches_nothing_more_and_a_failed_gate_never() {
        let refused = [seen(false, 0.40, false), seen(false, 0.39, true)];
        assert_eq!(
            pick(
                &refused,
                Selection {
                    max: 5,
                    margin: 1.0,
                    by_evidence: false,
                    named: Named::Off,
                    named_floor: 0.62,
                }
            ),
            vec![0]
        );
        let mut failed = seen(true, 0.69, true);
        failed.failed = true;
        let v = [seen(true, 0.70, false), failed];
        assert_eq!(
            pick(
                &v,
                Selection {
                    max: 5,
                    margin: 1.0,
                    by_evidence: false,
                    named: Named::Off,
                    named_floor: 0.62,
                }
            ),
            vec![0]
        );
    }

    fn evidence(max: usize, margin: f32) -> Selection {
        Selection {
            max,
            margin,
            by_evidence: true,
            named: Named::Off,
            named_floor: 0.62,
        }
    }

    #[test]
    fn by_evidence_a_refusing_gate_does_not_hide_the_nearest_corpus() {
        // The Spanish tenant: Spain's gate refuses at 0.702, the French gazette serves at 0.591.
        let v = [seen(true, 0.591, false), seen(false, 0.702, false)];
        assert_eq!(pick(&v, evidence(1, 0.05)), vec![1]);
        assert_eq!(pick(&v, evidence(3, 0.05)), vec![1]);
        assert_eq!(pick(&v, evidence(3, 0.2)), vec![1, 0]);
        // Serves-first, as measured before: the gazette.
        let old = Selection {
            max: 1,
            margin: 0.05,
            by_evidence: false,
            named: Named::Off,
            named_floor: 0.62,
        };
        assert_eq!(pick(&v, old), vec![0]);
    }

    #[test]
    fn by_evidence_holding_the_question_still_comes_first_and_nothing_legal_is_refused() {
        let mut thin = seen(true, 0.75, false);
        thin.holds = false;
        let v = [thin, seen(false, 0.70, false)];
        assert_eq!(pick(&v, evidence(1, 0.0)), vec![1]);
        // No domain serves: refused by the winner's gate, as before.
        let refused = [seen(false, 0.40, false), seen(false, 0.45, true)];
        assert_eq!(pick(&refused, evidence(5, 1.0)), vec![0]);
        // A failed gate is never searched.
        let mut failed = seen(true, 0.90, true);
        failed.failed = true;
        assert_eq!(
            pick(&[seen(true, 0.6, false), failed], evidence(5, 1.0)),
            vec![0]
        );
    }

    #[test]
    fn a_query_is_told_by_its_script_first_then_by_its_words() {
        let l = Languages::parse(
            r#"{"_doc": "x",
                "scripts": [{"language": "ja", "ranges": ["3040-30FF"]},
                            {"language": "zh", "ranges": ["4E00-9FFF"]}],
                "stopwords": {"de": ["der", "die", "und", "ich"],
                              "en": ["the", "and", "i", "my"]}}"#,
        )
        .expect("valid");
        assert_eq!(l.len(), 4);
        assert_eq!(
            l.detect("会社法の取締役"),
            Some("ja"),
            "kana decides before Han"
        );
        assert_eq!(l.detect("勞動基準法第17條"), Some("zh"));
        assert_eq!(l.detect("Ich habe die Kündigung und der Chef"), Some("de"));
        assert_eq!(l.detect("My landlord and the deposit"), Some("en"));
        assert_eq!(l.detect("Rollator"), None, "no marked word: no language");
        assert_eq!(l.detect("ich my"), None, "a tie: no language");
        assert!(
            Languages::parse(r#"{"scripts": [{"language": "ja", "ranges": ["30FF-3040"]}]}"#)
                .is_err()
        );
        assert!(Languages::parse(r#"{"scripts": [{"language": " ", "ranges": []}]}"#).is_err());
        assert!(Languages::parse(r#"{"words": {}}"#).is_err());
    }

    #[test]
    fn a_latin_name_is_a_word_and_any_other_a_substring() {
        assert!(names("data protection in japan and germany", "japan"));
        assert!(!names("japanese data protection", "japan"));
        assert!(names("japanese data protection", "japanese"));
        assert!(names("個人情報保護法 日本", "日本"));
        assert!(!names("anything", ""));
    }

    fn reply(ids: &[(&str, f32)]) -> SearchResponse {
        let mut r = SearchResponse::no_matching_domain("q", Vec::new());
        r.results = ids
            .iter()
            .map(|(id, dense)| SearchResult {
                id: (*id).to_owned(),
                snippet: String::new(),
                score: 0.0,
                scores: contract::ComponentScores {
                    dense: *dense,
                    bm25: 0.0,
                },
                source: contract::Source {
                    title: (*id).to_owned(),
                    citation: None,
                    jurisdiction: None,
                    document: None,
                    page: None,
                    url: None,
                    locator: contract::Locator {
                        page: None,
                        section: None,
                    },
                },
                expanded_from: None,
                currency: None,
                domain: None,
                refers_to: Vec::new(),
            })
            .collect();
        r
    }

    #[test]
    fn dense_merge_keeps_each_domains_order_and_takes_the_nearest_next() {
        // Japan's own order puts j2 (0.60) before j3 (0.65): the merge never reorders it.
        let jp = reply(&[("j1", 0.70), ("j2", 0.60), ("j3", 0.65)]);
        let de = reply(&[("d1", 0.68), ("d2", 0.62)]);
        let out = merge(
            vec![("jp".into(), 0.0, jp), ("de".into(), 0.0, de)],
            Merge::Dense,
        );
        // `top_k` is the winner's: 3 here (no `applied`, so its own list's length).
        let ids: Vec<&str> = out.results.iter().map(|r| r.id.as_str()).collect();
        assert_eq!(ids, ["j1", "d1", "d2"]);
        assert_eq!(out.results[1].domain.as_deref(), Some("de"));
        assert_eq!(out.citation_block.len(), 3);
    }

    #[test]
    fn a_named_domain_s_bonus_decides_which_comes_next_and_reports_the_cosine() {
        // de is ahead on every cosine; the query named Japan, and 0.05 lifts j1 over d1.
        let jp = reply(&[("j1", 0.66), ("j2", 0.60)]);
        let de = reply(&[("d1", 0.68), ("d2", 0.62)]);
        let out = merge(
            vec![("de".into(), 0.0, de), ("jp".into(), 0.05, jp)],
            Merge::Dense,
        );
        let ids: Vec<&str> = out.results.iter().map(|r| r.id.as_str()).collect();
        // top_k is the winner's 2: j1 at 0.71 over d1's 0.68, then d1 over j2's 0.65.
        assert_eq!(ids, ["j1", "d1"]);
        assert!(
            (out.results[0].scores.dense - 0.66).abs() < 1e-6,
            "the cosine, unchanged"
        );
    }

    #[test]
    fn a_two_step_gate_reads_the_best_the_named_and_its_languages_own_in_full() {
        let look = |holds, standing, always| Look {
            failed: false,
            holds,
            standing,
            always,
        };
        let mut looks = vec![
            look(true, 0.30, false),
            look(false, 0.90, false),
            look(true, 0.50, false),
            look(false, 0.10, true),
            look(true, 0.40, false),
        ];
        assert_eq!(
            read_in_full(&looks, 2),
            [2, 4, 3],
            "those that hold it, then the named and the language's own"
        );
        assert_eq!(read_in_full(&looks, 9), [2, 4, 0, 1, 3], "each once");
        looks[2].failed = true;
        assert_eq!(read_in_full(&looks, 1), [4, 3], "never one that failed");
    }

    #[test]
    fn a_domain_only_looked_at_narrowly_is_not_chosen_but_may_find_the_question_legal() {
        let sel = Selection {
            max: 3,
            margin: 0.05,
            by_evidence: true,
            named: Named::Off,
            named_floor: 0.0,
        };
        let at = |serves, standing, narrow| Seen {
            serves,
            holds: true,
            failed: false,
            standing,
            named: false,
            cites: false,
            narrow,
            nearest_chunk: standing,
            aside: None,
            called: false,
        };
        assert_eq!(
            pick(
                &[
                    at(true, 0.7, true),
                    at(false, 0.7, false),
                    at(false, 0.68, false)
                ],
                sel
            ),
            [1, 2]
        );
    }

    #[test]
    fn statutes_and_regulations_bring_each_other() {
        let to =
            |names: &[&str]| -> Vec<String> { names.iter().map(|n| (*n).to_owned()).collect() };
        let (code, cfr, register) = (to(&["us_cfr", "us_fr"]), to(&["us_code"]), to(&[]));
        let all = |failed| {
            [
                ("us_code", code.as_slice(), failed),
                ("us_cfr", cfr.as_slice(), false),
                ("us_fr", register.as_slice(), false),
                ("uk", register.as_slice(), false),
            ]
        };
        assert_eq!(partners(&all(false), &[0]), [1]);
        assert_eq!(partners(&all(false), &[1]), [0]);
        assert_eq!(
            partners(&all(false), &[2]),
            [0],
            "✗ the regulations by way of the code"
        );
        assert!(partners(&all(false), &[3]).is_empty());
        assert!(partners(&all(false), &[0, 1]).is_empty(), "both are there");
        assert!(partners(&all(true), &[1]).is_empty(), "✗ one that failed");
    }

    #[test]
    fn beside_names_another_domain_of_the_file() {
        let file = |beside: &str| {
            parse(&format!(
                r#"{{"domains": [{{"name": "a", "schema": "a", "vocab": "a", "beside": ["{beside}"]}}, {{"name": "b", "schema": "b", "vocab": "b"}}]}}"#
            ))
        };
        assert_eq!(file("b").unwrap()[0].beside, ["b"]);
        assert!(file("a").is_err());
        assert!(file("c").is_err());
    }

    #[test]
    fn a_domain_searched_when_named_needs_its_name_in_the_query() {
        let n = vec!["cour de cassation".to_owned(), "jurisprudence".to_owned()];
        assert!(
            may_search(false, &n, "délai de préavis"),
            "an ordinary domain always"
        );
        assert!(!may_search(
            true,
            &n,
            "délai de préavis en cas de licenciement"
        ));
        assert!(may_search(
            true,
            &n,
            "que dit la jurisprudence sur le préavis ?"
        ));
        assert!(may_search(
            true,
            &n,
            "un arrêt de la cour de cassation sur le préavis"
        ));
    }

    #[test]
    fn guidance_is_set_back_only_where_the_law_lies_about_as_near() {
        let lean = |set_back| Lean {
            bonus: 0.0,
            set_back,
        };
        let order = |law: f32| {
            let guide = reply(&[("g1", 0.70), ("g2", 0.69)]);
            let act = reply(&[("a1", law), ("a2", 0.50)]);
            let replies = vec![
                ("uk_hmrc".into(), lean(0.06), guide),
                ("uk_legislation".into(), lean(0.0), act),
            ];
            let out = merge(settle(replies, 0.05), Merge::Dense);
            let dense = out.results[0].scores.dense;
            let ids: Vec<String> = out.results.into_iter().map(|r| r.id).collect();
            (ids, dense)
        };
        let (ids, dense) = order(0.66);
        // Two: a merged reply is as long as the first one was.
        assert_eq!(ids, ["a1", "g1"]);
        assert!((dense - 0.66).abs() < 1e-6, "the cosine as it is");
        assert_eq!(order(0.64).0, ["g1", "g2"], "the manual alone answers");
        // Guidance without law beside it.
        let alone = settle(vec![("g".into(), lean(0.06), reply(&[("g1", 0.7)]))], 0.05);
        assert!(alone[0].1.abs() < 1e-6);
    }

    #[test]
    fn a_cited_provision_stands_before_every_nearer_result() {
        let us = reply(&[("u1", 0.80), ("u2", 0.79)]);
        let mut hk = reply(&[("h270", 0.20), ("h1", 0.10)]);
        hk.exact_matches = vec![contract::ExactMatch {
            id: "h270".into(),
            matched_on: format!("{}Cap. 571 s. 270", crate::pipeline::CITED),
        }];
        let replies = vec![("us".into(), 0.0, us), ("hk".into(), 0.0, hk)];
        let out = merge(replies, Merge::Dense);
        assert_eq!(out.results[0].id, "h270");
        assert_eq!(out.results[1].id, "u1");
    }

    #[test]
    fn both_keeps_what_the_question_names() {
        let said = [" ".to_owned(), "Wages includes salaries.".to_owned()];
        let words = |c: Choice| c.words("Wages in Canada?", &said);
        assert_eq!(words(Choice::Question), None);
        assert_eq!(
            words(Choice::Rewording).unwrap(),
            "Wages includes salaries."
        );
        assert_eq!(
            words(Choice::Both).unwrap(),
            "Wages in Canada?\nWages includes salaries."
        );
        assert_eq!(Choice::Both.words("q", &[]), None);
        assert_eq!(Choice::parse("Both"), None);
    }

    #[test]
    fn a_rewording_chooses_only_for_a_question_some_corpus_admits() {
        assert!(admitted(&[Some(false), Some(true)]));
        // Off-topic everywhere: refused by its own words, whatever the rewording says.
        assert!(!admitted(&[Some(false), Some(false)]));
        // It cites a provision or names a jurisdiction nobody serves: its own gates decide.
        assert!(!admitted(&[Some(true), None]));
        assert!(!admitted(&[]));
    }

    #[test]
    fn ranks_merge_takes_turns_whatever_the_cosines() {
        let jp = reply(&[("j1", 0.50), ("j2", 0.40), ("j3", 0.30)]);
        let de = reply(&[("d1", 0.99), ("j1", 0.98)]);
        let out = merge(
            vec![("jp".into(), 0.0, jp), ("de".into(), 0.0, de)],
            Merge::Ranks,
        );
        let ids: Vec<&str> = out.results.iter().map(|r| r.id.as_str()).collect();
        // One list of `top_k`, here the winner's three.
        assert_eq!(ids, ["j1", "d1", "j2"]);
    }

    #[test]
    fn grouped_merge_keeps_every_domains_list_whole() {
        let jp = reply(&[("j1", 0.70), ("j2", 0.60)]);
        let de = reply(&[("d1", 0.99), ("j1", 0.98)]);
        let out = merge(
            vec![("jp".into(), 0.0, jp), ("de".into(), 0.0, de)],
            Merge::Grouped,
        );
        let ids: Vec<&str> = out.results.iter().map(|r| r.id.as_str()).collect();
        assert_eq!(ids, ["j1", "j2", "d1"], "winner first; an id seen once");
    }

    #[test]
    fn a_file_lists_domains_by_the_variable_that_holds_their_dsn() {
        let d = parse(
            r#"{"_doc": "x", "domains": [
                {"name": "id_reg", "schema": "id_reg", "vocab": "/vocab/id_reg.bm25.json",
                 "algorithms": "/cfg/algorithms.json"},
                {"name": "ca_laws", "vocab": "/vocab/ca.bm25.json", "dsn_env": "CA_DATABASE_URL"}
            ]}"#,
        )
        .expect("parses");
        assert_eq!(d.len(), 2);
        assert_eq!(d[0].dsn_env, "DATABASE_URL");
        assert_eq!(d[0].schema.as_deref(), Some("id_reg"));
        assert_eq!(d[1].dsn_env, "CA_DATABASE_URL");
        assert!(d[1].schema.is_none() && d[1].algorithms.is_none());
    }

    #[test]
    fn a_connection_string_in_the_file_is_refused() {
        // ! `deny_unknown_fields`: a `dsn` key would put a password in git.
        let e = parse(r#"{"domains": [{"name": "a", "vocab": "v", "dsn": "postgres://u:p@h/d"}]}"#)
            .expect_err("refused");
        assert!(e.contains("dsn"), "{e}");
    }

    #[test]
    fn no_domain_and_a_name_twice_are_refused() {
        assert!(parse(r#"{"domains": []}"#).is_err());
        let e = parse(r#"{"domains": [{"name": "a", "vocab": "v"}, {"name": "a", "vocab": "w"}]}"#)
            .expect_err("refused");
        assert!(e.contains("twice"), "{e}");
        assert!(parse(r#"{"domains": [{"name": " ", "vocab": "v"}]}"#).is_err());
    }
}
