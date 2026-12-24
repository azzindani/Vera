//! Article designations a question names, in every language a domain declares.
//!
//! ! The exact arm (`CLAUDE.md` §7.4) recognised Indonesian citations only
//! (`identifier.rs`), so "l'article D615-28 du code rural" or "§ 55 Druckgerätegesetz" was
//! ranked on meaning alone, as one candidate among sixty. Measured offline over the
//! thirteen sets (`dev_tools/eval/studies/named_article_sim.py`, 2026-12-20): of 1,429
//! questions outside Indonesia, the named chunk looked up by its designation and ordered by
//! meaning took Recall@5 from 1,050 to 1,068 and Recall@25 from 1,295 to 1,304.
//!
//! The patterns are a FILE (`CITATIONS_FILE`, `config/citations.json`), ✗ compiled in: a
//! question's language and a corpus's way of writing an article are properties of the
//! corpus, as the vector space is (`CLAUDE.md` §5.2).
//!
//! ! One normalisation on both sides. A stored `article` (`Artículo sesenta`, `§ 1020.31`,
//! `第 238 條`, `43 §`) and a question's designation (`sesenta`, `1020.31`, `238`, `43`)
//! become one key: `strip` removed, lowercased, spaces out, a letter's dot dropped
//! (`L. 251-4` is `l251-4`). The database computes the stored side with
//! `public.vera_article_key` (`migrations/0008_article_key.sql`), whose expression is the
//! file's `strip`; a test holds the two to the same string.

use std::collections::BTreeSet;
use std::path::Path;
use std::sync::Arc;

use regex::Regex;

/// The forms one domain's questions name an article in.
#[derive(Debug)]
pub(crate) struct ArticleForms {
    strip: Regex,
    patterns: Vec<Regex>,
    /// How a question names an annex, and the words a corpus may store it under. Read by
    /// [`Self::citation_phrases`] alone: "Schedule 1" is in half the laws, so it names nothing
    /// without the law beside it.
    annexes: Vec<(Regex, Vec<String>)>,
}

/// `CITATIONS_FILE`, parsed: the shared `strip` and every language's patterns.
#[derive(Debug)]
pub(crate) struct Citations {
    strip: String,
    languages: std::collections::BTreeMap<String, Vec<String>>,
    annexes: std::collections::BTreeMap<String, Annex>,
}

#[derive(serde::Deserialize)]
struct File {
    strip: String,
    languages: std::collections::BTreeMap<String, Vec<String>>,
    #[serde(default)]
    annexes: std::collections::BTreeMap<String, Annex>,
}

/// One language's annexes: the pattern a question names one by, whose group is its number, and
/// the words a corpus may store before that number.
#[derive(Debug, serde::Deserialize)]
struct Annex {
    pattern: String,
    words: Vec<String>,
}

impl Citations {
    /// Read and check the file: every pattern compiles and captures a designation.
    pub(crate) fn load(path: &Path) -> Result<Self, String> {
        let body = std::fs::read_to_string(path)
            .map_err(|e| format!("CITATIONS_FILE={} \u{b7} {e}", path.display()))?;
        Self::parse(&body).map_err(|e| format!("CITATIONS_FILE={} \u{b7} {e}", path.display()))
    }

    pub(crate) fn parse(body: &str) -> Result<Self, String> {
        let f: File = serde_json::from_str(body).map_err(|e| e.to_string())?;
        Regex::new(&format!("(?i){}", f.strip)).map_err(|e| format!("strip: {e}"))?;
        let annexes = f.annexes.iter().map(|(l, a)| (l, vec![a.pattern.clone()]));
        for (lang, pats) in f
            .languages
            .iter()
            .map(|(l, p)| (l, p.clone()))
            .chain(annexes)
        {
            for p in &pats {
                let re = Regex::new(&format!("(?i){p}")).map_err(|e| format!("{lang}: {e}"))?;
                // ! A pattern with no group would make the whole match the designation:
                // "article D615-28" would be looked up as `articled615-28`, found nowhere.
                if re.captures_len() < 2 {
                    return Err(format!("{lang}: `{p}` captures no designation"));
                }
            }
        }
        Ok(Self {
            strip: f.strip,
            languages: f.languages,
            annexes: f.annexes,
        })
    }

    /// The forms of the languages a domain declares; `None` when it declares none the file
    /// knows, so a domain without them looks nothing up.
    pub(crate) fn for_languages(&self, languages: &[String]) -> Option<Arc<ArticleForms>> {
        let patterns: Vec<Regex> = languages
            .iter()
            .filter_map(|l| self.languages.get(&l.to_lowercase()))
            .flatten()
            .filter_map(|p| Regex::new(&format!("(?i){p}")).ok())
            .collect();
        if patterns.is_empty() {
            return None;
        }
        let annexes = languages
            .iter()
            .filter_map(|l| self.annexes.get(&l.to_lowercase()))
            .filter_map(|a| {
                let re = Regex::new(&format!("(?i){}", a.pattern)).ok()?;
                Some((re, a.words.clone()))
            })
            .collect();
        Some(Arc::new(ArticleForms {
            strip: Regex::new(&format!("(?i){}", self.strip)).ok()?,
            patterns,
            annexes,
        }))
    }
}

impl ArticleForms {
    /// The key a stored `article` and a question's designation are compared on.
    pub(crate) fn key(&self, designation: &str) -> String {
        let stripped = self.strip.replace_all(designation.trim(), "");
        let key: String = stripped
            .to_lowercase()
            .chars()
            .filter(|c| !c.is_whitespace())
            .collect();
        let mut chars = key.chars();
        match (chars.next(), chars.next()) {
            (Some(l), Some('.')) if l.is_ascii_lowercase() => format!("{l}{}", chars.as_str()),
            _ => key,
        }
    }

    /// Every designation `query` names, as keys, each once, in the order they appear.
    pub(crate) fn designations(&self, query: &str) -> Vec<String> {
        let mut found: Vec<(usize, String)> = Vec::new();
        for p in &self.patterns {
            for c in p.captures_iter(query) {
                if let Some(m) = c.get(1) {
                    let k = self.key(m.as_str());
                    if !k.is_empty() && !found.iter().any(|(_, x)| *x == k) {
                        found.push((m.start(), k));
                    }
                }
            }
        }
        found.sort_by_key(|(at, _)| *at);
        found.into_iter().map(|(_, k)| k).collect()
    }

    /// Every run of words in `query` that could be a citation as a corpus writes it (`Cap.
    /// 571 s. 270`, `§ 14 SGB 11`, `所得税法第七十八条`), lowercased, for `SearchOps::cited`.
    ///
    /// A run holds an article the query names, at its start or its end, and a digit; it is
    /// tried with and without the punctuation around it. In a script without spaces it ends
    /// at the article and starts anywhere before it.
    ///
    /// ! Only around a named article, ✗ around every number: "ist 61, hat 38 Jahre" was 75
    /// phrases, each a random page of a 20-corpus index, 3-6 s a corpus on a busy disk and
    /// the human set three times slower (measured 2026-12-24).
    /// ! Lowercased twice, as Unicode and as ASCII alone: `lower()` in a database of locale
    /// `C` leaves `Ü` as it is, and `§ 1 AÜG` was never found.
    /// ! The law's title may stand between its number and the article: an agent asked for
    /// "C-26, Carriage by Air Act, Schedule VI" and the corpus writes `C-26, Schedule VI`. So
    /// the article is also tried right after the nearest number before it (`after_number`).
    pub(crate) fn citation_phrases(&self, query: &str) -> Vec<String> {
        let mut out = BTreeSet::new();
        let mut add = |run: &str| {
            if run
                .chars()
                .any(|c| c.is_ascii_digit() || CJK_NUMERALS.contains(c))
            {
                out.insert(run.to_lowercase());
                out.insert(run.to_ascii_lowercase());
            }
        };
        let mut words: Vec<(usize, &str)> = Vec::new();
        for w in query.split_whitespace() {
            // Where `w` stands: `split_whitespace` returns slices of `query`.
            words.push((w.as_ptr() as usize - query.as_ptr() as usize, w));
        }
        let word_at = |byte: usize| {
            words
                .partition_point(|(at, _)| *at <= byte)
                .saturating_sub(1)
        };
        for (re, stored) in &self.annexes {
            for c in re.captures_iter(query) {
                let (Some(m), Some(number)) = (c.get(0), c.get(1)) else {
                    continue;
                };
                for word in stored {
                    let annex = format!("{word} {}", number.as_str());
                    for run in after_number(&words[..word_at(m.start())], &annex) {
                        add(&run);
                    }
                }
            }
        }
        for m in self.patterns.iter().flat_map(|p| p.find_iter(query)) {
            if m.as_str().contains(['条', '條']) {
                let before: Vec<usize> = query[..m.start()]
                    .char_indices()
                    .map(|(at, _)| at)
                    .collect();
                for at in before.iter().rev().take(PHRASE_CHARS) {
                    add(query[*at..m.end()].trim());
                }
                continue;
            }
            let (first, last) = (word_at(m.start()), word_at(m.end().saturating_sub(1)));
            let from_it = (last..words.len().min(first + PHRASE_WORDS)).map(|j| (first, j));
            let to_it = ((last + 1).saturating_sub(PHRASE_WORDS)..=first).map(|i| (i, last));
            for (i, j) in from_it.chain(to_it).filter(|(i, j)| i < j) {
                let run = words[i..=j]
                    .iter()
                    .map(|(_, w)| *w)
                    .collect::<Vec<_>>()
                    .join(" ");
                add(&run);
                add(run
                    .trim_start_matches(|c: char| "\"'«“„‘([{,;:".contains(c))
                    .trim_end_matches(|c: char| "\"'»”“’)]},;:.?!".contains(c)));
            }
            let article = words[first..=last]
                .iter()
                .map(|(_, w)| *w)
                .collect::<Vec<_>>()
                .join(" ");
            let article = article.trim_end_matches(|c: char| "\"'»”“’)]},;:.?!".contains(c));
            for run in after_number(&words[..first], article) {
                add(&run);
            }
        }
        out.into_iter().collect()
    }
}

/// `article` set right after the last number among the words `before` it, with and without the
/// word before that number (`Cap. 622`, `C-26`) and a comma: how a corpus writes a citation
/// whose law the question also named by its title. Nothing without a number near enough.
fn after_number(before: &[(usize, &str)], article: &str) -> Vec<String> {
    let far = before.len().saturating_sub(PHRASE_WORDS);
    let Some(at) = (far..before.len())
        .rev()
        .find(|i| before[*i].1.chars().any(|c| c.is_ascii_digit()))
    else {
        return Vec::new();
    };
    let clean = |w: &str| {
        w.trim_matches(|c: char| "\"'«»“”„‘’([{}]),;:".contains(c))
            .to_owned()
    };
    let number = clean(before[at].1);
    let mut laws = vec![number.clone()];
    if at > 0 {
        laws.push(format!("{} {number}", clean(before[at - 1].1)));
    }
    laws.iter()
        .flat_map(|law| [format!("{law} {article}"), format!("{law}, {article}")])
        .collect()
}

/// What a law's title may share with the question, as `SearchOps::named_articles` scores
/// the chunks carrying a designation: `(words, cjk)`.
///
/// ! Without it, "section 7" is two thousand chunks in one corpus and ranking them all by
/// meaning read every vector from disk (12 s, measured): the lookup timed out. Scored by
/// title, only the best-titled few are ranked by meaning.
///
/// Words, matched whole: 5+ letters, an abbreviation (two capitals: `ZKG`, `InsO`), or a
/// number with `/` or `-` (`7/2020`, `2008/48/EC`); never a bare number, which is the
/// article. ! A function word ("der", "nach", "del") is in half the titles and outvoted the
/// abbreviation naming the law (`§ 272 InsO` lost to the `VAG` on "die" and "der").
/// CJK, matched as substrings: every pair of adjacent characters in the run before 第,
/// which holds the law's name. ! Pairs, ✗ the run's suffixes: a Japanese question says
/// `...施行令の平成三十年改正附則第三条`, whose only suffix a title holds is `附則`, and
/// "附則 第三条" is in hundreds of laws (3 questions lost @10, measured 2026-12-20).
pub(crate) fn title_terms(query: &str) -> (Vec<String>, Vec<String>) {
    let is_cjk = |c: char| ('\u{3040}'..='\u{9fff}').contains(&c);
    let mut words: Vec<String> = Vec::new();
    for raw in query.split(|c: char| c.is_whitespace() || ",;:()«»\"'¿?¡![]".contains(c)) {
        let raw = raw.trim_matches(|c| c == '.' || c == '-');
        let w = raw.to_lowercase();
        if w.is_empty() || w.chars().all(|c| c.is_ascii_digit()) || w.chars().any(is_cjk) {
            continue;
        }
        let abbreviation = raw.chars().filter(|c| c.is_uppercase()).count() >= 2;
        let numbered = w.as_bytes().windows(3).any(|t| {
            t[0].is_ascii_digit() && (t[1] == b'/' || t[1] == b'-') && t[2].is_ascii_digit()
        });
        if (w.chars().count() >= 5 || abbreviation || numbered) && !words.contains(&w) {
            words.push(w);
        }
    }
    let mut cjk: Vec<String> = Vec::new();
    let chars: Vec<char> = query.chars().collect();
    for (i, c) in chars.iter().enumerate() {
        if *c != '\u{7b2c}' {
            continue;
        }
        let start = chars[..i]
            .iter()
            .rposition(|c| !is_cjk(*c))
            .map_or(0, |p| p + 1);
        for pair in chars[start..i].windows(2) {
            let s: String = pair.iter().collect();
            if !cjk.contains(&s) {
                cjk.push(s);
            }
        }
    }
    (words, cjk)
}

/// The longest citation looked for, in words. Of the citations stored in `std`, 99% have at
/// most this many wherever a law is cited by number and not by its whole title.
const PHRASE_WORDS: usize = 14;
/// The same for a script without spaces, in characters.
const PHRASE_CHARS: usize = 60;
const CJK_NUMERALS: &str = "〇一二三四五六七八九十百千";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_citation_is_among_the_phrases_however_it_is_wrapped() {
        for (lang, q, cite) in [
            ("en", "Cap. 571 s. 270", "cap. 571 s. 270"),
            (
                "en",
                "Please quote \"Cap. 571 s. 270\" in full.",
                "cap. 571 s. 270",
            ),
            ("en", "Show me L-2, s. 128.", "l-2, s. 128"),
            (
                "en",
                "What is 26 CFR 54.4980B-7 about?",
                "26 cfr 54.4980b-7",
            ),
            (
                "en",
                "Quote Directive 93/13/EEC, Article 3 please",
                "directive 93/13/eec, article 3",
            ),
            // The law's title between its number and the article, as agents write it.
            (
                "en",
                "C-26, Carriage by Air Act, Schedule VI",
                "c-26, schedule vi",
            ),
            (
                "en",
                "Carriage by Air Act Canada, C-26, Sch. VI: liability for baggage",
                "c-26, schedule vi",
            ),
            (
                "en",
                "Cap. 622 Companies Ordinance s. 509",
                "cap. 622 s. 509",
            ),
            ("de", "Was sagt § 14 SGB 11 genau?", "§ 14 sgb 11"),
            (
                "de",
                "Zitiere Art. 1 § 8 Angestelltengesetz",
                "art. 1 § 8 angestelltengesetz",
            ),
            ("de", "Zitiere § 1 AÜG", "§ 1 aüg"),
            ("de", "Zitiere § 1 AÜG", "§ 1 aÜg"),
            (
                "fr",
                "Cite le Code du travail, art. L1237-13 en entier",
                "code du travail, art. l1237-13",
            ),
            (
                "no",
                "Siter LOV-1997-06-13-44 § 3-7",
                "lov-1997-06-13-44 § 3-7",
            ),
            (
                "ja",
                "所得税法第七十八条の全文を見せてください",
                "所得税法第七十八条",
            ),
            (
                "ja",
                "地方税法第三十七条の二を引用して",
                "地方税法第三十七条の二",
            ),
            ("zh", "請引用專利法第114條的全文", "專利法第114條"),
            (
                "fr",
                "Cite Code de l'urbanisme, art. R*421-14",
                "code de l'urbanisme, art. r*421-14",
            ),
        ] {
            let p = forms(lang).citation_phrases(q);
            assert!(p.iter().any(|x| x == cite), "{q}: {p:?}");
        }
    }

    #[test]
    fn a_question_naming_no_article_asks_for_no_citation() {
        for (lang, q) in [
            (
                "de",
                "Mein Mann ist 61, hat 38 Jahre als Maurer gearbeitet. Kann er in Pension gehen?",
            ),
            (
                "en",
                "I let my spare bedroom for £500 a month. Do I pay tax on that?",
            ),
            (
                "ja",
                "副業で年に15万円くらいの利益があります。確定申告は必要ですか？",
            ),
            ("en", "Can my boss change my work schedule 3 days before?"),
        ] {
            assert!(forms(lang).citation_phrases(q).is_empty(), "{q}");
        }
    }

    fn file() -> Citations {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../config/citations.json");
        Citations::load(&path).expect("config/citations.json parses")
    }

    fn forms(lang: &str) -> Arc<ArticleForms> {
        file()
            .for_languages(&[lang.to_owned()])
            .expect("the language has forms")
    }

    #[test]
    fn a_question_s_designation_is_found_in_each_language() {
        let cases = [
            (
                "fr",
                "Selon l'article D615-28 du code rural, jusqu'à quand ?",
                "d615-28",
            ),
            (
                "fr",
                "Que dit l'article L. 251-4 du code du cinéma ?",
                "l251-4",
            ),
            ("de", "Was regelt § 55 Druckgerätegesetz?", "55"),
            (
                "en",
                "Under section 522.34 of the Bank Act, when is it",
                "522.34",
            ),
            ("en", "What does 21 CFR 1020.31 require?", "1020.31"),
            ("es", "Según el artículo veinte de la Ley 27/1984", "veinte"),
            ("ja", "法律第四十三条で、延滞金は", "四十三"),
            ("zh", "依行政訴訟法第43條,第三人", "43"),
            ("fi", "Mitä 43 § sanoo?", "43"),
            ("no", "Hva sier § 12 i loven?", "12"),
        ];
        for (lang, q, want) in cases {
            assert_eq!(forms(lang).designations(q), [want], "{lang}: {q}");
        }
    }

    #[test]
    fn a_stored_article_and_the_question_s_designation_meet_on_one_key() {
        let f = forms("es");
        for (stored, key) in [
            ("Artículo sesenta", "sesenta"),
            ("§ 1020.31", "1020.31"),
            ("第 238 條", "238"),
            ("第五十七条", "五十七"),
            ("43 §", "43"),
            ("Art. 95", "95"),
            ("L. 251-4", "l251-4"),
            ("18A", "18a"),
        ] {
            assert_eq!(f.key(stored), key, "{stored}");
        }
    }

    #[test]
    fn a_question_naming_no_article_looks_nothing_up() {
        assert!(
            forms("en")
                .designations("Can I deduct moving costs?")
                .is_empty()
        );
        assert!(
            forms("fr")
                .designations("Combien coûte un permis ?")
                .is_empty()
        );
    }

    #[test]
    fn a_title_is_matched_on_the_words_that_name_the_law() {
        let (w, c) = title_terms("Según el artículo 5 del Decreto-ley 7/2020, ¿qué ocurre?");
        assert_eq!(w, ["según", "artículo", "decreto-ley", "7/2020", "ocurre"]);
        assert!(c.is_empty());
        let (w, _) = title_terms("Wann kann ein Verbraucher nach § 48 ZKG bei der BaFin");
        assert_eq!(w, ["verbraucher", "zkg", "bafin"]);
        let (w, _) = title_terms("under Directive 2008/48/EC, Article 4.");
        assert_eq!(w, ["under", "directive", "2008/48/ec", "article"]);
    }

    #[test]
    fn a_cjk_law_is_the_run_before_its_article() {
        let (w, c) = title_terms("依行政訴訟法第43條,第三人");
        assert!(w.is_empty());
        assert_eq!(c, ["依行", "行政", "政訴", "訴訟", "訟法"]);
        assert_eq!(title_terms("民法第七百一条で").1, ["民法"]);
        let (_, c) = title_terms("共済組合法施行令の改正附則第三条");
        assert!(
            c.contains(&"施行".to_owned()) && c.contains(&"附則".to_owned()),
            "{c:?}"
        );
    }

    #[test]
    fn a_domain_whose_languages_the_file_does_not_know_has_no_forms() {
        assert!(file().for_languages(&["xx".to_owned()]).is_none());
    }

    #[test]
    fn a_pattern_without_a_group_is_refused() {
        let e = Citations::parse(r#"{"strip": "^x", "languages": {"en": ["section \\d+"]}}"#)
            .unwrap_err();
        assert!(e.contains("captures no designation"), "{e}");
    }

    #[test]
    fn the_database_normalises_with_the_file_s_strip() {
        // ! Two copies of one rule: the migration's function and the file. A key the two
        // compute differently is a lookup that silently finds nothing.
        let sql = std::fs::read_to_string(
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../migrations/0008_article_key.sql"),
        )
        .expect("the migration exists");
        let strip = file().strip.replace('\'', "''");
        assert!(
            sql.contains(&strip),
            "migrations/0008_article_key.sql must use the file's strip"
        );
    }
}
