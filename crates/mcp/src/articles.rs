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

use std::path::Path;
use std::sync::Arc;

use regex::Regex;

/// The forms one domain's questions name an article in.
#[derive(Debug)]
pub(crate) struct ArticleForms {
    strip: Regex,
    patterns: Vec<Regex>,
}

/// `CITATIONS_FILE`, parsed: the shared `strip` and every language's patterns.
#[derive(Debug)]
pub(crate) struct Citations {
    strip: String,
    languages: std::collections::BTreeMap<String, Vec<String>>,
}

#[derive(serde::Deserialize)]
struct File {
    strip: String,
    languages: std::collections::BTreeMap<String, Vec<String>>,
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
        for (lang, pats) in &f.languages {
            for p in pats {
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
        Some(Arc::new(ArticleForms {
            strip: Regex::new(&format!("(?i){}", self.strip)).ok()?,
            patterns,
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
}

#[cfg(test)]
mod tests {
    use super::*;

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
