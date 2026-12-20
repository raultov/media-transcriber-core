//! Literal substitutions applied to the transcript text.
//!
//! `initial_prompt` only conditions Whisper; it cannot force a spelling. A
//! name that still comes out wrong ("Not.cafeta" for "knot.kz") is fixed here,
//! after decoding, deterministically.

use crate::Error;

/// Upper bound on the number of rules in one call. Matching is a linear scan
/// per position, so this keeps a hostile map from making rendering slow.
pub const MAX_REPLACEMENTS: usize = 200;

/// Validated rules, ready to apply.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Replacements {
    /// `(from, to)`, longest `from` first so the longest match wins.
    rules: Vec<(String, String)>,
}

impl Replacements {
    /// Validates `(from, to)` rules: NUL bytes are stripped, empty keys and
    /// more than [`MAX_REPLACEMENTS`] rules are rejected.
    pub fn new<I, K, V>(rules: I) -> Result<Self, Error>
    where
        I: IntoIterator<Item = (K, V)>,
        I::IntoIter: ExactSizeIterator,
        K: AsRef<str>,
        V: AsRef<str>,
    {
        let rules = rules.into_iter();
        if rules.len() > MAX_REPLACEMENTS {
            return Err(Error::TooManyReplacements(rules.len()));
        }
        let mut validated = Vec::with_capacity(rules.len());
        for (from, to) in rules {
            let from = strip_nul(from.as_ref());
            if from.is_empty() {
                return Err(Error::EmptyReplacementKey);
            }
            validated.push((from, strip_nul(to.as_ref())));
        }
        validated.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.0.cmp(&b.0)));
        Ok(Self { rules: validated })
    }

    pub fn is_empty(&self) -> bool {
        self.rules.is_empty()
    }

    /// Replaces every match in `text`, scanning left to right. At each
    /// position the longest key wins, and replaced text is never matched
    /// again, so the result does not depend on the order of the map.
    pub fn apply(&self, text: &str) -> String {
        if self.is_empty() {
            return text.to_string();
        }
        let mut out = String::with_capacity(text.len());
        let mut rest = text;
        while let Some(ch) = rest.chars().next() {
            match self
                .rules
                .iter()
                .find(|(from, _)| rest.starts_with(from.as_str()))
            {
                Some((from, to)) => {
                    out.push_str(to);
                    rest = &rest[from.len()..];
                }
                None => {
                    out.push(ch);
                    rest = &rest[ch.len_utf8()..];
                }
            }
        }
        out
    }
}

fn strip_nul(s: &str) -> String {
    s.chars().filter(|c| *c != '\0').collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rules(pairs: &[(&str, &str)]) -> Replacements {
        Replacements::new(pairs.iter().copied()).unwrap()
    }

    #[test]
    fn test_apply_fixes_field_report_names() {
        let r = rules(&[
            ("Not.cafeta", "knot.kz"),
            ("Chrome Divac", "chrome-debug"),
            ("Raúl Togar", "Raúl Tovar"),
        ]);
        assert_eq!(
            r.apply("Soy Raúl Togar y uso Not.cafeta con Chrome Divac."),
            "Soy Raúl Tovar y uso knot.kz con chrome-debug."
        );
    }

    #[test]
    fn test_apply_is_case_sensitive() {
        let r = rules(&[("Knot", "knot")]);
        assert_eq!(r.apply("Knot y KNOT y knot"), "knot y KNOT y knot");
    }

    #[test]
    fn test_apply_prefers_the_longest_key() {
        let r = rules(&[("web", "Web"), ("web mcp", "WebMCP")]);
        assert_eq!(r.apply("la web mcp y la web"), "la WebMCP y la Web");
    }

    #[test]
    fn test_apply_does_not_rematch_replaced_text() {
        let r = rules(&[("a", "ab"), ("b", "c")]);
        assert_eq!(r.apply("ab"), "abc");
    }

    #[test]
    fn test_apply_handles_multibyte_text() {
        let r = rules(&[("ñu", "gnu")]);
        assert_eq!(r.apply("¿Un ñu? Sí, ñu."), "¿Un gnu? Sí, gnu.");
    }

    #[test]
    fn test_empty_rules_leave_text_identical() {
        assert_eq!(Replacements::default().apply("abc"), "abc");
    }

    #[test]
    fn test_new_strips_nul_and_rejects_empty_keys() {
        let r = rules(&[("a\0b", "c\0d")]);
        assert_eq!(r.apply("ab"), "cd");
        let err = Replacements::new([("\0", "x")]).unwrap_err();
        assert_eq!(
            err.to_string(),
            "Invalid replacements: keys must not be empty"
        );
    }

    #[test]
    fn test_new_rejects_too_many_rules() {
        let at_cap: Vec<(String, &str)> = (0..MAX_REPLACEMENTS)
            .map(|i| (format!("k{i}"), "v"))
            .collect();
        assert!(Replacements::new(at_cap).is_ok());
        let over: Vec<(String, &str)> = (0..=MAX_REPLACEMENTS)
            .map(|i| (format!("k{i}"), "v"))
            .collect();
        let err = Replacements::new(over).unwrap_err();
        assert_eq!(
            err.to_string(),
            "Too many replacements (201): at most 200 are allowed"
        );
    }
}
