//! Whisper's typical failure: writing the same words over and over.

use std::collections::HashSet;

/// Letters and digits in a row that are not said twice by chance, some four
/// words. In 178 sentences read aloud, none said 20 of them twice, and two
/// transcripts repeated 16.
const LONG: usize = 20;

/// Whether `text` says something twice: a long stretch of it, or all of it.
/// Punctuation, spaces and case do not count.
///
/// It may be what was said, so it is a reason to try again, not to cut it.
pub(crate) fn repeats_itself(text: &str) -> bool {
    let said: Vec<char> = text
        .chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect();
    let mut seen = HashSet::new();
    let long = said.windows(LONG).any(|stretch| !seen.insert(stretch));
    long || is_periodic(&said)
}

/// Whether `said` is the same thing twice or more, the last time perhaps cut
/// short.
fn is_periodic(said: &[char]) -> bool {
    (1..=said.len() / 2).any(|period| said[period..] == said[..said.len() - period])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_what_whisper_repeats_is_told() {
        for text in [
            "Algunos de ellos, algunos de ellos, algunos de ellos, algunos",
            "Ученые говорят, что вздохновение, ученые говорят, что вздохновение",
            // Twice, the second one with other commas and cut short.
            "Es probable que los safaris sean el mayor atractivo turístico de África. \
             Es probable, que los safaris sean el mayor atractivo",
            // After something else.
            "Sí. However, most signs are indicated. However, most signs are indicated.",
            "Hola. Hola.",
            "请检查这个组件请检查这个组件",
        ] {
            assert!(repeats_itself(text), "{text}");
        }
    }

    #[test]
    fn test_what_people_say_is_not() {
        for text in [
            "",
            "Sí.",
            "Revisa el componente de React y dime si el componente está bien.",
            "No, no, no lo cambies: es muy, muy importante.",
            "We can start living more friendly to the environment, we can join the \
             environmental movement and we can even be activists.",
            "请检查这个组件，然后告诉我这个组件怎么样",
        ] {
            assert!(!repeats_itself(text), "{text}");
        }
    }
}
