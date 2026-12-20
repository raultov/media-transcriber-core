//! Transcript segments and the post-processing every output shares.
//!
//! Times are in Whisper's 10 ms ticks: `150` is 1.5 s.

/// Pause between two fragments up to which they are still joined (0.5 s).
const MERGE_MAX_GAP_TICKS: i64 = 50;
/// Length a merged segment must stay under (15 s).
const MERGE_MAX_TICKS: i64 = 1_500;

/// A piece of transcript with its place in the original media.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Segment {
    /// Start, in 10 ms ticks.
    pub t0: i64,
    /// End, in 10 ms ticks.
    pub t1: i64,
    /// Text as decoded; Whisper usually puts a leading space in it.
    pub text: String,
    /// Speaker turn number, starting at 1.
    pub speaker: usize,
}

/// Joins Whisper fragments back into sentence-sized segments.
///
/// Whisper sometimes ends a segment after every word or two. A segment is
/// appended to the one before it when both have the same speaker, the pause
/// between them is under [`MERGE_MAX_GAP_TICKS`], the result stays under
/// [`MERGE_MAX_TICKS`] and the previous one does not end a sentence. Every
/// word is kept, in order, and each merged segment keeps its first start.
pub(crate) fn merge_fragments(segments: Vec<Segment>) -> Vec<Segment> {
    let mut merged: Vec<Segment> = Vec::with_capacity(segments.len());
    for seg in segments {
        match merged.last_mut() {
            Some(prev) if continues(prev, &seg) => append(prev, seg),
            _ => merged.push(seg),
        }
    }
    merged
}

fn continues(prev: &Segment, next: &Segment) -> bool {
    prev.speaker == next.speaker
        && next.t0 - prev.t1 < MERGE_MAX_GAP_TICKS
        && next.t1 - prev.t0 < MERGE_MAX_TICKS
        && !ends_sentence(&prev.text)
}

/// Whether `text` ends in `.`, `?`, `!` or `…`, closing quotes and brackets
/// aside.
fn ends_sentence(text: &str) -> bool {
    text.trim_end()
        .trim_end_matches(['"', '\'', '”', '’', '»', ')', ']'])
        .ends_with(['.', '?', '!', '…'])
}

fn append(prev: &mut Segment, next: Segment) {
    if !prev.text.ends_with(char::is_whitespace) && !next.text.starts_with(char::is_whitespace) {
        prev.text.push(' ');
    }
    prev.text.push_str(&next.text);
    prev.t1 = prev.t1.max(next.t1);
}

/// The text of `segments` without timestamps, keeping Whisper's spacing.
pub fn plain_text(segments: &[Segment]) -> String {
    segments
        .iter()
        .map(|s| format!("{} ", s.text))
        .collect::<String>()
        .trim()
        .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seg(t0: i64, t1: i64, text: &str, speaker: usize) -> Segment {
        Segment {
            t0,
            t1,
            text: text.to_string(),
            speaker,
        }
    }

    /// One-word fragments as Whisper emits them on a degraded run.
    fn fragments() -> Vec<Segment> {
        vec![
            seg(22_657, 22_660, " Una", 1),
            seg(22_660, 22_690, " colisión", 1),
            seg(22_690, 22_700, " de", 1),
            seg(22_700, 22_700, " nombres.", 1),
            seg(22_710, 22_740, " Y", 1),
            seg(22_740, 22_790, " otra", 1),
        ]
    }

    #[test]
    fn test_merge_fragments_restores_sentences() {
        assert_eq!(
            merge_fragments(fragments()),
            vec![
                seg(22_657, 22_700, " Una colisión de nombres.", 1),
                seg(22_710, 22_790, " Y otra", 1),
            ]
        );
    }

    #[test]
    fn test_merge_fragments_keeps_text_word_for_word() {
        let words = |s: &[Segment]| {
            plain_text(s)
                .split_whitespace()
                .map(str::to_string)
                .collect::<Vec<_>>()
        };
        assert_eq!(words(&merge_fragments(fragments())), words(&fragments()));
    }

    #[test]
    fn test_merge_fragments_keeps_long_pauses() {
        let segments = vec![seg(0, 100, " antes", 1), seg(150, 200, " después", 1)];
        assert_eq!(merge_fragments(segments.clone()), segments);
    }

    #[test]
    fn test_merge_fragments_caps_merged_length() {
        let segments = vec![seg(0, 1_000, " largo", 1), seg(1_000, 1_500, " más", 1)];
        assert_eq!(merge_fragments(segments.clone()), segments);
    }

    #[test]
    fn test_merge_fragments_keeps_speaker_turns() {
        let segments = vec![seg(0, 100, " hola", 1), seg(100, 200, " qué tal", 2)];
        assert_eq!(merge_fragments(segments.clone()), segments);
    }

    #[test]
    fn test_merge_fragments_keeps_repetitions_and_zero_length_segments() {
        let segments = vec![
            seg(0, 50, " no", 1),
            seg(50, 50, " no", 1),
            seg(50, 100, " no.", 1),
            seg(100, 100, " Sí.", 1),
            seg(100, 150, " Sí.", 1),
        ];
        assert_eq!(
            merge_fragments(segments),
            vec![
                seg(0, 100, " no no no.", 1),
                seg(100, 100, " Sí.", 1),
                seg(100, 150, " Sí.", 1),
            ]
        );
    }

    #[test]
    fn test_merge_fragments_adds_a_space_between_glued_words() {
        let segments = vec![seg(0, 100, "hola", 1), seg(100, 200, "mundo", 1)];
        assert_eq!(
            merge_fragments(segments),
            vec![seg(0, 200, "hola mundo", 1)]
        );
    }

    #[test]
    fn test_ends_sentence() {
        assert!(ends_sentence(" Fin. "));
        assert!(ends_sentence(" ¿Seguro?"));
        assert!(ends_sentence(" Y entonces…"));
        assert!(ends_sentence(" «Hola.»"));
        assert!(!ends_sentence(" de"));
        assert!(!ends_sentence(" uno,"));
        assert!(!ends_sentence(""));
    }

    #[test]
    fn test_plain_text_keeps_whisper_spacing() {
        let segments = vec![seg(0, 100, " Hola.", 1), seg(100, 200, " Adiós ", 2)];
        assert_eq!(plain_text(&segments), "Hola.  Adiós");
        assert_eq!(plain_text(&[]), "");
    }
}
