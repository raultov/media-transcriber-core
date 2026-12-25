//! What a transcription returns.

use std::fmt;

use crate::language::SpokenLanguage;
use crate::segment::{Segment, plain_text};

/// The result of [`crate::Engine::transcribe`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Transcript {
    /// Final segments: timed in the original audio, merged into sentences
    /// and with the replacements applied.
    pub segments: Vec<Segment>,
    /// The language the speech was decoded in: the requested one or the
    /// detected one. `None` when there was no speech to decode.
    pub language: Option<SpokenLanguage>,
    /// Problems that degraded the result without failing it.
    pub warnings: Vec<Warning>,
    /// What VAD kept, when it ran.
    pub vad: Option<VadSummary>,
}

impl Transcript {
    /// The text without timestamps, keeping Whisper's spacing.
    pub fn plain_text(&self) -> String {
        plain_text(&self.segments)
    }
}

/// A problem that degraded a transcription without failing it.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Warning {
    /// VAD could not run, so the whole audio was decoded.
    VadFailed(String),
}

impl fmt::Display for Warning {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::VadFailed(reason) => write!(f, "{reason}; transcribing without VAD"),
        }
    }
}

/// How much speech VAD kept.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct VadSummary {
    /// Stretches of speech decoded.
    pub spans: usize,
    /// Seconds of speech decoded.
    pub speech_secs: f64,
    /// Seconds of audio received.
    pub total_secs: f64,
}

impl fmt::Display for VadSummary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "VAD: kept {} speech span(s), {:.1} s of {:.1} s",
            self.spans, self.speech_secs, self.total_secs
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_warning_and_vad_summary_messages() {
        let warning = Warning::VadFailed("VAD failed: boom".to_string());
        assert_eq!(
            warning.to_string(),
            "VAD failed: boom; transcribing without VAD"
        );
        let summary = VadSummary {
            spans: 3,
            speech_secs: 12.345,
            total_secs: 30.0,
        };
        assert_eq!(
            summary.to_string(),
            "VAD: kept 3 speech span(s), 12.3 s of 30.0 s"
        );
    }

    #[test]
    fn test_plain_text_of_a_transcript() {
        let transcript = Transcript {
            segments: vec![Segment {
                t0: 0,
                t1: 100,
                text: " Hola.".to_string(),
                speaker: 1,
            }],
            language: None,
            warnings: Vec::new(),
            vad: None,
        };
        assert_eq!(transcript.plain_text(), "Hola.");
    }
}
