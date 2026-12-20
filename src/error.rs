//! Errors returned by the engine and its input validation.

use std::path::PathBuf;

use crate::replacements::MAX_REPLACEMENTS;

/// Everything that can make a call into this crate fail.
///
/// The messages are part of the contract of the products built on it (the
/// MCP server returns them to its clients), so they only change on purpose.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// The Whisper model file does not exist.
    #[error("Whisper model not found at {path:?}")]
    ModelMissing { path: PathBuf },
    /// whisper.cpp only takes UTF-8 paths.
    #[error("Model path is not valid UTF-8: {path:?}")]
    ModelPathNotUtf8 { path: PathBuf },
    /// whisper.cpp could not load the model, on the GPU nor on the CPU.
    #[error("Failed to load model at {path:?}: {reason}")]
    ModelLoad { path: PathBuf, reason: String },
    /// A sample is NaN or infinite.
    #[error("Invalid audio: sample {index} is not a finite number")]
    InvalidAudio { index: usize },
    /// whisper.cpp failed while decoding; the message says at which step.
    #[error("{0}")]
    Inference(String),
    /// A language tag that is neither `auto` nor a 2-3 letter code.
    #[error("Invalid language code '{0}': use a 2-3 letter ISO-639 code or 'auto'")]
    InvalidLanguage(String),
    /// More rules than [`MAX_REPLACEMENTS`].
    #[error("Too many replacements ({0}): at most {max} are allowed", max = MAX_REPLACEMENTS)]
    TooManyReplacements(usize),
    /// A replacement rule with nothing to match.
    #[error("Invalid replacements: keys must not be empty")]
    EmptyReplacementKey,
}
