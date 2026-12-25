#![doc = include_str!("../README.md")]

mod backend;
mod cache;
mod decode;
mod engine;
mod error;
mod language;
mod logs;
mod pcm;
mod replacements;
mod segment;
mod transcript;
mod vad;

pub use backend::{Backend, GpuSettings, Reason};
pub use cache::{DEFAULT_IDLE_TIMEOUT, idle_timeout_from_secs};
pub use decode::{
    DecodeOptions, MAX_THREADS, ProgressCallback, Task, default_threads, sanitize_prompt,
};
pub use engine::{Engine, EngineConfig, ModelLoad, ModelSpec, display_name};
pub use error::Error;
pub use language::{Language, SpokenLanguage};
pub use logs::silence_native_logs;
pub use pcm::{Pcm16kMono, SAMPLE_RATE, i16_to_f32};
pub use replacements::{MAX_REPLACEMENTS, Replacements};
pub use segment::{Segment, plain_text};
pub use transcript::{Transcript, VadSummary, Warning};
