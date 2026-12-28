//! A quick look at what is being said, while it is still being recorded.

use std::ops::Range;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperState};

use crate::Error;
use crate::language::{Language, SpokenLanguage};
use crate::repetition::repeats_itself;
use crate::vad;
use crate::window::{self, Fit};

/// Tokens a preview may write per second of speech. Speech gives some 4, so
/// more than this is the model repeating itself.
const TOKENS_PER_SEC: f64 = 10.0;
/// And however little speech there is.
const FEWEST_TOKENS: f64 = 80.0;

/// Knobs for [`crate::Engine::preview`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct PreviewOptions {
    pub language: Language,
    /// Decoder threads. Leave some cores free: the machine is recording, and
    /// its user is speaking to another program.
    pub threads: u16,
}

impl PreviewOptions {
    pub fn new(language: Language, threads: u16) -> Self {
        Self { language, threads }
    }
}

/// What [`crate::Engine::preview`] heard.
#[derive(Debug, Clone, Default, PartialEq)]
#[non_exhaustive]
pub struct Preview {
    /// Empty when there was no speech, or nothing worth showing.
    pub text: String,
    /// The language it was decoded in; `None` when there was no speech.
    pub language: Option<SpokenLanguage>,
    /// Seconds of speech it was made from.
    pub speech_secs: f64,
    /// Where that speech is in the audio, in samples: there is a pause between
    /// two stretches, and one that reaches the end of the audio may go on.
    /// Without VAD, all of it.
    pub speech: Vec<Range<usize>>,
}

/// Decodes `samples` once: no beam, no timestamps and no second try at a
/// higher temperature. `None` when `cancel` was set meanwhile.
pub(crate) fn preview(
    ctx: &WhisperContext,
    samples: &[f32],
    vad_model: Option<&Path>,
    opts: &PreviewOptions,
    cancel: &Arc<AtomicBool>,
) -> Result<Option<Preview>, Error> {
    // As in a transcription, without VAD the whole audio is decoded.
    let kept = vad_model.and_then(|model| vad::keep_speech(model, samples).ok());
    let (speech, speech_secs, stretches) = match &kept {
        Some((speech, kept)) => (
            speech.samples.as_ref(),
            kept.speech_secs,
            speech.timeline.stretches(),
        ),
        None => {
            let all = std::iter::once(0..samples.len()).collect();
            (samples, vad::secs(samples.len()), all)
        }
    };
    if speech.is_empty() {
        return Ok(Some(Preview::default()));
    }
    if cancel.load(Ordering::Relaxed) {
        return Ok(None);
    }
    let mut state = ctx.create_state().map_err(failed)?;
    let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
    window::fit(&mut params, speech, Fit::Quick);
    if !opts.language.is_fixed() {
        window::fit_detection(&mut state, speech, Fit::Quick);
    }
    let resolved = opts
        .language
        .resolve(ctx, &mut state, speech, opts.threads)?;
    let code = resolved
        .as_ref()
        .map_or(opts.language.as_str(), |spoken| spoken.code.as_str());
    configure_params(&mut params, code, opts.threads, speech_secs);
    let asked = Arc::clone(cancel);
    window::abort_when(&mut params, move || asked.load(Ordering::Relaxed));

    let done = state.full(params, speech);
    if cancel.load(Ordering::Relaxed) {
        return Ok(None);
    }
    done.map_err(failed)?;
    let mut text = text(&state)?;
    if repeats_itself(&text) {
        // Better nothing than nonsense; the next preview comes soon.
        text.clear();
    }
    Ok(Some(Preview {
        text,
        language: resolved.or_else(|| opts.language.decoded(&state)),
        speech_secs,
        speech: stretches,
    }))
}

fn failed(error: impl std::fmt::Display) -> Error {
    Error::Inference(format!("Failed to preview: {error}"))
}

fn configure_params<'a>(
    params: &mut FullParams<'a, 'a>,
    language: &'a str,
    threads: u16,
    speech_secs: f64,
) {
    params.set_language(Some(language));
    params.set_n_threads(i32::from(threads));
    params.set_no_timestamps(true);
    params.set_single_segment(true);
    params.set_temperature_inc(0.0);
    params.set_max_tokens((speech_secs * TOKENS_PER_SEC).max(FEWEST_TOKENS) as i32);
    params.set_suppress_nst(true);
    params.set_print_progress(false);
    params.set_print_realtime(false);
    params.set_print_special(false);
    params.set_print_timestamps(false);
}

fn text(state: &WhisperState) -> Result<String, Error> {
    let mut text = String::new();
    for segment in state.as_iter() {
        text.push_str(&segment.to_str_lossy().map_err(failed)?);
    }
    Ok(text.trim().to_string())
}
