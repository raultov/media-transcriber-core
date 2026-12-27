//! Decoding options and the pipeline from PCM to final segments: VAD,
//! Whisper, then the segment post-processing.

use std::borrow::Cow;
use std::path::Path;
use std::sync::Arc;

use whisper_rs::{FullParams, SamplingStrategy, WhisperContext};

use crate::Error;
use crate::language::{Language, SpokenLanguage};
use crate::pcm::Pcm16kMono;
use crate::repetition::repeats_itself;
use crate::replacements::Replacements;
use crate::segment::{self, Segment};
use crate::transcript::{Transcript, VadSummary, Warning};
use crate::vad::{self, SpeechAudio, Timeline};
use crate::window::{self, Fit};

/// Upper bound on decoder threads.
///
/// Whisper's decoder is memory-bandwidth bound: past this point extra threads
/// only add contention. Measured on a 16-core/32-thread Ryzen 9 7950X, going
/// from 16 to 32 threads made a 5-minute clip roughly **13x slower**.
pub const MAX_THREADS: u16 = 16;

/// Receives decoding progress in percent (`0..=100`).
///
/// Called on the decoding thread, so it must return quickly and do no I/O.
pub type ProgressCallback = Arc<dyn Fn(u8) + Send + Sync + 'static>;

/// What Whisper does with the speech.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Task {
    /// Text in the spoken language.
    #[default]
    Transcribe,
    /// Text in English, whatever the spoken language.
    Translate,
}

/// Knobs for one decode.
///
/// Times are in Whisper's 10 ms ticks throughout this crate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodeOptions {
    pub task: Task,
    pub language: Language,
    /// Vocabulary hint: jargon, acronyms and proper nouns expected in the
    /// audio. Cleaned with [`sanitize_prompt`] before decoding.
    pub initial_prompt: Option<String>,
    /// Beam width; `1` (or `0`) selects greedy decoding.
    pub beam_size: u8,
    /// Decoder threads.
    pub threads: u16,
    /// Detect speaker turns with tinydiarize. Only the English `*-tdrz`
    /// models support it; leave it off for every other model.
    pub speaker_turns: bool,
    /// Start of the audio in the original media, in seconds, added once to
    /// every timestamp (saturating).
    pub start_offset_secs: u64,
    /// Literal substitutions applied to the final segments' text.
    pub replacements: Replacements,
    /// Hear only as much as the audio lasts, plus a margin, instead of
    /// Whisper's 30 s. With the models up to `small`, recordings of under
    /// 25 s, such as dictations, take about half the time, and the text is as
    /// good, but not always the same. If it repeats itself, as it now and then
    /// does, the audio is decoded again as usual, and the progress starts
    /// over. Longer recordings do not change, nor do the larger models, which
    /// would repeat themselves too often.
    pub fit_window: bool,
}

impl Default for DecodeOptions {
    /// Transcription in an auto-detected language, with a 5-wide beam and
    /// [`default_threads`].
    fn default() -> Self {
        Self {
            task: Task::Transcribe,
            language: Language::auto(),
            initial_prompt: None,
            beam_size: 5,
            threads: default_threads(),
            speaker_turns: false,
            start_offset_secs: 0,
            replacements: Replacements::default(),
            fit_window: false,
        }
    }
}

/// Default decoder thread count.
///
/// [`std::thread::available_parallelism`] reports **logical** CPUs, and SMT
/// siblings hurt this workload, so the count is halved first (a no-op on CPUs
/// without SMT) and then clamped to [`MAX_THREADS`].
pub fn default_threads() -> u16 {
    let logical = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let physical_estimate = (logical / 2).max(1);
    u16::try_from(physical_estimate.min(usize::from(MAX_THREADS))).unwrap_or(MAX_THREADS)
}

/// Cleans a vocabulary hint before it reaches the decoder.
///
/// whisper.cpp's prompt setter panics on interior NUL bytes, so they are
/// stripped. Returns `None` when nothing is left.
pub fn sanitize_prompt(prompt: &str) -> Option<String> {
    let cleaned: String = prompt
        .trim()
        .chars()
        .filter(|c| *c != '\0')
        .collect::<String>()
        .trim()
        .to_string();
    if cleaned.is_empty() {
        None
    } else {
        Some(cleaned)
    }
}

/// Shifts a Whisper timestamp (in 10 ms ticks) by `start_offset_secs`.
fn offset_timestamp_ticks(ticks: i64, start_offset_secs: u64) -> i64 {
    let offset_ticks = i64::try_from(start_offset_secs)
        .unwrap_or(i64::MAX / 100)
        .saturating_mul(100);
    ticks.saturating_add(offset_ticks)
}

/// Clamps a Whisper progress value to a percentage.
fn percent(pct: i32) -> u8 {
    u8::try_from(pct.clamp(0, 100)).unwrap_or(100)
}

/// Beam search above one candidate, greedy otherwise.
fn sampling_strategy(beam_size: u8) -> SamplingStrategy {
    if beam_size > 1 {
        SamplingStrategy::BeamSearch {
            beam_size: i32::from(beam_size),
            patience: -1.0,
        }
    } else {
        SamplingStrategy::Greedy { best_of: 1 }
    }
}

/// Transcribes `audio` with an already loaded model.
///
/// Every call gets its own `WhisperState`, so calls that share a context stay
/// independent. Empty input, or input in which VAD finds no speech, gives no
/// segments.
pub(crate) fn transcribe(
    ctx: &WhisperContext,
    audio: Pcm16kMono<'_>,
    vad_model: Option<&Path>,
    opts: &DecodeOptions,
    progress: Option<ProgressCallback>,
) -> Result<Transcript, Error> {
    transcribe_with(
        audio.into_samples(),
        vad_model,
        opts,
        |samples, vad_applied| decode(ctx, samples, opts, vad_applied, progress),
    )
}

/// A segment as the decoder returns it, timed in the decoded audio.
#[derive(Debug, Clone, PartialEq, Eq)]
struct DecodedSegment {
    t0: i64,
    t1: i64,
    text: String,
    /// The decoder saw a speaker turn right after this segment.
    speaker_turn_next: bool,
}

/// What the decoder returns.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Decoded {
    segments: Vec<DecodedSegment>,
    language: Option<SpokenLanguage>,
}

impl Decoded {
    fn text(&self) -> String {
        self.segments.iter().map(|seg| seg.text.as_str()).collect()
    }
}

/// VAD, then `decode`, then the segment post-processing.
///
/// `decode` gets the audio to decode and whether VAD cut anything out of it;
/// it is a parameter so the pipeline is tested without a model.
fn transcribe_with(
    samples: Cow<'_, [f32]>,
    vad_model: Option<&Path>,
    opts: &DecodeOptions,
    decode: impl FnOnce(&[f32], bool) -> Result<Decoded, Error>,
) -> Result<Transcript, Error> {
    let mut warnings = Vec::new();
    let (
        SpeechAudio {
            samples: audio,
            timeline,
        },
        vad,
    ) = speech_samples(samples, vad_model, &mut warnings);
    let (segments, language) = if audio.is_empty() {
        (Vec::new(), None)
    } else {
        let Decoded { segments, language } = decode(&audio, !timeline.is_identity())?;
        (finish_segments(segments, &timeline, opts), language)
    };
    Ok(Transcript {
        segments,
        language,
        warnings,
        vad,
    })
}

/// Applies VAD when there is a model, keeping only the speech in `samples`.
///
/// A VAD failure degrades quality but must not fail the transcription, so it
/// becomes a warning and the whole audio is decoded instead. When VAD
/// succeeds, `samples` is dropped here, before decoding.
fn speech_samples<'a>(
    samples: Cow<'a, [f32]>,
    vad_model: Option<&Path>,
    warnings: &mut Vec<Warning>,
) -> (SpeechAudio<'a>, Option<VadSummary>) {
    let Some(vad_path) = vad_model else {
        return (SpeechAudio::whole(samples), None);
    };
    match vad::keep_speech(vad_path, &samples) {
        Ok((speech, summary)) => (speech, Some(summary)),
        Err(reason) => {
            warnings.push(Warning::VadFailed(reason));
            (SpeechAudio::whole(samples), None)
        }
    }
}

/// Runs Whisper on `audio`: in a window fitted to it, if that is wanted and
/// worth it, and in the whole one if the text then repeats itself.
fn decode(
    ctx: &WhisperContext,
    audio: &[f32],
    opts: &DecodeOptions,
    vad_applied: bool,
    progress: Option<ProgressCallback>,
) -> Result<Decoded, Error> {
    if opts.fit_window && window::is_worth_fitting(ctx, audio.len()) {
        let quick = decode_once(ctx, audio, opts, vad_applied, progress.clone())?;
        if !repeats_itself(&quick.text()) {
            return Ok(quick);
        }
    }
    let whole = DecodeOptions {
        fit_window: false,
        ..opts.clone()
    };
    decode_once(ctx, audio, &whole, vad_applied, progress)
}

/// Runs Whisper on `audio` in a fresh state and reads its segments.
fn decode_once(
    ctx: &WhisperContext,
    audio: &[f32],
    opts: &DecodeOptions,
    vad_applied: bool,
    progress: Option<ProgressCallback>,
) -> Result<Decoded, Error> {
    let mut state = ctx
        .create_state()
        .map_err(|e| Error::Inference(format!("Failed to create state: {e}")))?;

    let mut params = FullParams::new(sampling_strategy(opts.beam_size));
    if opts.fit_window {
        window::fit(&mut params, audio, Fit::Careful);
        if !opts.language.is_fixed() {
            window::fit_detection(&mut state, audio, Fit::Careful);
        }
    }
    let resolved = opts
        .language
        .resolve(ctx, &mut state, audio, opts.threads)?;
    let language = resolved
        .as_ref()
        .map_or(opts.language.as_str(), |spoken| spoken.code.as_str());
    let prompt = opts.initial_prompt.as_deref().and_then(sanitize_prompt);
    configure_params(&mut params, opts, language, prompt.as_deref(), vad_applied);
    if let Some(progress) = progress {
        params.set_progress_callback_safe(move |pct| progress(percent(pct)));
    }

    state
        .full(params, audio)
        .map_err(|e| Error::Inference(format!("Failed to run model: {e}")))?;

    let segments = state
        .as_iter()
        .map(|seg| {
            let text = seg
                .to_str_lossy()
                .map_err(|e| Error::Inference(format!("Failed to read segment text: {e}")))?;
            Ok(DecodedSegment {
                t0: seg.start_timestamp(),
                t1: seg.end_timestamp(),
                text: text.into_owned(),
                speaker_turn_next: seg.next_segment_speaker_turn(),
            })
        })
        .collect::<Result<_, Error>>()?;
    let language = resolved.or_else(|| opts.language.decoded(&state));
    Ok(Decoded { segments, language })
}

/// Whether each 30 s window is decoded with the text before it as prompt.
///
/// Without VAD, that rolling context makes long runs degrade to one or two
/// words per segment until the end of the file: the fragmented output,
/// timestamp tokens included, conditions the next window. On a 42-minute
/// talk, 78% of the segments had two words or fewer with it and 4% without.
/// whisper.cpp only feeds the initial prompt through the same context, so it
/// is kept when there is a prompt; fragments are merged back into sentences
/// afterwards.
fn conditions_on_previous_text(vad_applied: bool, has_prompt: bool) -> bool {
    vad_applied || has_prompt
}

/// Applies the decoding options to a fresh parameter set.
///
/// VAD is not set here: whisper.cpp ignores it on a `WhisperState` (see
/// [`vad`]); `vad_applied` only tells whether the speech was already cut out.
/// The lifetimes are tied together because `FullParams` borrows the language
/// and prompt strings for its whole life.
fn configure_params<'a>(
    params: &mut FullParams<'a, 'a>,
    opts: &DecodeOptions,
    language: &'a str,
    prompt: Option<&'a str>,
    vad_applied: bool,
) {
    params.set_language(Some(language));
    params.set_n_threads(i32::from(opts.threads));
    params.set_print_progress(false);
    params.set_print_realtime(false);
    params.set_print_special(false);
    params.set_print_timestamps(false);
    params.set_suppress_nst(true);
    // tinydiarize only ships with the English `*-tdrz` models, so it stays
    // off unless the caller asks for speaker turns, to avoid feeding a
    // meaningless token in.
    params.set_tdrz_enable(opts.speaker_turns);
    params.set_translate(opts.task == Task::Translate);
    // `no_context` would not help: it only drops the context left over from
    // a previous call on the same state.
    if !conditions_on_previous_text(vad_applied, prompt.is_some()) {
        params.set_n_max_text_ctx(0);
    }
    if let Some(prompt) = prompt {
        params.set_initial_prompt(prompt);
    }
}

/// Turns decoded segments into transcript segments of the original media.
///
/// The order matters. Timestamps go through `timeline` first, so they point
/// at the original audio even when VAD removed the silence, and then get the
/// start offset, once. Speaker numbers follow the decoder's turns. Fragments
/// are merged back into sentences, and only then are the replacements
/// applied, so they match across fragments but never touch a timestamp.
fn finish_segments(
    decoded: Vec<DecodedSegment>,
    timeline: &Timeline,
    opts: &DecodeOptions,
) -> Vec<Segment> {
    let mut segments = Vec::with_capacity(decoded.len());
    let mut speaker = 1;
    for seg in decoded {
        let (t0, t1) = timeline.segment_to_original(seg.t0, seg.t1);
        segments.push(Segment {
            t0: offset_timestamp_ticks(t0, opts.start_offset_secs),
            t1: offset_timestamp_ticks(t1, opts.start_offset_secs),
            text: seg.text,
            speaker,
        });
        if seg.speaker_turn_next {
            speaker += 1;
        }
    }

    let mut segments = segment::merge_fragments(segments);
    for seg in &mut segments {
        seg.text = opts.replacements.apply(&seg.text);
    }
    segments
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::path::PathBuf;

    #[test]
    fn test_offset_timestamp_ticks_shifts_once_and_saturates() {
        assert_eq!(offset_timestamp_ticks(150, 0), 150);
        // 900 s (15 min) = 90_000 ticks of 10 ms.
        assert_eq!(offset_timestamp_ticks(250, 900), 90_250);
        // Huge values saturate instead of overflowing.
        assert_eq!(offset_timestamp_ticks(0, u64::MAX), i64::MAX / 100 * 100);
        assert_eq!(offset_timestamp_ticks(i64::MAX, 1), i64::MAX);
    }

    #[test]
    fn test_percent_clamps_whisper_progress() {
        assert_eq!(percent(42), 42);
        assert_eq!(percent(150), 100);
        assert_eq!(percent(-10), 0);
    }

    #[test]
    fn test_sampling_strategy_beam_vs_greedy() {
        assert!(matches!(
            sampling_strategy(1),
            SamplingStrategy::Greedy { best_of: 1 }
        ));
        assert!(matches!(
            sampling_strategy(5),
            SamplingStrategy::BeamSearch { beam_size: 5, .. }
        ));
        assert!(matches!(
            sampling_strategy(0),
            SamplingStrategy::Greedy { .. }
        ));
    }

    #[test]
    fn test_conditions_on_previous_text_only_with_vad_or_prompt() {
        assert!(!conditions_on_previous_text(false, false));
        assert!(conditions_on_previous_text(false, true));
        assert!(conditions_on_previous_text(true, false));
        assert!(conditions_on_previous_text(true, true));
    }

    #[test]
    fn test_sanitize_prompt_strips_nul_and_trims() {
        assert_eq!(
            sanitize_prompt("  WebMCP, knot.kz\0  ").as_deref(),
            Some("WebMCP, knot.kz")
        );
    }

    #[test]
    fn test_sanitize_prompt_none_for_empty() {
        assert_eq!(sanitize_prompt(""), None);
        assert_eq!(sanitize_prompt("   "), None);
        assert_eq!(sanitize_prompt("\0\0"), None);
    }

    #[test]
    fn test_default_threads_within_bounds() {
        let t = default_threads();
        assert!((1..=MAX_THREADS).contains(&t), "threads out of range: {t}");
    }

    #[test]
    fn test_default_options_match_the_documented_defaults() {
        let opts = DecodeOptions::default();
        assert_eq!(opts.task, Task::Transcribe);
        assert_eq!(opts.language, Language::auto());
        assert_eq!(opts.beam_size, 5);
        assert_eq!(opts.threads, default_threads());
        assert!(!opts.speaker_turns);
        assert!(opts.replacements.is_empty());
        assert!(!opts.fit_window);
    }

    fn decoded(t0: i64, t1: i64, text: &str, speaker_turn_next: bool) -> DecodedSegment {
        DecodedSegment {
            t0,
            t1,
            text: text.to_string(),
            speaker_turn_next,
        }
    }

    fn seg(t0: i64, t1: i64, text: &str, speaker: usize) -> Segment {
        Segment {
            t0,
            t1,
            text: text.to_string(),
            speaker,
        }
    }

    /// The audio and the `vad_applied` flag each decoder call received.
    type Calls = RefCell<Vec<(Vec<f32>, bool)>>;

    fn spanish() -> Option<SpokenLanguage> {
        Some(SpokenLanguage {
            code: "es".to_string(),
            certain: true,
        })
    }

    /// What a decoder that took the speech for Spanish returns.
    fn in_spanish(segments: Vec<DecodedSegment>) -> Decoded {
        Decoded {
            segments,
            language: spanish(),
        }
    }

    /// Decoder stand-in that records its input and returns `out`.
    fn recorder(
        calls: &Calls,
        out: Vec<DecodedSegment>,
    ) -> impl FnOnce(&[f32], bool) -> Result<Decoded, Error> + '_ {
        move |audio, vad_applied| {
            calls.borrow_mut().push((audio.to_vec(), vad_applied));
            Ok(in_spanish(out))
        }
    }

    #[test]
    fn test_speech_samples_without_vad_borrows_the_audio() {
        let samples = vec![0.25_f32; 1_600];
        let mut warnings = Vec::new();
        let (speech, summary) = speech_samples(Cow::Borrowed(&samples), None, &mut warnings);
        assert!(matches!(speech.samples, Cow::Borrowed(s) if s.as_ptr() == samples.as_ptr()));
        assert!(speech.timeline.is_identity());
        assert_eq!(summary, None);
        assert!(warnings.is_empty());
    }

    #[test]
    fn test_owned_and_borrowed_audio_reach_the_decoder_identically() {
        let pcm: Vec<f32> = [i16::MIN, -12_345, -1, 0, 1, 12_345, i16::MAX]
            .into_iter()
            .map(crate::pcm::i16_to_f32)
            .collect();
        let opts = DecodeOptions::default();
        let calls = Calls::default();
        let out = vec![decoded(0, 100, " Hola", false)];
        let owned = transcribe_with(
            Cow::Owned(pcm.clone()),
            None,
            &opts,
            recorder(&calls, out.clone()),
        )
        .unwrap();
        let borrowed =
            transcribe_with(Cow::Borrowed(&pcm), None, &opts, recorder(&calls, out)).unwrap();

        assert_eq!(owned, borrowed);
        assert_eq!(owned.segments, [seg(0, 100, " Hola", 1)]);
        assert_eq!(owned.language, spanish());
        assert_eq!(calls.into_inner(), [(pcm.clone(), false), (pcm, false)]);
    }

    #[test]
    fn test_empty_audio_never_reaches_the_decoder() {
        let transcript = transcribe_with(
            Cow::Borrowed(&[]),
            None,
            &DecodeOptions::default(),
            |_, _| panic!("decoder called"),
        )
        .unwrap();
        assert!(transcript.segments.is_empty());
        assert!(transcript.warnings.is_empty());
        assert_eq!(transcript.language, None);
    }

    #[test]
    fn test_vad_failure_decodes_the_whole_audio_uncopied_as_not_cut() {
        // A VAD model path alone does not mean the audio was cut: a failed
        // VAD falls back to the whole audio, which the decoder must treat as
        // uncut, so it does not carry the previous text as context.
        let samples = vec![0.25_f32; 16_000];
        let buffer = samples.as_ptr();
        let missing = PathBuf::from("non_existent_vad.bin");
        let mut seen = None;
        let transcript = transcribe_with(
            Cow::Owned(samples),
            Some(&missing),
            &DecodeOptions::default(),
            |audio, vad_applied| {
                seen = Some((audio.as_ptr(), audio.len(), vad_applied));
                Ok(in_spanish(Vec::new()))
            },
        )
        .unwrap();
        assert_eq!(seen, Some((buffer, 16_000, false)));
        assert_eq!(transcript.vad, None);
        assert!(matches!(
            transcript.warnings.as_slice(),
            [Warning::VadFailed(reason)] if reason.contains("non_existent_vad.bin")
        ));
    }

    #[test]
    fn test_decoder_errors_are_returned() {
        let err = transcribe_with(
            Cow::Borrowed(&[0.1; 10]),
            None,
            &DecodeOptions::default(),
            |_, _| Err(Error::Inference("Failed to run model: boom".to_string())),
        )
        .unwrap_err();
        assert_eq!(err.to_string(), "Failed to run model: boom");
    }

    /// Speech at 10-12 s and 60-65 s of a 70 s clip. In the decoded audio it
    /// sits at 0-2 s and 2.1-7.1 s (after the 0.1 s gap).
    fn two_span_timeline() -> Timeline {
        let s = 16_000;
        let spans = [
            vad::Span {
                start: 10 * s,
                end: 12 * s,
            },
            vad::Span {
                start: 60 * s,
                end: 65 * s,
            },
        ];
        vad::splice(&vec![0.0; 70 * s], &spans).timeline
    }

    #[test]
    fn test_finish_segments_maps_offsets_turns_merges_then_replaces() {
        let opts = DecodeOptions {
            start_offset_secs: 900,
            replacements: Replacements::new([("Raúl Togar", "Raúl Tovar")]).unwrap(),
            ..DecodeOptions::default()
        };
        let decoded = vec![
            decoded(0, 50, " Soy Raúl", false),
            decoded(50, 120, " Togar.", true),
            decoded(120, 120, " Sí.", false),
            decoded(210, 300, " Sí.", false),
            decoded(300, 400, " el componente", false),
            decoded(400, 450, " de React", false),
        ];

        let segments = finish_segments(decoded, &two_span_timeline(), &opts);

        // Original time plus the offset, once; the rule matches only after
        // the two fragments of the name are merged; the turn starts speaker
        // 2; the zero-length segment and the repeated "Sí." are kept.
        assert_eq!(
            segments,
            [
                seg(91_000, 91_120, " Soy Raúl Tovar.", 1),
                seg(91_120, 91_120, " Sí.", 2),
                seg(96_000, 96_090, " Sí.", 2),
                seg(96_090, 96_240, " el componente de React", 2),
            ]
        );
    }
}
