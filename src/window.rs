//! How much audio the encoder hears at once.
//!
//! Whisper always encodes 30 s: shorter audio is padded with silence, and
//! costs the same. whisper.cpp can encode less, and then a short recording
//! takes a fraction of the time.

use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperState};

use crate::pcm::SAMPLE_RATE;

/// Encoder positions per second of audio.
const POSITIONS_PER_SEC: usize = 50;
/// Positions left past the end of the audio, some 5 s of silence. The model
/// was trained with that silence: with 2 s of it, `base` repeated itself in 3
/// of 178 sentences, and with 5 s in none.
const MARGIN: usize = 256;
/// The shortest window, 14 s. In recordings of 1.5 to 4 s, 5 s of silence are
/// not enough: `base` and `small` repeated themselves in 4 of 108 each, and
/// with 9 s in none.
const SHORTEST: usize = 700;
/// The whole window: 30 s.
const WHOLE: usize = 1_500;
/// The encoder width of `small`, the largest model that takes a shorter
/// window well.
const SMALL_WIDTH: i32 = 768;

/// The window for `samples` samples of audio, in encoder positions. `None`
/// when it takes the whole one.
fn fitted(samples: usize) -> Option<i32> {
    let positions = samples * POSITIONS_PER_SEC / SAMPLE_RATE as usize + MARGIN;
    let positions = positions.max(SHORTEST);
    i32::try_from(positions).ok().filter(|_| positions < WHOLE)
}

/// Whether a transcription of `samples` samples can do with less than the
/// whole window.
///
/// The larger models take it badly: `large-v3-turbo-q5_0` wrote the whole
/// sentence twice in 4 of 27. `medium` was not tried.
pub(crate) fn is_worth_fitting(ctx: &WhisperContext, samples: usize) -> bool {
    ctx.model_n_audio_state() <= SMALL_WIDTH && fitted(samples).is_some()
}

/// Fits the window to `audio`: in `params`, for the transcription, and in
/// `state` if the language is `detected` first.
///
/// whisper.cpp encodes the audio also to detect its language, in the window
/// of the last transcription made with the state, and has no other way to set
/// it. So one is started, and given up at once.
pub(crate) fn fit(
    state: &mut WhisperState,
    params: &mut FullParams<'_, '_>,
    audio: &[f32],
    detected: bool,
) {
    let Some(window) = fitted(audio.len()) else {
        return;
    };
    params.set_audio_ctx(window);
    if detected {
        let mut nothing = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
        nothing.set_language(Some("en"));
        nothing.set_audio_ctx(window);
        nothing.set_print_progress(false);
        nothing.set_print_realtime(false);
        abort_when(&mut nothing, || true);
        // It fails, because it was given up.
        let _ = state.full(nothing, audio);
    }
}

/// Gives the decoding up as soon as `asked` says so. On the CPU whisper.cpp
/// asks after every step; on a GPU, between the encoder and the decoder.
///
/// The closure is boxed twice on purpose: whisper-rs 0.16 calls it as the type
/// it is given, but hands whisper.cpp a boxed one, so only a box is called as
/// what it is. It is never freed, some 50 bytes each time.
pub(crate) fn abort_when(params: &mut FullParams<'_, '_>, asked: impl FnMut() -> bool + 'static) {
    let asked: Box<dyn FnMut() -> bool> = Box::new(asked);
    params.set_abort_callback_safe::<_, Box<dyn FnMut() -> bool>>(Some(asked));
}

#[cfg(test)]
mod tests {
    use super::*;

    const SEC: usize = SAMPLE_RATE as usize;

    #[test]
    fn test_the_window_is_the_audio_and_the_margin() {
        assert_eq!(fitted(10 * SEC), Some(756));
        assert_eq!(fitted(20 * SEC), Some(1_256));
    }

    #[test]
    fn test_short_audio_gets_the_shortest_window() {
        for secs in [0, 1, 8] {
            assert_eq!(fitted(secs * SEC), Some(700), "{secs} s");
        }
    }

    #[test]
    fn test_long_audio_takes_the_whole_window() {
        assert_eq!(fitted(24 * SEC), Some(1_456));
        for secs in [25, 30, 3_600] {
            assert_eq!(fitted(secs * SEC), None, "{secs} s");
        }
    }
}
