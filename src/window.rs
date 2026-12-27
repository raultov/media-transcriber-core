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
/// Audio that whisper.cpp takes and does not encode, in milliseconds: it is
/// the least it takes, and also what it leaves out at the end.
const NOTHING_MS: i32 = 100;

/// How closely the window follows the audio. To detect the language and to
/// transcribe, use the same one: the patched whisper.cpp of the release
/// binaries then encodes the audio only once.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Fit {
    /// For the text that counts: [`SHORTEST`] at least. The language is
    /// detected as well as in the whole window: in 180 recordings it was wrong
    /// in one more at 2 s of speech, and in none at 1.5 and 3 s.
    Careful,
    /// For a preview, in half the time: no more than the margin. Of the words
    /// of `base`, 17 % are then not in the final text, instead of 15 %, and of
    /// those of `small`, 10 % either way.
    Quick,
}

impl Fit {
    /// The window for `samples` samples of audio, in encoder positions. `None`
    /// when it takes the whole one.
    fn window(self, samples: usize) -> Option<i32> {
        let positions = samples * POSITIONS_PER_SEC / SAMPLE_RATE as usize + MARGIN;
        let positions = match self {
            Self::Careful => positions.max(SHORTEST),
            Self::Quick => positions,
        };
        i32::try_from(positions).ok().filter(|_| positions < WHOLE)
    }
}

/// Whether a transcription of `samples` samples can do with less than the
/// whole window.
///
/// The larger models take it badly: `large-v3-turbo-q5_0` wrote the whole
/// sentence twice in 4 of 27. `medium` was not tried.
pub(crate) fn is_worth_fitting(ctx: &WhisperContext, samples: usize) -> bool {
    ctx.model_n_audio_state() <= SMALL_WIDTH && Fit::Careful.window(samples).is_some()
}

/// Fits the window of the transcription to `audio`.
pub(crate) fn fit(params: &mut FullParams<'_, '_>, audio: &[f32], how: Fit) {
    if let Some(window) = how.window(audio.len()) {
        params.set_audio_ctx(window);
    }
}

/// Fits the window in which the language of `audio` is detected.
///
/// whisper.cpp encodes the audio to detect its language in the window of the
/// last transcription made with the state, and has no other way to set it. So
/// it is asked for one of [`NOTHING_MS`], which takes no time. Giving a longer
/// one up at once would not do: whisper.cpp only looks after encoding it.
pub(crate) fn fit_detection(state: &mut WhisperState, audio: &[f32], how: Fit) {
    let Some(window) = how.window(audio.len()) else {
        return;
    };
    let mut nothing = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
    nothing.set_language(Some("en"));
    nothing.set_audio_ctx(window);
    nothing.set_duration_ms(NOTHING_MS);
    nothing.set_print_progress(false);
    nothing.set_print_realtime(false);
    // If it fails, the language is detected in the whole window.
    let _ = state.full(nothing, audio);
}

/// Gives the decoding up as soon as `asked` says so. whisper.cpp asks once the
/// audio is encoded, and then after each token.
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
        for how in [Fit::Careful, Fit::Quick] {
            assert_eq!(how.window(10 * SEC), Some(756));
            assert_eq!(how.window(20 * SEC), Some(1_256));
        }
    }

    #[test]
    fn test_short_audio_gets_the_shortest_window() {
        for secs in [0, 1, 8] {
            assert_eq!(Fit::Careful.window(secs * SEC), Some(700), "{secs} s");
        }
        // Except for a preview.
        assert_eq!(Fit::Quick.window(2 * SEC), Some(356));
    }

    #[test]
    fn test_long_audio_takes_the_whole_window() {
        assert_eq!(Fit::Careful.window(24 * SEC), Some(1_456));
        for secs in [25, 30, 3_600] {
            assert_eq!(Fit::Careful.window(secs * SEC), None, "{secs} s");
        }
    }
}
