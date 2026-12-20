//! The audio the engine decodes.

use std::borrow::Cow;

use crate::Error;

/// Sample rate Whisper decodes, in Hz.
pub const SAMPLE_RATE: u32 = 16_000;

/// Converts a 16-bit PCM sample to the `-1.0..1.0` range Whisper expects.
pub fn i16_to_f32(sample: i16) -> f32 {
    f32::from(sample) / 32768.0
}

/// 16 kHz mono audio, normalised to `-1.0..=1.0`.
///
/// A slice does not say its sample rate: the caller resamples to
/// [`SAMPLE_RATE`] and mixes down to one channel before building it.
///
/// Borrowed audio is never copied. Owned audio is freed as soon as VAD has
/// cut the speech out of it, so long media does not hold both while
/// decoding.
#[derive(Debug, Clone, PartialEq)]
pub struct Pcm16kMono<'a>(Cow<'a, [f32]>);

impl<'a> Pcm16kMono<'a> {
    /// Wraps `samples`, rejecting NaN and infinite values, which no decoder
    /// can make sense of.
    pub fn try_new(samples: impl Into<Cow<'a, [f32]>>) -> Result<Self, Error> {
        let samples = samples.into();
        if let Some(index) = samples.iter().position(|s| !s.is_finite()) {
            return Err(Error::InvalidAudio { index });
        }
        Ok(Self(samples))
    }

    /// Number of samples.
    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub(crate) fn into_samples(self) -> Cow<'a, [f32]> {
        self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_i16_to_f32_normalises_the_full_range() {
        let converted: Vec<f32> = [i16::MIN, -1, 0, 1, i16::MAX]
            .into_iter()
            .map(i16_to_f32)
            .collect();
        assert_eq!(
            converted,
            [-1.0, -1.0 / 32768.0, 0.0, 1.0 / 32768.0, 32767.0 / 32768.0]
        );
    }

    #[test]
    fn test_try_new_rejects_non_finite_samples() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let err = Pcm16kMono::try_new(vec![0.0, 0.5, bad]).unwrap_err();
            assert!(matches!(err, Error::InvalidAudio { index: 2 }), "{err:?}");
        }
    }

    #[test]
    fn test_borrowed_audio_stays_borrowed() {
        let samples = [0.25_f32; 4];
        let pcm = Pcm16kMono::try_new(&samples[..]).unwrap();
        assert_eq!(pcm.len(), 4);
        assert!(!pcm.is_empty());
        assert!(matches!(pcm.into_samples(), Cow::Borrowed(s) if s.as_ptr() == samples.as_ptr()));
    }

    #[test]
    fn test_empty_audio_is_valid() {
        assert!(Pcm16kMono::try_new(Vec::new()).unwrap().is_empty());
    }
}
