//! The spoken language: given by the caller or detected by the model.

use whisper_rs::{WhisperContext, WhisperState, get_lang_id, get_lang_max_id, get_lang_str};

use crate::Error;
use crate::pcm::SAMPLE_RATE;

/// How many times likelier it is that a speaker goes on in the language they
/// were last heard in than that they change to a given other one. From 5 to 10
/// it is right as often; 5 is the least in the way of a change.
const PREVIOUS_ODDS: f32 = 5.0;
/// The probability from which a language is beyond doubt.
const CERTAIN: f32 = 0.5;
/// What the model hears at once, and all it uses to detect the language.
const WINDOW: usize = 30 * SAMPLE_RATE as usize;

/// The spoken language: a 2-3 letter ISO-639 code, `auto` to detect it from
/// the first seconds of each call, or [`Language::detect`] to detect it in
/// short recordings of a known speaker.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Language {
    tag: String,
    detect: Option<Detect>,
}

/// What is known of the speaker whose language is detected.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Detect {
    /// The languages they use; empty for any.
    among: Vec<String>,
    /// The language they were last heard in.
    previous: Option<String>,
}

/// The language of a transcript.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct SpokenLanguage {
    /// Its ISO-639 code, as Whisper names it.
    pub code: String,
    /// Whether it is beyond doubt: the caller fixed it, or
    /// [`Language::detect`] heard it clearly. With [`Language::auto`] it is
    /// always `false`, because whisper.cpp does not tell.
    pub certain: bool,
}

impl Language {
    /// Detect the language per call.
    pub fn auto() -> Self {
        Self::fixed("auto".to_string())
    }

    fn fixed(tag: String) -> Self {
        Self { tag, detect: None }
    }

    /// Normalizes a caller-supplied language tag.
    ///
    /// `None`, `""` and `"auto"` all mean auto-detection. Anything else must
    /// be a short ASCII code, so a typo cannot silently become part of the
    /// audio prompt.
    pub fn parse(raw: Option<&str>) -> Result<Self, Error> {
        let Some(raw) = raw else {
            return Ok(Self::auto());
        };
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
            return Ok(Self::auto());
        }
        iso_code(trimmed).map(Self::fixed)
    }

    /// Detect the language of a short recording, such as a dictation, among
    /// those the speaker uses. An empty list means any, and a single one is a
    /// fixed language.
    ///
    /// In a second of speech a small model may well hear another language,
    /// and then it writes in it. The list helps with that, and
    /// [`Self::with_previous`] helps more. It takes as long as
    /// [`Self::auto`].
    ///
    /// A code Whisper does not know is an error: leaving it out would hide the
    /// typo.
    pub fn detect<S: AsRef<str>>(among: &[S]) -> Result<Self, Error> {
        let mut codes: Vec<String> = Vec::new();
        for code in among {
            let code = known_code(code.as_ref())?;
            if !codes.contains(&code) {
                codes.push(code);
            }
        }
        let tag = match codes.as_slice() {
            [] => "auto".to_string(),
            [only] => return Ok(Self::fixed(only.clone())),
            several => several.join(","),
        };
        Ok(Self {
            tag,
            detect: Some(Detect {
                among: codes,
                previous: None,
            }),
        })
    }

    /// With [`Self::detect`], lean towards `previous` when the speech is too
    /// short to tell its language clearly. Pass the [`SpokenLanguage::code`]
    /// of the speaker's last transcript that was
    /// [`certain`](SpokenLanguage::certain).
    ///
    /// It changes nothing in a fixed language or in [`Self::auto`], nor when
    /// `previous` is not one of the languages to detect.
    pub fn with_previous(mut self, previous: &str) -> Result<Self, Error> {
        let previous = known_code(previous)?;
        if let Some(detect) = &mut self.detect {
            detect.previous = Some(previous);
        }
        Ok(self)
    }

    /// `auto`, one code, or the codes to choose from separated by commas.
    pub fn as_str(&self) -> &str {
        &self.tag
    }

    /// Whether there is nothing to detect.
    pub(crate) fn is_fixed(&self) -> bool {
        self.detect.is_none() && *self != Self::auto()
    }

    /// The language to decode `audio` in, when it is up to this crate and
    /// not to whisper.cpp.
    pub(crate) fn resolve(
        &self,
        ctx: &WhisperContext,
        state: &mut WhisperState,
        audio: &[f32],
        threads: u16,
    ) -> Result<Option<SpokenLanguage>, Error> {
        match &self.detect {
            None => Ok(None),
            // An English-only model has no language to choose.
            Some(_) if !ctx.is_multilingual() => Ok(Some(SpokenLanguage {
                code: "en".to_string(),
                certain: true,
            })),
            Some(detect) => detect.listen(state, audio, threads).map(Some),
        }
    }

    /// The language whisper.cpp decoded in, when it was up to it.
    pub(crate) fn decoded(&self, state: &WhisperState) -> Option<SpokenLanguage> {
        let code = get_lang_str(state.full_lang_id_from_state())?;
        Some(SpokenLanguage {
            code: code.to_string(),
            certain: self.is_fixed(),
        })
    }
}

impl Default for Language {
    fn default() -> Self {
        Self::auto()
    }
}

impl Detect {
    /// Detects the language of `audio`. whisper.cpp makes this same pass for
    /// `auto`, and skips it once it is given a language.
    fn listen(
        &self,
        state: &mut WhisperState,
        audio: &[f32],
        threads: u16,
    ) -> Result<SpokenLanguage, Error> {
        let threads = usize::from(threads);
        let failed = |e| Error::Inference(format!("Failed to detect the language: {e}"));
        state
            .pcm_to_mel(&audio[..audio.len().min(WINDOW)], threads)
            .map_err(failed)?;
        let (_, probabilities) = state.lang_detect(0, threads).map_err(failed)?;
        self.decide(&probabilities).ok_or_else(|| {
            Error::Inference("Failed to detect the language: no candidate".to_string())
        })
    }

    /// The likeliest language, given that the speaker probably goes on in the
    /// previous one. `probabilities` has one entry per Whisper language id.
    fn decide(&self, probabilities: &[f32]) -> Option<SpokenLanguage> {
        let odds = |code: &str| match &self.previous {
            Some(previous) if previous == code => PREVIOUS_ODDS,
            _ => 1.0,
        };
        let (code, probability) = (0..=get_lang_max_id())
            .filter_map(|id| {
                let code = get_lang_str(id)?;
                let probability = *probabilities.get(usize::try_from(id).ok()?)?;
                self.allows(code).then_some((code, probability))
            })
            .reduce(|best, next| {
                if next.1 * odds(next.0) > best.1 * odds(best.0) {
                    next
                } else {
                    best
                }
            })?;
        Some(SpokenLanguage {
            code: code.to_string(),
            certain: probability >= CERTAIN,
        })
    }

    fn allows(&self, code: &str) -> bool {
        self.among.is_empty() || self.among.iter().any(|known| known == code)
    }
}

/// `code` in lowercase, if it has the shape of an ISO-639 code.
fn iso_code(code: &str) -> Result<String, Error> {
    if !code.chars().all(|c| c.is_ascii_alphabetic()) || !(2..=3).contains(&code.len()) {
        return Err(Error::InvalidLanguage(code.to_string()));
    }
    Ok(code.to_ascii_lowercase())
}

/// `code` as Whisper names it, if it knows it.
fn known_code(code: &str) -> Result<String, Error> {
    let code = iso_code(code.trim())?;
    if get_lang_id(&code).is_none() {
        return Err(Error::InvalidLanguage(code));
    }
    Ok(code)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_language_defaults_to_auto() {
        for raw in [None, Some(""), Some("   "), Some("auto"), Some("AUTO")] {
            assert_eq!(Language::parse(raw).unwrap(), Language::auto(), "{raw:?}");
        }
        assert_eq!(Language::default().as_str(), "auto");
    }

    #[test]
    fn test_language_lowercases_valid_codes() {
        assert_eq!(Language::parse(Some("ES")).unwrap().as_str(), "es");
        assert_eq!(Language::parse(Some(" eng ")).unwrap().as_str(), "eng");
    }

    #[test]
    fn test_language_rejects_invalid() {
        for raw in ["spanish", "e", "es1", "españa", "es,en"] {
            assert!(Language::parse(Some(raw)).is_err(), "{raw}");
        }
        assert_eq!(
            Language::parse(Some(" spanish ")).unwrap_err().to_string(),
            "Invalid language code 'spanish': use a 2-3 letter ISO-639 code or 'auto'"
        );
    }

    #[test]
    fn test_detect_names_the_languages_once_and_in_order() {
        let several = Language::detect(&["es", " EN ", "ru", "es"]).unwrap();
        assert_eq!(several.as_str(), "es,en,ru");
        let any = Language::detect::<&str>(&[]).unwrap();
        assert_eq!(any.as_str(), "auto");
        assert_ne!(any, Language::auto(), "whisper.cpp's own detection");
    }

    #[test]
    fn test_a_fixed_language_has_no_previous() {
        let es = Language::parse(Some("es")).unwrap();
        assert_eq!(Language::detect(&["ES", "es"]).unwrap(), es);
        assert_eq!(es.clone().with_previous("en").unwrap(), es);
        assert_eq!(
            Language::auto().with_previous("en").unwrap(),
            Language::auto()
        );
    }

    #[test]
    fn test_only_a_single_language_is_fixed() {
        assert!(Language::parse(Some("es")).unwrap().is_fixed());
        assert!(!Language::auto().is_fixed());
        assert!(!Language::detect::<&str>(&[]).unwrap().is_fixed());
        assert!(!Language::detect(&["es", "en"]).unwrap().is_fixed());
    }

    #[test]
    fn test_detect_rejects_what_whisper_does_not_know() {
        for (codes, reported) in [
            (vec!["es", "xx"], "xx"),
            (vec!["es", "russian"], "russian"),
            (vec!["es", "auto"], "auto"),
            (vec!["es", ""], ""),
            (vec!["es,en"], "es,en"),
            (vec!["e\0"], "e\0"),
        ] {
            assert!(
                matches!(Language::detect(&codes), Err(Error::InvalidLanguage(code)) if code == reported),
                "{codes:?}"
            );
        }
        let detect = Language::detect(&["es", "en"]).unwrap();
        assert!(detect.with_previous("xx").is_err());
    }

    /// The decision for probabilities given by code, zero for the rest.
    fn decide(among: &[&str], previous: Option<&str>, heard: &[(&str, f32)]) -> (String, bool) {
        let mut all = vec![0.0; usize::try_from(get_lang_max_id()).unwrap() + 1];
        for (code, probability) in heard {
            all[usize::try_from(get_lang_id(code).unwrap()).unwrap()] = *probability;
        }
        let mut language = Language::detect(among).unwrap();
        if let Some(previous) = previous {
            language = language.with_previous(previous).unwrap();
        }
        let spoken = language.detect.unwrap().decide(&all).unwrap();
        (spoken.code, spoken.certain)
    }

    fn unsure(code: &str) -> (String, bool) {
        (code.to_string(), false)
    }

    fn certain(code: &str) -> (String, bool) {
        (code.to_string(), true)
    }

    #[test]
    fn test_only_the_languages_of_the_speaker_are_considered() {
        // Short Spanish that sounds Galician or Portuguese to the model.
        let heard = [("gl", 0.4), ("pt", 0.3), ("es", 0.2), ("ru", 0.01)];
        assert_eq!(decide(&[], None, &heard), unsure("gl"));
        assert_eq!(decide(&["en", "es", "ru"], None, &heard), unsure("es"));
        assert_eq!(decide(&["en", "ru"], None, &heard), unsure("ru"));
    }

    #[test]
    fn test_unclear_speech_leans_towards_the_previous_language() {
        let heard = [("en", 0.4), ("es", 0.15), ("ru", 0.05)];
        for among in [&["es", "en", "ru"][..], &[]] {
            assert_eq!(decide(among, None, &heard), unsure("en"));
            assert_eq!(decide(among, Some("en"), &heard), unsure("en"));
            assert_eq!(decide(among, Some("es"), &heard), unsure("es"));
            // But it is not Russian only because the last one was.
            assert_eq!(decide(among, Some("ru"), &heard), unsure("en"));
        }
    }

    #[test]
    fn test_clear_speech_changes_the_language() {
        let heard = [("en", 0.9), ("es", 0.08)];
        assert_eq!(decide(&[], Some("es"), &heard), certain("en"));
    }

    #[test]
    fn test_a_language_chosen_for_being_the_previous_one_is_not_certain() {
        // So it is not what the next recording leans towards on its own.
        let heard = [("en", 0.7), ("es", 0.2)];
        assert_eq!(decide(&[], Some("es"), &heard), unsure("es"));
    }

    #[test]
    fn test_a_previous_language_the_speaker_does_not_use_is_ignored() {
        let heard = [("en", 0.4), ("es", 0.35), ("fr", 0.2)];
        assert_eq!(decide(&["es", "en"], Some("fr"), &heard), unsure("en"));
    }

    #[test]
    fn test_no_probabilities_is_no_language() {
        let detect = Detect {
            among: vec!["es".into(), "en".into()],
            previous: None,
        };
        assert_eq!(detect.decide(&[]), None);
    }
}
