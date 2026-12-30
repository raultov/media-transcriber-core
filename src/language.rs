//! The spoken language: given by the caller or detected by the model.

use whisper_rs::{
    WhisperContext, WhisperState, get_lang_id, get_lang_max_id, get_lang_str, get_lang_str_full,
};

use crate::Error;
use crate::pcm::SAMPLE_RATE;

/// How many times likelier the language the speaker was last heard in is than
/// another. From 5 to 10 the choice is right as often; 5 is the least in the
/// way of a change of language.
const PREVIOUS: f32 = 5.0;
/// The same when their mother tongue is known: from 2 to 4 the choice is right
/// as often.
const PREVIOUS_OF_KNOWN_SPEAKER: f32 = 2.0;
/// The same in under a second of speech ([`BRIEF`]), where the model can hardly
/// tell and most recordings go on in the same language. In 0.6 s of it, `base`
/// is then wrong in 9 % instead of 17 %, and in 33 % instead of 26 % when the
/// language changes.
const PREVIOUS_IN_BRIEF: f32 = 10.0;
/// A second. In less, no language is beyond doubt: 1 in 6 of those that `base`
/// is sure of in 0.6 s are wrong, and 1 in 3 in 0.4 s.
const BRIEF: usize = SAMPLE_RATE as usize;
/// How many times likelier another language is than its probability, when all
/// the model doubts is whether it is that one or the mother tongue: an accent
/// sounds like the latter.
///
/// 15 people with six mother tongues read 624 pieces of English of 2 s or
/// more. Right after their own language, `base` and `small` took 10 % for it,
/// and with this 1 %. Their own language is recognized as well as before.
const ACCENTED: f32 = 5.0;
/// The least probability for that, with its share of its relatives
/// ([`RELATIVES`]). Below it, it is no accent.
const HEARD: f32 = 0.15;
/// The least that the two add up to, for the doubt to be between them.
const BETWEEN_BOTH: f32 = 0.7;
/// Languages that sound alike, and the model takes for one another.
const FAMILIES: [&[&str]; 5] = [
    &[
        "be", "bg", "bs", "cs", "hr", "lt", "lv", "mk", "pl", "ru", "sk", "sl", "sr", "uk",
    ],
    &["ca", "es", "fr", "gl", "it", "la", "oc", "pt", "ro"],
    &[
        "af", "da", "de", "en", "fo", "is", "lb", "nl", "nn", "no", "sv", "yi",
    ],
    &[
        "as", "bn", "gu", "hi", "mr", "ne", "pa", "sa", "sd", "si", "ur",
    ],
    &["az", "ba", "kk", "tk", "tr", "tt", "uz"],
];
/// How much of the probability of a language that the speaker does not use
/// goes to the one of theirs that sounds like it, unless it also sounds like
/// their mother tongue. With an accent, the model hears a relative of the
/// language as often as the mother tongue: Slovak or Croatian for Russian.
///
/// 7 people who grew up with Spanish spoke 314 sentences of Russian: `base` was
/// wrong about the language in 23 % of them, and with this in 17 %, and `small`
/// in 27 % and 21 %. In 125 of Spanish by 3 who grew up with Russian, `base`
/// was in 5 % and 2 %.
const RELATIVES: f32 = 0.5;
/// The probability from which a language is beyond doubt.
const CERTAIN: f32 = 0.5;
/// The share of all the weights from which it is, with a mother tongue. The
/// probability would not do: an accent halves it. But the languages of the
/// speaker and those that sound like them have to add up to [`CERTAIN`].
const CERTAIN_SHARE: f32 = 0.8;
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

/// What the model says of a language.
struct Heard {
    code: &'static str,
    probability: f32,
    /// That, or more for a language that may be spoken with an accent.
    weight: f32,
}

/// What is known of the speaker whose language is detected.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Detect {
    /// The languages they use; empty for any.
    among: Vec<String>,
    /// The one of them they grew up with.
    mother_tongue: Option<String>,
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
    /// [`Language::detect`] heard it clearly, for a second at least. With
    /// [`Language::auto`] it is always `false`, because whisper.cpp does not
    /// tell.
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
    /// and then it writes in it, and an accent has the same effect in longer
    /// speech. The list helps with that, and [`Self::with_mother_tongue`] and
    /// [`Self::with_previous`] help more. It takes as long as [`Self::auto`].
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
                mother_tongue: None,
                previous: None,
            }),
        })
    }

    /// With several languages in [`Self::detect`], the one of them that the
    /// speaker grew up with.
    ///
    /// Their accent in the others sounds like it: the model may be surer of
    /// it than of the language they speak, and then it translates. So the
    /// others get the benefit of the doubt. The model may also hear a relative
    /// of the language that the speaker does not use, such as Slovak for
    /// Russian, and that counts for it.
    ///
    /// It changes nothing in a fixed language or in [`Self::auto`], nor when
    /// it is not one of the languages to detect, or they are any.
    pub fn with_mother_tongue(mut self, code: &str) -> Result<Self, Error> {
        let code = known_code(code)?;
        if let Some(detect) = &mut self.detect
            && detect.among.contains(&code)
        {
            detect.mother_tongue = Some(code);
        }
        Ok(self)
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

    /// The languages Whisper knows: the code of each and its name in English,
    /// in lowercase.
    pub fn known() -> impl Iterator<Item = (&'static str, &'static str)> {
        (0..=get_lang_max_id()).filter_map(|id| Some((get_lang_str(id)?, get_lang_str_full(id)?)))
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
        self.decide(&probabilities, audio.len()).ok_or_else(|| {
            Error::Inference("Failed to detect the language: no candidate".to_string())
        })
    }

    /// The likeliest language of `samples` samples of speech, given what is
    /// known of the speaker. `probabilities` has one entry per Whisper
    /// language id.
    fn decide(&self, probabilities: &[f32], samples: usize) -> Option<SpokenLanguage> {
        let all: Vec<(&'static str, f32)> = (0..=get_lang_max_id())
            .filter_map(|id| {
                let probability = probabilities.get(usize::try_from(id).ok()?)?;
                Some((get_lang_str(id)?, *probability))
            })
            .collect();
        let mother_tongue = self.mother_tongue.as_deref();
        let own = all.iter().find(|(code, _)| mother_tongue == Some(code));
        let own = own.map(|(_, probability)| *probability);
        let weigh = |code, probability: f32| match (mother_tongue, own) {
            (Some(mother_tongue), Some(own)) if code != mother_tongue => {
                let likely = probability + RELATIVES * self.relatives(code, mother_tongue, &all);
                let accented = likely >= HEARD && likely + own >= BETWEEN_BOTH;
                likely * if accented { ACCENTED } else { 1.0 }
            }
            _ => probability,
        };
        let ours = all.iter().filter(|(code, _)| self.allows(code));
        let heard: Vec<Heard> = ours
            .map(|&(code, probability)| Heard {
                code,
                probability,
                weight: weigh(code, probability),
            })
            .collect();
        let lean = if samples < BRIEF {
            PREVIOUS_IN_BRIEF
        } else if mother_tongue.is_some() {
            PREVIOUS_OF_KNOWN_SPEAKER
        } else {
            PREVIOUS
        };
        let chance = |heard: &Heard| {
            let last = self.previous.as_deref() == Some(heard.code);
            heard.weight * if last { lean } else { 1.0 }
        };
        let best = heard.iter().reduce(|best, next| {
            if chance(next) > chance(best) {
                next
            } else {
                best
            }
        })?;
        // A language chosen for being the previous one is not certain, so it
        // is not what the next recording leans towards.
        let clear = if mother_tongue.is_some() {
            let weights: f32 = heard.iter().map(|heard| heard.weight).sum();
            let familiar = all.iter().filter(|(code, _)| self.is_familiar(code));
            let familiar: f32 = familiar.map(|(_, probability)| probability).sum();
            best.weight >= CERTAIN_SHARE * weights && familiar >= CERTAIN
        } else {
            best.probability >= CERTAIN
        };
        Some(SpokenLanguage {
            code: best.code.to_string(),
            certain: clear && samples >= BRIEF,
        })
    }

    fn allows(&self, code: &str) -> bool {
        self.among.is_empty() || self.among.iter().any(|known| known == code)
    }

    /// Whether the speaker uses a language, or one that sounds like it.
    fn is_familiar(&self, code: &str) -> bool {
        self.allows(code) || family(code).iter().any(|relative| self.allows(relative))
    }

    /// What goes, of all the probabilities, to languages that sound like
    /// `code` and the speaker does not use. Nothing if their mother tongue
    /// sounds so too, as it would be as good a reason for it.
    fn relatives(&self, code: &str, mother_tongue: &str, all: &[(&str, f32)]) -> f32 {
        let family = family(code);
        if family.contains(&mother_tongue) {
            return 0.0;
        }
        all.iter()
            .filter(|(other, _)| family.contains(other) && !self.allows(other))
            .map(|(_, probability)| probability)
            .sum()
    }
}

/// The languages that sound like `code`, with itself. Empty if none does.
fn family(code: &str) -> &'static [&'static str] {
    let with_it = FAMILIES.iter().find(|family| family.contains(&code));
    with_it.copied().unwrap_or_default()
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
    fn test_the_known_languages_can_be_detected() {
        let known: Vec<_> = Language::known().collect();
        assert!(known.len() > 90);
        assert!(known.contains(&("es", "spanish")));
        for (code, _) in known {
            assert!(Language::detect(&[code]).is_ok(), "{code}");
        }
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
        assert_eq!(es.clone().with_mother_tongue("en").unwrap(), es);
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
        assert!(detect.clone().with_previous("xx").is_err());
        assert!(detect.with_mother_tongue("xx").is_err());
    }

    /// What is heard in `samples` samples of speech with the probabilities
    /// given by code, zero for the rest.
    fn hear(language: Language, samples: usize, heard: &[(&str, f32)]) -> (String, bool) {
        let mut all = vec![0.0; usize::try_from(get_lang_max_id()).unwrap() + 1];
        for (code, probability) in heard {
            all[usize::try_from(get_lang_id(code).unwrap()).unwrap()] = *probability;
        }
        let spoken = language.detect.unwrap().decide(&all, samples).unwrap();
        (spoken.code, spoken.certain)
    }

    /// [`hear`] in speech that is not too brief.
    fn listen(language: Language, heard: &[(&str, f32)]) -> (String, bool) {
        hear(language, BRIEF, heard)
    }

    /// [`listen`] to a speaker of unknown mother tongue.
    fn decide(among: &[&str], previous: Option<&str>, heard: &[(&str, f32)]) -> (String, bool) {
        let mut language = Language::detect(among).unwrap();
        if let Some(previous) = previous {
            language = language.with_previous(previous).unwrap();
        }
        listen(language, heard)
    }

    /// One who grew up with Spanish, and speaks English and Russian.
    fn spaniard(previous: &str) -> Language {
        let several = Language::detect(&["ru", "es", "en"]).unwrap();
        let spaniard = several.with_mother_tongue("es").unwrap();
        spaniard.with_previous(previous).unwrap()
    }

    /// One of whom only the last language is known.
    fn anybody(previous: &str) -> Language {
        let any = Language::detect::<&str>(&[]).unwrap();
        any.with_previous(previous).unwrap()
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
    fn test_an_accent_is_not_the_mother_tongue() {
        // English with a strong Spanish accent, as `small` hears it.
        let heard = [("es", 0.61), ("en", 0.38), ("ru", 0.001)];
        let several = Language::detect(&["es", "en", "ru"]).unwrap();
        assert_eq!(listen(several, &heard), certain("es"));
        for previous in ["es", "en", "ru"] {
            assert_eq!(listen(spaniard(previous), &heard).0, "en");
        }
    }

    #[test]
    fn test_the_mother_tongue_is_told_from_an_accent() {
        for heard in [[("es", 0.95), ("en", 0.02)], [("es", 0.85), ("en", 0.12)]] {
            for previous in ["es", "en", "ru"] {
                assert_eq!(listen(spaniard(previous), &heard), certain("es"));
            }
        }
    }

    #[test]
    fn test_what_an_accent_leaves_in_doubt_is_not_certain() {
        let clear = [("es", 0.3), ("en", 0.65)];
        assert_eq!(listen(spaniard("es"), &clear), certain("en"));
        let unclear = [("es", 0.55), ("en", 0.4)];
        assert_eq!(listen(spaniard("es"), &unclear), unsure("en"));
    }

    #[test]
    fn test_a_doubt_among_other_languages_is_no_accent() {
        // A third of it goes to languages the speaker does not use.
        let heard = [("es", 0.4), ("en", 0.25), ("ru", 0.02)];
        assert_eq!(listen(spaniard("es"), &heard), unsure("es"));
        assert_eq!(listen(spaniard("ru"), &heard), unsure("es"));
        assert_eq!(listen(spaniard("en"), &heard), unsure("en"));
    }

    #[test]
    fn test_what_sounds_like_a_language_counts_for_it() {
        // Russian with a Spanish accent, as `small` hears it.
        let heard = [
            ("sk", 0.32),
            ("sl", 0.2),
            ("cs", 0.18),
            ("en", 0.09),
            ("ru", 0.004),
        ];
        for previous in ["es", "en", "ru"] {
            assert_eq!(listen(spaniard(previous), &heard).0, "ru");
        }
        // Without a mother tongue, there is no accent to think of.
        assert_eq!(decide(&["ru", "es", "en"], None, &heard), unsure("en"));
    }

    #[test]
    fn test_what_sounds_like_the_mother_tongue_counts_for_no_other() {
        let heard = [("gl", 0.5), ("es", 0.3), ("pt", 0.04), ("ru", 0.01)];
        let several = Language::detect(&["es", "pt", "ru"]).unwrap();
        let spaniard = several.with_mother_tongue("es").unwrap();
        assert_eq!(listen(spaniard, &heard), certain("es"));
    }

    #[test]
    fn test_nothing_is_certain_when_it_sounds_like_no_known_language() {
        let heard = [("si", 0.6), ("ml", 0.2), ("en", 0.03), ("es", 0.001)];
        assert_eq!(listen(spaniard("ru"), &heard), unsure("en"));
    }

    #[test]
    fn test_whisper_knows_the_languages_of_the_families() {
        for code in FAMILIES.concat() {
            assert!(get_lang_id(code).is_some(), "{code}");
        }
    }

    #[test]
    fn test_under_a_second_goes_on_in_the_previous_language() {
        let heard = [("es", 0.75), ("ru", 0.1)];
        for speaker in [spaniard as fn(&str) -> Language, anybody] {
            assert_eq!(hear(speaker("ru"), BRIEF, &heard), certain("es"));
            assert_eq!(hear(speaker("ru"), BRIEF - 1, &heard), unsure("ru"));
            // However clear, it is not certain.
            assert_eq!(hear(speaker("es"), BRIEF - 1, &heard), unsure("es"));
        }
    }

    #[test]
    fn test_a_mother_tongue_that_is_not_to_be_detected_is_ignored() {
        for among in [&["en", "ru"][..], &[]] {
            let language = Language::detect(among).unwrap();
            assert_eq!(language.clone().with_mother_tongue("es").unwrap(), language);
        }
    }

    #[test]
    fn test_no_probabilities_is_no_language() {
        let detect = Language::detect(&["es", "en"]).unwrap().detect.unwrap();
        assert_eq!(detect.decide(&[], BRIEF), None);
    }
}
