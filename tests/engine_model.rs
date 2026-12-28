//! The engine with a real Whisper model: one load serves several
//! independent transcriptions, and the idle timeout frees it.
//!
//! Ignored by default: it needs a model and a 16 kHz mono 16-bit WAV clip
//! with speech in Spanish.
//!
//! ```text
//! MT_E2E_MODEL=/path/to/ggml-base.bin MT_E2E_CLIP=/path/to/speech.wav \
//!     cargo test --release --test engine_model -- --ignored --nocapture
//! ```

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use media_transcriber_core::{
    DecodeOptions, Engine, EngineConfig, Language, ModelLoad, ModelSpec, Pcm16kMono,
    PreviewOptions, i16_to_f32,
};

fn env_path(name: &str) -> PathBuf {
    std::env::var_os(name)
        .map(PathBuf::from)
        .unwrap_or_else(|| panic!("set {name}; see the docs of tests/engine_model.rs"))
}

fn read_clip(path: &PathBuf) -> Vec<f32> {
    let mut reader = hound::WavReader::open(path).expect("a WAV clip");
    let spec = reader.spec();
    assert_eq!((spec.sample_rate, spec.channels), (16_000, 1), "{spec:?}");
    reader
        .samples::<i16>()
        .map(|s| i16_to_f32(s.expect("a 16-bit sample")))
        .collect()
}

/// Whether most words of `said` are in `expected` too.
fn similar(said: &str, expected: &str) -> bool {
    let words: Vec<&str> = said.split_whitespace().collect();
    let known = words.iter().filter(|w| expected.contains(**w)).count();
    !words.is_empty() && known * 4 >= words.len() * 3
}

#[test]
#[ignore = "needs a Whisper model and a WAV clip; see the module docs"]
fn a_preview_hears_the_words_and_can_be_given_up() {
    let model = ModelSpec {
        whisper: env_path("MT_E2E_MODEL"),
        vad: None,
    };
    let samples = read_clip(&env_path("MT_E2E_CLIP"));
    let mut engine = Engine::new(EngineConfig {
        no_gpu: true,
        ..EngineConfig::default()
    });
    let audio = || Pcm16kMono::try_new(&samples[..samples.len().min(16_000 * 8)]).unwrap();
    let whole = engine
        .transcribe(&model, audio(), &DecodeOptions::default(), None)
        .unwrap()
        .plain_text();
    let options = PreviewOptions::new(Language::detect(&["en", "es", "ru"]).unwrap(), 4);
    let cancel = Arc::new(AtomicBool::new(false));
    let preview = engine
        .preview(&model, audio(), &options, &cancel)
        .unwrap()
        .expect("nobody gave it up");
    eprintln!("{preview:?}");
    assert!(similar(&preview.text, &whole), "{whole}");
    assert!(preview.language.is_some_and(|l| l.code == "es"));
    // Without VAD it cannot tell where the speech is.
    let all = 0..audio().len();
    assert_eq!(preview.speech.first(), Some(&all));

    cancel.store(true, Ordering::Relaxed);
    let given_up = engine.preview(&model, audio(), &options, &cancel).unwrap();
    assert_eq!(given_up, None);
}

#[test]
#[ignore = "needs a Whisper model and a WAV clip; see the module docs"]
fn one_load_serves_independent_transcriptions_until_idle() {
    let model = ModelSpec {
        whisper: env_path("MT_E2E_MODEL"),
        vad: None,
    };
    let samples = read_clip(&env_path("MT_E2E_CLIP"));
    let timeout = Duration::from_secs(1);
    let mut engine = Engine::new(EngineConfig {
        no_gpu: true,
        gpu_device: 0,
        idle_timeout: Some(timeout),
    });
    let options = DecodeOptions {
        language: Language::parse(Some("es")).unwrap(),
        ..DecodeOptions::default()
    };

    assert!(matches!(
        engine.load(&model).unwrap(),
        ModelLoad::Loaded { replaced: None, .. }
    ));
    let borrowed = Pcm16kMono::try_new(&samples[..]).unwrap();
    let first = engine.transcribe(&model, borrowed, &options, None).unwrap();
    assert_eq!(engine.load(&model).unwrap(), ModelLoad::Reused);
    let owned = Pcm16kMono::try_new(samples.clone()).unwrap();
    let second = engine.transcribe(&model, owned, &options, None).unwrap();

    eprintln!("{}", first.plain_text());
    assert!(!first.plain_text().is_empty());
    assert_eq!(first, second, "a call must not leak state into the next");

    let spaniard = Language::detect(&["en", "es", "ru"]).unwrap();
    let detecting = DecodeOptions {
        language: spaniard.with_mother_tongue("es").unwrap(),
        ..DecodeOptions::default()
    };
    let again = Pcm16kMono::try_new(&samples[..]).unwrap();
    let third = engine.transcribe(&model, again, &detecting, None).unwrap();
    assert_eq!(first, third, "detected or given, it is the same language");
    let spanish = first.language.as_ref();
    assert!(spanish.is_some_and(|l| l.code == "es" && l.certain));

    let fitted = DecodeOptions {
        fit_window: true,
        ..detecting.clone()
    };
    let audio = Pcm16kMono::try_new(&samples[..]).unwrap();
    let quick = engine.transcribe(&model, audio, &fitted, None).unwrap();
    eprintln!("{}", quick.plain_text());
    assert_eq!(quick.language, first.language);
    assert!(similar(&quick.plain_text(), &first.plain_text()));

    let done = Instant::now();
    assert_eq!(engine.evict_idle(done), None);
    assert_eq!(
        engine.evict_idle(done + timeout),
        Some(model.whisper.clone())
    );
    assert_eq!(engine.loaded(), None);
}
