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
use std::time::{Duration, Instant};

use media_transcriber_core::{
    DecodeOptions, Engine, EngineConfig, Language, ModelLoad, ModelSpec, Pcm16kMono, i16_to_f32,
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

    let detecting = DecodeOptions {
        language: Language::detect(&["en", "es", "ru"]).unwrap(),
        ..DecodeOptions::default()
    };
    let again = Pcm16kMono::try_new(&samples[..]).unwrap();
    let third = engine.transcribe(&model, again, &detecting, None).unwrap();
    assert_eq!(first, third, "detected or given, it is the same language");
    assert!(first.language.is_some_and(|l| l.code == "es" && l.certain));

    let done = Instant::now();
    assert_eq!(engine.evict_idle(done), None);
    assert_eq!(
        engine.evict_idle(done + timeout),
        Some(model.whisper.clone())
    );
    assert_eq!(engine.loaded(), None);
}
