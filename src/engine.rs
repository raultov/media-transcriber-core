//! The engine: one loaded model, reused across transcriptions.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

use whisper_rs::WhisperContext;

use crate::Error;
use crate::backend::GpuSettings;
use crate::cache::{DEFAULT_IDLE_TIMEOUT, Lookup, ModelCache, ModelKey};
use crate::decode::{self, DecodeOptions, ProgressCallback};
use crate::pcm::Pcm16kMono;
use crate::preview::{self, Preview, PreviewOptions};
use crate::transcript::Transcript;

/// Settings fixed when the engine is created.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EngineConfig {
    /// Decode on the CPU even when the crate was built with a GPU backend.
    pub no_gpu: bool,
    /// GPU device index, for machines with more than one GPU.
    pub gpu_device: i32,
    /// Idle time after which [`Engine::evict_idle`] frees the model; `None`
    /// keeps it until the engine is dropped.
    pub idle_timeout: Option<Duration>,
}

impl Default for EngineConfig {
    /// The GPU when the build has one, device 0, and a 600 s idle timeout.
    fn default() -> Self {
        Self {
            no_gpu: false,
            gpu_device: 0,
            idle_timeout: Some(DEFAULT_IDLE_TIMEOUT),
        }
    }
}

/// The local model files to decode with.
///
/// Paths are used as given: the engine downloads nothing and never looks in
/// the working directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelSpec {
    /// Whisper GGML model.
    pub whisper: PathBuf,
    /// Silero VAD model; `None` decodes the whole audio.
    pub vad: Option<PathBuf>,
}

/// How [`Engine::load`] obtained the model.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum ModelLoad {
    /// It was already loaded.
    Reused,
    /// It was loaded now.
    Loaded {
        elapsed: Duration,
        /// The model it replaced, freed before this one was loaded.
        replaced: Option<PathBuf>,
        /// Why the GPU could not load it, when it was loaded on the CPU
        /// instead.
        gpu_fallback: Option<String>,
    },
}

/// File name of `path` for logs, falling back to the whole path.
pub fn display_name(path: &Path) -> String {
    path.file_name().map_or_else(
        || path.display().to_string(),
        |name| name.to_string_lossy().into_owned(),
    )
}

/// Transcribes 16 kHz mono PCM with a Whisper model it keeps loaded.
///
/// It holds at most one model: asking for another one (or for other GPU
/// settings) frees the current one first. Each transcription gets a fresh
/// decoder state, so nothing carries over between calls. Methods take
/// `&mut self`, so calls on one engine never overlap; share it behind a
/// mutex and take the lock on the thread that decodes.
pub struct Engine {
    gpu: GpuSettings,
    /// The GPU could not load the last model, which is on the CPU instead.
    fell_back: bool,
    cache: ModelCache<WhisperContext>,
}

impl std::fmt::Debug for Engine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Engine")
            .field("gpu", &self.gpu())
            .field("loaded", &self.loaded())
            .field("idle_timeout", &self.idle_timeout())
            .finish()
    }
}

impl Engine {
    /// Resolves the GPU settings against the compiled backend and, for
    /// Vulkan builds, the devices on this host. Loads nothing yet.
    pub fn new(config: EngineConfig) -> Self {
        Self {
            gpu: GpuSettings::from_flags(config.no_gpu, config.gpu_device),
            fell_back: false,
            cache: ModelCache::new(config.idle_timeout),
        }
    }

    /// The compute backend models are loaded on. While one that the GPU could
    /// not load is on the CPU instead, that is the CPU.
    pub fn gpu(&self) -> GpuSettings {
        if self.fell_back && self.loaded().is_some() {
            GpuSettings::cpu()
        } else {
            self.gpu
        }
    }

    pub fn idle_timeout(&self) -> Option<Duration> {
        self.cache.idle_timeout()
    }

    /// Path of the loaded model, if any.
    pub fn loaded(&self) -> Option<&Path> {
        self.cache.loaded().map(|key| key.path.as_path())
    }

    /// Loads `model` unless it is already loaded.
    ///
    /// [`Engine::transcribe`] loads it too; calling this first lets the
    /// caller report the load, or have the model ready before audio arrives.
    /// A GPU load error retries on the CPU and is reported in the result.
    pub fn load(&mut self, model: &ModelSpec) -> Result<ModelLoad, Error> {
        self.context(model).map(|(_, load)| load)
    }

    /// Transcribes `audio` with `model`, loading it if needed.
    ///
    /// The idle clock starts when the call ends, whether it succeeded or not.
    pub fn transcribe(
        &mut self,
        model: &ModelSpec,
        audio: Pcm16kMono<'_>,
        options: &DecodeOptions,
        progress: Option<ProgressCallback>,
    ) -> Result<Transcript, Error> {
        let (ctx, _) = self.context(model)?;
        let result = decode::transcribe(&ctx, audio, model.vad.as_deref(), options, progress);
        self.cache.release(ctx, Instant::now());
        result
    }

    /// The words in `audio`, a few seconds of a recording that goes on, to
    /// show them while the user speaks. Loads `model` if needed.
    ///
    /// It takes a fraction of what [`Engine::transcribe`] takes, and makes
    /// more mistakes. Pass the last 8 seconds or so: the whole recording
    /// would take longer each time.
    ///
    /// Set `cancel` from another thread to give it up, as when the recording
    /// ends and the engine is wanted for its transcription; the result is
    /// then `None`. Detecting the language cannot be given up, so fix it once
    /// a preview is [`certain`](crate::SpokenLanguage::certain) of it.
    pub fn preview(
        &mut self,
        model: &ModelSpec,
        audio: Pcm16kMono<'_>,
        options: &PreviewOptions,
        cancel: &Arc<AtomicBool>,
    ) -> Result<Option<Preview>, Error> {
        let (ctx, _) = self.context(model)?;
        let samples = audio.into_samples();
        let result = preview::preview(&ctx, &samples, model.vad.as_deref(), options, cancel);
        self.cache.release(ctx, Instant::now());
        result
    }

    /// Frees the model if it has been idle for the timeout, returning its
    /// path.
    pub fn evict_idle(&mut self, now: Instant) -> Option<PathBuf> {
        self.cache.evict_idle(now).map(|key| key.path)
    }

    /// Frees a model that is on the GPU when something else has taken the
    /// memory to work with it since. It is then loaded on the CPU.
    fn leave_a_full_gpu(&mut self) {
        let on_gpu = self.loaded().is_some() && self.gpu().uses_gpu();
        if on_gpu && self.gpu.free_memory().is_some_and(|free| is_full(free, 0)) {
            self.cache.clear();
        }
    }

    fn context(&mut self, model: &ModelSpec) -> Result<(Arc<WhisperContext>, ModelLoad), Error> {
        self.leave_a_full_gpu();
        let key = ModelKey {
            path: model.whisper.clone(),
            gpu: self.gpu,
        };
        let started = Instant::now();
        let mut gpu_fallback = None;
        let (ctx, lookup) = self.cache.get_or_load(&key, started, || {
            load_context(&key.path, key.gpu, &mut gpu_fallback)
        })?;
        let load = match lookup {
            Lookup::Hit => ModelLoad::Reused,
            Lookup::Miss { replaced } => {
                self.fell_back = gpu_fallback.is_some();
                ModelLoad::Loaded {
                    elapsed: started.elapsed(),
                    replaced: replaced.map(|old| old.key.path),
                    gpu_fallback,
                }
            }
        };
        Ok((ctx, load))
    }
}

/// Loads the model on the requested backend, retrying on the CPU on failure.
///
/// A GPU build must keep working on machines without a usable GPU (no
/// device, missing driver, too little VRAM), so a GPU load error degrades to
/// CPU decoding, recorded in `gpu_fallback`, instead of failing. whisper.cpp
/// already falls back on its own when it finds no GPU device at all.
fn load_context(
    path: &Path,
    gpu: GpuSettings,
    gpu_fallback: &mut Option<String>,
) -> Result<WhisperContext, Error> {
    if !path.exists() {
        return Err(Error::ModelMissing {
            path: path.to_path_buf(),
        });
    }
    let model = path.to_str().ok_or_else(|| Error::ModelPathNotUtf8 {
        path: path.to_path_buf(),
    })?;
    let load = |settings: GpuSettings| {
        WhisperContext::new_with_params(model, settings.context_params()).map_err(|e| {
            Error::ModelLoad {
                path: path.to_path_buf(),
                reason: e.to_string(),
            }
        })
    };

    let size = std::fs::metadata(path).map_or(0, |file| file.len());
    if let Some(free) = gpu.free_memory().filter(|free| is_full(*free, size)) {
        let free = free >> 20;
        *gpu_fallback = Some(format!(
            "The GPU has only {free} MiB of memory free; falling back to CPU"
        ));
        return load(GpuSettings::cpu());
    }
    match load(gpu) {
        Err(e) if gpu.uses_gpu() => {
            *gpu_fallback = Some(format!(
                "{} initialisation failed ({e}); falling back to CPU",
                gpu.backend.name()
            ));
            load(GpuSettings::cpu())
        }
        result => result,
    }
}

/// Memory of the GPU to transcribe with a model, on top of the size of its
/// file: `base` took 230 MiB, `small` 387 and `large-v3-turbo-q5_0` 362. The
/// larger ones, which were not measured, take more.
const WORKING_MEMORY: u64 = 768 << 20;

/// Whether a GPU with `free` bytes of memory has too little to load a model
/// file of `size` bytes and transcribe with it. whisper.cpp does not report
/// it: when it cannot get what it needs, it ends the process.
fn is_full(free: u64, size: u64) -> bool {
    free < size + WORKING_MEMORY
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Language;

    fn cpu_engine() -> Engine {
        Engine::new(EngineConfig {
            no_gpu: true,
            ..EngineConfig::default()
        })
    }

    fn missing_model() -> ModelSpec {
        ModelSpec {
            whisper: PathBuf::from("non_existent_model.bin"),
            vad: None,
        }
    }

    #[test]
    fn test_new_resolves_the_config_without_loading() {
        let engine = cpu_engine();
        assert!(!engine.gpu().uses_gpu());
        assert_eq!(engine.idle_timeout(), Some(DEFAULT_IDLE_TIMEOUT));
        assert_eq!(engine.loaded(), None);

        let never = Engine::new(EngineConfig {
            no_gpu: true,
            idle_timeout: None,
            ..EngineConfig::default()
        });
        assert_eq!(never.idle_timeout(), None);
    }

    #[test]
    fn test_missing_model_fails_and_loads_nothing() {
        let mut engine = cpu_engine();
        let err = engine.load(&missing_model()).unwrap_err();
        assert!(matches!(err, Error::ModelMissing { .. }), "{err:?}");
        assert_eq!(
            err.to_string(),
            "Whisper model not found at \"non_existent_model.bin\""
        );
        assert_eq!(engine.loaded(), None);
    }

    #[test]
    fn test_transcribe_with_a_missing_model_fails_before_decoding() {
        let mut engine = cpu_engine();
        let audio = Pcm16kMono::try_new(vec![0.0; 16_000]).unwrap();
        let err = engine
            .transcribe(&missing_model(), audio, &DecodeOptions::default(), None)
            .unwrap_err();
        assert!(matches!(err, Error::ModelMissing { .. }), "{err:?}");
        let audio = Pcm16kMono::try_new(vec![0.0; 16_000]).unwrap();
        let options = PreviewOptions::new(Language::auto(), 1);
        let err = engine
            .preview(&missing_model(), audio, &options, &Arc::default())
            .unwrap_err();
        assert!(matches!(err, Error::ModelMissing { .. }), "{err:?}");
        assert_eq!(engine.loaded(), None);
    }

    #[test]
    fn test_unreadable_model_is_a_load_error() {
        let dir = std::env::temp_dir().join(format!("mtc-engine-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let bogus = dir.join("not-a-model.bin");
        std::fs::write(&bogus, b"not a ggml file").unwrap();
        let mut engine = cpu_engine();
        let err = engine
            .load(&ModelSpec {
                whisper: bogus.clone(),
                vad: None,
            })
            .unwrap_err();
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(
            matches!(err, Error::ModelLoad { ref path, .. } if *path == bogus),
            "{err:?}"
        );
        assert_eq!(engine.loaded(), None);
    }

    #[test]
    fn test_a_model_needs_more_than_its_size_on_the_gpu() {
        let turbo = 547 << 20;
        assert!(!is_full(2 << 30, turbo));
        assert!(is_full(1 << 30, turbo));
        // Once it is loaded.
        assert!(!is_full(1 << 30, 0));
        assert!(is_full(250 << 20, 0));
    }

    #[test]
    fn test_evict_idle_without_a_model_does_nothing() {
        let mut engine = cpu_engine();
        assert_eq!(
            engine.evict_idle(Instant::now() + Duration::from_secs(86_400)),
            None
        );
    }

    #[test]
    fn test_display_name() {
        assert_eq!(
            display_name(Path::new("/models/ggml-base.bin")),
            "ggml-base.bin"
        );
        assert_eq!(display_name(Path::new("/")), "/");
    }
}
