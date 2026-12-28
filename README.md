# media-transcriber-core

Local Whisper transcription engine shared by
[media-transcriber-mcp](https://github.com/raultov/media-transcriber-mcp) and
[media-transcriber-dictate](https://github.com/raultov/media-transcriber-dictate).
It turns 16 kHz mono PCM into timed transcript segments, on the machine:
nothing is downloaded and no audio leaves the process.

- [whisper.cpp](https://github.com/ggml-org/whisper.cpp) through
  [whisper-rs](https://crates.io/crates/whisper-rs), on the CPU or, with a
  GPU feature, on CUDA, Vulkan or Metal, falling back to the CPU at run time
  when the GPU cannot be used.
- Optional Silero VAD: only the speech is decoded, and timestamps are mapped
  back to the original audio.
- One model kept loaded between calls, freed after an idle timeout.
- Post-processing: fragments merged back into sentences, then literal
  replacements on the text.

It does not read media files, resample audio or fetch models: the caller
hands it PCM samples and local model paths.

## Usage

```rust,no_run
use std::path::PathBuf;
use media_transcriber_core::{
    DecodeOptions, Engine, EngineConfig, Language, ModelSpec, Pcm16kMono,
};

let mut engine = Engine::new(EngineConfig::default());
let model = ModelSpec {
    whisper: PathBuf::from("/models/ggml-large-v3-turbo-q5_0.bin"),
    vad: Some(PathBuf::from("/models/ggml-silero-v6.2.0.bin")),
};
let options = DecodeOptions {
    language: Language::parse(Some("es"))?,
    initial_prompt: Some("WebMCP, knot.kz".to_string()),
    ..DecodeOptions::default()
};

// 16 kHz mono samples in -1.0..=1.0, resampled and mixed down by the caller.
let samples: Vec<f32> = vec![0.0; 16_000 * 5];
let transcript = engine.transcribe(&model, Pcm16kMono::try_new(samples)?, &options, None)?;
for warning in &transcript.warnings {
    eprintln!("warning: {warning}");
}
println!("{}", transcript.plain_text());
# Ok::<(), media_transcriber_core::Error>(())
```

Segment times are in Whisper's 10 ms ticks (`150` is 1.5 s), counted from
the start of the audio plus `DecodeOptions::start_offset_secs`.

## Behaviour worth knowing

- **One model per engine.** Asking for another model, or for other GPU
  settings, frees the loaded one before loading the next. `Engine::load`
  loads ahead of time and says how long it took; `Engine::evict_idle` frees
  the model once it has been idle for `EngineConfig::idle_timeout`. Call it
  from a timer; the engine starts no thread of its own.
- **Calls never overlap.** Methods take `&mut self`. To share an engine
  between threads, put it behind a mutex and take the lock on the thread
  that decodes.
- **Fresh state per call.** Nothing carries over from one transcription to
  the next.
- **Short speech needs help to detect its language.** `Language::auto` is
  whisper.cpp's own detection. In a second or two of speech a small model
  often takes it for English. For dictations and the like, use
  `Language::detect` with the languages the speaker uses, `with_mother_tongue`
  with the one they grew up with, whose accent the model may take for the
  language itself, and `with_previous` with the last one
  `Transcript::language` was certain of.
- **Short audio costs as much as 30 s** unless `DecodeOptions::fit_window` is
  on: Whisper pads it with silence. With it, and a model up to `small`,
  recordings of under 25 s, such as dictations, take about half the time, and
  their text is as good but not always the same, so it is off by default.
- **`Engine::preview` is only to be shown.** It hears a recording that goes on
  in a fraction of the time, and makes more mistakes. `Preview::speech` says
  where its pauses are, to hear only what comes after one of them when it gets
  too long: Whisper takes in 30 s at once.
- **Rolling context only when it helps.** Each 30 s window is decoded with
  the previous text as context only when VAD cut the audio or there is an
  `initial_prompt`; on long runs without VAD that context degrades the
  output into one-word segments.
- **whisper.cpp's own logs go to stderr** unless you call
  `silence_native_logs()` once at startup, as a tool that runs in the
  user's terminal should. It lasts for the whole process.
- **Recoverable problems are warnings.** A VAD failure decodes the whole
  audio and adds a `Warning`; it does not fail the call.
- **No copy of the audio.** Borrowed samples are never copied; owned
  samples are freed as soon as VAD has cut the speech out of them.

## GPU features

`cuda`, `vulkan` and `metal` select a whisper.cpp backend and need its SDK at
build time; the default build is CPU-only. A GPU build still runs on
machines without a usable GPU: it decodes on the CPU and `Engine::gpu`
reports why.

## License

MIT
