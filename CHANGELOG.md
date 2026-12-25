# Changelog

All notable changes to this crate are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.0.0/) and the crate uses
[Semantic Versioning](https://semver.org/).

## [0.1.2] - 2026-12-25

### Added

- `Language::detect`, for short recordings of a known speaker: it detects the
  language among those the speaker uses, or any, at the cost of
  `Language::auto`. `Language::with_previous` adds the language they were last
  heard in, and leans towards it when the speech is too short to be clear.
- `Transcript::language`: a `SpokenLanguage` with the code of the language the
  speech was decoded in, and whether it is certain.

`Language::parse` and `Language::auto` do what they did.

## [0.1.1] - 2026-12-20

### Added

- `silence_native_logs()` stops whisper.cpp and ggml from writing their
  diagnostics to stderr for the rest of the process, for tools that run in
  the user's terminal. Without it, nothing changes.

## [0.1.0] - 2026-12-20

### Added

- First usable release, extracted from `media-transcriber-mcp` 0.12.2 with
  the same transcription output.
- `Engine`: keeps one Whisper model loaded, reuses it across calls with a
  fresh decoder state each time, frees it after an idle timeout
  (`evict_idle`), and loads on the GPU with a CPU fallback (`cuda`, `vulkan`
  and `metal` features).
- `Engine::transcribe` on `Pcm16kMono` audio: optional Silero VAD with the
  timestamps mapped back to the original audio, fragment merging and
  literal `Replacements`. Returns a `Transcript` with the segments, the VAD
  summary and recoverable `Warning`s.
- Typed `Error`s for a missing model, load failures, invalid audio,
  inference failures and invalid options.

## [0.0.1] - 2026-12-20

Placeholder reserving the crate name.
