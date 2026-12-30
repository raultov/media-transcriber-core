# Changelog

All notable changes to this crate are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.0.0/) and the crate uses
[Semantic Versioning](https://semver.org/).

## [0.2.4] - 2026-12-30

### Changed

- With `Language::with_mother_tongue`, what the model hears in languages that
  the speaker does not use counts by half for the one of theirs that sounds
  alike, as Slovak does for Russian. An accent makes the model take a language
  for its relatives as often as for the mother tongue. 7 people who grew up with
  Spanish spoke 314 sentences of Russian: `base` took 23 % of them for Spanish
  or English, and now 17 %; `small`, 27 % and 21 %; and `large-v3-turbo-q5_0`,
  22 % and 19 %. Most of those left are of one person with a very strong accent:
  without them, `small` goes from 14 % to 9 %. It took 1.2 % of 160 sentences of
  English with a Spanish accent for another language, and now 1.9 %. Of 360 by
  native speakers of the three languages, under 1 %.
- With a mother tongue, a language is not `certain` when most of what the model
  hears is neither in the languages of the speaker nor in their relatives.

## [0.2.3] - 2026-12-28

### Added

- `Preview::speech`: where in the audio there was speech, in samples. It tells
  whether the speaker had finished when the audio ended, and at which pauses a
  recording that goes on can be cut.

### Fixed

- `Engine::preview` writes as many tokens as the speech may need, 10 per second,
  instead of 80 at most. It cut the text of more than some 15 s short.

## [0.2.2] - 2026-12-27

### Added

- `Language::with_mother_tongue`, for a speaker of several languages in
  `Language::detect`. An accent sounds like the mother tongue, so the model may
  take the one for the other, and then it writes a translation. 15 people with
  six mother tongues read 624 pieces of English of 2 s or more: right after
  their own language, `base` and `small` took 10 % of them for it, and now 1 %.
  With `base`, their own language is wrong in 3.5 % after another one, instead
  of 4.7 %, and in 1.8 % after itself, instead of 0.9 %.
- `Language::known`: the code and the name of every language Whisper knows.

### Fixed

- **A short recording is encoded once less when its language is detected**, with
  `fit_window` and in `Engine::preview`. The window was set by giving up a
  transcription at once, but whisper.cpp only looks whether it is unwanted
  after encoding the audio. The text does not change.

### Changed

- In under a second of speech `Language::detect` leans more towards the language
  of `with_previous`, and `SpokenLanguage::certain` is `false`: up to 1 in 3 of
  the ones it was sure of were wrong.
- `Engine::preview` leaves 5 s after the speech also to transcribe it, not only
  to detect its language. It takes about half the time, and 17 % of the words
  of `base` are not in the final text, instead of 15 %; with `small`, 10 %
  either way.

## [0.2.1] - 2026-12-27

### Added

- `GpuSettings::device_name`: the GPU in use, as its driver names it, in
  Vulkan builds.

### Fixed

- **A GPU without enough free memory no longer ends the process.** whisper.cpp
  aborts when it cannot get the memory it needs, to load a model or to
  transcribe with it. In Vulkan builds the free memory is now checked before
  each use, and the model is loaded on the CPU, or goes there if it was on the
  GPU, when it is less than 768 MiB besides the model. `gpu_fallback` tells.
- `Engine::gpu` is the CPU while the loaded model is there because the GPU
  could not load it. It used to go on saying the GPU.

## [0.2.0] - 2026-12-26

### Added

- `DecodeOptions::fit_window` makes Whisper hear as much as the audio lasts,
  plus 5 s, and 14 s at least, instead of 30 s. Audio of under 25 s is then
  transcribed in about half the time, just as well. `base` gets 12.9 % of the
  words wrong either way in 178 sentences of 10 s on average, in 344 ms
  instead of 610, and 25 % instead of 27 % in 108 pieces of 1.5 to 4 s, in
  230 ms instead of 510. If the text repeats itself, the audio is decoded
  again as usual. It only applies to the models up to `small`, because
  `large-v3-turbo-q5_0` repeated the sentence in 4 of 27. It is off by
  default, and then nothing changes.
- `Engine::preview` hears the last seconds of a recording that goes on, to
  show the words while they are said. It can be given up from another thread
  when the recording ends.

### Changed

- `DecodeOptions` has one field more, so code that lists them all has to add
  it, or end in `..DecodeOptions::default()`.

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
