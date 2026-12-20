# Instructions for agents

`media-transcriber-core` — the local Whisper transcription engine shared by
`media-transcriber-mcp` and `media-transcriber-dictate`: 16 kHz mono PCM in,
timed transcript segments out.

## Scope

The crate decodes; it does not fetch. No downloads, no media files, no
resampling, no microphone, no async runtime, no MCP types: callers hand it
PCM samples and local model paths. Keep it that way, so that a consumer
never pulls in what another one needs. `cargo tree -e normal` must only show
whisper-rs and thiserror (and their own dependencies).

Behaviour changes reach every product, so they need the same care as in the
MCP server: its reference transcripts (`tests/e2e_transcribe.rs` there) must
stay byte-identical unless the change is meant to alter them.

## Code & language standards

- **Language:** all code and comments in English.
- **`unsafe` is prohibited** (denied in `Cargo.toml`).
- **`#[allow(...)]` is prohibited** at any level. `#[expect(..., reason = "...")]`
  only as a last resort, and the human must be warned explicitly.
- **Fix lint and duplication findings by refactoring.** Never loosen
  `clippy.toml` or `dupes.toml`.
- Rust edition 2024. Unit tests next to the code they test.
- Must build on Linux, macOS and Windows.
- Error messages are part of the contract: the MCP server returns them to
  its clients.

## Quality gates

`make check` must be green before committing: `cargo fmt -- --check`,
`cargo clippy --all-targets -- -D warnings`, `cargo test`, `cargo doc`,
`cargo dupes check` (0%) and `cargo publish --dry-run`. Never run them with
`--all-features`; use `make check FEATURES=vulkan` for a GPU build.

`tests/engine_model.rs` is ignored by default: it needs a real model and a
WAV clip (see its docs).

## Development workspace

This repository builds on its own. Locally it usually sits in the
`media-transcriber/` directory, a Cargo workspace (not a repository) with
`media-transcriber-mcp` and `media-transcriber-dictate`, which use this
checkout through `[patch.crates-io]`. There, cargo uses the workspace's
`Cargo.lock`: after changing dependencies, run `make lock` to update this
repository's own before committing.

## Releasing

Never push to `main` or publish to crates.io without explicit permission
from the human. Work on a branch. Bump `version` in `Cargo.toml`, close the
`CHANGELOG.md` section, `make check`, then `cargo publish`. The products that
depend on this crate can only update after it is published.
