# media-transcriber-core

This crate is a functionally empty crate that exists to reserve the crate name
of the upcoming transcription engine of the media-transcriber project. It
should not be used.

The engine (Whisper inference, Silero VAD, model cache and transcript
post-processing on 16 kHz PCM) is being extracted from
[media-transcriber-mcp](https://github.com/raultov/media-transcriber-mcp), so
that the MCP server and a local dictation tool, `media-transcriber-dictate`,
share the same implementation. Version 0.1.0 will be its first usable
release.
