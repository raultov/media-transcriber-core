//! whisper.cpp's own diagnostics.

/// Stops whisper.cpp and ggml from writing their diagnostics to stderr,
/// for the rest of the process.
///
/// They write a few dozen lines on every model load and transcription.
/// That is useful in a server's log, but a tool that runs in the user's
/// terminal shows them to the user. Call this once at startup, before the
/// first [`crate::Engine`] call. It cannot be undone, because whisper.cpp
/// keeps a single log handler per process; calling it again has no effect.
pub fn silence_native_logs() {
    whisper_rs::install_logging_hooks();
}
