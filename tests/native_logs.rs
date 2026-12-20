//! whisper.cpp writes its diagnostics to stderr until
//! `silence_native_logs` is called.
//!
//! The setting lasts for the whole process, so each case runs this test
//! binary again in a child process, which loads a file that is not a model:
//! whisper.cpp logs while it tries. No real model is needed.

use std::path::PathBuf;
use std::process::Command;

use media_transcriber_core::{Engine, EngineConfig, ModelSpec, silence_native_logs};

/// Tells the child test what to do: `default` or `silenced`.
const CHILD_MODE: &str = "MTC_NATIVE_LOGS_CHILD";

#[test]
#[ignore = "run in a child process by the tests below"]
fn child_loads_a_file_that_is_not_a_model() {
    let Ok(mode) = std::env::var(CHILD_MODE) else {
        return;
    };
    if mode == "silenced" {
        silence_native_logs();
    }
    let bogus: PathBuf =
        std::env::temp_dir().join(format!("mtc-native-logs-{}.bin", std::process::id()));
    std::fs::write(&bogus, b"not a ggml model").expect("write the bogus model");
    let mut engine = Engine::new(EngineConfig {
        no_gpu: true,
        ..EngineConfig::default()
    });
    let result = engine.load(&ModelSpec {
        whisper: bogus.clone(),
        vad: None,
    });
    std::fs::remove_file(&bogus).expect("remove the bogus model");
    assert!(result.is_err(), "a file that is not a model must not load");
}

/// stderr of the child test run in `mode`.
fn child_stderr(mode: &str) -> String {
    let output = Command::new(std::env::current_exe().expect("test binary path"))
        .args([
            "child_loads_a_file_that_is_not_a_model",
            "--exact",
            "--ignored",
        ])
        .env(CHILD_MODE, mode)
        .output()
        .expect("the test binary runs");
    assert!(output.status.success(), "{output:?}");
    String::from_utf8_lossy(&output.stderr).into_owned()
}

/// Lines whisper.cpp or ggml wrote, which start with their function names.
fn native_lines(stderr: &str) -> Vec<&str> {
    stderr
        .lines()
        .filter(|line| line.starts_with("whisper_") || line.starts_with("ggml_"))
        .collect()
}

#[test]
fn native_logs_reach_stderr_by_default() {
    let stderr = child_stderr("default");
    assert!(!native_lines(&stderr).is_empty(), "{stderr}");
}

#[test]
fn silenced_native_logs_stay_off_stderr() {
    let stderr = child_stderr("silenced");
    assert_eq!(native_lines(&stderr), Vec::<&str>::new(), "{stderr}");
}
