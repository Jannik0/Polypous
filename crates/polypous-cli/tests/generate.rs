//! `polyp generate` end to end on the CPU (public-api.md §1.5, "CLI"; issue #150 part B): runs the
//! built binary on the tiny test models (`python tools/reference/fetch_fixtures.py 'llm-tiny-*'`;
//! without them the tests print `SKIPPED` and pass).
//!
//! Each run uses a fresh probe cache directory (`--probe-cache-dir`). The Ctrl-C tests send SIGINT
//! with the `kill` command and run on Unix only (as `train.rs`'s); a tiny model generates a token
//! in milliseconds, so they slow each token down with the test build's fault injection
//! (`POLYPOUS_TEST_TOKEN_DELAY_MS`, the `test-fault-injection` feature of this crate's
//! dev-dependency, never in a release build).

#![allow(clippy::unwrap_used, clippy::expect_used)] // Test code: a panic is a test failure.
#![allow(clippy::result_large_err)] // `polypous::Error` is large by design (public-api.md §2 rule 7).

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use polypous::{
    CancellationToken, DeviceId, Engine, EngineConfig, LoadOptions, ModelSource, TextRequest,
    TextSessionOptions,
};
use serde_json::{Value, json};

const EXIT_ERROR: i32 = 1;
const EXIT_USAGE: i32 = 2;

const PROMPT: &str = "Alice was beginning to get very tired";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// A fresh directory for one test's files.
fn dir(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("cli-generate-{name}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// A tiny model file, or `None` with a `SKIPPED` line.
fn tiny(rel: &str) -> Option<PathBuf> {
    let p = root().join("fixtures/cache/llm-tiny").join(rel);
    if p.exists() {
        Some(p)
    } else {
        eprintln!(
            "SKIPPED: {} is not fetched (python tools/reference/fetch_fixtures.py 'llm-tiny-*')",
            p.display()
        );
        None
    }
}

fn model() -> Option<PathBuf> {
    tiny("llama_gqa/llama_gqa-f16.gguf")
}

fn command(dir: &Path, args: &[&str]) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_polyp"));
    command
        .arg("generate")
        .args(args)
        .args(["--device", "cpu"])
        .args(["--probe-cache-dir", path_str(&dir.join("probe-cache"))])
        .env_remove("RUST_LOG")
        .env_remove("POLYPOUS_TEST_TOKEN_DELAY_MS")
        .env_remove("POLYPOUS_TEST_PROBER_FAULTS")
        .env_remove("POLYPOUS_TEST_FINGERPRINT");
    command
}

fn polyp(dir: &Path, args: &[&str]) -> Output {
    command(dir, args).output().expect("polyp runs")
}

fn stdout(output: &Output) -> String {
    String::from_utf8_lossy(&output.stdout).into_owned()
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

fn path_str(path: &Path) -> &str {
    path.to_str().unwrap()
}

/// The JSON Lines of stdout; every line must be JSON.
fn events(output: &Output) -> Vec<Value> {
    stdout(output)
        .lines()
        .map(|line| {
            serde_json::from_str(line).unwrap_or_else(|e| panic!("not JSON: {line:?}: {e}"))
        })
        .collect()
}

/// The error JSON on stderr's last line.
fn error_json(output: &Output) -> Value {
    let text = stderr(output);
    let line = text.lines().last().unwrap_or_default();
    serde_json::from_str(line).unwrap_or_else(|e| panic!("not an error JSON: {text:?}: {e}"))
}

/// The greedy tokens of `PROMPT` through the facade's `TextSession`, as `polyp generate` runs it
/// (CPU, the default load options and session options).
fn session_tokens(path: &Path, max_tokens: u32) -> Vec<u64> {
    let cpu = json!({
        "id": {"backend": "cpu"}, "backend": "cpu", "name": "test cpu", "vendor": null,
        "driver": null, "kind": "cpu", "dedicated_memory": null, "free_memory": null,
        "unified_memory": true,
        "identity": { "pci_bus_id": null, "luid": null, "registry_id": null },
        "capabilities": { "f16": true, "bf16": true, "subgroup_size_min": null,
            "subgroup_size_max": null, "max_buffer_size": null, "max_shared_memory": null,
            "compute_units": null },
        "status": {"state": "available", "isolated": true}, "physical_gpu": null, "primary": false
    });
    let config = json!({ "probe_report": { "devices": [cpu], "isolated": true } });
    let engine = Engine::new(EngineConfig::from_json(&config.to_string()).unwrap()).unwrap();
    let mut o = LoadOptions::default();
    o.device = Some(DeviceId::Cpu);
    let model = engine
        .load(
            ModelSource::path(path),
            o,
            &CancellationToken::new(),
            |_| {},
        )
        .unwrap();
    let session = model
        .text_generation()
        .unwrap()
        .new_session(TextSessionOptions::default())
        .unwrap();
    let mut r = TextRequest::prompt(PROMPT);
    r.temperature = Some(0.0);
    r.max_tokens = Some(Some(max_tokens));
    let result = session
        .generate(r, &CancellationToken::new(), |_| {})
        .unwrap();
    result.tokens.iter().map(|&t| u64::from(t)).collect()
}

#[test]
fn json_lines_and_the_sessions_tokens() {
    let Some(path) = model() else { return };
    let dir = dir("json");
    let out = polyp(
        &dir,
        &[
            path_str(&path),
            "--prompt",
            PROMPT,
            "--temperature",
            "0",
            "--max-tokens",
            "24",
            "--json",
        ],
    );
    assert_eq!(out.status.code(), Some(0), "{}", stderr(&out));
    let ev = events(&out);
    let names: Vec<&str> = ev.iter().map(|e| e["event"].as_str().unwrap()).collect();
    assert_eq!(names[0], "stage_started");
    let loaded = names.iter().position(|&n| n == "loaded").unwrap();
    assert_eq!(names[loaded + 1], "prompt_processed");
    assert_eq!(*names.last().unwrap(), "finished");
    assert!(
        names[loaded + 2..names.len() - 1]
            .iter()
            .all(|&n| n == "token")
    );
    let result = &ev.last().unwrap()["result"];
    assert_eq!(result["finish_reason"], "length");
    let tokens: Vec<u64> = result["tokens"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t.as_u64().unwrap())
        .collect();
    let streamed: Vec<u64> = ev
        .iter()
        .filter(|e| e["event"] == "token")
        .map(|e| e["id"].as_u64().unwrap())
        .collect();
    assert_eq!(streamed, tokens);
    // testing-strategy.md §3.13: `polyp generate --temperature 0` gives the session's tokens.
    assert_eq!(tokens, session_tokens(&path, 24));
}

#[test]
fn the_human_output() {
    let Some(path) = model() else { return };
    let dir = dir("human");
    let args = [
        path_str(&path),
        "--prompt",
        PROMPT,
        "--temperature",
        "0",
        "--max-tokens",
        "12",
        "--seed",
        "7",
    ];
    let out = polyp(&dir, &args);
    assert_eq!(out.status.code(), Some(0), "{}", stderr(&out));
    let mut json_args = args.to_vec();
    json_args.push("--json");
    let json = polyp(&dir, &json_args);
    let result = events(&json).last().unwrap()["result"].clone();
    // The text on stdout, then a newline; nothing else.
    assert_eq!(
        stdout(&out),
        format!("{}\n", result["text"].as_str().unwrap())
    );
    let err = stderr(&out);
    for line in [
        "load: open_source",
        "definition: polypous.llama 1.0.0 (builtin)",
        "load: weights 100% (32/32 params)",
        "loaded: 32 params on cpu",
        "finished: length; prompt 14 tokens (0 cached), generated 12 tokens",
        "seed 7",
    ] {
        assert!(err.contains(line), "{line:?} not in {err}");
    }
}

#[test]
fn chats_from_options_and_files() {
    let Some(path) = model() else { return };
    let dir = dir("chat");
    let run = |extra: &[&str]| {
        let mut args = vec![
            path_str(&path),
            "--temperature",
            "0",
            "--max-tokens",
            "4",
            "--json",
        ];
        args.extend_from_slice(extra);
        let out = polyp(&dir, &args);
        assert_eq!(out.status.code(), Some(0), "{extra:?}: {}", stderr(&out));
        events(&out)
            .into_iter()
            .find(|e| e["event"] == "prompt_processed")
            .unwrap()["prompt_tokens"]
            .as_u64()
            .unwrap()
    };
    let user = run(&["--user", "Hi"]);
    let with_system = run(&["--user", "Hi", "--system", "Be brief."]);
    assert!(with_system > user);
    let file = dir.join("chat.json");
    std::fs::write(
        &file,
        json!([{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}])
            .to_string(),
    )
    .unwrap();
    assert_eq!(run(&["--messages", path_str(&file)]), with_system);
    // `--parse-special-in-content` reaches the request: a noncharacter U+FDD0–U+FDEF in a content
    // is `InvalidInput` only in the default mode (pipelines.md §2.1, §2.2.1). The ids of both
    // modes are tested through the facade (`polypous/tests/text_generation.rs`).
    let parsed = run(&["--user", "a\u{FDD0}", "--parse-special-in-content"]);
    assert!(parsed > 0);
    let out = polyp(&dir, &[path_str(&path), "--user", "a\u{FDD0}", "--json"]);
    assert_eq!(out.status.code(), Some(EXIT_ERROR));
    let e = error_json(&out);
    assert_eq!(e["kind"], "invalid_input", "{e}");
    assert_eq!(e["context"]["pointer"], "/messages/0/content");
}

#[test]
fn usage_errors_exit_with_2() {
    let dir = dir("usage");
    for args in [
        &["m.gguf"][..],
        &["m.gguf", "--prompt", "x", "--user", "y"][..],
        &["m.gguf", "--prompt", "x", "--system", "s"][..],
        &["m.gguf", "--prompt", "x", "--parse-special-in-content"][..],
        &[
            "m.gguf",
            "--prompt",
            "x",
            "--definition",
            "a",
            "--polyp",
            "b",
        ][..],
        &["m.gguf", "--prompt", "x", "--max-tokens", "many"][..],
        &["--prompt", "x"][..],
    ] {
        let out = polyp(&dir, args);
        assert_eq!(out.status.code(), Some(EXIT_USAGE), "{args:?}");
        assert!(stderr(&out).starts_with("error: "), "{args:?}");
    }
}

#[test]
fn errors_exit_with_1() {
    let dir = dir("errors");
    // A model file that can't be read.
    let missing = dir.join("missing.gguf");
    let out = polyp(&dir, &[path_str(&missing), "--prompt", "x", "--json"]);
    assert_eq!(out.status.code(), Some(EXIT_ERROR));
    let e = error_json(&out);
    assert_eq!(e["kind"], "io", "{e}");
    assert_eq!(e["context"]["operation"], "engine_load");
    // A messages file that isn't an array, and one over 4 MiB.
    let file = dir.join("chat.json");
    std::fs::write(&file, r#"{"role": "user"}"#).unwrap();
    let out = polyp(&dir, &["m.gguf", "--messages", path_str(&file), "--json"]);
    assert_eq!(out.status.code(), Some(EXIT_ERROR));
    assert_eq!(error_json(&out)["kind"], "invalid_input");
    std::fs::write(&file, vec![b' '; (4 << 20) + 1]).unwrap();
    let out = polyp(&dir, &["m.gguf", "--messages", path_str(&file)]);
    assert_eq!(out.status.code(), Some(EXIT_ERROR));
    assert!(stderr(&out).contains("4 MiB"), "{}", stderr(&out));

    let Some(path) = model() else { return };
    // A value the request rejects: after loading, `InvalidInput` with its pointer.
    let out = polyp(
        &dir,
        &[
            path_str(&path),
            "--prompt",
            "x",
            "--temperature",
            "1e-7",
            "--json",
        ],
    );
    assert_eq!(out.status.code(), Some(EXIT_ERROR));
    assert!(events(&out).iter().any(|e| e["event"] == "loaded"));
    let e = error_json(&out);
    assert_eq!(e["kind"], "invalid_input");
    assert_eq!(e["context"]["operation"], "text_generate");
    assert_eq!(e["context"]["pointer"], "/temperature");
    assert!(
        e["message"]
            .as_str()
            .unwrap()
            .starts_with("Text generation failed: ")
    );
    // The human form: the message and the context on stderr.
    let out = polyp(
        &dir,
        &[path_str(&path), "--prompt", "x", "--max-context", "4096"],
    );
    assert_eq!(out.status.code(), Some(EXIT_ERROR));
    let err = stderr(&out);
    assert!(
        err.contains("error: Could not create the session: ")
            && err.contains("\"pointer\":\"/max_context\""),
        "{err}"
    );
}

// ---- Ctrl-C ----

#[cfg(unix)]
fn sigint(child: &std::process::Child) {
    let status = Command::new("kill")
        .args(["-INT", &child.id().to_string()])
        .status()
        .expect("the kill command runs");
    assert!(status.success());
}

/// Lines of a child's pipe, on a thread.
#[cfg(unix)]
fn lines(pipe: impl std::io::Read + Send + 'static) -> std::sync::mpsc::Receiver<String> {
    use std::io::BufRead;
    let (send, receive) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        for line in std::io::BufReader::new(pipe).lines() {
            let Ok(line) = line else { break };
            if send.send(line).is_err() {
                break;
            }
        }
    });
    receive
}

/// A greedy run of up to 400 tokens (no EOG id among the first 32, the llama.cpp reference
/// says) with `delay_ms` after each, `--json`; its stdout and stderr
/// lines, after the first `token` event.
#[cfg(unix)]
fn interruptible(
    dir: &Path,
    path: &Path,
    delay_ms: u32,
) -> (
    std::process::Child,
    std::sync::mpsc::Receiver<String>,
    std::sync::mpsc::Receiver<String>,
    Vec<Value>,
) {
    use std::process::Stdio;
    use std::time::Duration;
    let mut child = command(
        dir,
        &[
            path_str(path),
            "--prompt",
            PROMPT,
            "--temperature",
            "0",
            "--max-tokens",
            "400",
            "--json",
        ],
    )
    .env("POLYPOUS_TEST_TOKEN_DELAY_MS", delay_ms.to_string())
    .stdout(Stdio::piped())
    .stderr(Stdio::piped())
    .spawn()
    .unwrap();
    let out = lines(child.stdout.take().unwrap());
    let err = lines(child.stderr.take().unwrap());
    let mut seen = Vec::new();
    loop {
        let line = out
            .recv_timeout(Duration::from_secs(120))
            .expect("a token event");
        let event: Value = serde_json::from_str(&line).unwrap();
        seen.push(event.clone());
        assert_ne!(
            event["event"], "finished",
            "finished before Ctrl-C: {seen:?}"
        );
        if event["event"] == "token" {
            break;
        }
    }
    (child, out, err, seen)
}

#[cfg(unix)]
#[test]
fn ctrl_c_cancels_and_prints_the_result() {
    let Some(path) = model() else { return };
    let dir = dir("ctrl-c");
    let (mut child, out, err, mut seen) = interruptible(&dir, &path, 200);
    sigint(&child);
    let status = child.wait().unwrap();
    seen.extend(
        out.iter()
            .map(|l| serde_json::from_str::<Value>(&l).unwrap()),
    );
    let stderr: Vec<String> = err.iter().collect();
    assert_eq!(status.code(), Some(4), "{stderr:?}");
    assert!(
        stderr.iter().any(|l| l.starts_with("Cancelling")),
        "{stderr:?}"
    );
    let last = seen.last().unwrap();
    assert_eq!(last["event"], "finished", "{seen:?}");
    assert_eq!(last["result"]["finish_reason"], "cancelled");
    let n = last["result"]["tokens"].as_array().unwrap().len();
    assert!((1..400).contains(&n), "{n}");
}

#[cfg(unix)]
#[test]
fn a_second_ctrl_c_ends_the_process_at_once() {
    use std::time::Duration;
    let Some(path) = model() else { return };
    let dir = dir("ctrl-c-twice");
    // A long delay: the token after the first Ctrl-C doesn't finish before the second.
    let (mut child, out, err, _) = interruptible(&dir, &path, 20_000);
    sigint(&child);
    // The second only after the first was handled (signals of one kind don't queue).
    loop {
        let line = err
            .recv_timeout(Duration::from_secs(60))
            .expect("the cancel message");
        if line.starts_with("Cancelling") {
            break;
        }
    }
    sigint(&child);
    let status = child.wait().unwrap();
    assert_eq!(status.code(), Some(130));
    let rest: Vec<String> = out.iter().collect();
    assert!(
        !rest.iter().any(|l| l.contains(r#""event":"finished""#)),
        "{rest:?}"
    );
}

#[test]
fn help_lists_generate() {
    let dir = dir("help");
    let output = Command::new(env!("CARGO_BIN_EXE_polyp"))
        .arg("--help")
        .current_dir(&dir)
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(0));
    let text = stdout(&output);
    for line in [
        "polyp generate MODEL (--prompt TEXT | --user TEXT [--system TEXT] | --messages FILE)",
        "Options of `generate`:",
        "--parse-special-in-content",
        "4 `train` or `generate` was cancelled",
        "130 `train` or `generate` was stopped by a second Ctrl-C",
    ] {
        assert!(text.contains(line), "{line:?} not in {text}");
    }
}
