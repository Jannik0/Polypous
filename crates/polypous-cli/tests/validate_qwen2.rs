//! `polyp validate` with `polyps/qwen2.polyp` (#152), running the built binary: without
//! `--weights`; with `--weights` on `qwen2_gqa`'s HF directory and every GGUF type (valid and
//! matched); on the Qwen2 vocabulary files of the tokenizer fixtures (testing-strategy.md §3.14),
//! which have the models' metadata and tokenizers but no tensors, so the tokenizer component is
//! built and the checks run, and the only errors are the missing tensors; and with Qwen2.5's
//! publisher `tokenizer.json`, whose 151,665 ids the tiny model's 512 embedding rows can't hold
//! (`check_failed`).
//!
//! The files: `python tools/reference/fetch_fixtures.py 'llm-tiny-*' 'tokenizer-qwen25-*'
//! ggml-vocab-qwen2`; without them the tests print SKIPPED and pass.

#![allow(clippy::unwrap_used, clippy::expect_used)] // Test code: a panic is a test failure.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use serde_json::Value;

const EXIT_INVALID: i32 = 3;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn qwen2_polyp() -> PathBuf {
    root().join("polyps/qwen2.polyp")
}

fn polyp(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_polyp"))
        .args(args)
        .env_remove("RUST_LOG")
        .output()
        .expect("polyp runs")
}

/// `polyp validate <def> --weights <model> --json`: the exit code and the report.
fn validate(def: &Path, model: &Path) -> (Option<i32>, Value) {
    let out = polyp(&[
        "validate",
        def.to_str().unwrap(),
        "--weights",
        model.to_str().unwrap(),
        "--json",
    ]);
    let report = serde_json::from_slice(&out.stdout).unwrap_or_else(|e| {
        panic!(
            "{}: {e}: {}",
            model.display(),
            String::from_utf8_lossy(&out.stdout)
        )
    });
    (out.status.code(), report)
}

fn codes(report: &Value) -> Vec<&str> {
    report["diagnostics"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|d| d["severity"] == "error")
        .map(|d| d["code"].as_str().unwrap())
        .collect()
}

fn skipped(paths: &[PathBuf]) -> bool {
    let missing: Vec<_> = paths.iter().filter(|p| !p.exists()).collect();
    if !missing.is_empty() {
        eprintln!(
            "SKIPPED: {} not fetched (python tools/reference/fetch_fixtures.py 'llm-tiny-*' \
             'tokenizer-qwen25-*' ggml-vocab-qwen2)",
            missing[0].display()
        );
    }
    !missing.is_empty()
}

#[test]
fn qwen2_polyp_validates_on_the_tiny_model() {
    let out = polyp(&["validate", qwen2_polyp().to_str().unwrap()]);
    assert_eq!(
        out.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&out.stdout)
    );
    let dir = root().join("fixtures/cache/llm-tiny/qwen2_gqa");
    let mut models: Vec<PathBuf> = ["f16", "q8_0", "q4_k_m", "q5_k_m", "q6_k"]
        .iter()
        .map(|t| dir.join(format!("qwen2_gqa-{t}.gguf")))
        .collect();
    models.push(dir.join("model.safetensors"));
    if skipped(&models) {
        return;
    }
    models.pop();
    models.push(dir);
    for model in &models {
        let (code, report) = validate(&qwen2_polyp(), model);
        assert_eq!(code, Some(0), "{}: {report}", model.display());
        assert_eq!(report["valid"], true);
        assert_eq!(report["model"]["matched"], true, "{}", model.display());
        let h = &report["model"]["hyperparameters"];
        assert_eq!((&h["n_layers"], &h["vocab"]), (&2.into(), &512.into()));
        assert_eq!(report["model"]["weights"]["tensors_unmapped"], 0);
    }
}

/// The vocabulary-only GGUF files: matched, the metadata's hyperparameters, the tokenizer built
/// with the definition's `qwen2` pre-tokenizer entry (without it: `unsupported_tokenizer`), and
/// no error but the missing tensors.
#[test]
fn qwen2_polyp_checks_the_metadata_of_the_qwen2_vocabularies() {
    let cache = root().join("fixtures/cache/tokenizer");
    let files = [
        (cache.join("qwen25/vocab.gguf"), 24, 896),
        (cache.join("ggml-vocab-qwen2.gguf"), 32, 4096),
    ];
    if skipped(&files.iter().map(|f| f.0.clone()).collect::<Vec<_>>()) {
        return;
    }
    // The definition without its pre-tokenizer entry, to show that the tokenizer is built.
    let tmp = Path::new(env!("CARGO_TARGET_TMPDIR")).join("cli-validate-qwen2");
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    let mut def: Value = serde_json::from_slice(&std::fs::read(qwen2_polyp()).unwrap()).unwrap();
    def["pipeline"]["components"]["tokenizer"]
        .as_object_mut()
        .unwrap()
        .remove("pre_tokenizers");
    let without = tmp.join("no-pre.polyp");
    std::fs::write(&without, def.to_string()).unwrap();
    for (file, layers, hidden) in &files {
        let (code, report) = validate(&qwen2_polyp(), file);
        assert_eq!(code, Some(EXIT_INVALID), "{}", file.display());
        assert_eq!(report["model"]["matched"], true, "{}", file.display());
        let h = &report["model"]["hyperparameters"];
        assert_eq!(h["n_layers"], *layers, "{}", file.display());
        assert_eq!(h["hidden"], *hidden, "{}", file.display());
        assert_eq!(h["vocab"], 151_936, "{}", file.display());
        let c = codes(&report);
        assert_eq!(c.len(), 2 + 12 * layers, "{}", file.display());
        assert!(c.iter().all(|c| *c == "missing_tensor"), "{c:?}");
        let (_, report) = validate(&without, file);
        assert!(
            codes(&report).contains(&"unsupported_tokenizer"),
            "{}: {report}",
            file.display()
        );
    }
}

/// Qwen2.5's `tokenizer.json` and `tokenizer_config.json` (the publisher's) with the tiny
/// model's `config.json` and weights: the HF tokenizer is built and the vocabulary check fails.
#[test]
fn qwen2_polyp_checks_the_vocabulary_of_qwen25s_tokenizer() {
    let tiny = root().join("fixtures/cache/llm-tiny/qwen2_gqa");
    let qwen25 = root().join("fixtures/cache/tokenizer/qwen25");
    let need = [
        tiny.join("config.json"),
        tiny.join("model.safetensors"),
        qwen25.join("tokenizer.json"),
        qwen25.join("tokenizer_config.json"),
    ];
    if skipped(&need) {
        return;
    }
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("cli-validate-qwen25-tokenizer");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    for f in &need {
        std::fs::copy(f, dir.join(f.file_name().unwrap())).unwrap();
    }
    let (code, report) = validate(&qwen2_polyp(), &dir);
    assert_eq!(code, Some(EXIT_INVALID), "{report}");
    assert_eq!(codes(&report), ["check_failed"], "{report}");
    let message = report["diagnostics"][0]["message"].as_str().unwrap();
    assert!(
        message.contains("512 rows for 151665 token ids"),
        "{message}"
    );
}
