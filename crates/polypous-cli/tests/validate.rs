//! `polyp validate` end to end: runs the built binary (public-api.md §1.5, "CLI").
//!
//! Synthetic HF directories are written with `polypous::tensor_file`. The tiny LLM fixtures
//! (`python tools/reference/fetch_fixtures.py 'llm-tiny-*'`) are used when fetched.

#![allow(clippy::unwrap_used, clippy::expect_used)] // Test code: a panic is a test failure.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use polypous::{Dtype, NamedTensor, TensorData, tensor_file};
use serde_json::{Value, json};

const EXIT_ERROR: i32 = 1;
const EXIT_USAGE: i32 = 2;
const EXIT_INVALID: i32 = 3;

fn llama_polyp() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../polyps/llama.polyp")
}

fn dir(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("cli-validate-{name}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn polyp(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_polyp"))
        .args(args)
        .env_remove("RUST_LOG")
        .output()
        .expect("polyp runs")
}

fn stdout(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).into_owned()
}

fn stderr(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

/// A minimal definition (one linear layer sized by `config.json`) and an HF directory for it.
fn minimal(name: &str, hidden: u64) -> (PathBuf, PathBuf) {
    let d = dir(name);
    let def = json!({
        "format": "polypous.polyp", "format_version": 1,
        "id": "test.min", "version": "1.0.0", "name": "Minimal",
        "requires": { "polypous": ">=0.0.0", "opsets": { "core": 1, "nn": 1 } },
        "match": [ { "source": "hf", "config": { "model_type": "tiny" } } ],
        "hyperparameters": { "hidden": { "type": "int", "from": { "hf": "hidden_size" } } },
        "checks": [ { "expr": "hidden % 2 == 0", "message": "hidden ${hidden} is odd" } ],
        "graphs": { "g": {
            "format": "polypous.graph", "format_version": 1, "opsets": { "core": 1, "nn": 1 },
            "dims": { "batch": {} },
            "inputs": [ { "name": "x", "dtype": "float", "shape": ["batch", "${hidden}"] } ],
            "outputs": [ { "name": "y", "value": "fc" } ],
            "params": [ { "name": "fc.weight", "dtype": "float", "shape": ["${hidden}", "${hidden}"] } ],
            "nodes": [ { "id": "fc", "op": "nn.linear", "inputs": { "x": "x" }, "params": { "weight": "fc.weight" } } ]
        } },
        "weights": { "g": { "rules": [ { "param": "fc.weight", "hf": "w" } ] } },
        "pipeline": { "task": "graph", "graph": "g" }
    });
    let file = d.join("min.polyp");
    std::fs::write(&file, def.to_string()).unwrap();
    let model = d.join("model");
    std::fs::create_dir_all(&model).unwrap();
    std::fs::write(
        model.join("config.json"),
        json!({ "model_type": "tiny", "hidden_size": hidden }).to_string(),
    )
    .unwrap();
    // Always [4, 4]: a model with another `hidden_size` doesn't fit.
    let w = TensorData::new(Dtype::F32, vec![4, 4], vec![0; 64]).unwrap();
    tensor_file::write(model.join("model.safetensors"), &[NamedTensor::new("w", w)]).unwrap();
    (file, model)
}

#[test]
fn a_valid_definition() {
    let out = polyp(&["validate", llama_polyp().to_str().unwrap()]);
    assert_eq!(out.status.code(), Some(0), "{}", stderr(&out));
    assert_eq!(stdout(&out), "valid (0 errors, 0 warnings)\n");
    let out = polyp(&["validate", llama_polyp().to_str().unwrap(), "--json"]);
    assert_eq!(out.status.code(), Some(0));
    let report: Value = serde_json::from_str(&stdout(&out)).unwrap();
    assert_eq!(report["valid"], true);
    assert_eq!(
        report["definition"],
        json!({ "id": "polypous.llama", "version": "1.0.0" })
    );
    assert_eq!(report["model"], Value::Null);
}

#[test]
fn an_invalid_definition_lists_every_diagnostic() {
    let d = dir("invalid");
    let file = d.join("bad.polyp");
    let text = std::fs::read_to_string(llama_polyp())
        .unwrap()
        .replace("\"${hidden // n_heads}\"", "\"${hidden / n_heads}\"")
        .replace("\"version\": \"1.0.0\"", "\"version\": \"1.0\"");
    std::fs::write(&file, text).unwrap();
    let out = polyp(&["validate", file.to_str().unwrap()]);
    assert_eq!(out.status.code(), Some(EXIT_INVALID), "{}", stderr(&out));
    let text = stdout(&out);
    assert!(text.contains("error invalid_version /version: "), "{text}");
    assert!(
        text.contains("error type_mismatch /hyperparameters/head_dim/default: "),
        "{text}"
    );
    assert!(text.ends_with("invalid (2 errors, 0 warnings)\n"), "{text}");
    let out = polyp(&["validate", file.to_str().unwrap(), "--json"]);
    assert_eq!(out.status.code(), Some(EXIT_INVALID));
    let report: Value = serde_json::from_str(&stdout(&out)).unwrap();
    assert_eq!(report["valid"], false);
    assert_eq!(report["diagnostics"].as_array().unwrap().len(), 2);
    assert_eq!(report["diagnostics"][0]["graph"], Value::Null);
}

#[test]
fn with_weights() {
    let (file, model) = minimal("weights", 4);
    let out = polyp(&[
        "validate",
        file.to_str().unwrap(),
        "--weights",
        model.to_str().unwrap(),
    ]);
    assert_eq!(
        out.status.code(),
        Some(0),
        "{}{}",
        stdout(&out),
        stderr(&out)
    );
    let text = stdout(&out);
    assert!(
        text.contains("definition: test.min 1.0.0 (model hf "),
        "{text}"
    );
    assert!(text.contains("  hidden = 4\n"), "{text}");
    assert!(text.contains("graph g: 1 params, 1 nodes\n"), "{text}");
    assert!(
        text.contains("weights: 1 tensors mapped, 0 unmapped, 64 bytes (f32 64)\n"),
        "{text}"
    );
    let out = polyp(&[
        "validate",
        file.to_str().unwrap(),
        "--weights",
        model.to_str().unwrap(),
        "--json",
    ]);
    let report: Value = serde_json::from_str(&stdout(&out)).unwrap();
    assert_eq!(report["model"]["matched"], true);
    assert_eq!(report["model"]["source"]["format"], "hf");
    assert_eq!(report["model"]["hyperparameters"], json!({ "hidden": 4 }));
    assert_eq!(
        report["model"]["graphs"],
        json!([{ "name": "g", "params": 1, "nodes": 1 }])
    );
    assert_eq!(
        report["model"]["weights"],
        json!({ "tensors_mapped": 1, "tensors_unmapped": 0, "bytes_by_storage": { "f32": 64 }, "dequantized": [] })
    );
    // The model doesn't fit: the checks and the weight shape fail; exit code 3.
    let (file, model) = minimal("weights-odd", 3);
    let out = polyp(&[
        "validate",
        file.to_str().unwrap(),
        "--weights",
        model.to_str().unwrap(),
    ]);
    assert_eq!(out.status.code(), Some(EXIT_INVALID), "{}", stdout(&out));
    assert!(
        stdout(&out).contains("error check_failed /checks/0: hidden 3 is odd"),
        "{}",
        stdout(&out)
    );
}

#[test]
fn errors_and_usage() {
    let out = polyp(&["validate", "/nonexistent/x.polyp"]);
    assert_eq!(out.status.code(), Some(EXIT_ERROR));
    assert!(
        stderr(&out).starts_with("error: Could not read the definition"),
        "{}",
        stderr(&out)
    );
    let out = polyp(&["validate", "/nonexistent/x.polyp", "--json"]);
    assert_eq!(out.status.code(), Some(EXIT_ERROR));
    let e: Value = serde_json::from_str(stderr(&out).trim()).unwrap();
    assert_eq!(e["kind"], "io");
    assert_eq!(e["context"]["operation"], "polyp_validate");
    // A model file of an unknown format.
    let d = dir("unknown-format");
    let model = d.join("model.bin");
    std::fs::write(&model, b"not a model").unwrap();
    let out = polyp(&[
        "validate",
        llama_polyp().to_str().unwrap(),
        "--weights",
        model.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(out.status.code(), Some(EXIT_ERROR));
    let e: Value = serde_json::from_str(stderr(&out).trim()).unwrap();
    assert_eq!(e["kind"], "unsupported_model");
    for args in [
        &["validate"][..],
        &["validate", "a", "b"],
        &["validate", "a", "--compute-dtype", "f8"],
    ] {
        assert_eq!(polyp(args).status.code(), Some(EXIT_USAGE), "{args:?}");
    }
}

#[test]
fn tiny_models_when_fetched() {
    let cache =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/cache/llm-tiny/llama_gqa");
    let gguf = cache.join("llama_gqa-q4_k_m.gguf");
    if !gguf.exists() || !cache.join("model.safetensors").exists() {
        eprintln!(
            "SKIPPED: fixtures/cache/llm-tiny not fetched (python tools/reference/fetch_fixtures.py 'llm-tiny-*')"
        );
        return;
    }
    let out = polyp(&[
        "validate",
        llama_polyp().to_str().unwrap(),
        "--weights",
        gguf.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(out.status.code(), Some(0), "{}", stdout(&out));
    let report: Value = serde_json::from_str(&stdout(&out)).unwrap();
    assert_eq!(report["model"]["graphs"][0]["params"], 32);
    assert_eq!(report["model"]["weights"]["tensors_mapped"], 30);
    let out = polyp(&[
        "validate",
        llama_polyp().to_str().unwrap(),
        "--weights",
        cache.to_str().unwrap(),
    ]);
    assert_eq!(out.status.code(), Some(0), "{}", stdout(&out));
    assert!(
        stdout(&out).contains("rope_type = llama3"),
        "{}",
        stdout(&out)
    );
}

/// Both shipped definitions (`polyps/llama.polyp`, `polyps/mistral.polyp`) pass `polyp validate`
/// without `--weights`, and with `--weights` on every tiny model file that loads through them:
/// `llama.polyp` with every GGUF file and the Llama HF checkpoints, `mistral.polyp` with
/// `mistral_swa`'s HF checkpoint (matched) and its GGUF files (chosen explicitly: valid with a
/// `not_matched` warning, polyp-format.md §9.6).
#[test]
fn both_definitions_validate_on_the_tiny_models() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let llama = root.join("polyps/llama.polyp");
    let mistral = root.join("polyps/mistral.polyp");
    for def in [&llama, &mistral] {
        let out = polyp(&["validate", def.to_str().unwrap()]);
        assert_eq!(out.status.code(), Some(0), "{}", stdout(&out));
    }
    let cache = root.join("fixtures/cache/llm-tiny");
    let models = ["llama_mha", "llama_gqa", "mistral_swa"];
    let types = ["f16", "q8_0", "q4_k_m", "q5_k_m", "q6_k"];
    let mut runs: Vec<(&PathBuf, PathBuf, bool)> = Vec::new();
    for m in models {
        for t in types {
            let f = cache.join(m).join(format!("{m}-{t}.gguf"));
            runs.push((&llama, f.clone(), true));
            if m == "mistral_swa" {
                runs.push((&mistral, f, false));
            }
        }
        let dir = cache.join(m);
        runs.push((
            if m == "mistral_swa" { &mistral } else { &llama },
            dir,
            true,
        ));
    }
    if runs
        .iter()
        .any(|(_, p, _)| !p.exists() || (p.is_dir() && !p.join("model.safetensors").exists()))
    {
        eprintln!(
            "SKIPPED: fixtures/cache/llm-tiny not fetched (python tools/reference/fetch_fixtures.py 'llm-tiny-*')"
        );
        return;
    }
    for (def, model, matched) in &runs {
        let out = polyp(&[
            "validate",
            def.to_str().unwrap(),
            "--weights",
            model.to_str().unwrap(),
            "--json",
        ]);
        assert_eq!(
            out.status.code(),
            Some(0),
            "{} {}: {}",
            def.display(),
            model.display(),
            stdout(&out)
        );
        let report: Value = serde_json::from_str(&stdout(&out)).unwrap();
        assert_eq!(report["valid"], true);
        assert_eq!(report["model"]["matched"], *matched, "{}", model.display());
    }
}

/// `polyps/phi3.polyp` passes `polyp validate` without `--weights`, and with `--weights` on the
/// tiny Phi-3 model `phi3_fused` (#154): its HF directory and every GGUF file, all matched; and
/// `config_longrope.json` as the HF directory's `config.json` is invalid (exit 3), with the
/// definition's check naming the RoPE scaling type (#129 D7).
#[test]
fn phi3_validates_on_its_tiny_model() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let phi3 = root.join("polyps/phi3.polyp");
    let out = polyp(&["validate", phi3.to_str().unwrap()]);
    assert_eq!(out.status.code(), Some(0), "{}", stdout(&out));
    let model = root.join("fixtures/cache/llm-tiny/phi3_fused");
    let mut runs: Vec<PathBuf> = ["f16", "q8_0", "q4_k_m", "q5_k_m", "q6_k"]
        .iter()
        .map(|t| model.join(format!("phi3_fused-{t}.gguf")))
        .collect();
    runs.push(model.clone());
    if runs
        .iter()
        .any(|p| !p.exists() || (p.is_dir() && !p.join("model.safetensors").exists()))
    {
        eprintln!(
            "SKIPPED: phi3_fused is not fetched (python tools/reference/fetch_fixtures.py 'llm-tiny-*')"
        );
        return;
    }
    for m in &runs {
        let out = polyp(&[
            "validate",
            phi3.to_str().unwrap(),
            "--weights",
            m.to_str().unwrap(),
            "--json",
        ]);
        assert_eq!(
            out.status.code(),
            Some(0),
            "{}: {}",
            m.display(),
            stdout(&out)
        );
        let report: Value = serde_json::from_str(&stdout(&out)).unwrap();
        assert_eq!(report["valid"], true, "{}", m.display());
        assert_eq!(report["model"]["matched"], true, "{}", m.display());
    }
    let d = dir("phi3-longrope");
    for f in [
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
    ] {
        std::fs::copy(model.join(f), d.join(f)).unwrap();
    }
    std::fs::copy(
        root.join("fixtures/small/llm/phi3_fused/config_longrope.json"),
        d.join("config.json"),
    )
    .unwrap();
    let out = polyp(&[
        "validate",
        phi3.to_str().unwrap(),
        "--weights",
        d.to_str().unwrap(),
    ]);
    assert_eq!(out.status.code(), Some(EXIT_INVALID), "{}", stdout(&out));
    assert!(
        stdout(&out).contains("check_failed")
            && stdout(&out).contains("RoPE scaling type 'longrope'"),
        "{}",
        stdout(&out)
    );
}

/// `polyps/gemma2.polyp` passes `polyp validate` without `--weights`, and with `--weights` on
/// `gemma2_swa`'s HF checkpoint and every GGUF file (all matched), with the attention scale's
/// `query_pre_attn_scalar` per source: 96 from `config.json`, `key_length` 128 for GGUF (llama.cpp's
/// rule, polyp-format.md §9.6). Skipped on its own when its files (release `fixtures-llm-tiny-v2`)
/// are missing.
#[test]
fn gemma2_validates_on_its_tiny_model() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let def = root.join("polyps/gemma2.polyp");
    let out = polyp(&["validate", def.to_str().unwrap()]);
    assert_eq!(out.status.code(), Some(0), "{}", stdout(&out));
    let dir = root.join("fixtures/cache/llm-tiny/gemma2_swa");
    let mut models: Vec<PathBuf> = ["f16", "q8_0", "q4_k_m", "q5_k_m", "q6_k"]
        .iter()
        .map(|t| dir.join(format!("gemma2_swa-{t}.gguf")))
        .collect();
    models.push(dir.clone());
    if !models[..5].iter().all(|p| p.is_file()) || !dir.join("model.safetensors").exists() {
        eprintln!(
            "SKIPPED: gemma2_swa not fetched (python tools/reference/fetch_fixtures.py 'llm-tiny-*')"
        );
        return;
    }
    for model in &models {
        let args = [
            "validate",
            def.to_str().unwrap(),
            "--weights",
            model.to_str().unwrap(),
        ];
        let out = polyp(&[&args[..], &["--json"]].concat());
        assert_eq!(
            out.status.code(),
            Some(0),
            "{}: {}",
            model.display(),
            stdout(&out)
        );
        let report: Value = serde_json::from_str(&stdout(&out)).unwrap();
        assert_eq!(report["valid"], true);
        assert_eq!(report["model"]["matched"], true, "{}", model.display());
        let text = stdout(&polyp(&args));
        let scalar = if model.is_dir() { "96" } else { "128" };
        assert!(
            text.contains(&format!("query_pre_attn_scalar = {scalar}")),
            "{}: {text}",
            model.display()
        );
    }
}
