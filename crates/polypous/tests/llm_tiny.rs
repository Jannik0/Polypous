//! The tiny LLM test models against their PyTorch f64 references (testing-strategy.md §3.13,
//! "Against a PyTorch case"; issue #150): every model (`llama_mha`, `llama_gqa`, `mistral_swa`),
//! every PyTorch case (GGUF F16, Q8_0, Q4_K_M, Q5_K_M, Q6_K and HF, with the f32 and f16 KV
//! caches the fixtures have), loaded with `Engine::load` (compute dtype `f32`, the case's cache
//! dtype) through the built-in definitions. `mistral_swa`'s GGUF files are loaded twice: through
//! `llama.polyp` (by `match`) and through `mistral.polyp` (chosen by id), both full attention
//! (polyp-format.md §9.6). `llama_gqa`'s GGUF files carry `rope_freqs.weight`, so they test the
//! `freq_factors` path (PR 157); its HF checkpoint tests `ntk_by_parts`. `qwen2_gqa` (#152) loads
//! through `qwen2.polyp` from both sources (the q/k/v biases, `rotate_half` RoPE from GGUF too)
//! with its own tokenizer's prompt ids (no BOS). `phi3_fused` (#154) loads through `phi3.polyp`,
//! and its long-context RoPE configs fail as `UnsupportedModel`. `gemma2_swa` (#153) loads through
//! `gemma2.polyp` from both sources (its GGUF files with llama.cpp's attention scale, §3.13).
//!
//! Per prompt, through `Model::run` with the KV caches given as values:
//! - the prompt as one prefill, then the reference's tokens fed one at a time (31 teacher-forced
//!   decode steps): the rows `n_prompt − 1 …` of the reference;
//! - the prompt fed one token at a time from an empty cache: the rows `0 … n_prompt − 2`, which a
//!   graph that returns the last position's logits gives only this way.
//!
//! Every logit must satisfy `|actual − expected| ≤ atol + rtol·|expected|` (f32 cache `3e-4`/`1e-4`,
//! f16 cache `2e-2`/`1e-3`); the argmax must equal the reference's where the reference's
//! top-1/top-2 gap exceeds `2·(atol + rtol·max|expected|)`. Every case prints its worst error as a
//! fraction of the tolerance, and every device a `SUMMARY` line (`--nocapture`). On `cuda:0` the
//! f32-cache cases are expected to fail through TF32 (#64, docs/status.md §4); the tolerance is
//! not loosened for it.
//!
//! The model files: `python tools/reference/fetch_fixtures.py 'llm-tiny-*'`; a model without
//! them prints `SKIPPED` and is left out (all missing: the tests pass). GPU devices run in a
//! `#[ignore = "gpu"]` test with the `vulkan` or `cuda` feature; software rasterizers (lavapipe)
//! only with `POLYPOUS_TEST_SOFTWARE_VULKAN=1`.

#![allow(clippy::unwrap_used, clippy::expect_used)] // Test code: a panic is a test failure.
#![allow(clippy::result_large_err)] // `polypous::Error` is large by design (public-api.md §2 rule 7).

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use polypous::{
    CancellationToken, ComputeDtype, DefinitionRef, DeviceInfo, Dim, Dtype, Engine, EngineConfig,
    KvCacheDtype, LoadOptions, Model, ModelSource, NamedTensor, TensorData, tensor_file,
};
use serde_json::{Value, json};

const MODELS: [&str; 6] = [
    "llama_mha",
    "llama_gqa",
    "mistral_swa",
    "qwen2_gqa",
    "phi3_fused",
    "gemma2_swa",
];

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn read_json(path: &Path) -> Value {
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

/// The prompt's ids for `model`: its own tokenizer's (`tiny.json`'s `tokenizers.<name>`, the v2
/// models) or the suite tokenizer's.
fn prompt_ids(suite: &Value, model: &str, prompt: &str) -> Vec<i64> {
    let own = suite["tokenizers"].as_object().and_then(|t| {
        t.values()
            .find(|t| t["models"].as_array().unwrap().iter().any(|m| m == model))
    });
    let ids = match own {
        Some(t) => &t["prompt_ids"][prompt],
        None => &suite["prompts"]
            .as_array()
            .unwrap()
            .iter()
            .find(|q| q["name"] == prompt)
            .unwrap()["ids"],
    };
    ids.as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_i64().unwrap())
        .collect()
}

/// The definition that `match` selects for `model`'s file (`hf`: its HF directory).
fn matched_definition(model: &str, hf: bool) -> &'static str {
    match model {
        "mistral_swa" if hf => "polypous.mistral",
        "qwen2_gqa" => "polypous.qwen2",
        "phi3_fused" => "polypous.phi3",
        "gemma2_swa" => "polypous.gemma2",
        _ => "polypous.llama",
    }
}

/// One prompt of a PyTorch case.
struct Prompt {
    name: String,
    ids: Vec<i64>,
    /// `[n_prompt + 31, vocab]`, row-major.
    logits: Vec<f32>,
    vocab: usize,
    tokens: Vec<i64>,
}

/// A PyTorch case (testing-strategy.md §3.13).
struct Case {
    model: String,
    name: String,
    /// The model file or HF directory.
    file: PathBuf,
    kv_cache: KvCacheDtype,
    atol: f64,
    rtol: f64,
    prompts: Vec<Prompt>,
}

/// Every PyTorch case of every model; a model whose files aren't fetched prints a `SKIPPED`
/// line and is left out. `None` if no model is left.
fn cases(models: &[&str]) -> Option<Vec<Case>> {
    let llm = root().join("fixtures/small/llm");
    let suite = read_json(&llm.join("tiny.json"));
    let mut out = Vec::new();
    'models: for &model in models {
        let first = out.len();
        let dir = llm.join(model);
        let mut names: Vec<String> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok()?.file_name().into_string().ok())
            .filter(|n| n.starts_with("torch_") && n.ends_with(".json"))
            .collect();
        names.sort();
        for n in names {
            let sidecar = read_json(&dir.join(&n));
            let rel = sidecar["file"].as_str().unwrap();
            let mut file = root().join("fixtures/cache").join(rel);
            if sidecar["format"] == "hf" {
                // The HF case names its weights; the model is their directory.
                file = file.parent().unwrap().to_path_buf();
            }
            let present = if file.is_dir() {
                file.join("model.safetensors").exists() && file.join("tokenizer.json").exists()
            } else {
                file.exists()
            };
            if !present {
                eprintln!(
                    "SKIPPED: {} is not fetched (python tools/reference/fetch_fixtures.py 'llm-tiny-*')",
                    file.display()
                );
                out.truncate(first);
                continue 'models;
            }
            let tensors = tensor_file::read(dir.join(n.replace(".json", ".safetensors"))).unwrap();
            let get = |name: &str| -> &TensorData {
                &tensors.iter().find(|t| t.name == name).unwrap().tensor
            };
            let mut prompts = Vec::new();
            for p in sidecar["prompts"].as_array().unwrap() {
                let name = p["name"].as_str().unwrap().to_string();
                let ids = prompt_ids(&suite, model, &name);
                assert_eq!(ids.len() as u64, p["n_prompt"].as_u64().unwrap());
                let l = get(p["logits"].as_str().unwrap());
                assert_eq!(l.dtype, Dtype::F32);
                let t = get(p["tokens"].as_str().unwrap());
                assert_eq!(t.dtype, Dtype::I64);
                prompts.push(Prompt {
                    name,
                    vocab: l.shape[1] as usize,
                    logits: f32s(&l.bytes),
                    tokens: t
                        .bytes
                        .as_chunks::<8>()
                        .0
                        .iter()
                        .map(|c| i64::from_le_bytes(*c))
                        .collect(),
                    ids,
                });
            }
            let tol = &sidecar["tolerance"];
            out.push(Case {
                model: model.to_string(),
                name: sidecar["case"].as_str().unwrap().to_string(),
                file,
                kv_cache: match sidecar["kv_cache"].as_str().unwrap() {
                    "f32" => KvCacheDtype::F32,
                    "f16" => KvCacheDtype::F16,
                    other => panic!("kv_cache {other}"),
                },
                atol: tol["atol"].as_f64().unwrap(),
                rtol: tol["rtol"].as_f64().unwrap(),
                prompts,
            });
        }
    }
    (!out.is_empty()).then_some(out)
}

fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn i64_tensor(name: &str, values: &[i64], shape: Vec<u64>) -> NamedTensor {
    NamedTensor::new(
        name,
        TensorData::new(
            Dtype::I64,
            shape,
            values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        )
        .unwrap(),
    )
}

/// The worst error of a comparison, as a fraction of the tolerance.
#[derive(Default)]
struct Worst {
    fraction: f64,
    at: Option<(usize, usize, f32, f32)>,
    failures: usize,
    argmax_failures: Vec<String>,
}

impl Worst {
    /// Compares one row of logits.
    fn row(&mut self, case: &Case, prompt: &Prompt, row: usize, actual: &[f32]) {
        let v = prompt.vocab;
        let expected = &prompt.logits[row * v..(row + 1) * v];
        assert_eq!(actual.len(), v, "row {row}");
        let mut max_abs = 0f64;
        for (col, (&a, &e)) in actual.iter().zip(expected).enumerate() {
            let allowed = case.atol + case.rtol * f64::from(e).abs();
            let d = (f64::from(a) - f64::from(e)).abs();
            let fraction = if d.is_nan() {
                f64::INFINITY
            } else {
                d / allowed
            };
            if fraction > 1.0 {
                self.failures += 1;
            }
            if fraction > self.fraction || self.at.is_none() {
                self.fraction = self.fraction.max(fraction);
                self.at = Some((row, col, a, e));
            }
            max_abs = max_abs.max(f64::from(e).abs());
        }
        // The argmax rule: only where the reference's top-1/top-2 gap is clear.
        let mut sorted: Vec<(usize, f32)> = expected.iter().copied().enumerate().collect();
        sorted.sort_by(|x, y| y.1.total_cmp(&x.1).then(x.0.cmp(&y.0)));
        let gap = f64::from(sorted[0].1) - f64::from(sorted[1].1);
        if gap > 2.0 * (case.atol + case.rtol * max_abs) {
            let got = argmax(actual);
            if got != sorted[0].0 {
                self.argmax_failures.push(format!(
                    "{} row {row}: argmax {got}, reference {} (gap {gap:.3e})",
                    prompt.name, sorted[0].0
                ));
            }
        }
    }
}

/// Argmax, ties to the lowest id.
fn argmax(values: &[f32]) -> usize {
    let mut best = 0;
    for (i, &v) in values.iter().enumerate() {
        if v > values[best] {
            best = i;
        }
    }
    best
}

/// A decoder session through `Model::run`: the KV caches as values.
struct Steps<'a> {
    model: &'a Model,
    state: Vec<NamedTensor>,
    past: i64,
}

impl<'a> Steps<'a> {
    /// Empty caches for `ctx` positions.
    fn new(model: &'a Model, ctx: u64) -> Steps<'a> {
        let state = model
            .info()
            .state
            .iter()
            .map(|s| {
                let shape: Vec<u64> = s
                    .shape
                    .iter()
                    .map(|d| match d {
                        Dim::Fixed(n) => *n,
                        Dim::Symbolic(n) if n == "batch" => 1,
                        Dim::Symbolic(n) if n == "ctx" => ctx,
                        Dim::Symbolic(n) => panic!("state dim {n}"),
                    })
                    .collect();
                let bytes =
                    vec![0u8; shape.iter().product::<u64>() as usize * s.dtype.size_bytes()];
                NamedTensor::new(
                    s.name.clone(),
                    TensorData::new(s.dtype, shape, bytes).unwrap(),
                )
            })
            .collect();
        Steps {
            model,
            state,
            past: 0,
        }
    }

    /// Feeds `ids`; the logits of the last position.
    fn feed(&mut self, ids: &[i64]) -> Vec<f32> {
        let inputs = vec![
            i64_tensor("tokens", ids, vec![1, ids.len() as u64]),
            i64_tensor("past", &[self.past], vec![1]),
        ];
        let out = self
            .model
            .run(
                inputs,
                std::mem::take(&mut self.state),
                &CancellationToken::new(),
            )
            .unwrap_or_else(|e| panic!("run: {}", e.message));
        let logits = out.output("logits").unwrap();
        assert_eq!(logits.dtype, Dtype::F32);
        assert_eq!(&logits.shape[..2], &[1, 1]);
        let logits = f32s(&logits.bytes);
        self.state = out.state;
        self.past += ids.len() as i64;
        logits
    }
}

/// Runs one case on one device with one definition; `Ok(line)` or `Err(line)`.
fn run_case(
    engine: &Engine,
    device: &DeviceInfo,
    case: &Case,
    definition: Option<&str>,
) -> Result<String, String> {
    let mut options = LoadOptions::default();
    options.device = Some(device.id);
    options.compute_dtype = ComputeDtype::F32;
    options.kv_cache_dtype = case.kv_cache;
    options.definition = definition.map(DefinitionRef::id);
    let label = format!(
        "{} {} {} via {}",
        device.id,
        case.model,
        case.name,
        definition.unwrap_or("match")
    );
    let model = engine
        .load(
            ModelSource::path(&case.file),
            options,
            &CancellationToken::new(),
            |_| {},
        )
        .map_err(|e| format!("FAILED {label}: the load failed: {}", e.message))?;
    let info = model.info();
    let want = definition.unwrap_or(matched_definition(&case.model, case.file.is_dir()));
    assert_eq!(info.definition.as_ref().unwrap().id, want, "{label}");
    let mut worst = Worst::default();
    for prompt in &case.prompts {
        let n = prompt.ids.len();
        let ctx = (n + prompt.tokens.len() - 1) as u64;
        // Prefill, then teacher-forced decode steps.
        let mut steps = Steps::new(&model, ctx);
        let logits = steps.feed(&prompt.ids);
        worst.row(case, prompt, n - 1, &logits);
        for k in 0..prompt.tokens.len() - 1 {
            let logits = steps.feed(&prompt.tokens[k..=k]);
            worst.row(case, prompt, n + k, &logits);
        }
        // The prompt one token at a time: the rows before the last prompt position.
        let mut steps = Steps::new(&model, ctx);
        for (i, id) in prompt.ids[..n - 1].iter().enumerate() {
            let logits = steps.feed(std::slice::from_ref(id));
            worst.row(case, prompt, i, &logits);
        }
    }
    model.close();
    let (row, col, a, e) = worst.at.unwrap();
    let line = format!(
        "{label}: worst {:.3} of the tolerance (row {row}, id {col}: {a} vs {e}), {} logits over, {} argmax mismatches",
        worst.fraction,
        worst.failures,
        worst.argmax_failures.len()
    );
    if worst.failures == 0 && worst.argmax_failures.is_empty() {
        Ok(format!("ok {line}"))
    } else {
        // The same attribution as the `llm` tests (tests/common/llm.rs): `cuda:0`'s f32 matmuls
        // run on TF32 (#64).
        let attribution = if device.backend == polypous::BackendKind::Cuda {
            " (cuda: f32 matmuls on TF32, #64)"
        } else {
            ""
        };
        Err(format!(
            "FAILED {line}{attribution}\n  {}",
            worst.argmax_failures.join("\n  ")
        ))
    }
}

/// Every case on every device; prints each case and a `SUMMARY` line per device, and fails with
/// the failed cases.
fn run_all(engine: &Engine, devices: &[DeviceInfo], models: &[&str]) {
    let Some(cases) = cases(models) else { return };
    let mut failures = Vec::new();
    for device in devices {
        let (mut passed, mut failed) = (0, 0);
        let mut log = String::new();
        for case in &cases {
            let mut defs = vec![None];
            if case.model == "mistral_swa" && !case.file.is_dir() {
                defs.push(Some("polypous.mistral"));
            }
            for def in defs {
                match run_case(engine, device, case, def) {
                    Ok(line) => {
                        passed += 1;
                        let _ = writeln!(log, "{line}");
                    }
                    Err(line) => {
                        failed += 1;
                        let _ = writeln!(log, "{line}");
                        failures.push(line);
                    }
                }
            }
        }
        let _ = writeln!(
            log,
            "SUMMARY llm_tiny {} {}: {passed} passed, {failed} failed",
            models.join(","),
            device.id
        );
        eprint!("{log}");
    }
    assert!(
        failures.is_empty(),
        "{} case(s) failed:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

/// An engine whose only device is an available CPU. No probe runs.
fn cpu_engine() -> Engine {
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
    Engine::new(EngineConfig::from_json(&config.to_string()).unwrap()).unwrap()
}

#[test]
fn llama_mha_matches_pytorch_on_the_cpu() {
    let engine = cpu_engine();
    run_all(&engine, &engine.devices(), &MODELS[0..1]);
}

#[test]
fn llama_gqa_matches_pytorch_on_the_cpu() {
    let engine = cpu_engine();
    run_all(&engine, &engine.devices(), &MODELS[1..2]);
}

#[test]
fn mistral_swa_matches_pytorch_on_the_cpu() {
    let engine = cpu_engine();
    run_all(&engine, &engine.devices(), &MODELS[2..3]);
}

#[test]
fn qwen2_gqa_matches_pytorch_on_the_cpu() {
    let engine = cpu_engine();
    run_all(&engine, &engine.devices(), &MODELS[3..4]);
}

#[test]
fn phi3_fused_matches_pytorch_on_the_cpu() {
    let engine = cpu_engine();
    run_all(&engine, &engine.devices(), &MODELS[4..5]);
}

#[test]
fn gemma2_swa_matches_pytorch_on_the_cpu() {
    let engine = cpu_engine();
    run_all(&engine, &engine.devices(), &MODELS[5..6]);
}

/// #129 D7: `phi3_fused`'s HF directory with `config_longrope.json` or `config_su.json`
/// (long-context RoPE, testing-strategy.md §3.13) as its `config.json` fails to load as
/// `UnsupportedModel`, with a message that names the RoPE scaling type (`phi3.polyp`'s `checks`,
/// polyp-format.md §9.6).
#[test]
fn phi3_long_rope_configs_are_unsupported() {
    let src = root().join("fixtures/cache/llm-tiny/phi3_fused");
    if !src.join("model.safetensors").exists() {
        eprintln!(
            "SKIPPED: {} is not fetched (python tools/reference/fetch_fixtures.py 'llm-tiny-*')",
            src.display()
        );
        return;
    }
    let engine = cpu_engine();
    for (config, kind) in [
        ("config_longrope.json", "longrope"),
        ("config_su.json", "su"),
    ] {
        let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("llm-tiny-phi3-{kind}"));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        for f in [
            "model.safetensors",
            "tokenizer.json",
            "tokenizer_config.json",
        ] {
            std::fs::copy(src.join(f), dir.join(f)).unwrap();
        }
        std::fs::copy(
            root().join("fixtures/small/llm/phi3_fused").join(config),
            dir.join("config.json"),
        )
        .unwrap();
        let e = engine
            .load(
                ModelSource::path(&dir),
                LoadOptions::default(),
                &CancellationToken::new(),
                |_| {},
            )
            .map(|_| ())
            .unwrap_err();
        assert_eq!(
            e.kind,
            polypous::ErrorKind::UnsupportedModel,
            "{config}: {}",
            e.message
        );
        assert!(
            e.message.contains(&format!("RoPE scaling type '{kind}'")),
            "{config}: {}",
            e.message
        );
        eprintln!("{config}: {}", e.message);
    }
}

/// Every case on every available GPU device. Software rasterizers are probed only with
/// `POLYPOUS_TEST_SOFTWARE_VULKAN=1` (the CI lavapipe job sets it).
#[cfg(any(feature = "vulkan", feature = "cuda", feature = "metal"))]
#[test]
#[ignore = "gpu"]
fn tiny_models_match_pytorch_on_gpus() {
    if cases(&MODELS).is_none() {
        return;
    }
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("llm-tiny-gpu");
    let _ = std::fs::remove_dir_all(&dir);
    let mut config = EngineConfig::default();
    config.software_rasterizers =
        std::env::var("POLYPOUS_TEST_SOFTWARE_VULKAN").is_ok_and(|v| v == "1");
    config.probe_cache_dir = Some(dir.join("probe-cache"));
    let engine = Engine::new(config).unwrap();
    let devices: Vec<DeviceInfo> = engine
        .devices()
        .into_iter()
        .filter(|d| d.backend != polypous::BackendKind::Cpu)
        .filter(|d| {
            let available = d.status.is_available();
            if !available {
                eprintln!("SKIP device {}: {:?}", d.id, d.status);
            }
            available
        })
        .collect();
    assert!(!devices.is_empty(), "no available GPU device");
    run_all(&engine, &devices, &MODELS);
}
