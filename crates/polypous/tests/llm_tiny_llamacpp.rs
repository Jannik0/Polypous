//! The tiny LLM test models against their llama.cpp references (testing-strategy.md §3.13,
//! "Against a llama.cpp case"; issue #150 part B): every model (`llama_mha`, `llama_gqa`,
//! `mistral_swa`, `qwen2_gqa` through `qwen2.polyp`, #152, and `phi3_fused` through `phi3.polyp`,
//! #154, `gemma2_swa` through `gemma2.polyp`, #153) and every llama.cpp case (GGUF F16, Q8_0,
//! Q4_K_M, Q5_K_M, Q6_K), loaded with
//! `Engine::load` (compute dtype `f32`, f16 KV cache, the definition by `match`). The references
//! are committed (`fixtures/small/llm/<model>/llamacpp_<format>.*`); llama.cpp doesn't run here.
//!
//! Per prompt:
//! - the prompt request's tokens (`TextGeneration::render_prompt`) equal `tiny.json`'s ids (the
//!   model's own tokenizer's for the v2 models: `qwen2_gqa`'s have no BOS);
//! - greedy decoding from the prompt through `TextSession::generate` (`temperature: 0`,
//!   `max_tokens: 32`): the first `robust_tokens` tokens equal the reference's `tokens`. The
//!   llama.cpp program decodes 32 tokens without stopping at an end-of-generation id, and the tiny
//!   models' vocabulary has `</s>` (id 1, an EOG id) among its greedy tokens (`llama_mha`'s F16
//!   `short` prompt, step 5). Where `generate` stops at an EOG id, that id is compared with the
//!   reference's token at that step, and the greedy decoding continues from there through
//!   `Model::run` (the graph statelessly, the f16 caches as values) up to `robust_tokens`;
//! - the first step's logits (`Model::run` on the prompt from empty caches) have cosine
//!   similarity ≥ `cosine_min` with the reference's `logits`;
//! - where `compare_top_k` is set, the same top-5 ids in the same order (ties to the lowest id).
//!
//! With the F16 rule `robust_tokens` is 32, and the test asserts that for every prompt of every
//! model (testing-strategy.md §3.13). Every case prints a line, every device a `SUMMARY` line
//! (`--nocapture`). The model files: `python tools/reference/fetch_fixtures.py 'llm-tiny-*'`; a
//! model without them prints `SKIPPED` and is left out (all missing: the tests pass). GPU devices
//! run in a `#[ignore = "gpu"]` test with the `vulkan` or `cuda` feature; software rasterizers
//! (lavapipe) only with `POLYPOUS_TEST_SOFTWARE_VULKAN=1`.

#![allow(clippy::unwrap_used, clippy::expect_used)] // Test code: a panic is a test failure.
#![allow(clippy::result_large_err)] // `polypous::Error` is large by design (public-api.md §2 rule 7).

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use polypous::text::{FinishReason, StopReason};
use polypous::{
    CancellationToken, ComputeDtype, DeviceInfo, Dim, Dtype, Engine, EngineConfig, KvCacheDtype,
    LoadOptions, Model, ModelSource, NamedTensor, TensorData, TextRequest, TextSessionOptions,
    tensor_file,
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
/// models) or the suite tokenizer's (`q`, the prompt's entry of `prompts`).
fn prompt_ids(suite: &Value, model: &str, q: &Value) -> Vec<u32> {
    let own = suite["tokenizers"].as_object().and_then(|t| {
        t.values()
            .find(|t| t["models"].as_array().unwrap().iter().any(|m| m == model))
    });
    let ids = match own {
        Some(t) => &t["prompt_ids"][q["name"].as_str().unwrap()],
        None => &q["ids"],
    };
    ids.as_array()
        .unwrap()
        .iter()
        .map(|v| u32::try_from(v.as_u64().unwrap()).unwrap())
        .collect()
}

/// One prompt of a llama.cpp case.
struct Prompt {
    name: String,
    text: String,
    ids: Vec<u32>,
    /// The first step's logits, `[vocab]`.
    logits: Vec<f32>,
    tokens: Vec<u32>,
    robust_tokens: usize,
    compare_top_k: bool,
}

/// A llama.cpp case (testing-strategy.md §3.13).
struct Case {
    model: String,
    name: String,
    file: PathBuf,
    /// `rule.cosine_min`.
    cosine_min: f64,
    /// `rule.top_k`.
    top_k: usize,
    /// Whether the rule is the F16 one (all 32 tokens asserted).
    all_tokens: bool,
    prompts: Vec<Prompt>,
}

fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

/// Every llama.cpp case of `models`; a model whose files aren't fetched prints a `SKIPPED` line
/// and is left out. `None` if no model is left.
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
            .filter(|n| n.starts_with("llamacpp_") && n.ends_with(".json"))
            .collect();
        names.sort();
        assert_eq!(names.len(), 5, "{model}: the five GGUF formats");
        for n in names {
            let sidecar = read_json(&dir.join(&n));
            assert_eq!(sidecar["kv_cache"], "f16");
            assert_eq!(sidecar["compute_dtype"], "f32");
            let file = root()
                .join("fixtures/cache")
                .join(sidecar["file"].as_str().unwrap());
            if !file.exists() {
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
            let rule = &sidecar["rule"];
            let mut prompts = Vec::new();
            for p in sidecar["prompts"].as_array().unwrap() {
                let name = p["name"].as_str().unwrap().to_string();
                let q = suite["prompts"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|q| q["name"] == name.as_str())
                    .unwrap();
                let ids = prompt_ids(&suite, model, q);
                assert_eq!(ids.len() as u64, p["n_prompt"].as_u64().unwrap());
                let l = get(p["logits"].as_str().unwrap());
                assert_eq!((l.dtype, l.shape.len()), (Dtype::F32, 1));
                let t = get(p["tokens"].as_str().unwrap());
                assert_eq!(t.dtype, Dtype::I64);
                prompts.push(Prompt {
                    name,
                    text: q["text"].as_str().unwrap().to_string(),
                    ids,
                    logits: f32s(&l.bytes),
                    tokens: t
                        .bytes
                        .as_chunks::<8>()
                        .0
                        .iter()
                        .map(|c| u32::try_from(i64::from_le_bytes(*c)).unwrap())
                        .collect(),
                    robust_tokens: usize::try_from(p["robust_tokens"].as_u64().unwrap()).unwrap(),
                    compare_top_k: p["compare_top_k"].as_bool().unwrap(),
                });
            }
            let all_tokens = sidecar["format"] == "f16";
            if all_tokens {
                // testing-strategy.md §3.13: every prompt passes the F16 rule on every model.
                for p in &prompts {
                    assert_eq!(p.robust_tokens, 32, "{model} {n} {}", p.name);
                }
            }
            out.push(Case {
                model: model.to_string(),
                name: sidecar["case"].as_str().unwrap().to_string(),
                file,
                cosine_min: rule["cosine_min"].as_f64().unwrap(),
                top_k: usize::try_from(rule["top_k"].as_u64().unwrap()).unwrap(),
                all_tokens,
                prompts,
            });
        }
    }
    (!out.is_empty()).then_some(out)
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

/// The `k` largest ids, in order (ties to the lowest id).
fn top_k(values: &[f32], k: usize) -> Vec<usize> {
    let mut ids: Vec<usize> = (0..values.len()).collect();
    ids.sort_by(|&a, &b| values[b].total_cmp(&values[a]).then(a.cmp(&b)));
    ids.truncate(k);
    ids
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let (mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64);
    for (&x, &y) in a.iter().zip(b) {
        let (x, y) = (f64::from(x), f64::from(y));
        ab += x * y;
        aa += x * x;
        bb += y * y;
    }
    ab / (aa.sqrt() * bb.sqrt())
}

/// The model's graph through `Model::run`, the KV caches as values.
struct Steps<'a> {
    model: &'a Model,
    state: Vec<NamedTensor>,
    past: i64,
}

impl<'a> Steps<'a> {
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
    fn feed(&mut self, ids: &[u32]) -> Result<Vec<f32>, String> {
        let tokens: Vec<u8> = ids
            .iter()
            .flat_map(|&v| i64::from(v).to_le_bytes())
            .collect();
        let inputs = vec![
            NamedTensor::new(
                "tokens",
                TensorData::new(Dtype::I64, vec![1, ids.len() as u64], tokens).unwrap(),
            ),
            NamedTensor::new(
                "past",
                TensorData::new(Dtype::I64, vec![1], self.past.to_le_bytes().to_vec()).unwrap(),
            ),
        ];
        let out = self
            .model
            .run(
                inputs,
                std::mem::take(&mut self.state),
                &CancellationToken::new(),
            )
            .map_err(|e| format!("run: {}", e.message))?;
        let logits = out.output("logits").unwrap();
        assert_eq!(logits.dtype, Dtype::F32);
        let logits = f32s(&logits.bytes);
        self.state = out.state;
        self.past += ids.len() as i64;
        Ok(logits)
    }
}

/// Runs one case on one device; `Ok(line)` or `Err(line)`.
fn run_case(engine: &Engine, device: &DeviceInfo, case: &Case) -> Result<String, String> {
    let mut options = LoadOptions::default();
    options.device = Some(device.id);
    options.compute_dtype = ComputeDtype::F32;
    options.kv_cache_dtype = KvCacheDtype::F16;
    let label = format!("{} {} {}", device.id, case.model, case.name);
    let model = engine
        .load(
            ModelSource::path(&case.file),
            options,
            &CancellationToken::new(),
            |_| {},
        )
        .map_err(|e| format!("FAILED {label}: the load failed: {}", e.message))?;
    let chat = model
        .text_generation()
        .map_err(|e| format!("FAILED {label}: {}", e.message))?;
    let mut problems = Vec::new();
    let mut worst_cosine = 1f64;
    let mut compared = 0;
    let mut via_run = 0;
    for p in &case.prompts {
        let request = || {
            let mut r = TextRequest::prompt(&p.text);
            r.temperature = Some(0.0);
            r.max_tokens = Some(Some(32));
            r
        };
        let rendered = chat
            .render_prompt(&request())
            .map_err(|e| format!("FAILED {label}: {}", e.message))?;
        if rendered.tokens != p.ids {
            problems.push(format!("{}: prompt tokens {:?}", p.name, rendered.tokens));
            continue;
        }
        let ctx = (p.ids.len() + 32) as u64;
        // Greedy decoding through the session.
        let session = chat
            .new_session(TextSessionOptions {
                max_context: Some(ctx),
                ..TextSessionOptions::default()
            })
            .map_err(|e| format!("FAILED {label}: {}", e.message))?;
        assert_eq!(session.info().kv_cache_dtype, "f16");
        let result = session
            .generate(request(), &CancellationToken::new(), |_| {})
            .map_err(|e| format!("FAILED {label}: {}", e.message))?;
        let mut tokens = result.tokens.clone();
        if let (FinishReason::Stop, Some(StopReason::Eog { token })) =
            (result.finish_reason, &result.stop)
        {
            tokens.push(*token);
        }
        // Past an EOG id: the greedy decoding continues through `Model::run`.
        if tokens.len() < p.robust_tokens && tokens.len() == result.tokens.len() + 1 {
            let mut steps = Steps::new(&model, ctx);
            let mut fed = p.ids.clone();
            fed.extend(&tokens);
            let mut logits = steps
                .feed(&fed)
                .map_err(|e| format!("FAILED {label}: {e}"))?;
            while tokens.len() < p.robust_tokens {
                let t = u32::try_from(argmax(&logits)).unwrap();
                tokens.push(t);
                logits = steps
                    .feed(&[t])
                    .map_err(|e| format!("FAILED {label}: {e}"))?;
            }
        }
        let n = p.robust_tokens;
        let got = &tokens[..n.min(tokens.len())];
        if got != &p.tokens[..n] {
            let at = got
                .iter()
                .zip(&p.tokens)
                .position(|(a, b)| a != b)
                .unwrap_or(got.len());
            problems.push(format!(
                "{}: token {at} differs (got {:?}, reference {:?}, {} of {n} compared)",
                p.name,
                got.get(at),
                p.tokens.get(at),
                got.len()
            ));
        }
        compared += n;
        via_run += n.saturating_sub(result.tokens.len() + 1).min(n);
        // The first step's logits.
        let mut steps = Steps::new(&model, ctx);
        let logits = steps
            .feed(&p.ids)
            .map_err(|e| format!("FAILED {label}: {e}"))?;
        let c = cosine(&logits, &p.logits);
        worst_cosine = worst_cosine.min(c);
        if c.is_nan() || c < case.cosine_min {
            problems.push(format!(
                "{}: cosine {c:.6} below {}",
                p.name, case.cosine_min
            ));
        }
        if p.compare_top_k {
            let (a, b) = (top_k(&logits, case.top_k), top_k(&p.logits, case.top_k));
            if a != b {
                problems.push(format!(
                    "{}: top-{} {a:?}, reference {b:?}",
                    p.name, case.top_k
                ));
            }
        }
        session.close();
    }
    model.close();
    let line = format!(
        "{label}: {compared} tokens compared{} ({via_run} of them after an EOG id, through Model::run), worst cosine {worst_cosine:.6} (min {})",
        if case.all_tokens {
            " (all 32 per prompt)"
        } else {
            ""
        },
        case.cosine_min
    );
    if problems.is_empty() {
        Ok(format!("ok {line}"))
    } else {
        Err(format!("FAILED {line}\n  {}", problems.join("\n  ")))
    }
}

/// Every case on every device; prints each case and a `SUMMARY` line per device.
fn run_all(engine: &Engine, devices: &[DeviceInfo], models: &[&str]) {
    let Some(cases) = cases(models) else { return };
    let mut failures = Vec::new();
    for device in devices {
        let (mut passed, mut failed) = (0, 0);
        let mut log = String::new();
        for case in &cases {
            match run_case(engine, device, case) {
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
        let _ = writeln!(
            log,
            "SUMMARY llm_tiny_llamacpp {} {}: {passed} passed, {failed} failed",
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
fn llama_mha_matches_llama_cpp_on_the_cpu() {
    let engine = cpu_engine();
    run_all(&engine, &engine.devices(), &MODELS[0..1]);
}

#[test]
fn llama_gqa_matches_llama_cpp_on_the_cpu() {
    let engine = cpu_engine();
    run_all(&engine, &engine.devices(), &MODELS[1..2]);
}

#[test]
fn mistral_swa_matches_llama_cpp_on_the_cpu() {
    let engine = cpu_engine();
    run_all(&engine, &engine.devices(), &MODELS[2..3]);
}

#[test]
fn qwen2_gqa_matches_llama_cpp_on_the_cpu() {
    let engine = cpu_engine();
    run_all(&engine, &engine.devices(), &MODELS[3..4]);
}

#[test]
fn phi3_fused_matches_llama_cpp_on_the_cpu() {
    let engine = cpu_engine();
    run_all(&engine, &engine.devices(), &MODELS[4..5]);
}

#[test]
fn gemma2_swa_matches_llama_cpp_on_the_cpu() {
    let engine = cpu_engine();
    run_all(&engine, &engine.devices(), &MODELS[5..6]);
}

/// Every case on every available GPU device. Software rasterizers are probed only with
/// `POLYPOUS_TEST_SOFTWARE_VULKAN=1` (the CI lavapipe job sets it).
#[cfg(any(feature = "vulkan", feature = "cuda", feature = "metal"))]
#[test]
#[ignore = "gpu"]
fn tiny_models_match_llama_cpp_on_gpus() {
    if cases(&MODELS).is_none() {
        return;
    }
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("llm-tiny-llamacpp-gpu");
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
