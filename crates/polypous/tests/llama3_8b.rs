//! The M3 exit test (roadmap.md M3; testing-strategy.md §3.16, "How Part B's test compares"; #151
//! D6): Meta-Llama-3-8B-Instruct Q4_K_M (the manifest entry `tokenizer-llama3-model.gguf`) loaded
//! with `Engine::load` through `llama.polyp`, compute dtype `f32`, an f16 KV cache, context 512.
//!
//! Per selected prompt of `fixtures/small/llama3_8b/suite.json`:
//! - the prompt request's tokens (`TextGeneration::render_prompt`) equal the case's `ids`, and
//!   greedy decoding through `TextSession::generate` (`temperature: 0`, `max_tokens: 32`,
//!   `max_context` 512) gives all 32 of llama.cpp's `tokens` (past an EOG id the decoding would
//!   continue through `Model::run`; none of the selected prompts has one);
//! - the first step's logits (`Model::run` on the ids from empty caches of 512 positions): cosine
//!   similarity with llama.cpp's ≥ `rule.cosine_min_llamacpp`, with the f64 reference's ≥ the f64
//!   case's `cosine_min`, and for every k in the case's `clear_ranks` the same top-k set as
//!   llama.cpp's. The full top-5 overlap is printed as information.
//!
//! Every number comes from the fixtures. Each prompt prints a line; each device a `PERF` line
//! (load time, prefill and decode tokens/s, memory) and a `SUMMARY` line (`--nocapture`).
//!
//! `cpu` runs in `llm_llama3_8b_matches_llama_cpp_on_the_cpu`. With the `cuda` or `vulkan`
//! feature, `llm_llama3_8b_matches_llama_cpp_on_gpus` covers every available GPU device, each in
//! its own child process (the test binary re-run with `POLYPOUS_LLM_CHILD_DEVICE`; #239): `cuda:0`
//! keeps the same checks (a failure there prints its worst value and is attributed to #64, and
//! fails the test); an integrated GPU (the reference machine's Iris Xe, #129 D3) is information
//! only. A child that hangs is stopped after its timeout and fails its device.
//! `llm_llama3_8b_memory_diagnostic_on_gpus` prints the device-memory diagnostic of #239 (its
//! `MEMORY` lines, testing-strategy.md §3.16).
//!
//! The model (4.9 GB): `python tools/reference/fetch_fixtures.py tokenizer-llama3-model.gguf`.
//! Without it the tests **fail** (#151 D4). All tests here are `#[ignore = "llm"]` and named
//! `llm_*`, so `-- --ignored llm` runs them and `--skip llm` skips them.

#![allow(clippy::unwrap_used, clippy::expect_used)] // Test code: a panic is a test failure.
#![allow(clippy::result_large_err)] // `polypous::Error` is large by design (public-api.md §2 rule 7).

#[path = "common/llm.rs"]
mod llm;

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::path::PathBuf;
use std::time::Instant;

use llm::*;
use polypous::text::{FinishReason, StopReason};
use polypous::{
    CancellationToken, ComputeDtype, DeviceInfo, Dtype, Engine, KvCacheDtype, LoadOptions,
    ModelSource, TextRequest, TextSessionOptions,
};
use serde_json::Value;

/// One selected prompt: its llama.cpp case and its f64 case.
struct Case {
    name: String,
    text: String,
    ids: Vec<u32>,
    /// llama.cpp's 32 greedy tokens.
    tokens: Vec<u32>,
    /// llama.cpp's first-step logits.
    logits: Vec<f32>,
    /// The k whose first-step margin between ranks k and k + 1 is at least the threshold.
    clear_ranks: Vec<usize>,
    /// The f64 reference's first-step logits.
    f64_logits: Vec<f32>,
    /// The f64 case's `cosine_min`.
    f64_cosine_min: f64,
}

/// `suite.json` and its selected cases.
struct Suite {
    file: PathBuf,
    n_tokens: usize,
    cosine_min: f64,
    top_k: usize,
    n_ctx: u64,
    cases: Vec<Case>,
}

fn suite() -> Result<Suite, String> {
    let dir = root().join("fixtures/small/llama3_8b");
    let suite = read_json(&dir.join("suite.json"));
    let model = &suite["model"];
    let file = fetched(
        model["file"].as_str().unwrap(),
        model["entry"].as_str().unwrap(),
    )?;
    let size = std::fs::metadata(&file).unwrap().len();
    if size != model["size"].as_u64().unwrap() {
        return Err(format!(
            "{} has {size} bytes, the manifest {}: fetch it again with \
             `python tools/reference/fetch_fixtures.py {}`",
            file.display(),
            model["size"],
            model["entry"].as_str().unwrap()
        ));
    }
    let rule = &suite["rule"];
    assert_eq!(rule["kv_cache"], "f16");
    let n_tokens = usize::try_from(rule["tokens"].as_u64().unwrap()).unwrap();
    let mut cases = Vec::new();
    for name in suite["selected"].as_array().unwrap() {
        let name = name.as_str().unwrap();
        let sidecar = read_json(&dir.join(format!("{name}.json")));
        let t = tensors(&dir.join(format!("{name}.safetensors")));
        let f64_sidecar = read_json(&dir.join(format!("{name}_f64.json")));
        let f = tensors(&dir.join(format!("{name}_f64.safetensors")));
        let name_of = |v: &Value| v.as_str().unwrap().to_string();
        let tokens: Vec<u32> = i64s(&tensor(&t, &name_of(&sidecar["tokens"]), Dtype::I64).bytes)
            .into_iter()
            .map(|v| u32::try_from(v).unwrap())
            .collect();
        assert_eq!(tokens.len(), n_tokens, "{name}");
        cases.push(Case {
            name: name.to_string(),
            text: name_of(&sidecar["text"]),
            ids: u32s(&sidecar["ids"]),
            tokens,
            logits: f32s(&tensor(&t, &name_of(&sidecar["logits"]), Dtype::F32).bytes),
            clear_ranks: sidecar["clear_ranks"]
                .as_array()
                .unwrap()
                .iter()
                .map(|k| usize::try_from(k.as_u64().unwrap()).unwrap())
                .collect(),
            f64_logits: f32s(&tensor(&f, &name_of(&f64_sidecar["logits"]), Dtype::F32).bytes),
            f64_cosine_min: f64_sidecar["cosine_min"].as_f64().unwrap(),
        });
    }
    assert!(!cases.is_empty());
    Ok(Suite {
        file,
        n_tokens,
        cosine_min: rule["cosine_min_llamacpp"].as_f64().unwrap(),
        top_k: usize::try_from(rule["top_k"].as_u64().unwrap()).unwrap(),
        n_ctx: rule["n_ctx"].as_u64().unwrap(),
        cases,
    })
}

/// A device's results.
#[derive(Default)]
struct Outcome {
    passed: usize,
    failed: Vec<String>,
}

/// The prefill and decode totals of a device, for its `PERF` line.
#[derive(Default)]
struct Speed {
    prompt_tokens: u64,
    prompt_ms: f64,
    generated: u64,
    generation_ms: f64,
}

/// Runs every case on one device, prints its lines; the outcome.
fn run_device(engine: &Engine, device: &DeviceInfo, suite: &Suite) -> Outcome {
    let mut log = String::new();
    let mut outcome = Outcome::default();
    let mut memory = Memory::start(device);
    let fail = |outcome: &mut Outcome, log: &mut String, line: String| {
        let line = format!("FAILED {line}{}", attribution(device));
        let _ = writeln!(log, "{line}");
        outcome.failed.push(line);
    };
    let mut options = LoadOptions::default();
    options.device = Some(device.id);
    options.compute_dtype = ComputeDtype::F32;
    options.kv_cache_dtype = KvCacheDtype::F16;
    let started = Instant::now();
    let loaded = engine.load(
        ModelSource::path(&suite.file),
        options,
        &CancellationToken::new(),
        |_| {},
    );
    let load_time = started.elapsed();
    let mut speed = Speed::default();
    match loaded {
        Err(e) => fail(
            &mut outcome,
            &mut log,
            format!(
                "{} llama3_8b: the load failed ({}): {}",
                device.id, e.kind, e.message
            ),
        ),
        Ok(model) => {
            memory.sample(device);
            let definition = model.info().definition.map(|d| d.id);
            assert_eq!(definition.as_deref(), Some("polypous.llama"));
            let chat = model.text_generation().unwrap();
            for case in &suite.cases {
                match run_case(&model, &chat, device, suite, case, &mut speed) {
                    Ok(line) => {
                        outcome.passed += 1;
                        let _ = writeln!(log, "ok {line}");
                    }
                    Err(line) => fail(&mut outcome, &mut log, line),
                }
                memory.sample(device);
            }
            model.close();
        }
    }
    let rate = |n: u64, ms: f64| {
        if ms > 0.0 {
            format!("{:.2}", n as f64 / (ms / 1000.0))
        } else {
            "n/a".to_string()
        }
    };
    let _ = writeln!(
        log,
        "PERF llama3_8b {}: load {:.1} s (Engine::load, wall time; the weights are memory-mapped, so pages are read on first use); prefill {} tokens/s ({} prompt tokens in {:.1} s, TextResult timings.prompt_ms); decode {} tokens/s ({} tokens in {:.1} s, timings.generation_ms); {}",
        device.id,
        secs(load_time),
        rate(speed.prompt_tokens, speed.prompt_ms),
        speed.prompt_tokens,
        speed.prompt_ms / 1000.0,
        rate(speed.generated, speed.generation_ms),
        speed.generated,
        speed.generation_ms / 1000.0,
        memory.describe(device)
    );
    let _ = writeln!(
        log,
        "SUMMARY llama3_8b {}: {} passed, {} failed{}",
        device.id,
        outcome.passed,
        outcome.failed.len(),
        if information_only(device) {
            " (integrated GPU: information only, #129 D3)"
        } else {
            ""
        }
    );
    eprint!("{log}");
    outcome
}

/// One prompt on a loaded model; `Ok(line)` or `Err(line)`, each with every number.
fn run_case(
    model: &polypous::Model,
    chat: &polypous::TextGeneration,
    device: &DeviceInfo,
    suite: &Suite,
    case: &Case,
    speed: &mut Speed,
) -> Result<String, String> {
    let label = format!("{} llama3_8b {}", device.id, case.name);
    let err =
        |what: &str, e: polypous::Error| format!("{label}: {what} ({}): {}", e.kind, e.message);
    let request = || {
        let mut r = TextRequest::prompt(&case.text);
        r.temperature = Some(0.0);
        r.max_tokens = Some(Some(u32::try_from(suite.n_tokens).unwrap()));
        r
    };
    let rendered = chat
        .render_prompt(&request())
        .map_err(|e| err("render_prompt", e))?;
    if rendered.tokens != case.ids {
        return Err(format!(
            "{label}: the prompt's tokens {:?} differ from the case's ids {:?}",
            rendered.tokens, case.ids
        ));
    }
    let session = chat
        .new_session(TextSessionOptions {
            max_context: Some(suite.n_ctx),
            ..TextSessionOptions::default()
        })
        .map_err(|e| err("new_session", e))?;
    assert_eq!(session.info().kv_cache_dtype, "f16");
    assert_eq!(session.info().max_context, suite.n_ctx);
    let result = session
        .generate(request(), &CancellationToken::new(), |_| {})
        .map_err(|e| err("generate", e))?;
    session.close();
    if let (Some(ms), Some(gen_ms)) = (result.timings.prompt_ms, result.timings.generation_ms) {
        speed.prompt_tokens += result.usage.prompt_tokens - result.usage.cached_tokens;
        speed.prompt_ms += ms;
        speed.generated += result.usage.completion_tokens;
        speed.generation_ms += gen_ms;
    }
    let mut tokens = result.tokens.clone();
    let mut via_run = 0;
    if let (FinishReason::Stop, Some(StopReason::Eog { token })) =
        (result.finish_reason, &result.stop)
    {
        // Past an EOG id the decoding continues through `Model::run` (§3.16; no selected prompt
        // has one).
        tokens.push(*token);
        let mut steps = Steps::new(model, suite.n_ctx);
        let mut fed = case.ids.clone();
        fed.extend(&tokens);
        let mut logits = steps.feed(&fed).map_err(|e| err("run", e))?;
        while tokens.len() < suite.n_tokens {
            let t = u32::try_from(argmax(&logits)).unwrap();
            tokens.push(t);
            via_run += 1;
            logits = steps.feed(&[t]).map_err(|e| err("run", e))?;
        }
    }
    let mut problems = Vec::new();
    let same = tokens
        .iter()
        .zip(&case.tokens)
        .take_while(|(a, b)| a == b)
        .count();
    if tokens.len() < suite.n_tokens || same < suite.n_tokens {
        problems.push(format!(
            "token {same} differs (got {:?}, llama.cpp {:?}; {} tokens generated)",
            tokens.get(same),
            case.tokens.get(same),
            tokens.len()
        ));
    }
    // The first step's logits.
    let mut steps = Steps::new(model, suite.n_ctx);
    let logits = steps.feed(&case.ids).map_err(|e| err("run", e))?;
    drop(steps);
    let c_llama = cosine(&logits, &case.logits);
    if c_llama.is_nan() || c_llama < suite.cosine_min {
        problems.push(format!(
            "cosine with llama.cpp {c_llama:.6} below {}",
            suite.cosine_min
        ));
    }
    let c_f64 = cosine(&logits, &case.f64_logits);
    if c_f64.is_nan() || c_f64 < case.f64_cosine_min {
        problems.push(format!(
            "cosine with the f64 reference {c_f64:.6} below {}",
            case.f64_cosine_min
        ));
    }
    let mut clear = Vec::new();
    for &k in &case.clear_ranks {
        let a: BTreeSet<usize> = top_k(&logits, k).into_iter().collect();
        let b: BTreeSet<usize> = top_k(&case.logits, k).into_iter().collect();
        let equal = a == b;
        clear.push(format!(
            "top-{k} {}",
            if equal { "equal" } else { "DIFFERENT" }
        ));
        if !equal {
            problems.push(format!("top-{k} set {a:?}, llama.cpp {b:?}"));
        }
    }
    let (a, b) = (
        top_k(&logits, suite.top_k),
        top_k(&case.logits, suite.top_k),
    );
    let overlap = a.iter().filter(|i| b.contains(i)).count();
    let line = format!(
        "{label}: {same} of {} tokens identical{}; first step: cosine llama.cpp {c_llama:.6} (1 − cos {:.3e}, min {}), cosine f64 {c_f64:.9} (1 − cos {:.3e}, min {}), clear ranks {:?} [{}], top-{} overlap {overlap} (information; ours {a:?}, llama.cpp {b:?}); prefill {} tokens in {:.0} ms, decode {} tokens in {:.0} ms",
        suite.n_tokens,
        if via_run > 0 {
            format!(" ({via_run} through Model::run after an EOG id)")
        } else {
            String::new()
        },
        1.0 - c_llama,
        suite.cosine_min,
        1.0 - c_f64,
        case.f64_cosine_min,
        case.clear_ranks,
        clear.join(", "),
        suite.top_k,
        result.usage.prompt_tokens,
        result.timings.prompt_ms.unwrap_or(f64::NAN),
        result.usage.completion_tokens,
        result.timings.generation_ms.unwrap_or(f64::NAN),
    );
    if problems.is_empty() {
        Ok(line)
    } else {
        Err(format!("{line}\n  {}", problems.join("\n  ")))
    }
}

/// Runs `devices` one at a time; fails on the failures of checked devices.
fn run_all(engine: &Engine, devices: &[DeviceInfo]) {
    let suite = suite().unwrap_or_else(|e| panic!("{e}"));
    let started = Instant::now();
    let mut failures = Vec::new();
    for device in devices {
        let outcome = run_device(engine, device, &suite);
        if !information_only(device) {
            failures.extend(outcome.failed);
        }
    }
    eprintln!(
        "llama3_8b: {} device(s) in {:.1} s",
        devices.len(),
        secs(started.elapsed())
    );
    assert!(
        failures.is_empty(),
        "{} case(s) failed:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
#[ignore = "llm"]
fn llm_llama3_8b_matches_llama_cpp_on_the_cpu() {
    let _one = one_model_at_a_time();
    let engine = cpu_engine();
    run_all(&engine, &engine.devices());
}

/// A child's timeout in the GPU tests (testing-strategy.md §3.16, "One process per device"): the
/// slowest device of the Windows runs, the Iris Xe at 0.17 decode tokens/s (docs/status.md), needs
/// about 12 min for the 3 prompts; 40 min is about 3 times that.
#[cfg(any(feature = "vulkan", feature = "cuda", feature = "metal"))]
const GPU_CHILD_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(40 * 60);

/// Every available CUDA and Vulkan device (no software rasterizers), each in its own child
/// process (#239): the parent lists the devices, a child runs one.
#[cfg(any(feature = "vulkan", feature = "cuda", feature = "metal"))]
#[test]
#[ignore = "llm"]
fn llm_llama3_8b_matches_llama_cpp_on_gpus() {
    const NAME: &str = "llm_llama3_8b_matches_llama_cpp_on_gpus";
    suite().unwrap_or_else(|e| panic!("{e}"));
    if let Some(device) = child_device() {
        run_all(&engine_for(&device), &[device]);
        return;
    }
    let _one = one_model_at_a_time();
    let (engine, devices) = gpu_engine("llm-llama3-8b-gpu");
    drop(engine);
    let children = run_in_children(NAME, &devices, child_timeout(GPU_CHILD_TIMEOUT));
    assert_children("llama3_8b", &children);
}

/// The device-memory diagnostic of #239 (testing-strategy.md §3.16, "The memory diagnostic") on
/// every available GPU device, each in its own child process: the 8B loaded as the exit test
/// loads it (f32 compute, f16 KV cache), the pool totals after every param's upload, every pool
/// after the load, the first prompt's prefill and its first decode step. Memory that runs out is
/// reported (`MEMORY_ERROR`), not a failure; only a child that crashes or hangs fails.
#[cfg(any(feature = "vulkan", feature = "cuda", feature = "metal"))]
#[test]
#[ignore = "llm"]
fn llm_llama3_8b_memory_diagnostic_on_gpus() {
    const NAME: &str = "llm_llama3_8b_memory_diagnostic_on_gpus";
    let suite = suite().unwrap_or_else(|e| panic!("{e}"));
    if let Some(device) = child_device() {
        let mut options = LoadOptions::default();
        options.compute_dtype = ComputeDtype::F32;
        options.kv_cache_dtype = KvCacheDtype::F16;
        memory_diagnostic(
            &engine_for(&device),
            &device,
            ModelSource::path(&suite.file),
            options,
            &suite.cases[0].text,
            suite.n_ctx,
        );
        return;
    }
    let _one = one_model_at_a_time();
    let (engine, devices) = gpu_engine("llm-llama3-8b-memory");
    drop(engine);
    // One prompt's prefill and one decode step after the load: a few minutes on the slowest
    // device; 20 min leaves room for a slow load.
    let children = run_in_children(
        NAME,
        &devices,
        child_timeout(std::time::Duration::from_secs(20 * 60)),
    );
    assert_children("llama3_8b memory diagnostic", &children);
}

/// The 8B from the publisher's HF safetensors (#129 D2, #151 D4): `polyp::validate` of
/// `llama.polyp` against the directory `POLYPOUS_LLAMA3_8B_HF_DIR` names (gated: the owner's
/// machine only). The report must be valid with the definition's `match` selecting the model,
/// every model tensor mapped (validate checks every param's shape and dtype against the file and
/// reports each mismatch as an error). Nothing is computed or uploaded: no engine, no device.
#[test]
#[ignore = "llm"]
fn llm_llama3_8b_hf_weights_validate() {
    const VAR: &str = "POLYPOUS_LLAMA3_8B_HF_DIR";
    // Not beside a model test: their peak memory would count this one's reads.
    let _one = one_model_at_a_time();
    let dir = required_dir(
        VAR,
        std::env::var_os(VAR),
        "meta-llama/Meta-Llama-3-8B-Instruct (config.json, the model-*.safetensors shards and their index, tokenizer.json, tokenizer_config.json; gated, from the publisher's repository)",
    )
    .unwrap_or_else(|e| panic!("{e}"));
    let mut options = polypous::polyp::PolypValidateOptions::default();
    options.weights = Some(ModelSource::hf_dir(&dir));
    let started = Instant::now();
    let report = polypous::polyp::validate(root().join("polyps/llama.polyp"), &options)
        .unwrap_or_else(|e| panic!("validate {}: {} ({})", dir.display(), e.message, e.kind));
    let (errors, warnings) = report.counts();
    for d in &report.diagnostics {
        eprintln!("{} {} {}: {}", d.severity, d.code, d.pointer, d.message);
    }
    let model = report.model.as_ref().expect("a model report");
    let w = &model.weights;
    eprintln!(
        "llama3_8b hf {}: valid {}, {errors} errors, {warnings} warnings, matched {}, {} tensors mapped, {} unmapped, bytes by storage {:?}, dequantized {:?}, graphs {}; {:.1} s",
        dir.display(),
        report.valid,
        model.matched,
        w.tensors_mapped,
        w.tensors_unmapped,
        w.bytes_by_storage,
        w.dequantized,
        model
            .graphs
            .iter()
            .map(|g| format!("{} ({} params)", g.name, g.params))
            .collect::<Vec<_>>()
            .join(", "),
        secs(started.elapsed())
    );
    assert!(report.valid && errors == 0, "the report is not valid");
    assert!(
        model.matched,
        "llama.polyp's match doesn't select the model"
    );
    assert!(w.tensors_mapped > 0, "no tensor mapped");
    assert_eq!(w.tensors_unmapped, 0, "model tensors no rule maps");
    eprintln!("SUMMARY llama3_8b hf weights: valid");
}

/// The failure paths of the shared helpers (run in every `cargo test`): a missing model fails with
/// the command or variable that fixes it.
#[test]
fn missing_models_fail_with_what_fixes_them() {
    let e = fetched("nonexistent/model.gguf", "some-entry").unwrap_err();
    assert!(
        e.contains("`python tools/reference/fetch_fixtures.py some-entry`"),
        "{e}"
    );
    let e = required_dir("POLYPOUS_X_DIR", None, "a model").unwrap_err();
    assert!(e.starts_with("POLYPOUS_X_DIR is not set: "), "{e}");
    let e = required_dir("POLYPOUS_X_DIR", Some("".into()), "a model").unwrap_err();
    assert!(e.starts_with("POLYPOUS_X_DIR is not set: "), "{e}");
    let e = required_dir(
        "POLYPOUS_X_DIR",
        Some("/nonexistent/polypous".into()),
        "a model",
    )
    .unwrap_err();
    assert!(e.contains("which is not a directory"), "{e}");
    assert!(required_dir("POLYPOUS_X_DIR", Some(root().into_os_string()), "a model").is_ok());
}
