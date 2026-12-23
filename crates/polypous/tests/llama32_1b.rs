//! Llama-3.2-1B from its HF directory against transformers (testing-strategy.md §3.13, the
//! Llama-3.2-1B part; #129 D2, #151 D4/D5): `meta-llama/Llama-3.2-1B` (BF16 safetensors, gated:
//! a local directory named by `POLYPOUS_LLAMA32_1B_DIR`, the one `gen_llama32_ref.py` used),
//! loaded with `Engine::load` (compute dtype `f32`) and compared with `fixtures/small/llama32_1b/`.
//!
//! Runs: `f64_kvf32` with an f32 KV cache and `f64_kvf16` with an f16 KV cache (`f32_kvf32` is the
//! evidence for the tolerance, not a reference). Per prompt, as a PyTorch case of §3.13, through
//! `Model::run` with the KV caches as values:
//! - the prompt request's tokens equal the run's `ids`;
//! - the prompt as one prefill, then the reference's tokens fed one at a time (31 teacher-forced
//!   decode steps): rows `n_prompt − 1 …`; the prompt one token at a time: rows `0 … n_prompt − 2`;
//! - every row at the stored token ids, and the log-sum-exp of the full row, within
//!   `atol + rtol·|expected|` of `tiny.json`'s `torch_tolerances` for the run's cache dtype;
//! - the greedy tokens: the full row's argmax equals the reference's where the reference's
//!   top-1/top-2 gap (both are among the stored ids, which hold the reference's top-8 of every row)
//!   exceeds `2·(atol + rtol·max|expected|)`, the maximum over the stored ids.
//!
//! Every run prints its worst error as a fraction of the tolerance, every device a `SUMMARY` line
//! (`--nocapture`). On `cuda:0` the f32-cache run is expected to miss through TF32 (#64): it
//! reports its worst error and fails. On a GPU where the load or a run fails with
//! `ErrorKind::OutOfMemory` (#151 D5: BF16 widened to f32 is about 4.9 GB on a 6 GB GPU) the run
//! is counted as `out_of_memory`, not as a pass or a failure; any other error fails. An integrated
//! GPU is information only (#129 D3). The GPU test runs each device in its own child process
//! (#239). Without the variable or its directory the tests **fail** (#151 D4). Both tests are
//! `#[ignore = "llm"]` and named `llm_*`.

#![allow(clippy::unwrap_used, clippy::expect_used)] // Test code: a panic is a test failure.
#![allow(clippy::result_large_err)] // `polypous::Error` is large by design (public-api.md §2 rule 7).

#[path = "common/llm.rs"]
mod llm;

use std::fmt::Write as _;
use std::path::PathBuf;
use std::time::Instant;

use llm::*;
use polypous::{
    CancellationToken, ComputeDtype, DeviceInfo, Dtype, Engine, ErrorKind, KvCacheDtype,
    LoadOptions, ModelSource, TextRequest,
};

const VAR: &str = "POLYPOUS_LLAMA32_1B_DIR";
const WHAT: &str = "meta-llama/Llama-3.2-1B (config.json, model.safetensors, tokenizer.json, tokenizer_config.json; gated, from the publisher's repository)";
const RUNS: [&str; 2] = ["f64_kvf32", "f64_kvf16"];

struct Prompt {
    name: String,
    text: String,
    ids: Vec<u32>,
    /// The stored token ids, `[K]`.
    token_ids: Vec<usize>,
    /// `[rows, K]`.
    logits: Vec<f32>,
    /// `[rows]`.
    lse: Vec<f32>,
    tokens: Vec<u32>,
}

struct Run {
    name: String,
    kv_cache: KvCacheDtype,
    atol: f64,
    rtol: f64,
    prompts: Vec<Prompt>,
}

fn runs() -> Vec<Run> {
    let dir = root().join("fixtures/small/llama32_1b");
    let tiny = read_json(&root().join("fixtures/small/llm/tiny.json"));
    RUNS.iter()
        .map(|&name| {
            let sidecar = read_json(&dir.join(format!("{name}.json")));
            let t = tensors(&dir.join(format!("{name}.safetensors")));
            let cache = sidecar["kv_cache"].as_str().unwrap();
            let tol = &tiny["torch_tolerances"][cache];
            let n_predict = sidecar["n_predict"].as_u64().unwrap() as usize;
            let prompts = sidecar["prompts"]
                .as_array()
                .unwrap()
                .iter()
                .map(|p| {
                    let get = |key: &str, dtype| tensor(&t, p[key].as_str().unwrap(), dtype);
                    let ids = u32s(&p["ids"]);
                    let token_ids: Vec<usize> = i64s(&get("token_ids", Dtype::I64).bytes)
                        .into_iter()
                        .map(|v| usize::try_from(v).unwrap())
                        .collect();
                    let logits = get("logits", Dtype::F32);
                    let rows = ids.len() + n_predict - 1;
                    assert_eq!(logits.shape, [rows as u64, token_ids.len() as u64]);
                    let tokens: Vec<u32> = i64s(&get("tokens", Dtype::I64).bytes)
                        .into_iter()
                        .map(|v| u32::try_from(v).unwrap())
                        .collect();
                    assert_eq!(tokens.len(), n_predict);
                    Prompt {
                        name: p["name"].as_str().unwrap().to_string(),
                        text: p["text"].as_str().unwrap().to_string(),
                        ids,
                        token_ids,
                        logits: f32s(&logits.bytes),
                        lse: f32s(&get("lse", Dtype::F32).bytes),
                        tokens,
                    }
                })
                .collect();
            Run {
                name: name.to_string(),
                kv_cache: match cache {
                    "f32" => KvCacheDtype::F32,
                    "f16" => KvCacheDtype::F16,
                    other => panic!("kv_cache {other}"),
                },
                atol: tol["atol"].as_f64().unwrap(),
                rtol: tol["rtol"].as_f64().unwrap(),
                prompts,
            }
        })
        .collect()
}

/// The worst error of a run, as a fraction of the tolerance.
#[derive(Default)]
struct Worst {
    fraction: f64,
    at: String,
    over: usize,
    argmax_failures: Vec<String>,
}

impl Worst {
    fn check(&mut self, run: &Run, a: f64, e: f64, at: impl FnOnce() -> String) {
        let d = (a - e).abs();
        let fraction = if d.is_nan() {
            f64::INFINITY
        } else {
            d / (run.atol + run.rtol * e.abs())
        };
        if fraction > 1.0 {
            self.over += 1;
        }
        if fraction > self.fraction || self.at.is_empty() {
            self.fraction = self.fraction.max(fraction);
            self.at = format!("{}: {a} vs {e}", at());
        }
    }

    /// One full row of logits against the stored row `row`.
    fn row(&mut self, run: &Run, p: &Prompt, row: usize, actual: &[f32]) {
        let k = p.token_ids.len();
        let expected = &p.logits[row * k..(row + 1) * k];
        let mut max_abs = 0f64;
        for (&id, &e) in p.token_ids.iter().zip(expected) {
            self.check(run, f64::from(actual[id]), f64::from(e), || {
                format!("{} row {row} id {id}", p.name)
            });
            max_abs = max_abs.max(f64::from(e).abs());
        }
        self.check(run, log_sum_exp(actual), f64::from(p.lse[row]), || {
            format!("{} row {row} log-sum-exp", p.name)
        });
        let mut sorted: Vec<(usize, f32)> = p
            .token_ids
            .iter()
            .copied()
            .zip(expected.iter().copied())
            .collect();
        sorted.sort_by(|x, y| y.1.total_cmp(&x.1).then(x.0.cmp(&y.0)));
        let gap = f64::from(sorted[0].1) - f64::from(sorted[1].1);
        if gap > 2.0 * (run.atol + run.rtol * max_abs) {
            let got = argmax(actual);
            if got != sorted[0].0 {
                self.argmax_failures.push(format!(
                    "{} row {row}: argmax {got}, reference {} (gap {gap:.3e})",
                    p.name, sorted[0].0
                ));
            }
        }
    }
}

/// How a run on a device ended.
enum RunOutcome {
    Ok(String),
    Failed(String),
    OutOfMemory(String),
}

fn run_one(engine: &Engine, dir: &PathBuf, device: &DeviceInfo, run: &Run) -> RunOutcome {
    let label = format!("{} llama32_1b {}", device.id, run.name);
    let oom_or_fail = |what: &str, e: polypous::Error| {
        let line = format!("{label}: {what} failed ({}): {}", e.kind, e.message);
        if e.kind == ErrorKind::OutOfMemory && device.backend != polypous::BackendKind::Cpu {
            RunOutcome::OutOfMemory(line)
        } else {
            RunOutcome::Failed(line)
        }
    };
    let mut options = LoadOptions::default();
    options.device = Some(device.id);
    options.compute_dtype = ComputeDtype::F32;
    options.kv_cache_dtype = run.kv_cache;
    let mut memory = Memory::start(device);
    let started = Instant::now();
    let model = match engine.load(
        ModelSource::hf_dir(dir),
        options,
        &CancellationToken::new(),
        |_| {},
    ) {
        Ok(m) => m,
        Err(e) => return oom_or_fail("the load", e),
    };
    let load_time = started.elapsed();
    memory.sample(device);
    let definition = model.info().definition.map(|d| d.id);
    assert_eq!(definition.as_deref(), Some("polypous.llama"), "{label}");
    let chat = model.text_generation().unwrap();
    let mut worst = Worst::default();
    let mut problems = Vec::new();
    let body = (|| -> Result<(), polypous::Error> {
        for p in &run.prompts {
            let rendered = chat.render_prompt(&TextRequest::prompt(&p.text))?;
            if rendered.tokens != p.ids {
                problems.push(format!("{}: prompt tokens {:?}", p.name, rendered.tokens));
                continue;
            }
            let n = p.ids.len();
            let ctx = (n + p.tokens.len() - 1) as u64;
            let mut steps = Steps::new(&model, ctx);
            let logits = steps.feed(&p.ids)?;
            worst.row(run, p, n - 1, &logits);
            for k in 0..p.tokens.len() - 1 {
                let logits = steps.feed(&p.tokens[k..=k])?;
                worst.row(run, p, n + k, &logits);
            }
            drop(steps);
            let mut steps = Steps::new(&model, ctx);
            for (i, id) in p.ids[..n - 1].iter().enumerate() {
                let logits = steps.feed(std::slice::from_ref(id))?;
                worst.row(run, p, i, &logits);
            }
            memory.sample(device);
        }
        Ok(())
    })();
    model.close();
    if let Err(e) = body {
        return oom_or_fail("a run", e);
    }
    let line = format!(
        "{label}: worst {:.3} of the tolerance ({}; atol {}, rtol {}), {} values over, {} argmax mismatches; load {:.1} s, {}",
        worst.fraction,
        worst.at,
        run.atol,
        run.rtol,
        worst.over,
        worst.argmax_failures.len(),
        secs(load_time),
        memory.describe(device)
    );
    problems.extend(worst.argmax_failures);
    if worst.over == 0 && problems.is_empty() {
        RunOutcome::Ok(format!("ok {line}"))
    } else {
        RunOutcome::Failed(format!(
            "FAILED {line}{}\n  {}",
            attribution(device),
            problems.join("\n  ")
        ))
    }
}

fn run_all(engine: &Engine, devices: &[DeviceInfo]) {
    let dir = required_dir(VAR, std::env::var_os(VAR), WHAT).unwrap_or_else(|e| panic!("{e}"));
    let runs = runs();
    let mut failures = Vec::new();
    for device in devices {
        let (mut passed, mut failed, mut oom) = (0, 0, 0);
        let mut log = String::new();
        for run in &runs {
            match run_one(engine, &dir, device, run) {
                RunOutcome::Ok(line) => {
                    passed += 1;
                    let _ = writeln!(log, "{line}");
                }
                RunOutcome::Failed(line) => {
                    failed += 1;
                    let line = if line.starts_with("FAILED") {
                        line
                    } else {
                        format!("FAILED {line}")
                    };
                    let _ = writeln!(log, "{line}");
                    if !information_only(device) {
                        failures.push(line);
                    }
                }
                RunOutcome::OutOfMemory(line) => {
                    oom += 1;
                    let _ = writeln!(
                        log,
                        "OUT_OF_MEMORY {line} (#151 D5: a known limitation until M4's placement; not run, not a pass)"
                    );
                }
            }
        }
        let _ = writeln!(
            log,
            "SUMMARY llama32_1b {}: {passed} passed, {failed} failed{}{}",
            device.id,
            if oom > 0 {
                format!(", {oom} out_of_memory")
            } else {
                String::new()
            },
            if information_only(device) {
                " (integrated GPU: information only, #129 D3)"
            } else {
                ""
            }
        );
        eprint!("{log}");
    }
    assert!(
        failures.is_empty(),
        "{} run(s) failed:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
#[ignore = "llm"]
fn llm_llama32_1b_matches_transformers_on_the_cpu() {
    let _one = one_model_at_a_time();
    let engine = cpu_engine();
    run_all(&engine, &engine.devices());
}

/// Every available CUDA and Vulkan device (no software rasterizers), each in its own child
/// process (#239). A child's timeout: the 2 runs are 276 `Model::run` calls and 2 loads; on the
/// slowest device of the Windows runs (the Iris Xe) about 12 min, estimated from its 8B rates
/// (docs/status.md); 40 min is about 3 times that.
#[cfg(any(feature = "vulkan", feature = "cuda", feature = "metal"))]
#[test]
#[ignore = "llm"]
fn llm_llama32_1b_matches_transformers_on_gpus() {
    const NAME: &str = "llm_llama32_1b_matches_transformers_on_gpus";
    required_dir(VAR, std::env::var_os(VAR), WHAT).unwrap_or_else(|e| panic!("{e}"));
    if let Some(device) = child_device() {
        run_all(&engine_for(&device), &[device]);
        return;
    }
    let _one = one_model_at_a_time();
    let (engine, devices) = gpu_engine("llm-llama32-1b-gpu");
    drop(engine);
    let timeout = child_timeout(std::time::Duration::from_secs(40 * 60));
    let children = run_in_children(NAME, &devices, timeout);
    assert_children("llama32_1b", &children);
}
