//! The one-layer session reference (`fixtures/small/models/decoder_layer`, testing-strategy.md
//! §3.5, model case schema version 3): a Llama-style decoder layer (RMS norm, RoPE, GQA attention
//! with a KV cache, SwiGLU MLP) run as a prefill, a chunked prefill step and decode steps on one
//! [`Session`], for an f32 and an f16 KV cache, against PyTorch in f64 (runtime.md §7).
//!
//! ```text
//! cargo test -p polypous-runtime --test decoder_layer -- --nocapture                          # CPU
//! cargo test -p polypous-runtime --features vulkan --test decoder_layer -- --include-ignored --nocapture
//! ```

#![allow(clippy::unwrap_used, clippy::expect_used)] // Test code: a panic is a test failure.

mod support;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use polypous_backend::device::DeviceId;
use polypous_backend::{DType, DynTensor};
use polypous_formats::safetensors::SafetensorsFile;
use polypous_ir::Graph;
use polypous_runtime::{Model, Plan, PlanOptions, RunOptions, RuntimeError, Session, WeightFile};
use serde_json::Value;
use support::*;

fn model_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/small/models/decoder_layer")
}

fn read_json(path: &Path) -> Value {
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

/// The tensor `name` of a case file, on `device`.
fn tensor_of(file: &SafetensorsFile, name: &str, device: DeviceId) -> DynTensor {
    let view = file.tensor(name).unwrap();
    let dtype = match view.info().dtype().name() {
        "F32" => DType::F32,
        "I64" => DType::I64,
        other => panic!("{name}: unexpected dtype {other}"),
    };
    tensor(dtype, view.info().shape(), view.data().to_vec(), device)
}

/// The largest error of a case on a device, as a fraction of the tolerance, or `None` if the
/// device lacks the cache dtype.
fn run_case(case: &str, device: DeviceId) -> Option<f64> {
    let dir = model_dir();
    let sidecar = read_json(&dir.join(format!("{case}.json")));
    let graph =
        Graph::from_json(&std::fs::read(dir.join(sidecar["graph"].as_str().unwrap())).unwrap())
            .unwrap();
    let plan = match Plan::new(&graph, PlanOptions::new(device)) {
        Ok(plan) => plan,
        Err(err @ RuntimeError::UnsupportedDtype { .. }) => {
            eprintln!("SKIP decoder_layer/{case} on {device}: {err}");
            return None;
        }
        Err(err) => panic!("{case} on {device}: {err}"),
    };
    let weights = WeightFile::open(dir.join("model.safetensors")).unwrap();
    let model = Arc::new(Model::load(plan, &weights).unwrap());
    let dims: Vec<(String, u64)> = sidecar["state_dims"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, v)| (k.clone(), v.as_u64().unwrap()))
        .collect();
    let dims: Vec<(&str, u64)> = dims.iter().map(|(k, v)| (k.as_str(), *v)).collect();
    let mut session = Session::new(model, &dims).unwrap();
    // The case's KV cache dtype is the session's: the f16 path really runs in `kv_f16`.
    let cache_dtype = match sidecar["kv_cache"].as_str().unwrap() {
        "f32" => DType::F32,
        "f16" => DType::F16,
        other => panic!("{case}: unexpected kv_cache {other}"),
    };
    for name in ["k_cache", "v_cache"] {
        assert_eq!(
            session.state_entry(name).unwrap().dtype(),
            cache_dtype,
            "{case} on {device}: {name}"
        );
    }
    let file = SafetensorsFile::open(dir.join(format!("{case}.safetensors"))).unwrap();
    let (atol, rtol) = (
        sidecar["tolerance"]["atol"].as_f64().unwrap(),
        sidecar["tolerance"]["rtol"].as_f64().unwrap(),
    );
    let mut worst = 0.0f64;
    for step in sidecar["steps"].as_array().unwrap() {
        let name = step["name"].as_str().unwrap();
        let inputs = vec![
            (
                "x".to_owned(),
                tensor_of(&file, &format!("{name}.x"), device),
            ),
            (
                "past".to_owned(),
                tensor_of(&file, &format!("{name}.past"), device),
            ),
        ];
        let out = session
            .run(inputs, None, &RunOptions::default())
            .unwrap_or_else(|e| panic!("{case}/{name} on {device}: {e}"));
        assert_eq!(out.len(), 1);
        let actual = read_f32(&out[0].1);
        let expected = read_f32(&tensor_of(&file, &format!("{name}.y"), DeviceId::Cpu));
        assert_eq!(actual.len(), expected.len());
        for (k, (&a, &e)) in actual.iter().zip(&expected).enumerate() {
            let allowed = atol + rtol * f64::from(e).abs();
            let err = (f64::from(a) - f64::from(e)).abs();
            assert!(
                err <= allowed,
                "{case}/{name} on {device}: element {k} is {a}, expected {e} (allowed {allowed:.3e})"
            );
            worst = worst.max(err / allowed);
        }
        // runtime.md §7.3: after a successful call, `filled` is past + seq.
        let end = step["past"].as_u64().unwrap() + step["seq"].as_u64().unwrap();
        assert_eq!(session.min_filled(), Some(end as usize), "{case}/{name}");
        assert_eq!(session.filled().len(), 2);
        for name in ["k_cache", "v_cache"] {
            assert_eq!(session.state_entry(name).unwrap().dtype(), cache_dtype);
        }
    }
    Some(worst)
}

fn run_on(device: DeviceId) {
    for case in ["kv_f32", "kv_f16"] {
        if let Some(worst) = run_case(case, device) {
            eprintln!(
                "SUMMARY decoder_layer/{case} {device}: largest error {worst:.3e} of the tolerance"
            );
        }
    }
}

#[test]
fn decoder_layer_session_matches_pytorch_on_cpu() {
    run_on(DeviceId::Cpu);
}

#[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
#[test]
#[ignore = "gpu"]
fn decoder_layer_session_matches_pytorch_on_gpus() {
    for device in gpu_devices() {
        run_on(device);
    }
}
