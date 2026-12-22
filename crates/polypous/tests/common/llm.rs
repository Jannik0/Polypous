//! Shared helpers of the real-model `llm` tests (`llama3_8b.rs`, `llama32_1b.rs`; testing-strategy.md
//! §3.13, §3.16): fixtures, engines and devices, `Model::run` steps, comparisons, and the memory
//! and speed numbers they print.
//!
//! Unlike the tiny-model tests, a missing model file or directory **fails** (#151 D4: the `llm`
//! tests never pass silently).

#![allow(dead_code)] // Each test binary uses a part of it.

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, PoisonError};

use polypous::{
    CancellationToken, DeviceInfo, DeviceKind, Dim, Dtype, Engine, EngineConfig, Error, Model,
    NamedTensor, TensorData, tensor_file,
};
use serde_json::{Value, json};

pub fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

pub fn read_json(path: &Path) -> Value {
    serde_json::from_slice(
        &std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display())),
    )
    .unwrap()
}

/// The tensors of a committed safetensors fixture.
pub fn tensors(path: &Path) -> Vec<NamedTensor> {
    tensor_file::read(path).unwrap_or_else(|e| panic!("{}: {}", path.display(), e.message))
}

/// The tensor `name` of `tensors`, with its dtype checked.
pub fn tensor<'a>(tensors: &'a [NamedTensor], name: &str, dtype: Dtype) -> &'a TensorData {
    let t = &tensors
        .iter()
        .find(|t| t.name == name)
        .unwrap_or_else(|| panic!("tensor {name}"))
        .tensor;
    assert_eq!(t.dtype, dtype, "{name}");
    t
}

pub fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

pub fn i64s(bytes: &[u8]) -> Vec<i64> {
    bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| i64::from_le_bytes(*c))
        .collect()
}

pub fn u32s(values: &Value) -> Vec<u32> {
    values
        .as_array()
        .unwrap()
        .iter()
        .map(|v| u32::try_from(v.as_u64().unwrap()).unwrap())
        .collect()
}

/// A fetched model file of `fixtures/cache/`, or the message that fails the test (#151 D4).
pub fn fetched(relative: &str, entry: &str) -> Result<PathBuf, String> {
    let path = root().join("fixtures/cache").join(relative);
    if path.is_file() {
        Ok(path)
    } else {
        Err(format!(
            "{} is not fetched: run `python tools/reference/fetch_fixtures.py {entry}` \
             (the llm tests never pass without their model)",
            path.display()
        ))
    }
}

/// The directory named by the environment variable `var` (whose value is `value`), or the
/// message that fails the test (#151 D4). `what` names the model and its source.
pub fn required_dir(var: &str, value: Option<OsString>, what: &str) -> Result<PathBuf, String> {
    let Some(value) = value.filter(|v| !v.is_empty()) else {
        return Err(format!(
            "{var} is not set: set it to a local directory of {what} (the llm tests never pass \
             without their model)"
        ));
    };
    let path = PathBuf::from(value);
    if path.is_dir() {
        Ok(path)
    } else {
        Err(format!(
            "{var} is {}, which is not a directory: set it to a local directory of {what}",
            path.display()
        ))
    }
}

/// One model at a time in a test binary: the `cpu` and GPU tests of a file would otherwise run in
/// parallel threads, with two 8B models in memory and the peak memory of one counted in the
/// other's.
pub fn one_model_at_a_time() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}

/// An engine whose only device is an available CPU. No probe runs.
pub fn cpu_engine() -> Engine {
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

/// An engine that probes the machine's devices (no software rasterizers: lavapipe is no target of
/// these models), and its available GPU devices. Fails if there is none.
pub fn gpu_engine(name: &str) -> (Engine, Vec<DeviceInfo>) {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = std::fs::remove_dir_all(&dir);
    let mut config = EngineConfig::default();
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
    (engine, devices)
}

/// How a device's result counts (#129 D3, #151 D6): integrated GPUs (the reference machine's Iris
/// Xe) are information only; every other device is checked.
pub fn information_only(device: &DeviceInfo) -> bool {
    device.kind == DeviceKind::Integrated
}

/// What a failure on `device` is attributed to, if anything: `cuda:0`'s f32 matmuls run on TF32
/// (#64, #129 D11).
pub fn attribution(device: &DeviceInfo) -> &'static str {
    if device.backend == polypous::BackendKind::Cuda {
        " (cuda: f32 matmuls on TF32, #64)"
    } else {
        ""
    }
}

/// Argmax, ties to the lowest id.
pub fn argmax(values: &[f32]) -> usize {
    let mut best = 0;
    for (i, &v) in values.iter().enumerate() {
        if v > values[best] {
            best = i;
        }
    }
    best
}

/// The `k` largest ids, in order (ties to the lowest id).
pub fn top_k(values: &[f32], k: usize) -> Vec<usize> {
    let mut ids: Vec<usize> = (0..values.len()).collect();
    ids.sort_by(|&a, &b| values[b].total_cmp(&values[a]).then(a.cmp(&b)));
    ids.truncate(k);
    ids
}

pub fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let (mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64);
    for (&x, &y) in a.iter().zip(b) {
        let (x, y) = (f64::from(x), f64::from(y));
        ab += x * y;
        aa += x * x;
        bb += y * y;
    }
    ab / (aa.sqrt() * bb.sqrt())
}

/// The log-sum-exp of a full row, in f64.
pub fn log_sum_exp(values: &[f32]) -> f64 {
    let max = values
        .iter()
        .fold(f64::NEG_INFINITY, |m, &v| m.max(f64::from(v)));
    let sum: f64 = values.iter().map(|&v| (f64::from(v) - max).exp()).sum();
    max + sum.ln()
}

/// The model's graph through `Model::run`, the KV caches as values.
pub struct Steps<'a> {
    model: &'a Model,
    state: Vec<NamedTensor>,
    past: i64,
}

impl<'a> Steps<'a> {
    /// Empty caches for `ctx` positions.
    pub fn new(model: &'a Model, ctx: u64) -> Steps<'a> {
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
    pub fn feed(&mut self, ids: &[u32]) -> Result<Vec<f32>, Error> {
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
        let out = self.model.run(
            inputs,
            std::mem::take(&mut self.state),
            &CancellationToken::new(),
        )?;
        let logits = out.output("logits").unwrap();
        assert_eq!(logits.dtype, Dtype::F32);
        let logits = f32s(&logits.bytes);
        self.state = out.state;
        self.past += ids.len() as i64;
        Ok(logits)
    }
}

// ---- memory ----

/// The process's peak resident memory (Linux `VmHWM` of `/proc/self/status`) is reset to its
/// current resident memory, so the next [`peak_resident_bytes`] covers one device's run. Linux
/// only (`/proc/self/clear_refs`, value 5); elsewhere a no-op. `false` if the reset failed.
pub fn reset_peak_resident() -> bool {
    if cfg!(target_os = "linux") {
        std::fs::write("/proc/self/clear_refs", "5").is_ok()
    } else {
        false
    }
}

/// The process's peak resident memory in bytes: `VmHWM` of `/proc/self/status` on Linux (the
/// memory-mapped model file's resident pages included). `None` elsewhere: on Windows the peak
/// working set needs a Win32 call no dependency of the workspace exposes, so it isn't measured.
pub fn peak_resident_bytes() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = status.lines().find(|l| l.starts_with("VmHWM:"))?;
    let kb: u64 = line
        .trim_start_matches("VmHWM:")
        .trim()
        .trim_end_matches("kB")
        .trim()
        .parse()
        .ok()?;
    Some(kb * 1024)
}

/// The memory a GPU device has in use after its queued work (the backend's test-only
/// `test-memory-queries`: CubeCL's tensor pools plus its auxiliary memories), in bytes; `None` on
/// the CPU or if the query fails.
pub fn device_memory_in_use(device: &DeviceInfo) -> Option<u64> {
    if device.backend == polypous::BackendKind::Cpu {
        return None;
    }
    // The facade's and the backend's ids have the same JSON form.
    let id: polypous_backend::device::DeviceId =
        serde_json::from_value(serde_json::to_value(device.id).ok()?).ok()?;
    let m = polypous_backend::test_queries::memory_in_use(id).ok()??;
    Some(m.pools + m.auxiliary)
}

/// The largest memory sample of a device's run.
#[derive(Default)]
pub struct Memory {
    device_peak: Option<u64>,
}

impl Memory {
    /// Starts a device's run.
    pub fn start(device: &DeviceInfo) -> Memory {
        if device.backend == polypous::BackendKind::Cpu && !reset_peak_resident() {
            eprintln!("note: the peak resident memory could not be reset; it covers the process");
        }
        Memory::default()
    }

    /// Takes a device-memory sample (GPU only).
    pub fn sample(&mut self, device: &DeviceInfo) {
        if let Some(b) = device_memory_in_use(device) {
            self.device_peak = Some(self.device_peak.map_or(b, |p| p.max(b)));
        }
    }

    /// The memory numbers of the run, with what they mean.
    pub fn describe(&self, device: &DeviceInfo) -> String {
        let gib = |b: u64| b as f64 / f64::from(1u32 << 30);
        if device.backend == polypous::BackendKind::Cpu {
            match peak_resident_bytes() {
                Some(b) => format!(
                    "peak resident memory {:.2} GiB (VmHWM of the test process over this device's run, the mapped model file's pages included)",
                    gib(b)
                ),
                None => "peak resident memory not measured on this OS".to_string(),
            }
        } else {
            let host = peak_resident_bytes().map_or_else(
                || "host peak not measured on this OS".to_string(),
                |b| format!("host peak resident {:.2} GiB (VmHWM)", gib(b)),
            );
            match self.device_peak {
                Some(b) => format!(
                    "device memory in use {:.2} GiB (largest sample after the load and each prompt: CubeCL pools and auxiliary memory), {host}",
                    gib(b)
                ),
                None => format!("device memory not measured, {host}"),
            }
        }
    }
}

/// Seconds, for the speed lines.
pub fn secs(d: std::time::Duration) -> f64 {
    d.as_secs_f64()
}
