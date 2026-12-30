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

use std::time::Instant;

use polypous::text::TextEvent;
use polypous::{
    CancellationToken, DeviceInfo, DeviceKind, Dim, Dtype, Engine, EngineConfig, Error, LoadEvent,
    LoadOptions, Model, ModelSource, NamedTensor, TensorData, TextRequest, TextSessionOptions,
    tensor_file,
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

// ---- one device per child process (testing-strategy.md §3.16, #239) ----

/// Set in a child process of [`run_in_children`]: the JSON of the [`DeviceInfo`] it tests, as the
/// parent probed it.
pub const CHILD_DEVICE_VAR: &str = "POLYPOUS_LLM_CHILD_DEVICE";

/// Replaces a test's child timeout, in seconds.
pub const CHILD_TIMEOUT_VAR: &str = "POLYPOUS_LLM_CHILD_TIMEOUT_S";

/// The device this process tests, if it is a child of [`run_in_children`].
pub fn child_device() -> Option<DeviceInfo> {
    let json = std::env::var(CHILD_DEVICE_VAR).ok()?;
    Some(serde_json::from_str(&json).unwrap_or_else(|e| panic!("{CHILD_DEVICE_VAR}: {e}")))
}

/// An engine whose only device is `device`, as the parent probed it: no probe runs, and no other
/// device is opened in this process.
pub fn engine_for(device: &DeviceInfo) -> Engine {
    // The parent chose the device (a software rasterizer only where its test asked for one).
    let config = json!({
        "probe_report": { "devices": [device], "isolated": true },
        "software_rasterizers": true
    });
    Engine::new(EngineConfig::from_json(&config.to_string()).unwrap()).unwrap()
}

/// What one child process did.
pub struct Child {
    pub device: DeviceInfo,
    /// Exited with success.
    pub passed: bool,
    /// Stopped after the timeout.
    pub timed_out: bool,
    /// The exit status, as text.
    pub status: String,
    pub duration: std::time::Duration,
    /// Every line it printed (stdout and stderr).
    pub lines: Vec<String>,
}

/// The timeout of a child: `default`, or [`CHILD_TIMEOUT_VAR`].
pub fn child_timeout(default: std::time::Duration) -> std::time::Duration {
    std::env::var(CHILD_TIMEOUT_VAR)
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .map_or(default, std::time::Duration::from_secs)
}

/// How one child process ended: [`run_child`]'s result.
pub struct ChildRun {
    /// Exited on its own with success (`ExitStatus::success`, not its text, which differs by OS:
    /// `exit status: 0` on Unix, `exit code: 0` on Windows).
    pub passed: bool,
    /// Stopped after the timeout.
    pub timed_out: bool,
    /// The exit status, as text, for the `CHILD` line.
    pub status: String,
    pub duration: std::time::Duration,
    /// Every line it printed (stdout and stderr).
    pub lines: Vec<String>,
}

/// Runs `command` with its stdout and stderr piped: each line is echoed as it comes and
/// collected. A child still running after `timeout` is killed and counts as failed.
pub fn run_child(mut command: std::process::Command, timeout: std::time::Duration) -> ChildRun {
    use std::io::{BufRead, BufReader};
    use std::process::Stdio;
    use std::sync::Arc;
    let started = std::time::Instant::now();
    let mut child = command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap_or_else(|e| panic!("{command:?}: {e}"));
    let lines = Arc::new(Mutex::new(Vec::<String>::new()));
    let readers: Vec<_> = [
        Box::new(child.stdout.take().unwrap()) as Box<dyn std::io::Read + Send>,
        Box::new(child.stderr.take().unwrap()),
    ]
    .into_iter()
    .map(|pipe| {
        let lines = Arc::clone(&lines);
        std::thread::spawn(move || {
            for line in BufReader::new(pipe).lines() {
                let Ok(line) = line else { break };
                eprintln!("{line}");
                lines
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .push(line);
            }
        })
    })
    .collect();
    let (passed, status, timed_out) = loop {
        if let Some(status) = child.try_wait().unwrap() {
            break (status.success(), status.to_string(), false);
        }
        if started.elapsed() >= timeout {
            let _ = child.kill();
            let status = child
                .wait()
                .map_or_else(|e| e.to_string(), |s| s.to_string());
            break (false, status, true);
        }
        std::thread::sleep(std::time::Duration::from_millis(200));
    };
    for reader in readers {
        let _ = reader.join();
    }
    let lines = std::mem::take(&mut *lines.lock().unwrap_or_else(PoisonError::into_inner));
    ChildRun {
        passed,
        timed_out,
        status,
        duration: started.elapsed(),
        lines,
    }
}

/// Runs the test `test` of this binary once per device, each in its own child process with the
/// device in [`CHILD_DEVICE_VAR`], one after the other ([`run_child`]). A child still running
/// after `timeout` is killed, counts as failed, and its last lines are printed again. Prints a
/// `CHILD` line per device.
pub fn run_in_children(
    test: &str,
    devices: &[DeviceInfo],
    timeout: std::time::Duration,
) -> Vec<Child> {
    let exe = std::env::current_exe().unwrap();
    let mut out = Vec::new();
    for device in devices {
        let mut command = std::process::Command::new(&exe);
        command
            .args([
                "--exact",
                test,
                "--ignored",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(CHILD_DEVICE_VAR, serde_json::to_string(device).unwrap());
        let run = run_child(command, timeout);
        if run.timed_out {
            eprintln!(
                "CHILD {} TIMEOUT: stopped after {:.0} s (limit {:.0} s, {CHILD_TIMEOUT_VAR} changes it); its last lines:",
                device.id,
                secs(run.duration),
                secs(timeout)
            );
            for line in run.lines.iter().rev().take(20).rev() {
                eprintln!("  | {line}");
            }
        }
        eprintln!(
            "CHILD {}: {}, {}, {:.1} s",
            device.id,
            if run.passed { "passed" } else { "FAILED" },
            run.status,
            secs(run.duration)
        );
        out.push(Child {
            device: device.clone(),
            passed: run.passed,
            timed_out: run.timed_out,
            status: run.status,
            duration: run.duration,
            lines: run.lines,
        });
    }
    out
}

/// Set for [`child_helper`]: exit with this code after printing a line.
const HELPER_EXIT_VAR: &str = "POLYPOUS_LLM_TEST_HELPER_EXIT";
/// Set for [`child_helper`]: sleep this many seconds first.
const HELPER_SLEEP_VAR: &str = "POLYPOUS_LLM_TEST_HELPER_SLEEP_S";

/// Not a test on its own: the child of [`a_child_passes_by_its_exit_status`], which sets the
/// variables. Without them it does nothing.
#[test]
fn child_helper() {
    if let Some(s) = std::env::var(HELPER_SLEEP_VAR)
        .ok()
        .and_then(|v| v.parse().ok())
    {
        std::thread::sleep(std::time::Duration::from_secs(s));
    }
    if let Some(code) = std::env::var(HELPER_EXIT_VAR)
        .ok()
        .and_then(|v| v.parse().ok())
    {
        println!("helper line");
        std::process::exit(code);
    }
}

/// [`run_child`] decides pass or fail from the exit status itself, on every OS (the Windows run
/// of PR 244 printed `exit code: 0`, which a text check for `exit status: 0` counted as a
/// failure), collects the child's lines, and kills and fails a child past its timeout.
#[test]
fn a_child_passes_by_its_exit_status() {
    // This module's test path in the binary (`llm::child_helper`).
    let name = format!(
        "{}::child_helper",
        module_path!().split_once("::").map_or("", |(_, m)| m)
    );
    let helper = |vars: &[(&str, &str)]| {
        let mut command = std::process::Command::new(std::env::current_exe().unwrap());
        command.args(["--exact", &name, "--nocapture", "--test-threads=1"]);
        for (k, v) in vars {
            command.env(k, v);
        }
        command
    };
    let long = std::time::Duration::from_secs(120);
    let ok = run_child(helper(&[(HELPER_EXIT_VAR, "0")]), long);
    assert!(ok.passed && !ok.timed_out, "{}: {:?}", ok.status, ok.lines);
    assert!(
        ok.lines.iter().any(|l| l.contains("helper line")),
        "{:?}",
        ok.lines
    );
    let failed = run_child(helper(&[(HELPER_EXIT_VAR, "3")]), long);
    assert!(!failed.passed && !failed.timed_out, "{}", failed.status);
    let hung = run_child(
        helper(&[(HELPER_SLEEP_VAR, "60"), (HELPER_EXIT_VAR, "0")]),
        std::time::Duration::from_secs(2),
    );
    assert!(!hung.passed && hung.timed_out, "{}", hung.status);
    assert!(hung.duration < std::time::Duration::from_secs(30));
}

/// The parent's result over `children`, as before the child processes: a failed or timed-out
/// checked device fails the test; an integrated GPU is information only (#129 D3).
pub fn assert_children(name: &str, children: &[Child]) {
    let failed: Vec<String> = children
        .iter()
        .filter(|c| !c.passed && !information_only(&c.device))
        .map(|c| {
            format!(
                "{} {}: {}{}",
                c.device.id,
                if c.timed_out { "timed out" } else { "failed" },
                c.status,
                attribution(&c.device)
            )
        })
        .collect();
    eprintln!(
        "{name}: {} device(s) in child processes, {:.1} s",
        children.len(),
        children.iter().map(|c| secs(c.duration)).sum::<f64>()
    );
    assert!(
        failed.is_empty(),
        "{} device(s) failed (their lines are above):\n{}",
        failed.len(),
        failed.join("\n")
    );
}

// ---- the device-memory diagnostic (testing-strategy.md §3.16, #239 step 1) ----

/// The backend's id of a facade device (the same JSON form).
pub fn backend_id(device: &DeviceInfo) -> polypous_backend::device::DeviceId {
    serde_json::from_value(serde_json::to_value(device.id).unwrap()).unwrap()
}

/// The pool totals of `device` for a `MEMORY` line, and its non-empty pools, one `MEMORY_POOL`
/// line each.
pub fn memory_now(device: &DeviceInfo, stage: &str) -> (String, Vec<String>) {
    let report = match polypous_backend::test_queries::memory_report(backend_id(device)) {
        Ok(Some(r)) => r,
        Ok(None) => return ("no CubeCL memory report (CPU)".into(), Vec::new()),
        Err(e) => return (format!("memory report failed: {e}"), Vec::new()),
    };
    let (pr, pu) = report.totals(false);
    let (ar, au) = report.totals(true);
    let pages: u64 = report.pools.iter().map(|p| p.pages).sum();
    let totals = format!(
        "pools reserved {pr} in_use {pu}, auxiliary reserved {ar} in_use {au}, pages {pages} (MiB: pools {:.1}/{:.1}, auxiliary {:.1}/{:.1})",
        pr as f64 / 1048576.0,
        pu as f64 / 1048576.0,
        ar as f64 / 1048576.0,
        au as f64 / 1048576.0
    );
    let opt = |v: Option<u64>| v.map_or("-".to_string(), |v| v.to_string());
    let pools = report
        .pools
        .iter()
        .filter(|p| p.reserved > 0 || p.pages > 0 || p.in_use > 0)
        .map(|p| {
            format!(
                "MEMORY_POOL {} {stage}: stream {} {}/{} {} page_size {} max_slice {} pages {} (peak {}) reserved {} in_use {} padding {} allocations {} largest {}",
                device.id,
                p.stream,
                p.memory,
                p.pool,
                p.kind,
                opt(p.page_size),
                opt(p.max_slice),
                p.pages,
                p.pages_peak,
                p.reserved,
                p.in_use,
                p.padding,
                p.allocations,
                p.largest_alloc
            )
        })
        .collect();
    (totals, pools)
}

/// Prints a `MEMORY` line of `stage` (with `what` after the stage) and, if `pools`, the
/// `MEMORY_POOL` lines; collects them in `log`.
fn memory_line(log: &mut Vec<String>, device: &DeviceInfo, stage: &str, what: &str, pools: bool) {
    let (totals, details) = memory_now(device, stage);
    let line = format!("MEMORY {} {stage}{what}: {totals}", device.id);
    eprintln!("{line}");
    log.push(line);
    if pools {
        for l in details {
            eprintln!("{l}");
            log.push(l);
        }
    }
}

/// The memory diagnostic of #239 on one device (testing-strategy.md §3.16, "The memory
/// diagnostic"): loads `source` with `options`, printing the pool totals after every param's
/// upload, then generates two tokens of `prompt` (context `max_context`), printing the totals and
/// every pool after the prefill and after the first decode step. Never fails for lack of memory:
/// an error of the load or the run is printed (`MEMORY_ERROR`) with the memory at that point,
/// and the diagnostic ends. The lines, in order.
pub fn memory_diagnostic(
    engine: &Engine,
    device: &DeviceInfo,
    source: ModelSource,
    mut options: LoadOptions,
    prompt: &str,
    max_context: u64,
) -> Vec<String> {
    let mut log = Vec::new();
    let header = format!(
        "MEMORY {} device: {} ({:?}), dedicated_memory {:?}, free_memory {:?}, max_buffer_size {:?}",
        device.id,
        device.name,
        device.kind,
        device.dedicated_memory,
        device.free_memory,
        device.capabilities.max_buffer_size
    );
    eprintln!("{header}");
    log.push(header);
    memory_line(&mut log, device, "start", "", true);
    options.device = Some(device.id);
    let mut last_done = 0u64;
    let started = Instant::now();
    let loaded = engine.load(source, options, &CancellationToken::new(), |event| {
        if let LoadEvent::WeightsProgress {
            param,
            tensor,
            params_done,
            params_total,
            bytes_done,
            ..
        } = &event
        {
            let bytes = bytes_done - last_done;
            last_done = *bytes_done;
            let what = format!(
                " {params_done}/{params_total} {param} ({}) {bytes} B",
                tensor.as_deref().unwrap_or("-")
            );
            memory_line(&mut log, device, "param", &what, false);
        }
    });
    let model = match loaded {
        Ok(model) => model,
        Err(e) => {
            let line = format!(
                "MEMORY_ERROR {} load ({}): {} [tensor {:?}, device {:?}]",
                device.id, e.kind, e.message, e.context.tensor, e.context.device
            );
            eprintln!("{line}");
            log.push(line);
            memory_line(&mut log, device, "after_failed_load", "", true);
            return log;
        }
    };
    let what = format!(" ({:.1} s)", secs(started.elapsed()));
    memory_line(&mut log, device, "after_load", &what, true);
    let run = (|| -> Result<(), Error> {
        let chat = model.text_generation()?;
        let session = chat.new_session(TextSessionOptions {
            max_context: Some(max_context),
            ..TextSessionOptions::default()
        })?;
        memory_line(&mut log, device, "after_session", "", true);
        let mut request = TextRequest::prompt(prompt);
        request.temperature = Some(0.0);
        request.max_tokens = Some(Some(2));
        let mut tokens = 0;
        session.generate(request, &CancellationToken::new(), |event| match event {
            TextEvent::PromptProcessed { prompt_tokens, .. } => {
                let what = format!(" ({prompt_tokens} prompt tokens)");
                memory_line(&mut log, device, "after_prefill", &what, true);
            }
            TextEvent::Token { .. } => {
                tokens += 1;
                // The first token comes from the prefill's logits, the second from the first
                // decode step.
                if tokens == 2 {
                    memory_line(&mut log, device, "after_first_decode", "", true);
                }
            }
            _ => {}
        })?;
        session.close();
        Ok(())
    })();
    if let Err(e) = run {
        let line = format!(
            "MEMORY_ERROR {} run ({}): {} [node {:?}, device {:?}]",
            device.id, e.kind, e.message, e.context.node, e.context.device
        );
        eprintln!("{line}");
        log.push(line);
        memory_line(&mut log, device, "after_failed_run", "", true);
    }
    model.close();
    memory_line(&mut log, device, "after_close", "", false);
    log
}
