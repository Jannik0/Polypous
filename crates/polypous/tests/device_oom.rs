//! A device out of memory is `OutOfMemory` (runtime.md §2 step 9, §5 "Device out of memory",
//! §7.1; public-api.md §1.5's load error table; #240), forced by the backend's test-only device
//! memory limit (`polypous-backend` `test-fault-injection`, `memory_limit`; runtime.md §2 step 9,
//! "Testing it"):
//! - a load that runs out ends in `Engine::load` with `OutOfMemory`, `context.tensor` naming the
//!   param's file tensor and `context.device` the device; everything uploaded so far is freed (the
//!   heap on the CPU, CubeCL's pools on a GPU, back to what they held before); a load without the
//!   limit afterwards works and generates;
//! - a session whose state doesn't fit is `OutOfMemory` at `new_session`, and a `generate` that
//!   runs out is `OutOfMemory`, not `Backend`.
//!
//! On the CPU the limit fails the upload itself; on a CubeCL device the allocation succeeds and
//! the failure comes at the next buffer check or read, as CubeCL's own does (M3-4), so the GPU
//! variant tests the deferred path: the per-param check of the load, the check after a session's
//! state allocation, and the logits read of `generate`.
//!
//! Its own test binary: the limit and the counting allocator are per process, and every test holds
//! one lock. Needs the tiny models (`python tools/reference/fetch_fixtures.py 'llm-tiny-*'`);
//! without them it prints `SKIPPED` and passes, as the other tiny-model tests do.
//!
//! ```text
//! cargo test -p polypous --test device_oom -- --nocapture
//! VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json POLYPOUS_TEST_SOFTWARE_VULKAN=1 \
//!   cargo test -p polypous --features vulkan --test device_oom -- --include-ignored --nocapture
//! ```

#![allow(clippy::unwrap_used, clippy::expect_used)] // Test code: a panic is a test failure.
#![allow(clippy::result_large_err)] // `polypous::Error` is large by design (public-api.md §2 rule 7).
#![allow(unsafe_code)] // The counting allocator (test only).

use std::alloc::{GlobalAlloc, Layout, System};
use std::path::PathBuf;
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};

use polypous::{
    CancellationToken, ComputeDtype, DeviceInfo, Engine, EngineConfig, ErrorKind, KvCacheDtype,
    LoadEvent, LoadOptions, Model, ModelSource, TextRequest, TextSessionOptions,
};
use polypous_backend::tensor::memory_limit::set_device_memory_limit;
use serde_json::json;

/// Bytes allocated and not yet freed, over the whole process.
static LIVE: AtomicI64 = AtomicI64::new(0);

struct Counting;

// SAFETY: every method forwards to `System` with the same arguments and only adds bookkeeping.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: forwarded unchanged.
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            LIVE.fetch_add(layout.size() as i64, Ordering::Relaxed);
        }
        p
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: forwarded unchanged.
        unsafe { System.dealloc(ptr, layout) };
        LIVE.fetch_sub(layout.size() as i64, Ordering::Relaxed);
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: forwarded unchanged.
        let p = unsafe { System.alloc_zeroed(layout) };
        if !p.is_null() {
            LIVE.fetch_add(layout.size() as i64, Ordering::Relaxed);
        }
        p
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // SAFETY: forwarded unchanged.
        let p = unsafe { System.realloc(ptr, layout, new_size) };
        if !p.is_null() {
            LIVE.fetch_add(new_size as i64 - layout.size() as i64, Ordering::Relaxed);
        }
        p
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// Held by every test: the limit is per process, and the CPU test counts the heap.
fn serial() -> MutexGuard<'static, ()> {
    static SERIAL: Mutex<()> = Mutex::new(());
    SERIAL.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Clears the limit when a test ends, also when it fails.
struct NoLimit;

impl Drop for NoLimit {
    fn drop(&mut self) {
        set_device_memory_limit(None);
    }
}

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// A tiny model file, if fetched.
fn tiny(file: &str) -> Option<PathBuf> {
    let path = root().join("fixtures/cache/llm-tiny/llama_gqa").join(file);
    if path.is_file() {
        Some(path)
    } else {
        eprintln!(
            "SKIPPED: {} is not fetched (python tools/reference/fetch_fixtures.py 'llm-tiny-*')",
            path.display()
        );
        None
    }
}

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

/// The memory the device holds: CubeCL's pools in use on a GPU, the heap on the CPU.
fn in_use(device: &DeviceInfo) -> i64 {
    let id: polypous_backend::device::DeviceId =
        serde_json::from_value(serde_json::to_value(device.id).unwrap()).unwrap();
    match polypous_backend::test_queries::memory_in_use(id).unwrap() {
        Some(m) => m.pools as i64,
        None => LIVE.load(Ordering::Relaxed),
    }
}

/// A param's progress: (param, file tensor, bytes uploaded after it).
type Progress = Vec<(String, Option<String>, u64)>;

fn load(
    engine: &Engine,
    device: &DeviceInfo,
    path: &PathBuf,
) -> (Result<Model, polypous::Error>, Progress) {
    let mut options = LoadOptions::default();
    options.device = Some(device.id);
    options.compute_dtype = ComputeDtype::F32;
    options.kv_cache_dtype = KvCacheDtype::F16;
    let mut progress = Vec::new();
    let result = engine.load(
        ModelSource::path(path),
        options,
        &CancellationToken::new(),
        |e| {
            if let LoadEvent::WeightsProgress {
                param,
                tensor,
                bytes_done,
                ..
            } = e
            {
                progress.push((param, tensor, bytes_done));
            }
        },
    );
    (result, progress)
}

/// Greedy tokens of a short prompt; `Err` with the error.
fn generate(model: &Model, max_tokens: u32) -> Result<Vec<u32>, polypous::Error> {
    let chat = model.text_generation()?;
    let session = chat.new_session(TextSessionOptions {
        max_context: Some(64),
        ..TextSessionOptions::default()
    })?;
    let mut request = TextRequest::prompt("Alice was");
    request.temperature = Some(0.0);
    request.max_tokens = Some(Some(max_tokens));
    let result = session.generate(request, &CancellationToken::new(), |_| {});
    session.close();
    Ok(result?.tokens)
}

/// The load of `path` on `device` with a limit of half its upload: `OutOfMemory` naming the param
/// that crosses it and the device, everything freed, then a load without the limit that works.
fn load_runs_out(engine: &Engine, device: &DeviceInfo, path: &PathBuf) {
    let _no_limit = NoLimit;
    let label = format!(
        "{} {}",
        device.id,
        path.file_name().unwrap().to_string_lossy()
    );
    // A first load warms the caches and gives every param's upload bytes.
    let (model, progress) = load(engine, device, path);
    let model = model.unwrap();
    let reference = generate(&model, 4).unwrap();
    model.close();
    let total = progress.last().unwrap().2;
    let limit = total / 2;
    // The upload counts exactly the bytes of the progress events, so the first param whose
    // cumulative bytes pass the limit is the one that fails.
    let crossing = progress.iter().position(|p| p.2 > limit).unwrap();
    let before = in_use(device);

    set_device_memory_limit(Some(limit));
    let (result, partial) = load(engine, device, path);
    set_device_memory_limit(None);
    let e = result
        .err()
        .unwrap_or_else(|| panic!("{label}: the load fit"));
    let after = in_use(device);
    let uploaded = partial.last().map_or(0, |p| p.2);
    eprintln!(
        "OOM {label}: {} params of {} loaded ({uploaded} of {total} B, limit {limit} B), then ({}) {} [tensor {:?}, device {:?}]; memory in use before {before} B, after {after} B",
        partial.len(),
        progress.len(),
        e.kind,
        e.message,
        e.context.tensor,
        e.context.device
    );
    assert_eq!(e.kind, ErrorKind::OutOfMemory, "{label}: {}", e.message);
    assert_eq!(
        partial.len(),
        crossing,
        "{label}: the params before the one that fails"
    );
    assert_eq!(e.context.tensor, progress[crossing].1, "{label}");
    assert_eq!(
        e.context.device.as_deref(),
        Some(device.id.to_string().as_str()),
        "{label}"
    );
    assert!(
        e.message.contains("out of device memory"),
        "{label}: {}",
        e.message
    );
    assert!(
        e.message.contains(&progress[crossing].0),
        "{label}: the message names the param: {}",
        e.message
    );
    // Freed as for a cancelled load: on a GPU the pools hold exactly what they held before; on
    // the CPU the heap is back within a small fraction of what had been uploaded (the allocator
    // counts every thread, and a load leaves small caches behind).
    if device.backend == polypous::BackendKind::Cpu {
        assert!(
            after - before < (uploaded / 8) as i64,
            "{label}: {} B of the {uploaded} B uploaded stayed allocated",
            after - before
        );
    } else {
        assert_eq!(after, before, "{label}: device memory stayed allocated");
    }

    // Without the limit the same load works, and generates the same tokens.
    let (model, _) = load(engine, device, path);
    let model = model.unwrap();
    assert_eq!(generate(&model, 4).unwrap(), reference, "{label}");
    model.close();
}

/// A session whose state doesn't fit, and a generation that runs out: both `OutOfMemory`.
fn session_and_generate_run_out(engine: &Engine, device: &DeviceInfo, path: &PathBuf) {
    let _no_limit = NoLimit;
    let label = format!(
        "{} {}",
        device.id,
        path.file_name().unwrap().to_string_lossy()
    );
    let (model, _) = load(engine, device, path);
    let model = model.unwrap();
    let chat = model.text_generation().unwrap();

    set_device_memory_limit(Some(1));
    let e = chat
        .new_session(TextSessionOptions {
            max_context: Some(64),
            ..TextSessionOptions::default()
        })
        .err()
        .unwrap_or_else(|| panic!("{label}: the session's state fit"));
    set_device_memory_limit(None);
    eprintln!("OOM {label} new_session: ({}) {}", e.kind, e.message);
    assert_eq!(e.kind, ErrorKind::OutOfMemory, "{label}: {}", e.message);

    let session = chat
        .new_session(TextSessionOptions {
            max_context: Some(64),
            ..TextSessionOptions::default()
        })
        .unwrap();
    let mut request = TextRequest::prompt("Alice was");
    request.temperature = Some(0.0);
    request.max_tokens = Some(Some(4));
    // The state is allocated; the first upload of the call (its tokens) passes the limit.
    set_device_memory_limit(Some(1));
    let e = session
        .generate(request, &CancellationToken::new(), |_| {})
        .err()
        .unwrap_or_else(|| panic!("{label}: the generation fit"));
    set_device_memory_limit(None);
    eprintln!(
        "OOM {label} generate: ({}) {} [device {:?}]",
        e.kind, e.message, e.context.device
    );
    assert_eq!(e.kind, ErrorKind::OutOfMemory, "{label}: {}", e.message);
    assert_eq!(
        e.context.device.as_deref(),
        Some(device.id.to_string().as_str()),
        "{label}"
    );
    session.close();
    // The model still generates.
    assert_eq!(generate(&model, 4).unwrap().len(), 4, "{label}");
    model.close();
}

#[test]
fn out_of_memory_on_the_cpu() {
    let _serial = serial();
    let Some(f16) = tiny("llama_gqa-f16.gguf") else {
        return;
    };
    let engine = cpu_engine();
    let cpu = engine.devices().remove(0);
    // F16 params are widened and uploaded; Q4_K blocks stay in the file's memory on the CPU and
    // aren't uploaded, so the F16 file is the one the limit applies to.
    load_runs_out(&engine, &cpu, &f16);
    session_and_generate_run_out(&engine, &cpu, &f16);
}

/// Every available GPU device (software rasterizers only with `POLYPOUS_TEST_SOFTWARE_VULKAN=1`),
/// with the F16 file (float params cast on the device) and the Q4_K_M file (blocks in row chunks).
#[cfg(any(feature = "vulkan", feature = "cuda", feature = "metal"))]
#[test]
#[ignore = "gpu"]
fn out_of_memory_on_gpus() {
    let _serial = serial();
    let (Some(f16), Some(q4)) = (tiny("llama_gqa-f16.gguf"), tiny("llama_gqa-q4_k_m.gguf")) else {
        return;
    };
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("device-oom");
    let _ = std::fs::remove_dir_all(&dir);
    let mut config = EngineConfig::default();
    config.software_rasterizers =
        std::env::var("POLYPOUS_TEST_SOFTWARE_VULKAN").is_ok_and(|v| v == "1");
    config.probe_cache_dir = Some(dir.join("probe-cache"));
    let engine = Engine::new(config).unwrap();
    let devices: Vec<DeviceInfo> = engine
        .devices()
        .into_iter()
        .filter(|d| d.backend != polypous::BackendKind::Cpu && d.status.is_available())
        .collect();
    assert!(!devices.is_empty(), "no available GPU device");
    for device in &devices {
        load_runs_out(&engine, device, &f16);
        load_runs_out(&engine, device, &q4);
        session_and_generate_run_out(&engine, device, &q4);
    }
}
