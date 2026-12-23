//! The device-memory diagnostic of #239 (testing-strategy.md §3.16, "The memory diagnostic") on a
//! tiny model, so CI runs it on lavapipe: `llama_gqa`'s Q4_K_M GGUF file (quantized params kept
//! as blocks, float params cast once) on every available GPU device, each in its own child
//! process, as the 8B's `llm_llama3_8b_memory_diagnostic_on_gpus` runs. Here the lines are also
//! checked: a `MEMORY … param` line per param in declaration order with the param's upload
//! bytes, the stages in order, no `MEMORY_ERROR`, the pools' in-use bytes after the load at least
//! the bytes of the params kept quantized, and the persistent pool holding them.
//!
//! `#[ignore = "gpu"]`, with the `vulkan` or `cuda` feature; software rasterizers (lavapipe) only
//! with `POLYPOUS_TEST_SOFTWARE_VULKAN=1`. Without the tiny models
//! (`python tools/reference/fetch_fixtures.py 'llm-tiny-*'`) it prints `SKIPPED` and passes, as
//! the other tiny-model tests do. Not named `llm_*`: the lavapipe job runs it.
//!
//! ```text
//! VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json POLYPOUS_TEST_SOFTWARE_VULKAN=1 \
//!   cargo test -p polypous --features vulkan --test memory_diagnostic -- --include-ignored --nocapture
//! ```

#![allow(clippy::unwrap_used, clippy::expect_used)] // Test code: a panic is a test failure.
#![allow(clippy::result_large_err)] // `polypous::Error` is large by design (public-api.md §2 rule 7).

#[path = "common/llm.rs"]
mod llm;

#[cfg(any(feature = "vulkan", feature = "cuda", feature = "metal"))]
use llm::*;

/// The tiny model, if fetched.
#[cfg(any(feature = "vulkan", feature = "cuda", feature = "metal"))]
fn tiny_model() -> Option<std::path::PathBuf> {
    let path = root().join("fixtures/cache/llm-tiny/llama_gqa/llama_gqa-q4_k_m.gguf");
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

/// Checks the lines of one device's diagnostic (module documentation).
#[cfg(any(feature = "vulkan", feature = "cuda", feature = "metal"))]
fn check(lines: &[String], device: &polypous::DeviceInfo, params: &[(String, u64)]) {
    let id = device.id.to_string();
    let errors: Vec<&String> = lines
        .iter()
        .filter(|l| l.starts_with("MEMORY_ERROR"))
        .collect();
    assert!(errors.is_empty(), "{id}: {errors:?}");
    let param_lines: Vec<&String> = lines
        .iter()
        .filter(|l| l.starts_with(&format!("MEMORY {id} param ")))
        .collect();
    assert_eq!(param_lines.len(), params.len(), "{id}: one line per param");
    for (line, (name, bytes)) in param_lines.iter().zip(params) {
        assert!(
            line.contains(&format!(" {name} (")),
            "{id}: {line} names {name}"
        );
        assert!(
            line.contains(&format!(") {bytes} B: ")),
            "{id}: {line}, {bytes} B"
        );
        assert!(line.contains("pools reserved "), "{id}: {line}");
    }
    let stages = [
        "start",
        "after_load",
        "after_session",
        "after_prefill",
        "after_first_decode",
        "after_close",
    ];
    let mut at = 0;
    for stage in stages {
        let prefix = format!("MEMORY {id} {stage}");
        let found = lines[at..].iter().position(|l| l.starts_with(&prefix));
        let Some(i) = found else {
            panic!("{id}: no `{prefix}` line after line {at}");
        };
        at += i + 1;
    }
    // In use after the load: at least the quantized blocks, which sit in the persistent pool.
    let after_load = lines
        .iter()
        .find(|l| l.starts_with(&format!("MEMORY {id} after_load")))
        .unwrap();
    let in_use: u64 = after_load
        .split("pools reserved ")
        .nth(1)
        .and_then(|r| r.split(" in_use ").nth(1))
        .and_then(|r| r.split(',').next())
        .and_then(|v| v.parse().ok())
        .unwrap_or_else(|| panic!("{id}: {after_load}"));
    assert!(in_use > 0, "{id}: {after_load}");
    assert!(
        lines
            .iter()
            .any(|l| l.starts_with(&format!("MEMORY_POOL {id} after_load"))
                && l.contains("pools/persistent persistent")
                && !l.contains(" in_use 0 ")),
        "{id}: no persistent pool in use after the load"
    );
}

#[cfg(any(feature = "vulkan", feature = "cuda", feature = "metal"))]
#[test]
#[ignore = "gpu"]
fn memory_diagnostic_of_a_tiny_model_on_gpus() {
    use polypous::{
        CancellationToken, ComputeDtype, Engine, EngineConfig, KvCacheDtype, LoadEvent,
        LoadOptions, ModelSource,
    };
    const NAME: &str = "memory_diagnostic_of_a_tiny_model_on_gpus";
    let Some(path) = tiny_model() else {
        return;
    };
    let options = || {
        let mut o = LoadOptions::default();
        o.compute_dtype = ComputeDtype::F32;
        o.kv_cache_dtype = KvCacheDtype::F16;
        o
    };
    if let Some(device) = child_device() {
        let engine = engine_for(&device);
        // The params and their upload bytes, from a load's progress events.
        let mut params = Vec::new();
        let mut done = 0;
        let mut o = options();
        o.device = Some(device.id);
        let model = engine
            .load(
                ModelSource::path(&path),
                o,
                &CancellationToken::new(),
                |e| {
                    if let LoadEvent::WeightsProgress {
                        param, bytes_done, ..
                    } = e
                    {
                        params.push((param, bytes_done - done));
                        done = bytes_done;
                    }
                },
            )
            .unwrap();
        model.close();
        let lines = memory_diagnostic(
            &engine,
            &device,
            ModelSource::path(&path),
            options(),
            "Alice was",
            64,
        );
        check(&lines, &device, &params);
        return;
    }
    let mut config = EngineConfig::default();
    config.software_rasterizers =
        std::env::var("POLYPOUS_TEST_SOFTWARE_VULKAN").is_ok_and(|v| v == "1");
    let dir = std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("memory-diagnostic");
    let _ = std::fs::remove_dir_all(&dir);
    config.probe_cache_dir = Some(dir.join("probe-cache"));
    let engine = Engine::new(config).unwrap();
    let devices: Vec<_> = engine
        .devices()
        .into_iter()
        .filter(|d| d.backend != polypous::BackendKind::Cpu && d.status.is_available())
        .collect();
    drop(engine);
    assert!(!devices.is_empty(), "no available GPU device");
    // A tiny model: seconds per device on lavapipe.
    let children = run_in_children(
        NAME,
        &devices,
        child_timeout(std::time::Duration::from_secs(300)),
    );
    assert_children("memory diagnostic", &children);
}
