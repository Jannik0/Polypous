//! `Model::close` returns what the model held on its device to the driver (public-api.md §1.3 and
//! §1.5, "Closing"; #241): CubeCL's pools keep their pages after a free until `memory_cleanup`
//! (upstream register M3-16), so `close` runs it on the model's device after the weights are
//! freed. Checked with CubeCL's memory report (the backend's test-only `test_queries`):
//! - after one model's close, the tensor pools of the device reserve **0 bytes**;
//! - with two models on the device, closing one keeps the other's pages, and the other still
//!   generates the same tokens. Both sides of the comparison are measured after a cleanup (#261,
//!   owner decision D1): the cleanup also empties CubeCL's shared cache of per-shape launch
//!   metadata (register M3-10), which the kept model's own launches filled and which belongs to no
//!   model, so the "kept alone" number is taken after `test_queries::memory_cleanup`. Then the
//!   bytes in use after the other's close must equal it, and the `persistent` tensor pool (which
//!   holds the weights) keeps the same bytes in use and allocations. No tolerance: the cache's
//!   size depends on the shapes launched. On `cuda:0` the cache sits in the tensor pools (1,008 B
//!   after the kept model's `generate`), on Vulkan in the auxiliary memory, which the check
//!   doesn't count.
//!
//! Needs the tiny models (`python tools/reference/fetch_fixtures.py 'llm-tiny-*'`); without them
//! it prints `SKIPPED` and passes, as the other tiny-model tests do. A GPU test; in the cloud it
//! runs on lavapipe:
//!
//! ```text
//! VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json POLYPOUS_TEST_SOFTWARE_VULKAN=1 \
//!   cargo test -p polypous --features vulkan --test close_memory -- --include-ignored --nocapture
//! ```

#![allow(clippy::unwrap_used, clippy::expect_used)] // Test code: a panic is a test failure.
#![allow(clippy::result_large_err)] // `polypous::Error` is large by design (public-api.md §2 rule 7).

#[cfg(any(feature = "vulkan", feature = "cuda", feature = "metal"))]
mod gpu {
    use std::path::PathBuf;

    use polypous::{
        CancellationToken, ComputeDtype, DeviceInfo, Engine, EngineConfig, KvCacheDtype,
        LoadOptions, Model, ModelSource, TextRequest, TextSessionOptions,
    };
    use polypous_backend::test_queries::{MemoryReport, memory_cleanup, memory_report};

    fn tiny(file: &str) -> Option<PathBuf> {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/cache/llm-tiny/llama_gqa")
            .join(file);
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

    fn backend_id(device: &DeviceInfo) -> polypous_backend::device::DeviceId {
        serde_json::from_value(serde_json::to_value(device.id).unwrap()).unwrap()
    }

    fn report(device: &DeviceInfo) -> MemoryReport {
        memory_report(backend_id(device)).unwrap().unwrap()
    }

    /// Bytes in use and allocations of the tensor memory's `persistent` pools (one per stream),
    /// which hold the weights; `None` if the report has no such pool.
    fn persistent(report: &MemoryReport) -> Option<(u64, u64)> {
        let pools: Vec<_> = report
            .pools
            .iter()
            .filter(|p| p.memory == "pools" && p.pool == "persistent")
            .collect();
        (!pools.is_empty()).then(|| {
            pools
                .iter()
                .fold((0, 0), |(b, n), p| (b + p.in_use, n + p.allocations))
        })
    }

    fn load(engine: &Engine, device: &DeviceInfo, path: &PathBuf) -> Model {
        let mut options = LoadOptions::default();
        options.device = Some(device.id);
        options.compute_dtype = ComputeDtype::F32;
        options.kv_cache_dtype = KvCacheDtype::F16;
        engine
            .load(
                ModelSource::path(path),
                options,
                &CancellationToken::new(),
                |_| {},
            )
            .unwrap()
    }

    fn generate(model: &Model) -> Vec<u32> {
        let chat = model.text_generation().unwrap();
        let session = chat
            .new_session(TextSessionOptions {
                max_context: Some(64),
                ..TextSessionOptions::default()
            })
            .unwrap();
        let mut request = TextRequest::prompt("Alice was");
        request.temperature = Some(0.0);
        request.max_tokens = Some(Some(8));
        let result = session
            .generate(request, &CancellationToken::new(), |_| {})
            .unwrap();
        session.close();
        result.tokens
    }

    pub(super) fn run() {
        let (Some(f16), Some(q4)) = (tiny("llama_gqa-f16.gguf"), tiny("llama_gqa-q4_k_m.gguf"))
        else {
            return;
        };
        let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("close-memory");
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
            // One model: nothing reserved after its close.
            for path in [&f16, &q4] {
                let model = load(&engine, device, path);
                generate(&model);
                let (reserved, in_use) = report(device).totals(false);
                eprintln!(
                    "{} {}: after generate reserved {reserved} in use {in_use}",
                    device.id,
                    path.display()
                );
                assert!(reserved > 0 && in_use > 0);
                model.close();
                let after = report(device);
                let (reserved, in_use) = after.totals(false);
                eprintln!(
                    "{} {}: after close reserved {reserved} in use {in_use}",
                    device.id,
                    path.display()
                );
                assert_eq!(
                    (reserved, in_use),
                    (0, 0),
                    "{}: the pools still hold pages after close: {:#?}",
                    device.id,
                    after
                        .pools
                        .iter()
                        .filter(|p| p.reserved > 0)
                        .collect::<Vec<_>>()
                );
            }
            // Two models: closing one keeps the other's pages. The "kept alone" side is measured
            // after a cleanup, as the other side is after the other's close: the cleanup empties
            // the shared launch-metadata cache (register M3-10), which belongs to no model.
            let keep = load(&engine, device, &q4);
            let expected = generate(&keep);
            let (_, before_cleanup) = report(device).totals(false);
            memory_cleanup(backend_id(device)).unwrap();
            let alone = report(device);
            let (_, kept_in_use) = alone.totals(false);
            let kept_persistent = persistent(&alone)
                .unwrap_or_else(|| panic!("{}: no persistent pool: {alone:#?}", device.id));
            eprintln!(
                "{}: the kept model alone: in use {before_cleanup} after generate, {kept_in_use} after a cleanup; persistent pool {} B in {} allocations",
                device.id, kept_persistent.0, kept_persistent.1
            );
            assert!(
                kept_persistent.0 > 0,
                "{}: the weights are not in the persistent pool",
                device.id
            );
            let other = load(&engine, device, &f16);
            generate(&other);
            other.close();
            let after = report(device);
            let (reserved, in_use) = after.totals(false);
            let after_persistent = persistent(&after)
                .unwrap_or_else(|| panic!("{}: no persistent pool: {after:#?}", device.id));
            eprintln!(
                "{}: one of two models closed: reserved {reserved} in use {in_use} (the other alone: {kept_in_use}); persistent pool {} B in {} allocations",
                device.id, after_persistent.0, after_persistent.1
            );
            assert_eq!(in_use, kept_in_use, "{}: bytes in use", device.id);
            assert_eq!(
                after_persistent, kept_persistent,
                "{}: the persistent pool's (bytes in use, allocations)",
                device.id
            );
            assert!(reserved >= in_use);
            assert_eq!(generate(&keep), expected, "{}", device.id);
            keep.close();
            assert_eq!(report(device).totals(false), (0, 0), "{}", device.id);
        }
    }
}

/// #241 decision 1: `Model::close` returns the device memory (module documentation).
#[cfg(any(feature = "vulkan", feature = "cuda", feature = "metal"))]
#[test]
#[ignore = "gpu"]
fn close_returns_the_device_memory() {
    gpu::run();
}
