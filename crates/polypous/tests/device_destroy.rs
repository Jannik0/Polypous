//! A Vulkan device lost in the middle of `generate` (#241): the backend's test-only hook
//! (`polypous-backend` `device::open_losable_device` / `lose_device`, features
//! `test-fault-injection` and `vulkan`) opens lavapipe with its own wgpu setup and destroys the
//! wgpu device after a few tokens, as a driver that loses the device does. The call must end with
//! an error within the engine's deadline (`device_timeout_ms`), never hang.
//!
//! Lines (stderr, `--nocapture`): `DESTROY pid=<pid>` at the start, `DESTROYED after token <n>`,
//! `RESULT after <s> s: …`, and `WATCHDOG` if nothing ended after the deadline plus 30 s; with
//! `POLYPOUS_DEVICE_DESTROY_HOLD=1` the watchdog then keeps the process alive (for
//! `gdb -p <pid> -batch -ex 'thread apply all bt'`), else it exits with code 3.
//!
//! **Opt-in for now** (`POLYPOUS_TEST_DESTROY_DEVICE=1`, else `SKIPPED`): on PR 257's head it
//! fails (#241, the lead's investigation of 2026-12-30): the device read happens outside the
//! deadline (Burn's `into_data` returns CubeCL's lazy `Bytes`, read on first access on the calling
//! thread), the error comes as a panic (`Internal`), and the cleanup's panic in a drop aborts the
//! process. It becomes a CI test with the fix.
//!
//! Its own test binary: the lost device stays lost for the process. Needs the tiny models
//! (`python tools/reference/fetch_fixtures.py 'llm-tiny-*'`; `SKIPPED` without them) and lavapipe:
//!
//! ```text
//! VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json POLYPOUS_TEST_DESTROY_DEVICE=1 \
//!   cargo test -p polypous --features vulkan --test device_destroy -- --include-ignored --nocapture
//! ```

#![allow(clippy::unwrap_used, clippy::expect_used)] // Test code: a panic is a test failure.
#![allow(clippy::result_large_err)] // `polypous::Error` is large by design (public-api.md §2 rule 7).

#[cfg(feature = "vulkan")]
mod destroy {
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::{Duration, Instant};

    use polypous::text::TextEvent;
    use polypous::{
        AdapterKind, CancellationToken, ComputeDtype, DeviceId, Engine, EngineConfig, KvCacheDtype,
        LoadOptions, ModelSource, TextRequest, TextSessionOptions,
    };

    static DONE: AtomicBool = AtomicBool::new(false);

    pub(super) fn run() {
        if !std::env::var("POLYPOUS_TEST_DESTROY_DEVICE").is_ok_and(|v| v == "1") {
            eprintln!("SKIPPED: set POLYPOUS_TEST_DESTROY_DEVICE=1 (module documentation)");
            return;
        }
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/cache/llm-tiny/llama_gqa/llama_gqa-q4_k_m.gguf");
        if !path.is_file() {
            eprintln!("SKIPPED: {} is not fetched", path.display());
            return;
        }
        let timeout_s: u64 = std::env::var("POLYPOUS_DEVICE_DESTROY_TIMEOUT_S")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(10);
        let after: u64 = std::env::var("POLYPOUS_DEVICE_DESTROY_AFTER")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(3);
        let hold = std::env::var("POLYPOUS_DEVICE_DESTROY_HOLD").is_ok_and(|v| v == "1");
        eprintln!(
            "DESTROY pid={} deadline {timeout_s} s, after token {after}",
            std::process::id()
        );
        let id = polypous_backend::device::DeviceId::Vulkan {
            adapter: polypous_backend::device::AdapterKind::Cpu,
            index: 0,
        };
        if let Err(e) = polypous_backend::device::open_losable_device(id) {
            eprintln!("SKIPPED: lavapipe can't be opened as losable: {e}");
            return;
        }
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_secs(timeout_s + 30));
            if !DONE.load(Ordering::SeqCst) {
                eprintln!(
                    "WATCHDOG nothing ended {} s after the start (pid {})",
                    timeout_s + 30,
                    std::process::id()
                );
                if hold {
                    loop {
                        std::thread::park();
                    }
                }
                std::process::exit(3);
            }
        });

        let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("device-destroy");
        let _ = std::fs::remove_dir_all(&dir);
        let mut config = EngineConfig::default();
        config.software_rasterizers = true;
        config.probe_cache_dir = Some(dir.join("probe-cache"));
        config.device_timeout_ms = timeout_s * 1000;
        let engine = Engine::new(config).unwrap();
        let device = DeviceId::Vulkan {
            adapter: AdapterKind::Cpu,
            index: 0,
        };
        let mut options = LoadOptions::default();
        options.device = Some(device);
        options.compute_dtype = ComputeDtype::F32;
        options.kv_cache_dtype = KvCacheDtype::F16;
        let model = engine
            .load(
                ModelSource::path(&path),
                options,
                &CancellationToken::new(),
                |_| {},
            )
            .unwrap();
        let chat = model.text_generation().unwrap();
        let session = chat
            .new_session(TextSessionOptions {
                max_context: Some(256),
                ..TextSessionOptions::default()
            })
            .unwrap();
        let mut request = TextRequest::prompt("Alice was");
        request.temperature = Some(0.0);
        request.max_tokens = Some(Some(200));
        let mut n = 0u64;
        let mut destroyed_at: Option<Instant> = None;
        let result = session.generate(request, &CancellationToken::new(), |event| {
            if let TextEvent::Token { .. } = event {
                n += 1;
                if n == after {
                    polypous_backend::device::lose_device(id).unwrap();
                    destroyed_at = Some(Instant::now());
                    eprintln!("DESTROYED after token {n}");
                }
            }
        });
        DONE.store(true, Ordering::SeqCst);
        let took = destroyed_at.map(|t| t.elapsed().as_secs_f64());
        eprintln!("RESULT after {took:?} s, tokens {n}: {result:?}");
        let err = result.expect_err("generate on a destroyed device must fail");
        assert!(
            matches!(
                err.kind,
                polypous::ErrorKind::Backend | polypous::ErrorKind::BackendUnavailable
            ),
            "{err:?}"
        );
        assert_eq!(
            err.context.device.as_deref(),
            Some("vulkan:cpu:0"),
            "{err:?}"
        );
        // Later use is refused at once.
        let started = Instant::now();
        let again = session.generate(
            TextRequest::prompt("Bob"),
            &CancellationToken::new(),
            |_| {},
        );
        eprintln!("AGAIN after {:?}: {again:?}", started.elapsed());
        assert!(again.is_err());
        assert!(started.elapsed() < Duration::from_secs(5));
    }
}

/// #241: a device lost mid-run ends with an error, never a hang (module documentation).
#[cfg(feature = "vulkan")]
#[test]
#[ignore = "gpu"]
fn a_device_lost_mid_generate_ends_with_an_error() {
    destroy::run();
}
