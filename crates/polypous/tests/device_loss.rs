//! The reproduction of #241 (Part A): a lost Vulkan device that panics in a background thread and
//! hangs the process (testing-strategy.md §3.16, "The device-loss reproduction").
//!
//! `llm_device_loss_in_one_process` runs every selected GPU device **in one process on purpose**
//! (the other GPU `llm` tests run each device in its own child, #239): per device it loads
//! Llama-3-8B-Instruct Q4_K_M as the exit test loads it (f32 compute, f16 KV cache), generates a
//! short greedy reply, closes the session and the model, and prints what the device and the
//! driver still hold. It fixes nothing; it records where the process panics or hangs, and whether
//! `Model::close` (and CubeCL's `memory_cleanup`) returns device memory to the driver.
//!
//! Grep-friendly lines (stderr, `--nocapture`):
//! - `PHASE device=<id> step=load|generate|close|cleanup|report start` and `… end (<s> s)`;
//! - `MEMORY <id> <stage>: …` and `MEMORY_POOL <id> <stage>: …` (the memory diagnostic's format,
//!   CubeCL's pools of that device) after the load, after every close (for every device used so
//!   far: `after_close` for the closed device, `after_close_of_<id>` for the earlier ones) and,
//!   in the cleanup mode, after the cleanup (`after_cleanup`, `after_cleanup_of_<id>`);
//! - `NVIDIA_SMI <stage> gpu<i> memory.used <MiB>` from `nvidia-smi` if it is on `PATH` (else one
//!   `NVIDIA_SMI <stage> skipped` line), at `start`, after each load, close and cleanup, and at
//!   `end`;
//! - `PANIC thread=<name or unnamed> id=<ThreadId> at <file:line:col>: <message>` from the test's
//!   panic hook (it then calls the previous hook), for any thread of the process;
//! - `WATCHDOG` if nothing progressed (a phase, a load event, a token, a record) for the
//!   watchdog's time: it names the last phase and ends the process with exit code 3;
//! - `ERROR device=<id> step=<step> (<kind>): <message>` for an operation that failed, and a
//!   final `SUMMARY`. The test fails if any operation failed or any thread panicked.
//!
//! Environment variables:
//! - `POLYPOUS_DEVICE_LOSS_DEVICES`: comma-separated device ids in `polyp devices` form
//!   (`cuda:0,vulkan:discrete_gpu:0,…`; a device may repeat). Default: `cuda:0`, then the Vulkan
//!   devices on the same physical GPU, then every other available GPU device in list order.
//! - `POLYPOUS_DEVICE_LOSS_CLEANUP=1`: after every close, CubeCL's `memory_cleanup` on the closed
//!   device (the backend's test-only `test_queries::memory_cleanup`), then the records again.
//! - `POLYPOUS_DEVICE_LOSS_WATCHDOG_S`: the watchdog's time in seconds (default 600).
//! - `POLYPOUS_DEVICE_LOSS_MODEL`: another GGUF file in place of the 8B (the cloud check runs a
//!   tiny model on lavapipe); `POLYPOUS_DEVICE_LOSS_TOKENS`: tokens to generate (default 16).
//! - `POLYPOUS_TEST_SOFTWARE_VULKAN=1`: software rasterizers (lavapipe) count as GPU devices.
//!
//! The 8B (4.9 GB): `python tools/reference/fetch_fixtures.py tokenizer-llama3-model.gguf`.
//! Without it (and without `POLYPOUS_DEVICE_LOSS_MODEL`) the test **fails** (#151 D4).
//! `#[ignore = "llm"]` and named `llm_*`, so `-- --ignored llm` runs it and `--skip llm` skips it.

#![allow(clippy::unwrap_used, clippy::expect_used)] // Test code: a panic is a test failure.
#![allow(clippy::result_large_err)] // `polypous::Error` is large by design (public-api.md §2 rule 7).

#[path = "common/llm.rs"]
mod llm;

#[cfg(any(feature = "vulkan", feature = "cuda", feature = "metal"))]
mod reproduction {
    use std::path::PathBuf;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::{Duration, Instant};

    use super::llm::*;
    use polypous::text::TextEvent;
    use polypous::{
        BackendKind, CancellationToken, ComputeDtype, DeviceId, DeviceInfo, Engine, EngineConfig,
        Error, KvCacheDtype, LoadOptions, ModelSource, TextRequest, TextSessionOptions,
    };

    /// The process's last progress: when, and what.
    struct Progress {
        at: Instant,
        phase: String,
    }

    static PROGRESS: Mutex<Option<Progress>> = Mutex::new(None);
    static PANICS: AtomicUsize = AtomicUsize::new(0);

    /// Records progress (`phase` names it) for the watchdog.
    fn touch(phase: &str) {
        let mut p = PROGRESS.lock().unwrap_or_else(|e| e.into_inner());
        *p = Some(Progress {
            at: Instant::now(),
            phase: phase.to_string(),
        });
    }

    /// Prints `line` and records it as progress.
    fn record(line: &str) {
        eprintln!("{line}");
        touch(line);
    }

    /// A number from the environment variable `var`, or `default`.
    fn env_number(var: &str, default: u64) -> u64 {
        match std::env::var(var) {
            Ok(v) => v
                .trim()
                .parse()
                .unwrap_or_else(|e| panic!("{var}={v:?}: {e}")),
            Err(_) => default,
        }
    }

    /// The panic hook: a `PANIC` line naming the thread, then the previous hook. Process-wide;
    /// this test owns its binary.
    fn install_panic_hook() {
        let previous = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            PANICS.fetch_add(1, Ordering::SeqCst);
            let thread = std::thread::current();
            let message = info
                .payload()
                .downcast_ref::<&str>()
                .map(|s| (*s).to_string())
                .or_else(|| info.payload().downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "<non-string payload>".to_string());
            let at = info.location().map_or_else(
                || "<unknown>".to_string(),
                |l| format!("{}:{}:{}", l.file(), l.line(), l.column()),
            );
            eprintln!(
                "PANIC thread={} id={:?} at {at}: {}",
                thread.name().unwrap_or("unnamed"),
                thread.id(),
                message.replace('\n', " | ")
            );
            previous(info);
        }));
    }

    /// The watchdog: ends the process with exit code 3 after `limit` without progress.
    fn start_watchdog(limit: Duration) {
        touch("start");
        std::thread::Builder::new()
            .name("device-loss-watchdog".into())
            .spawn(move || {
                loop {
                    std::thread::sleep(Duration::from_secs(5).min(limit));
                    let p = PROGRESS.lock().unwrap_or_else(|e| e.into_inner());
                    let Some(p) = p.as_ref() else { continue };
                    if p.at.elapsed() >= limit {
                        eprintln!(
                            "WATCHDOG no progress for {:.0} s (limit {} s), panics so far {}; last phase: {}",
                            p.at.elapsed().as_secs_f64(),
                            limit.as_secs(),
                            PANICS.load(Ordering::SeqCst),
                            p.phase
                        );
                        std::process::exit(3);
                    }
                }
            })
            .unwrap();
    }

    /// The `NVIDIA_SMI` lines of `stage`.
    fn nvidia_smi(stage: &str) {
        touch(&format!("nvidia-smi {stage}"));
        let out = std::process::Command::new("nvidia-smi")
            .args(["--query-gpu=memory.used", "--format=csv,noheader,nounits"])
            .output();
        match out {
            Ok(o) if o.status.success() => {
                for (i, l) in String::from_utf8_lossy(&o.stdout).lines().enumerate() {
                    record(&format!(
                        "NVIDIA_SMI {stage} gpu{i} memory.used {} MiB",
                        l.trim()
                    ));
                }
            }
            Ok(o) => record(&format!(
                "NVIDIA_SMI {stage} failed: {} {}",
                o.status,
                String::from_utf8_lossy(&o.stderr)
                    .trim()
                    .replace('\n', " | ")
            )),
            Err(e) => record(&format!(
                "NVIDIA_SMI {stage} skipped: nvidia-smi could not be run ({e})"
            )),
        }
    }

    /// The `MEMORY` line and the `MEMORY_POOL` lines of `device` at `stage`.
    fn pools(device: &DeviceInfo, stage: &str) {
        let (totals, details) = memory_now(device, stage);
        record(&format!("MEMORY {} {stage}: {totals}", device.id));
        for l in details {
            record(&l);
        }
    }

    /// Runs `f` as `step` of `device` between its `PHASE` lines.
    fn phase<T>(device: &DeviceInfo, step: &str, f: impl FnOnce() -> T) -> T {
        record(&format!("PHASE device={} step={step} start", device.id));
        let started = Instant::now();
        let out = f();
        record(&format!(
            "PHASE device={} step={step} end ({:.1} s)",
            device.id,
            secs(started.elapsed())
        ));
        out
    }

    /// The model file: `POLYPOUS_DEVICE_LOSS_MODEL`, else the exit test's 8B.
    fn model_file() -> PathBuf {
        if let Some(p) = std::env::var_os("POLYPOUS_DEVICE_LOSS_MODEL") {
            let p = PathBuf::from(p);
            assert!(
                p.is_file(),
                "POLYPOUS_DEVICE_LOSS_MODEL: {} is no file",
                p.display()
            );
            return p;
        }
        let suite = read_json(&root().join("fixtures/small/llama3_8b/suite.json"));
        let model = &suite["model"];
        fetched(
            model["file"].as_str().unwrap(),
            model["entry"].as_str().unwrap(),
        )
        .unwrap_or_else(|e| panic!("{e}"))
    }

    /// An engine with every device of the machine (software rasterizers only with
    /// `POLYPOUS_TEST_SOFTWARE_VULKAN=1`), and its available GPU devices.
    fn engine() -> (Engine, Vec<DeviceInfo>) {
        let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("llm-device-loss");
        let _ = std::fs::remove_dir_all(&dir);
        let mut config = EngineConfig::default();
        config.probe_cache_dir = Some(dir.join("probe-cache"));
        config.software_rasterizers =
            std::env::var("POLYPOUS_TEST_SOFTWARE_VULKAN").is_ok_and(|v| v == "1");
        let engine = Engine::new(config).unwrap();
        let devices = engine
            .devices()
            .into_iter()
            .filter(|d| d.backend != BackendKind::Cpu)
            .filter(|d| {
                let available = d.status.is_available();
                if !available {
                    eprintln!("SKIP device {}: {:?}", d.id, d.status);
                }
                available
            })
            .collect();
        (engine, devices)
    }

    /// The default order: `cuda:0`, the Vulkan devices on its physical GPU, then the rest in list
    /// order.
    pub(super) fn default_order(devices: &[DeviceInfo]) -> Vec<DeviceInfo> {
        let first = devices
            .iter()
            .find(|d| d.id == DeviceId::Cuda { index: 0 })
            .cloned();
        let mut order: Vec<DeviceInfo> = first.iter().cloned().collect();
        if let Some(gpu) = first.as_ref().and_then(|d| d.physical_gpu) {
            order.extend(
                devices
                    .iter()
                    .filter(|d| d.backend == BackendKind::Vulkan && d.physical_gpu == Some(gpu))
                    .cloned(),
            );
        }
        for d in devices {
            if !order.iter().any(|o| o.id == d.id) {
                order.push(d.clone());
            }
        }
        order
    }

    /// The devices to run: `POLYPOUS_DEVICE_LOSS_DEVICES` (looked up among every device of the
    /// engine, available or not), else [`default_order`].
    fn selected(engine: &Engine, available: &[DeviceInfo]) -> Vec<DeviceInfo> {
        let Ok(list) = std::env::var("POLYPOUS_DEVICE_LOSS_DEVICES") else {
            return default_order(available);
        };
        let all = engine.devices();
        list.split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| {
                let id = DeviceId::parse(s).unwrap_or_else(|e| panic!("{e}"));
                all.iter().find(|d| d.id == id).cloned().unwrap_or_else(|| {
                    let ids: Vec<String> = all.iter().map(|d| d.id.to_string()).collect();
                    panic!("POLYPOUS_DEVICE_LOSS_DEVICES: no device {id} (devices: {ids:?})")
                })
            })
            .collect()
    }

    /// Prints an `ERROR` line; counts it.
    fn error(errors: &mut usize, device: &DeviceInfo, step: &str, e: &Error) {
        *errors += 1;
        record(&format!(
            "ERROR device={} step={step} ({}): {} [device {:?}, node {:?}]",
            device.id,
            e.kind,
            e.message.replace('\n', " | "),
            e.context.device,
            e.context.node
        ));
    }

    /// Generates `tokens` greedy tokens of `prompt` in a new session (context 512, the exit
    /// test's), then closes the session.
    fn generate(
        model: &polypous::Model,
        device: &DeviceInfo,
        prompt: &str,
        tokens: u64,
    ) -> Result<(), Error> {
        let chat = model.text_generation()?;
        let session = chat.new_session(TextSessionOptions {
            max_context: Some(512),
            ..TextSessionOptions::default()
        })?;
        let mut request = TextRequest::prompt(prompt);
        request.temperature = Some(0.0);
        request.max_tokens = Some(Some(tokens.try_into().unwrap()));
        let mut text = String::new();
        let mut n = 0u64;
        let result = session.generate(request, &CancellationToken::new(), |event| match event {
            TextEvent::PromptProcessed { prompt_tokens, .. } => {
                touch(&format!(
                    "{} prompt processed ({prompt_tokens} tokens)",
                    device.id
                ));
            }
            TextEvent::Token { text_delta, .. } => {
                n += 1;
                text.push_str(&text_delta);
                touch(&format!("{} token {n}", device.id));
            }
            TextEvent::Finished { text_delta, .. } => text.push_str(&text_delta),
            _ => {}
        });
        session.close();
        result?;
        record(&format!(
            "GENERATED device={} tokens={n} text={text:?}",
            device.id
        ));
        Ok(())
    }

    pub(super) fn run() {
        install_panic_hook();
        let limit = Duration::from_secs(env_number("POLYPOUS_DEVICE_LOSS_WATCHDOG_S", 600).max(1));
        start_watchdog(limit);
        let cleanup = std::env::var("POLYPOUS_DEVICE_LOSS_CLEANUP").is_ok_and(|v| v == "1");
        let tokens = env_number("POLYPOUS_DEVICE_LOSS_TOKENS", 16);
        let file = model_file();
        nvidia_smi("start");
        let (engine, available) = engine();
        let devices = selected(&engine, &available);
        assert!(!devices.is_empty(), "no available GPU device");
        let ids: Vec<String> = devices.iter().map(|d| d.id.to_string()).collect();
        record(&format!(
            "DEVICE_LOSS model {} devices {} cleanup {cleanup} watchdog {} s tokens {tokens}",
            file.display(),
            ids.join(","),
            limit.as_secs()
        ));
        for d in &devices {
            record(&format!(
                "DEVICE {}: {} ({:?}), physical_gpu {:?}, dedicated_memory {:?}, free_memory {:?}",
                d.id, d.name, d.kind, d.physical_gpu, d.dedicated_memory, d.free_memory
            ));
        }
        let mut errors = 0usize;
        let mut used: Vec<DeviceInfo> = Vec::new();
        // The records after a close or cleanup (`what`) of `device`, for every device used so far.
        let records = |used: &[DeviceInfo], device: &DeviceInfo, what: &str| {
            phase(device, "report", || {
                for u in used {
                    let stage = if u.id == device.id {
                        what.to_string()
                    } else {
                        format!("{what}_of_{}", device.id)
                    };
                    pools(u, &stage);
                }
                nvidia_smi(&format!("{what}_of_{}", device.id));
            });
        };
        for device in &devices {
            if !used.iter().any(|u| u.id == device.id) {
                used.push(device.clone());
            }
            let mut options = LoadOptions::default();
            options.compute_dtype = ComputeDtype::F32;
            options.kv_cache_dtype = KvCacheDtype::F16;
            options.device = Some(device.id);
            let loaded = phase(device, "load", || {
                engine.load(
                    ModelSource::path(&file),
                    options,
                    &CancellationToken::new(),
                    |e| touch(&format!("{} load {e:?}", device.id)),
                )
            });
            let model = match loaded {
                Ok(m) => m,
                Err(e) => {
                    error(&mut errors, device, "load", &e);
                    records(&used, device, "after_failed_load");
                    continue;
                }
            };
            phase(device, "report", || {
                pools(device, "after_load");
                nvidia_smi(&format!("after_load_of_{}", device.id));
            });
            let generated = phase(device, "generate", || {
                generate(&model, device, "Alice was", tokens)
            });
            if let Err(e) = generated {
                error(&mut errors, device, "generate", &e);
            }
            phase(device, "close", || model.close());
            records(&used, device, "after_close");
            if cleanup {
                let id = backend_id(device);
                let cleaned = phase(device, "cleanup", || {
                    polypous_backend::test_queries::memory_cleanup(id)
                });
                if let Err(e) = cleaned {
                    errors += 1;
                    record(&format!("ERROR device={} step=cleanup: {e}", device.id));
                }
                records(&used, device, "after_cleanup");
            }
        }
        nvidia_smi("end");
        let panics = PANICS.load(Ordering::SeqCst);
        record(&format!(
            "SUMMARY devices {} errors {errors} panics {panics}",
            devices.len()
        ));
        assert!(
            errors == 0 && panics == 0,
            "{errors} operation(s) failed, {panics} thread(s) panicked (the ERROR and PANIC lines)"
        );
    }
}

/// #241 Part A: every selected GPU device in one process (module documentation).
#[cfg(any(feature = "vulkan", feature = "cuda", feature = "metal"))]
#[test]
#[ignore = "llm"]
fn llm_device_loss_in_one_process() {
    let _one = llm::one_model_at_a_time();
    reproduction::run();
}
