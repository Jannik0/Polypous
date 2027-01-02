//! Uploads that are freed before any kernel used them must not overwrite later uploads (upstream
//! register M3-17, #260; testing-strategy.md §3.17). On a Vulkan integrated GPU, CubeCL 0.11.3
//! copies an upload straight into mapped memory when the queue looks idle, while an earlier upload
//! to the same memory may still wait in wgpu's queue; the backend's upload barrier
//! (`polypous-backend`, `tensor/upload_order.rs`) orders them. This test drives the paths of the
//! public API that free uploads unused, from several threads while other threads keep the device
//! busy, and compares every result with the CPU's:
//!
//! - **a rejected call:** `Model::run` uploads every value, then the runtime rejects the call for
//!   an input of the wrong shape, and every upload is freed unused;
//! - **an unused graph input** (freed at the start of the run) followed by nodes that upload host
//!   data before any kernel (`core.constant`, `core.arange`);
//! - **a model dropped unused** before the next model is loaded on the device.
//!
//! The model is a batch norm with params of distinct values (running mean `-3 - c`, variance
//! `4 + c`, weight `1.5 + c / 10`, bias `10 + c`), the unused input is `-1000 - i`, and the
//! constant and the range have their own values, so any buffer holding another's bytes shows.
//!
//! A GPU test, on every available GPU device. It can fail only on a Vulkan integrated GPU; in the
//! cloud it runs on lavapipe (a CPU device, no mapped memory), where it checks the paths but can't
//! show the race:
//!
//! ```text
//! VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json POLYPOUS_TEST_SOFTWARE_VULKAN=1 \
//!   cargo test -p polypous --features vulkan --test upload_order -- --include-ignored --nocapture
//! ```
//!
//! `POLYPOUS_UPLOAD_ORDER_ROUNDS` sets the rounds per worker thread (default 16). The test-only
//! `POLYPOUS_TEST_SKIP_UPLOAD_BARRIER=1` turns the barrier off; the test prints which mode it runs
//! in (`UPLOAD BARRIER …`).
//!
//! **Coverage, not a reproduction.** The test covers the library paths, but it doesn't reproduce
//! the race: on the reference machine's Iris Xe it caught nothing with the barrier skipped (0 of
//! 20 runs of 64 rounds, 2027-01-02). The negative check stays `reference_ops`'s
//! `stress_m3_17_ops_with_params_in_parallel` with the old harness and the barrier skipped
//! (testing-strategy.md §3.17).

#![allow(clippy::unwrap_used, clippy::expect_used)] // Test code: a panic is a test failure.
#![allow(clippy::result_large_err)] // `polypous::Error` is large by design (public-api.md §2 rule 7).

#[cfg(any(feature = "vulkan", feature = "cuda", feature = "metal"))]
mod gpu {
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    use polypous::{
        BackendKind, CancellationToken, DeviceId, DeviceInfo, Dtype, Engine, EngineConfig,
        ErrorKind, Graph, GraphLoadOptions, Model, NamedTensor, TensorData, tensor_file,
    };
    use serde_json::json;

    /// Channels of the batch norm.
    const C: usize = 4;
    /// The input shape `[N, C, L]`.
    const SHAPE: [u64; 3] = [2, C as u64, 3];
    const NUMEL: usize = 2 * C * 3;
    /// Worker threads (the paths above) and busy threads (large runs that keep the queue busy).
    const WORKERS: usize = 4;
    const BUSY: usize = 2;
    /// The tolerance of the `nn.batch_norm` op fixtures (testing-strategy.md §3.2): the batch
    /// norm is the only inexact op here (the adds are exactly rounded on every device). No two
    /// tensors of the test hold the same value at the same position, so a buffer holding
    /// another's bytes moves outputs by far more.
    const ATOL: f32 = 1e-5;
    const RTOL: f32 = 1e-3;

    fn f32_tensor(shape: &[u64], values: &[f32]) -> TensorData {
        TensorData::new(
            Dtype::F32,
            shape.to_vec(),
            values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        )
        .unwrap()
    }

    fn f32_values(tensor: &TensorData) -> Vec<f32> {
        assert_eq!(tensor.dtype, Dtype::F32);
        let (chunks, _) = tensor.bytes.as_chunks::<4>();
        chunks.iter().map(|b| f32::from_le_bytes(*b)).collect()
    }

    /// `y = batch_norm(x + constant) + reshape(arange(NUMEL))`, with an input `unused` that no
    /// node reads. The constant and the range come first, so their uploads run before any kernel
    /// of the run, right after `unused` was freed.
    fn graph() -> Graph {
        let constant: Vec<f32> = (0..NUMEL).map(|i| 0.25 + i as f32 / 64.0).collect();
        let doc = json!({
            "format": "polypous.graph", "format_version": 1, "opsets": { "core": 1, "nn": 1 },
            "name": "upload_order",
            "inputs": [
                { "name": "x", "dtype": "float", "shape": SHAPE },
                { "name": "unused", "dtype": "float", "shape": SHAPE }
            ],
            "outputs": [ { "name": "y", "value": "y" } ],
            "params": [
                { "name": "bn.running_mean", "dtype": "float", "shape": [C] },
                { "name": "bn.running_var", "dtype": "float", "shape": [C] },
                { "name": "bn.weight", "dtype": "float", "shape": [C] },
                { "name": "bn.bias", "dtype": "float", "shape": [C] }
            ],
            "nodes": [
                { "id": "c", "op": "core.constant",
                  "attrs": { "dtype": "float", "shape": SHAPE, "values": constant } },
                { "id": "r", "op": "core.arange", "attrs": { "end": NUMEL, "dtype": "float" } },
                { "id": "xc", "op": "core.add", "inputs": { "a": "x", "b": "c" } },
                { "id": "bn", "op": "nn.batch_norm", "inputs": { "x": "xc" },
                  "params": { "running_mean": "bn.running_mean", "running_var": "bn.running_var",
                              "weight": "bn.weight", "bias": "bn.bias" } },
                { "id": "rs", "op": "core.reshape", "inputs": { "x": "r" },
                  "attrs": { "shape": SHAPE } },
                { "id": "y", "op": "core.add", "inputs": { "a": "bn", "b": "rs" } }
            ]
        });
        Graph::from_json(&doc.to_string()).unwrap()
    }

    /// The params, each with values no other tensor of the test has.
    fn write_weights(dir: &Path) -> PathBuf {
        let per_channel = |f: fn(f32) -> f32| -> Vec<f32> { (0..C).map(|c| f(c as f32)).collect() };
        let tensors = vec![
            NamedTensor::new(
                "bn.running_mean",
                f32_tensor(&[C as u64], &per_channel(|c| -3.0 - c)),
            ),
            NamedTensor::new(
                "bn.running_var",
                f32_tensor(&[C as u64], &per_channel(|c| 4.0 + c)),
            ),
            NamedTensor::new(
                "bn.weight",
                f32_tensor(&[C as u64], &per_channel(|c| 1.5 + c / 10.0)),
            ),
            NamedTensor::new(
                "bn.bias",
                f32_tensor(&[C as u64], &per_channel(|c| 10.0 + c)),
            ),
        ];
        let path = dir.join("upload_order.safetensors");
        tensor_file::write(&path, &tensors).unwrap();
        path
    }

    fn load(engine: &Engine, graph: &Graph, weights: &Path, device: DeviceId) -> Model {
        let mut options = GraphLoadOptions::default();
        options.weights = Some(weights.to_path_buf());
        options.device = Some(device);
        engine
            .load_graph(graph, options, &CancellationToken::new())
            .unwrap()
    }

    /// The call of thread `thread`, round `round`: `x` in [-2, 2), distinct per call, and the
    /// unused input at `-1000 - i`.
    fn call(thread: usize, round: usize) -> Vec<NamedTensor> {
        let seed = (thread * 7919 + round * 104_729) as u32;
        let x: Vec<f32> = (0..NUMEL as u32)
            .map(|i| {
                let v = seed.wrapping_add(i).wrapping_mul(2_654_435_761) >> 8;
                v as f32 / (1u32 << 24) as f32 * 4.0 - 2.0
            })
            .collect();
        let unused: Vec<f32> = (0..NUMEL).map(|i| -1000.0 - i as f32).collect();
        vec![
            NamedTensor::new("x", f32_tensor(&SHAPE, &x)),
            NamedTensor::new("unused", f32_tensor(&SHAPE, &unused)),
        ]
    }

    fn output(model: &Model, inputs: Vec<NamedTensor>) -> Vec<f32> {
        let out = model
            .run(inputs, vec![], &CancellationToken::new())
            .unwrap();
        f32_values(&out.outputs[0].tensor)
    }

    /// `Err` with the first element outside the tolerance.
    fn compare(what: &str, actual: &[f32], expected: &[f32]) -> Result<(), String> {
        assert_eq!(actual.len(), expected.len());
        for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
            // A NaN fails: the comparison is false.
            let within = (a - e).abs() <= ATOL + RTOL * e.abs();
            if !within {
                return Err(format!("{what}: element {i} is {a}, expected {e}"));
            }
        }
        Ok(())
    }

    /// One worker's rounds on `device`: every path of the module documentation, every result
    /// compared with the CPU's.
    fn worker(
        engine: &Engine,
        graph: &Graph,
        weights: &Path,
        device: DeviceId,
        thread: usize,
        rounds: usize,
    ) -> Vec<String> {
        let cpu = load(engine, graph, weights, DeviceId::Cpu);
        let mut problems = Vec::new();
        let mut model = load(engine, graph, weights, device);
        for round in 0..rounds {
            if round % 4 == 3 {
                // A model dropped unused, then the next one loaded into the memory it freed.
                drop(model);
                drop(load(engine, graph, weights, device));
                model = load(engine, graph, weights, device);
            }
            let expected = output(&cpu, call(thread, round));
            // A rejected call: `x` of the wrong shape, after every value was uploaded.
            let mut wrong = call(thread, round + 1_000_000);
            wrong[0] = NamedTensor::new("x", f32_tensor(&[2, C as u64, 2], &[7.0; 2 * C * 2]));
            let err = model
                .run(wrong, vec![], &CancellationToken::new())
                .unwrap_err();
            assert_eq!(err.kind, ErrorKind::InvalidInput, "{err}");
            // The call that must give the CPU's result.
            let actual = output(&model, call(thread, round));
            if let Err(problem) = compare(
                &format!("thread {thread} round {round}"),
                &actual,
                &expected,
            ) {
                problems.push(problem);
            }
        }
        problems
    }

    /// A large batch norm run over and over until `stop`, to keep the device's queue busy.
    fn busy(engine: &Engine, dir: &Path, device: DeviceId, stop: &AtomicBool) {
        const BIG: [u64; 3] = [64, C as u64, 16_384];
        let doc = json!({
            "format": "polypous.graph", "format_version": 1, "opsets": { "nn": 1 },
            "inputs": [ { "name": "x", "dtype": "float", "shape": BIG } ],
            "outputs": [ { "name": "y", "value": "bn" } ],
            "params": [
                { "name": "m", "dtype": "float", "shape": [C] },
                { "name": "v", "dtype": "float", "shape": [C] }
            ],
            "nodes": [ { "id": "bn", "op": "nn.batch_norm", "inputs": { "x": "x" },
                         "params": { "running_mean": "m", "running_var": "v" } } ]
        });
        let graph = Graph::from_json(&doc.to_string()).unwrap();
        let path = dir.join("busy.safetensors");
        if !path.is_file() {
            let tensors = vec![
                NamedTensor::new("m", f32_tensor(&[C as u64], &[0.5; C])),
                NamedTensor::new("v", f32_tensor(&[C as u64], &[2.0; C])),
            ];
            tensor_file::write(&path, &tensors).unwrap();
        }
        let model = load(engine, &graph, &path, device);
        let numel = BIG.iter().product::<u64>() as usize;
        let x = f32_tensor(&BIG, &vec![1.0; numel]);
        while !stop.load(Ordering::Relaxed) {
            output(&model, vec![NamedTensor::new("x", x.clone())]);
        }
    }

    pub(super) fn run() {
        let rounds: usize = std::env::var("POLYPOUS_UPLOAD_ORDER_ROUNDS")
            .ok()
            .map(|v| v.parse().expect("POLYPOUS_UPLOAD_ORDER_ROUNDS is a number"))
            .unwrap_or(16);
        let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("upload-order");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut config = EngineConfig::default();
        config.software_rasterizers =
            std::env::var("POLYPOUS_TEST_SOFTWARE_VULKAN").is_ok_and(|v| v == "1");
        config.probe_cache_dir = Some(dir.join("probe-cache"));
        let engine = Engine::new(config).unwrap();
        if polypous_backend::tensor::upload_barrier_skipped() {
            eprintln!(
                "UPLOAD BARRIER skipped ({}=1): the M3-17 workaround is off",
                polypous_backend::tensor::SKIP_BARRIER_VAR
            );
        } else {
            eprintln!("UPLOAD BARRIER active (on Vulkan integrated GPUs)");
        }
        let devices: Vec<DeviceInfo> = engine
            .devices()
            .into_iter()
            .filter(|d| d.backend != BackendKind::Cpu && d.status.is_available())
            .collect();
        assert!(!devices.is_empty(), "no available GPU device");
        let graph = graph();
        let weights = write_weights(&dir);
        let mut problems = Vec::new();
        for device in &devices {
            let id = device.id;
            let stop = Arc::new(AtomicBool::new(false));
            let found: Vec<String> = std::thread::scope(|s| {
                let busy_threads: Vec<_> = (0..BUSY)
                    .map(|_| {
                        let (engine, dir, stop) = (&engine, &dir, Arc::clone(&stop));
                        s.spawn(move || busy(engine, dir, id, &stop))
                    })
                    .collect();
                let workers: Vec<_> = (0..WORKERS)
                    .map(|thread| {
                        let (engine, graph, weights) = (&engine, &graph, &weights);
                        s.spawn(move || worker(engine, graph, weights, id, thread, rounds))
                    })
                    .collect();
                let found = workers
                    .into_iter()
                    .flat_map(|w| w.join().expect("a worker panicked"))
                    .collect();
                stop.store(true, Ordering::Relaxed);
                for b in busy_threads {
                    b.join().expect("a busy thread panicked");
                }
                found
            });
            eprintln!(
                "UPLOAD ORDER {id}: {WORKERS} workers × {rounds} rounds, {} wrong result(s)",
                found.len()
            );
            problems.extend(found.into_iter().map(|p| format!("{id}: {p}")));
        }
        assert!(
            problems.is_empty(),
            "{} wrong result(s):\n{}",
            problems.len(),
            problems.join("\n")
        );
    }
}

/// See the module documentation.
#[cfg(any(feature = "vulkan", feature = "cuda", feature = "metal"))]
#[test]
#[ignore = "gpu"]
fn gpu_uploads_freed_unused_leave_later_uploads_intact() {
    gpu::run();
}
