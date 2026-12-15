//! Weights from a resolved weight map (`docs/specs/runtime.md` §2, polyp-format.md §10.7): the
//! checks of steps 1–4 at and past their limits, quantized `nn.linear`/`nn.embedding` against
//! the same graph on the dequantized params (quantization.md §6's tolerance), dequantize-on-load,
//! host transforms, casts, progress and cancellation, and the GGUF error mapping (formats.md
//! §2.5). Malformed or hostile maps must never panic.

#![allow(clippy::unwrap_used, clippy::expect_used)] // Test code: a panic is a test failure.

mod support;

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use polypous_backend::device::DeviceId;
use polypous_backend::{DType, DynTensor};
use polypous_formats::gguf::{GgmlType, GgufFile};
use polypous_formats::safetensors::Dtype as St;
use polypous_ir::{ComputeDtype, Graph};
use polypous_polyp::source::StorageDtype;
use polypous_polyp::weights::{ResolvedEntry, ResolvedTransform, ResolvedWeightMap};
use polypous_quant::{BlockType, QStorage, dequantize_host};
use polypous_runtime::{
    CancellationToken, ErrorKind, LoadOptions, LoadProgress, Model, Params, Plan, PlanOptions,
    RunMode, RunOptions, RuntimeError, WeightProblem, gguf_error_kind,
};
use serde_json::json;
use support::*;

const CPU: DeviceId = DeviceId::Cpu;

// ---------------------------------------------------------------------------------------------
// Files.

/// A fresh directory for one test's files. `test` may contain a device id (`cuda:0`): every
/// character but ASCII letters, digits, `-` and `_` becomes `-`, since Windows paths forbid `:`
/// and others.
fn temp_dir(test: &str) -> PathBuf {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let test: String = test
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '-'
            }
        })
        .collect();
    let dir = std::env::temp_dir().join(format!(
        "polypous-weight-map-{}-{test}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// One tensor of a GGUF file: name, ggml type id, shape in graph order, data.
struct GgufTensor {
    name: &'static str,
    ty: u32,
    shape: Vec<usize>,
    data: Vec<u8>,
}

/// A GGUF v3 file without metadata, alignment 32 (formats.md §2.1).
fn gguf_bytes(tensors: &[GgufTensor]) -> Vec<u8> {
    let align = |n: usize| n.div_ceil(32) * 32;
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes());
    let mut offset = 0usize;
    for t in tensors {
        out.extend_from_slice(&(t.name.len() as u64).to_le_bytes());
        out.extend_from_slice(t.name.as_bytes());
        out.extend_from_slice(&(t.shape.len() as u32).to_le_bytes());
        for &d in t.shape.iter().rev() {
            out.extend_from_slice(&(d as u64).to_le_bytes());
        }
        out.extend_from_slice(&t.ty.to_le_bytes());
        out.extend_from_slice(&(offset as u64).to_le_bytes());
        offset = align(offset + t.data.len());
    }
    out.resize(align(out.len()), 0);
    for t in tensors {
        out.extend_from_slice(&t.data);
        out.resize(align(out.len()), 0);
    }
    out
}

fn write_gguf(dir: &Path, name: &str, tensors: &[GgufTensor]) -> PathBuf {
    let path = dir.join(name);
    std::fs::write(&path, gguf_bytes(tensors)).unwrap();
    path
}

fn storage_of(t: GgmlType) -> StorageDtype {
    match t {
        GgmlType::F32 => StorageDtype::F32,
        GgmlType::F16 => StorageDtype::F16,
        GgmlType::BF16 => StorageDtype::Bf16,
        other => StorageDtype::Ggml(other),
    }
}

/// The resolved entry of tensor `tensor` of GGUF file `path` for `param`, as the `.polyp` layer
/// builds it without views or transforms.
fn gguf_entry(path: &Path, tensor: &str, param: &str) -> ResolvedEntry {
    let file = GgufFile::open(path).unwrap();
    let info = file.info(tensor).unwrap();
    ResolvedEntry {
        param: param.into(),
        file: path.to_path_buf(),
        tensor: tensor.into(),
        storage_dtype: storage_of(info.ggml_type()),
        shape: info.shape().iter().map(|&d| d as u64).collect(),
        byte_range: info.byte_range(),
        host_transform: vec![],
    }
}

fn map(entries: Vec<ResolvedEntry>) -> ResolvedWeightMap {
    ResolvedWeightMap {
        graph: "main".into(),
        entries,
    }
}

// ---------------------------------------------------------------------------------------------
// Quantized blocks with finite scales.

/// Deterministic bytes.
fn bytes(n: usize, seed: u64) -> Vec<u8> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(7);
    (0..n)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 56) as u8
        })
        .collect()
}

/// `rows · (row_len / B)` blocks of `ty` with random quants and positive `f16` scales in
/// `[2^-7, 2^-6)` (no NaN or infinity), so the dequantized values are ordinary numbers.
fn blocks(ty: BlockType, rows: usize, row_len: usize, seed: u64) -> Vec<u8> {
    let (b, s) = (ty.block_size(), ty.block_bytes());
    let count = rows * row_len / b;
    let mut out = bytes(count * s, seed);
    // Offsets of the f16 scale fields per block (ggml's block structs).
    let scales: &[usize] = match ty {
        BlockType::Q8_0 | BlockType::Q4_0 => &[0],
        BlockType::Q4_K | BlockType::Q5_K => &[0, 2],
        BlockType::Q6_K => &[208],
        _ => panic!("no layout for {ty}"),
    };
    for k in 0..count {
        for &off in scales {
            let bits: u16 = 0x2000 | u16::from(out[k * s + off]) << 3;
            out[k * s + off..k * s + off + 2].copy_from_slice(&bits.to_le_bytes());
        }
    }
    out
}

// ---------------------------------------------------------------------------------------------
// The quantized graph.

const VOCAB: usize = 16;
const DIM: usize = 256;

/// `emb = embedding(ids, tok)`, `h = linear(emb, w1, b1)`, `logits = linear(emb, tok)` (tied):
/// every output is one op on exact inputs, so each can be compared with its own tolerance.
fn quant_graph() -> Graph {
    graph(&json!({
        "format": "polypous.graph", "format_version": 1, "opsets": { "nn": 1 },
        "dims": { "batch": { "max": 4 }, "seq": { "max": 64 } },
        "inputs": [ { "name": "ids", "dtype": "i64", "shape": ["batch", "seq"] } ],
        "outputs": [
            { "name": "emb", "value": "emb" },
            { "name": "h", "value": "fc" },
            { "name": "logits", "value": "head" }
        ],
        "params": [
            { "name": "tok", "dtype": "float", "shape": [VOCAB, DIM] },
            { "name": "w1", "dtype": "float", "shape": [DIM, DIM] },
            { "name": "b1", "dtype": "float", "shape": [DIM] },
            { "name": "unused", "dtype": "float", "shape": [32] }
        ],
        "nodes": [
            { "id": "emb", "op": "nn.embedding", "inputs": { "ids": "ids" }, "params": { "weight": "tok" } },
            { "id": "fc", "op": "nn.linear", "inputs": { "x": "emb" }, "params": { "weight": "w1", "bias": "b1" } },
            { "id": "head", "op": "nn.linear", "inputs": { "x": "emb" }, "params": { "weight": "tok" } }
        ]
    }))
}

struct QuantFiles {
    dir: PathBuf,
    path: PathBuf,
    /// The dequantized `f32` values of `tok` and `w1`, `b1`'s values.
    tok: Vec<f32>,
    w1: Vec<f32>,
    b1: Vec<f32>,
}

/// A GGUF file with `tok` and `w1` in `ty`, `b1` in `F32`, `unused` in `F32`.
fn quant_files(test: &str, ty: BlockType) -> QuantFiles {
    let dir = temp_dir(test);
    let tok_blocks = blocks(ty, VOCAB, DIM, 11);
    let w1_blocks = blocks(ty, DIM, DIM, 12);
    let b1 = values(DIM, 13);
    let path = write_gguf(
        &dir,
        "model.gguf",
        &[
            GgufTensor {
                name: "token_embd.weight",
                ty: ty.ggml_id(),
                shape: vec![VOCAB, DIM],
                data: tok_blocks.clone(),
            },
            GgufTensor {
                name: "blk.0.w1",
                ty: ty.ggml_id(),
                shape: vec![DIM, DIM],
                data: w1_blocks.clone(),
            },
            GgufTensor {
                name: "blk.0.b1",
                ty: 0,
                shape: vec![DIM],
                data: f32_bytes(&b1),
            },
            GgufTensor {
                name: "unused",
                ty: 0,
                shape: vec![32],
                data: f32_bytes(&values(32, 14)),
            },
        ],
    );
    QuantFiles {
        tok: dequantize_host(ty, &tok_blocks, &[VOCAB, DIM]).unwrap(),
        w1: dequantize_host(ty, &w1_blocks, &[DIM, DIM]).unwrap(),
        b1,
        dir,
        path,
    }
}

fn quant_map(f: &QuantFiles) -> ResolvedWeightMap {
    map(vec![
        gguf_entry(&f.path, "token_embd.weight", "tok"),
        gguf_entry(&f.path, "blk.0.w1", "w1"),
        gguf_entry(&f.path, "blk.0.b1", "b1"),
        gguf_entry(&f.path, "unused", "unused"),
    ])
}

fn plan(graph: &Graph, device: DeviceId, compute: ComputeDtype) -> Plan {
    Plan::new(
        graph,
        PlanOptions {
            device,
            compute_dtype: compute,
        },
    )
    .unwrap()
}

fn load(graph: &Graph, device: DeviceId, m: &ResolvedWeightMap) -> Result<Model, RuntimeError> {
    Model::from_weight_map(
        plan(graph, device, ComputeDtype::F32),
        m,
        &mut LoadOptions::default(),
    )
}

fn ids(rows: usize, seq: usize, device: DeviceId) -> DynTensor {
    let v: Vec<i64> = (0..rows * seq)
        .map(|k| ((k * 7 + 3) % VOCAB) as i64)
        .collect();
    i64_tensor(&[rows, seq], &v, device)
}

/// quantization.md §6: `|a − e| ≤ 1e-3 · |e| + 1e-5 · Σ_j |w_j · x_j|` per output element, with
/// `e` the float op on the dequantized weight, `Σ` in f64. Returns the largest error divided by
/// its bound.
fn check_linear(what: &str, actual: &[f32], expected: &[f32], x: &[f32], w: &[f32], out: usize) {
    let inn = w.len() / out;
    let rows = x.len() / inn;
    assert_eq!(actual.len(), rows * out, "{what}: length");
    let mut worst = 0.0f64;
    for r in 0..rows {
        for o in 0..out {
            let m: f64 = (0..inn)
                .map(|j| (f64::from(w[o * inn + j]) * f64::from(x[r * inn + j])).abs())
                .sum();
            let (a, e) = (
                f64::from(actual[r * out + o]),
                f64::from(expected[r * out + o]),
            );
            let bound = 1e-3 * e.abs() + 1e-5 * m;
            assert!(
                (a - e).abs() <= bound,
                "{what}[{r}, {o}]: {a} vs {e} (bound {bound})"
            );
            if bound > 0.0 {
                worst = worst.max((a - e).abs() / bound);
            }
        }
    }
    eprintln!("{what}: largest error / tolerance = {worst:.3e}");
}

/// The quantized model on `device` against the same graph with the params dequantized to `f32`
/// and given to the call (the reference formula, quantization.md §6), for `rows` activation rows.
/// The reference always runs on the CPU: §6's tolerance is defined against dequantize and an
/// accurate matmul, and the f32 `nn.linear` of a GPU isn't one everywhere (on `cuda:0` it runs on
/// TF32, #64, M1-9), so a same-device reference would measure that error, not the kernels'.
fn compare_quantized(ty: BlockType, device: DeviceId, rows_list: &[(usize, usize)]) {
    let f = quant_files(&format!("cmp-{}-{device}", ty.name()), ty);
    let g = quant_graph();
    let model = load(&g, device, &quant_map(&f)).unwrap();
    // Both linear weights are kept quantized; the tied one is a single tensor.
    let tok = model.quantized_param("tok").expect("tok stays quantized");
    assert!(model.quantized_param("w1").is_some());
    assert!(model.param("tok").is_none() && model.param("unused").is_none());
    assert!(model.param("b1").is_some());
    if device == CPU {
        // On the CPU the blocks stay in the file's memory map (runtime.md §2 step 5).
        assert!(matches!(tok.storage(), QStorage::Host(_)), "host blocks");
    } else {
        assert!(
            matches!(tok.storage(), QStorage::Device(_)),
            "device chunks"
        );
    }

    // The reference: the graph on the CPU with the dequantized params given to the call.
    let reference = load(&g, CPU, &quant_map(&f)).unwrap();
    let reference_params: Params = [
        ("tok", f32_tensor(&[VOCAB, DIM], &f.tok, CPU)),
        ("w1", f32_tensor(&[DIM, DIM], &f.w1, CPU)),
        ("b1", f32_tensor(&[DIM], &f.b1, CPU)),
        ("unused", f32_tensor(&[32], &values(32, 14), CPU)),
    ]
    .into_iter()
    .map(|(n, t)| (n.to_owned(), t))
    .collect();
    for &(batch, seq) in rows_list {
        let inputs = |on| vec![("ids".to_owned(), ids(batch, seq, on))];
        let q = model
            .run(inputs(device), vec![], &RunOptions::default())
            .unwrap();
        let r = reference
            .run_with(
                inputs(CPU),
                vec![],
                Some(&reference_params),
                RunMode::Inference,
                &RunOptions::default(),
            )
            .unwrap();
        let get = |o: &polypous_runtime::RunOutput, n: &str| read_f32(o.output(n).unwrap());
        // qget_rows: bit-exact for f32 (quantization.md §6).
        let emb = get(&q, "emb");
        assert_eq!(
            emb.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            get(&r, "emb")
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            "{ty} {device}: embedding"
        );
        let what = format!("{ty} {device} rows {}", batch * seq);
        // `h` includes the bias: the bias adds no rounding beyond the tolerance's rtol term.
        check_linear(
            &format!("{what} h"),
            &get(&q, "h"),
            &get(&r, "h"),
            &emb,
            &f.w1,
            DIM,
        );
        check_linear(
            &format!("{what} logits"),
            &get(&q, "logits"),
            &get(&r, "logits"),
            &emb,
            &f.tok,
            VOCAB,
        );
    }
    std::fs::remove_dir_all(&f.dir).ok();
}

const NATIVE: [BlockType; 4] = [
    BlockType::Q8_0,
    BlockType::Q4_K,
    BlockType::Q5_K,
    BlockType::Q6_K,
];

/// 1 and 8 rows run `qmatvec`, 9 and 64 `qmatmul` (quantization.md §4).
const ROWS: [(usize, usize); 4] = [(1, 1), (2, 4), (1, 9), (4, 16)];

#[test]
fn quantized_linear_and_embedding_match_the_dequantized_graph_on_cpu() {
    for ty in NATIVE {
        compare_quantized(ty, CPU, &ROWS);
    }
}

#[test]
#[ignore = "gpu"]
#[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
fn quantized_linear_and_embedding_match_the_dequantized_graph_on_gpus() {
    // Every format on every device; the test fails at the end, listing each failing pair (the
    // panic message of each is printed above).
    let mut failures = Vec::new();
    for device in gpu_devices() {
        for ty in NATIVE {
            let run = std::panic::catch_unwind(|| compare_quantized(ty, device, &ROWS));
            match run {
                Ok(()) => eprintln!("SUMMARY quantized {ty} {device}: within the tolerance"),
                Err(_) => {
                    eprintln!("SUMMARY quantized {ty} {device}: FAILED");
                    failures.push(format!("{ty} on {device}"));
                }
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} failure(s) (messages above): {}",
        failures.len(),
        failures.join(", ")
    );
}

/// Temp-dir names built from device ids are valid on Windows (`cuda:0` has a `:`).
#[test]
fn temp_dir_names_are_valid_paths() {
    let dir = temp_dir("cmp-Q8_0-cuda:0 vulkan:1/x\\y*?");
    let name = dir.file_name().unwrap().to_str().unwrap().to_owned();
    assert!(
        name.chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-'),
        "{name}"
    );
    assert!(name.contains("cmp-Q8_0-cuda-0-vulkan-1-x-y--"), "{name}");
    std::fs::remove_dir_all(&dir).ok();
}

/// runtime.md §7: sessions of one model may run concurrently, so a model with quantized and
/// memory-mapped weights is shared between threads.
#[test]
fn models_are_send_and_sync() {
    fn shared<T: Send + Sync>() {}
    shared::<Model>();
    let f = quant_files("threads", BlockType::Q8_0);
    let model = load(&quant_graph(), CPU, &quant_map(&f)).unwrap();
    std::thread::scope(|s| {
        for k in 0..3 {
            let model = &model;
            s.spawn(move || {
                let out = model
                    .run(
                        vec![("ids".into(), ids(1, k + 1, CPU))],
                        vec![],
                        &RunOptions::default(),
                    )
                    .unwrap();
                assert_eq!(out.output("logits").unwrap().shape(), vec![1, k + 1, VOCAB]);
            });
        }
    });
    std::fs::remove_dir_all(&f.dir).ok();
}

#[test]
fn quantized_weights_with_an_f16_compute_dtype() {
    // qget_rows rounds once to f16; qmatvec's f16 path has its own tolerance (§6), checked by
    // polypous-quant. Here: the load works and the outputs have the compute dtype.
    let f = quant_files("f16", BlockType::Q8_0);
    let model = Model::from_weight_map(
        plan(&quant_graph(), CPU, ComputeDtype::F16),
        &quant_map(&f),
        &mut LoadOptions::default(),
    )
    .unwrap();
    assert!(model.quantized_param("tok").is_some());
    assert_eq!(model.param("b1").unwrap().dtype(), DType::F16);
    let out = model
        .run(
            vec![("ids".into(), ids(1, 3, CPU))],
            vec![],
            &RunOptions::default(),
        )
        .unwrap();
    for name in ["emb", "h", "logits"] {
        assert_eq!(out.output(name).unwrap().dtype(), DType::F16, "{name}");
    }
    // The embedding is the dequantized row rounded once to f16.
    let emb = out.output("emb").unwrap().clone().cast(DType::F32).unwrap();
    let row = ((3usize) % VOCAB) * DIM;
    let want = f32_tensor(&[1, DIM], &f.tok[row..row + DIM], CPU)
        .cast(DType::F16)
        .unwrap()
        .cast(DType::F32)
        .unwrap();
    assert_eq!(
        read_f32(&emb)[..DIM],
        read_f32(&want)[..],
        "f16 embedding row"
    );
    std::fs::remove_dir_all(&f.dir).ok();
}

#[test]
fn quantized_embedding_ids_out_of_range_name_the_node() {
    let f = quant_files("oob", BlockType::Q8_0);
    let model = load(&quant_graph(), CPU, &quant_map(&f)).unwrap();
    let err = model
        .run(
            vec![("ids".into(), i64_tensor(&[1, 2], &[0, VOCAB as i64], CPU))],
            vec![],
            &RunOptions::default(),
        )
        .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::InvalidInput, "{err}");
    assert_eq!(err.node(), Some("emb"));
    assert!(matches!(err, RuntimeError::QuantNode { .. }), "{err:?}");
    std::fs::remove_dir_all(&f.dir).ok();
}

// ---------------------------------------------------------------------------------------------
// Dequantize-on-load, fallback types, host transforms, casts.

/// `y = rms_norm(x, g)`, `z = linear(x, w)`, `e = embedding(ids, t)`.
fn mixed_graph(dim: usize) -> Graph {
    graph(&json!({
        "format": "polypous.graph", "format_version": 1, "opsets": { "nn": 1 },
        "inputs": [
            { "name": "x", "dtype": "float", "shape": [1, dim] },
            { "name": "ids", "dtype": "i64", "shape": [1, 2] }
        ],
        "outputs": [
            { "name": "y", "value": "norm" },
            { "name": "z", "value": "fc" },
            { "name": "e", "value": "emb" }
        ],
        "params": [
            { "name": "g", "dtype": "float", "shape": [dim] },
            { "name": "w", "dtype": "float", "shape": [dim, dim] },
            { "name": "t", "dtype": "float", "shape": [4, dim] }
        ],
        "nodes": [
            { "id": "norm", "op": "nn.rms_norm", "inputs": { "x": "x" }, "params": { "weight": "g" }, "attrs": { "eps": 1e-6 } },
            { "id": "fc", "op": "nn.linear", "inputs": { "x": "x" }, "params": { "weight": "w" } },
            { "id": "emb", "op": "nn.embedding", "inputs": { "ids": "ids" }, "params": { "weight": "t" } }
        ]
    }))
}

#[test]
fn another_use_a_fallback_type_and_a_host_transform_dequantize_when_loading() {
    let dir = temp_dir("dequant");
    let dim = 32;
    let g_blocks = blocks(BlockType::Q8_0, 1, dim, 21);
    let w_blocks = blocks(BlockType::Q4_0, dim, dim, 22);
    let t_blocks = blocks(BlockType::Q8_0, 4, dim, 23);
    let path = write_gguf(
        &dir,
        "m.gguf",
        &[
            GgufTensor {
                name: "g",
                ty: 8,
                shape: vec![dim],
                data: g_blocks.clone(),
            },
            GgufTensor {
                name: "w",
                ty: 2,
                shape: vec![dim, dim],
                data: w_blocks.clone(),
            },
            GgufTensor {
                name: "t",
                ty: 8,
                shape: vec![4, dim],
                data: t_blocks.clone(),
            },
        ],
    );
    let mut t = gguf_entry(&path, "t", "t");
    // A native format with a host transform: dequantized, scaled on the host, cast once.
    t.host_transform = vec![ResolvedTransform::Scale { factor: 0.5 }];
    let m = map(vec![
        gguf_entry(&path, "g", "g"),
        gguf_entry(&path, "w", "w"),
        t,
    ]);
    let model = load(&mixed_graph(dim), CPU, &m).unwrap();
    for name in ["g", "w", "t"] {
        assert!(
            model.quantized_param(name).is_none(),
            "{name} is dequantized"
        );
    }
    let deq = |ty, b: &[u8], shape: &[usize]| dequantize_host(ty, b, shape).unwrap();
    // `g`: another use (rms_norm's weight) of a native format.
    assert_eq!(
        read_f32(model.param("g").unwrap()),
        deq(BlockType::Q8_0, &g_blocks, &[dim])
    );
    // `w`: a fallback type used by nn.linear.
    assert_eq!(
        read_f32(model.param("w").unwrap()),
        deq(BlockType::Q4_0, &w_blocks, &[dim, dim])
    );
    let scaled: Vec<f32> = deq(BlockType::Q8_0, &t_blocks, &[4, dim])
        .iter()
        .map(|v| v * 0.5)
        .collect();
    assert_eq!(read_f32(model.param("t").unwrap()), scaled);
    std::fs::remove_dir_all(&dir).ok();
}

/// A float param stored as `F16`, `BF16` or `F32` in a GGUF file, with a view folded into its
/// range and a host transform, cast once to the compute dtype.
#[test]
fn float_entries_views_transforms_and_casts() {
    let dir = temp_dir("float");
    let raw = values(8 * 4, 31);
    let f16: Vec<u8> = f32_tensor(&[32], &raw, CPU)
        .cast(DType::F16)
        .unwrap()
        .to_data()
        .unwrap()
        .bytes;
    let bf16: Vec<u8> = f32_tensor(&[32], &raw, CPU)
        .cast(DType::BF16)
        .unwrap()
        .to_data()
        .unwrap()
        .bytes;
    let path = write_gguf(
        &dir,
        "f.gguf",
        &[
            // A fused [8, 4] tensor: rows 4..8 are `b` (a split along dim 0, a view).
            GgufTensor {
                name: "fused",
                ty: 1,
                shape: vec![8, 4],
                data: f16.clone(),
            },
            GgufTensor {
                name: "c",
                ty: 30,
                shape: vec![4, 8],
                data: bf16.clone(),
            },
            GgufTensor {
                name: "d",
                ty: 0,
                shape: vec![4],
                data: f32_bytes(&raw[..4]),
            },
        ],
    );
    let doc = json!({
        "format": "polypous.graph", "format_version": 1, "opsets": { "core": 1 },
        "inputs": [ { "name": "x", "dtype": "float", "shape": [1] } ],
        "outputs": [ { "name": "y", "value": "x" } ],
        "params": [
            { "name": "b", "dtype": "float", "shape": [4, 4] },
            { "name": "c", "dtype": "float", "shape": [8, 4] },
            { "name": "d", "dtype": "float", "shape": [4] }
        ],
        "nodes": []
    });
    // Unused params aren't uploaded; give every param a use instead.
    let doc = {
        let mut d = doc;
        d["opsets"] = json!({ "core": 1, "nn": 1 });
        d["inputs"] = json!([{ "name": "x", "dtype": "float", "shape": [1, 4] }]);
        d["outputs"] = json!([
            { "name": "yb", "value": "lb" }, { "name": "yc", "value": "lc" }, { "name": "yd", "value": "nd" }
        ]);
        d["nodes"] = json!([
            { "id": "lb", "op": "nn.linear", "inputs": { "x": "x" }, "params": { "weight": "b" } },
            { "id": "lc", "op": "nn.linear", "inputs": { "x": "x" }, "params": { "weight": "c" } },
            { "id": "nd", "op": "nn.rms_norm", "inputs": { "x": "x" }, "params": { "weight": "d" }, "attrs": { "eps": 1e-6 } }
        ]);
        d
    };
    let g = graph(&doc);
    let mut b = gguf_entry(&path, "fused", "b");
    b.shape = vec![4, 4];
    b.byte_range = b.byte_range.start + 16 * 2..b.byte_range.end;
    let mut c = gguf_entry(&path, "c", "c");
    c.host_transform = vec![ResolvedTransform::Transpose];
    let m = map(vec![b, c, gguf_entry(&path, "d", "d")]);

    let widened = |bytes: &[u8], dtype| {
        read_f32(
            &tensor(dtype, &[bytes.len() / 2], bytes.to_vec(), CPU)
                .cast(DType::F32)
                .unwrap(),
        )
    };
    let f16_values = widened(&f16, DType::F16);
    let bf16_values = widened(&bf16, DType::BF16);
    let mut transposed = vec![0.0f32; 32];
    for i in 0..4 {
        for j in 0..8 {
            transposed[j * 4 + i] = bf16_values[i * 8 + j];
        }
    }

    for compute in [ComputeDtype::F32, ComputeDtype::F16, ComputeDtype::Bf16] {
        let model = Model::from_weight_map(plan(&g, CPU, compute), &m, &mut LoadOptions::default())
            .unwrap();
        let dt = match compute {
            ComputeDtype::F32 => DType::F32,
            ComputeDtype::F16 => DType::F16,
            _ => DType::BF16,
        };
        // Each value rounded once from its exact f32 value.
        let once = |v: &[f32], shape: &[usize]| {
            read_f32(
                &f32_tensor(shape, v, CPU)
                    .cast(dt)
                    .unwrap()
                    .cast(DType::F32)
                    .unwrap(),
            )
        };
        let got = |n: &str| {
            let t = model.param(n).unwrap();
            assert_eq!(t.dtype(), dt, "{n} {compute:?}");
            read_f32(&t.clone().cast(DType::F32).unwrap())
        };
        assert_eq!(got("b"), once(&f16_values[16..], &[4, 4]), "{compute:?} b");
        assert_eq!(got("c"), once(&transposed, &[8, 4]), "{compute:?} c");
        assert_eq!(got("d"), once(&raw[..4], &[4]), "{compute:?} d");
    }
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn safetensors_files_of_a_map() {
    let dir = temp_dir("st");
    let w = values(6, 41);
    let path = dir.join("model.safetensors");
    std::fs::write(
        &path,
        weight_bytes(&[
            ("other", St::F32, vec![2], f32_bytes(&[1.0, 2.0])),
            ("lin", St::F32, vec![3, 2], f32_bytes(&w)),
        ]),
    )
    .unwrap();
    let file = polypous_formats::safetensors::SafetensorsFile::open(&path).unwrap();
    let info = file.info("lin").unwrap();
    let header = u64::from_le_bytes(std::fs::read(&path).unwrap()[..8].try_into().unwrap());
    let (begin, end) = info.data_offsets();
    let start = 8 + header;
    let entry = ResolvedEntry {
        param: "fc.weight".into(),
        file: path.clone(),
        tensor: "lin".into(),
        storage_dtype: StorageDtype::F32,
        shape: vec![3, 2],
        byte_range: start + begin as u64..start + end as u64,
        host_transform: vec![],
    };
    let g = graph(&json!({
        "format": "polypous.graph", "format_version": 1, "opsets": { "nn": 1 },
        "inputs": [ { "name": "x", "dtype": "float", "shape": [1, 2] } ],
        "outputs": [ { "name": "y", "value": "fc" } ],
        "params": [ { "name": "fc.weight", "dtype": "float", "shape": [3, 2] } ],
        "nodes": [ { "id": "fc", "op": "nn.linear", "inputs": { "x": "x" }, "params": { "weight": "fc.weight" } } ]
    }));
    // A tensor of the file the map doesn't name (`other`) is not loaded and not an error.
    let model = load(&g, CPU, &map(vec![entry.clone()])).unwrap();
    assert_eq!(read_f32(model.param("fc.weight").unwrap()), w);

    // A range one element off is outside the tensor, or not its size.
    let mut shifted = entry.clone();
    shifted.byte_range = shifted.byte_range.start + 4..shifted.byte_range.end + 4;
    let err = load(&g, CPU, &map(vec![shifted])).unwrap_err();
    assert!(
        matches!(
            &err,
            RuntimeError::Weight {
                problem: WeightProblem::NotInFile { .. },
                ..
            }
        ),
        "{err:?}"
    );
    let mut dtype = entry;
    dtype.storage_dtype = StorageDtype::F16;
    let err = load(&g, CPU, &map(vec![dtype])).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::InvalidInput, "{err}");
    std::fs::remove_dir_all(&dir).ok();
}

// ---------------------------------------------------------------------------------------------
// Steps 1–4: every check, at and past its limit.

fn problem(err: &RuntimeError) -> (&str, &WeightProblem) {
    match err {
        RuntimeError::Weight { tensor, problem } => (tensor.as_str(), problem),
        other => panic!("expected a weight error, got {other:?}"),
    }
}

#[test]
fn strict_match() {
    let f = quant_files("strict", BlockType::Q8_0);
    let g = quant_graph();
    let good = quant_map(&f);
    load(&g, CPU, &good).unwrap();

    // A missing entry (the first in declaration order).
    let mut m = good.clone();
    m.entries.retain(|e| e.param != "w1" && e.param != "b1");
    let err = load(&g, CPU, &m).unwrap_err();
    assert_eq!(problem(&err), ("w1", &WeightProblem::Missing));
    assert_eq!(err.kind(), ErrorKind::InvalidInput);

    // A declared but unused param must be present too.
    let mut m = good.clone();
    m.entries.retain(|e| e.param != "unused");
    assert_eq!(
        problem(&load(&g, CPU, &m).unwrap_err()),
        ("unused", &WeightProblem::Missing)
    );

    // An entry no param declares; a duplicate entry is extra too.
    let mut m = good.clone();
    let mut extra = m.entries[2].clone();
    extra.param = "zzz".into();
    m.entries.push(extra);
    assert_eq!(
        problem(&load(&g, CPU, &m).unwrap_err()),
        ("zzz", &WeightProblem::Extra)
    );
    let mut m = good;
    m.entries.push(m.entries[1].clone());
    assert_eq!(
        problem(&load(&g, CPU, &m).unwrap_err()),
        ("w1", &WeightProblem::Extra)
    );
    std::fs::remove_dir_all(&f.dir).ok();
}

#[test]
fn storage_dtypes() {
    let f = quant_files("dtypes", BlockType::Q8_0);
    let g = quant_graph();
    let with = |dtype: StorageDtype| {
        let mut m = quant_map(&f);
        // `unused` is checked like every other param (step 1).
        m.entries[3].storage_dtype = dtype;
        load(&g, CPU, &m).unwrap_err()
    };
    for (dtype, kind, unsupported) in [
        (
            StorageDtype::Ggml(GgmlType::Q8_1),
            ErrorKind::UnsupportedModel,
            true,
        ),
        (
            StorageDtype::Ggml(GgmlType::Q8_K),
            ErrorKind::UnsupportedModel,
            true,
        ),
        (
            StorageDtype::Ggml(GgmlType::F64),
            ErrorKind::UnsupportedModel,
            true,
        ),
        (
            StorageDtype::Safetensors(St::F64),
            ErrorKind::UnsupportedModel,
            true,
        ),
        (
            StorageDtype::Safetensors(St::F8E4M3),
            ErrorKind::UnsupportedModel,
            true,
        ),
        (
            StorageDtype::Ggml(GgmlType::I32),
            ErrorKind::InvalidInput,
            false,
        ),
        (
            StorageDtype::Safetensors(St::I64),
            ErrorKind::InvalidInput,
            false,
        ),
        (
            StorageDtype::Safetensors(St::Bool),
            ErrorKind::InvalidInput,
            false,
        ),
    ] {
        let err = with(dtype);
        assert_eq!(err.kind(), kind, "{dtype}: {err}");
        let (tensor, p) = problem(&err);
        assert_eq!(tensor, "unused");
        assert_eq!(
            matches!(p, WeightProblem::UnsupportedStorage { .. }),
            unsupported,
            "{dtype}: {p:?}"
        );
        assert!(
            err.to_string().contains(&dtype.name().to_ascii_uppercase()),
            "{err}"
        );
    }
    std::fs::remove_dir_all(&f.dir).ok();
}

#[test]
fn shapes_and_row_lengths() {
    let f = quant_files("shapes", BlockType::Q8_0);
    let g = quant_graph();
    // The stored shape must equal the declared one.
    let mut m = quant_map(&f);
    m.entries[2].shape = vec![DIM as u64, 1];
    let err = load(&g, CPU, &m).unwrap_err();
    assert!(
        matches!(problem(&err), ("b1", WeightProblem::Shape { .. })),
        "{err:?}"
    );
    // A host transform's output shape counts: transposing [16, 256] gives [256, 16].
    let mut m = quant_map(&f);
    m.entries[0].host_transform = vec![ResolvedTransform::Transpose];
    let err = load(&g, CPU, &m).unwrap_err();
    assert!(
        matches!(problem(&err), ("tok", WeightProblem::Shape { .. })),
        "{err:?}"
    );
    // A transform that doesn't fit the tensor.
    let mut m = quant_map(&f);
    m.entries[2].host_transform = vec![ResolvedTransform::Transpose];
    let err = load(&g, CPU, &m).unwrap_err();
    assert!(matches!(err, RuntimeError::HostTransform { .. }), "{err:?}");
    assert_eq!(err.kind(), ErrorKind::InvalidInput);
    std::fs::remove_dir_all(&f.dir).ok();

    // Row lengths: 32 is one Q8_0 block, 16 and 48 are not whole blocks; 256 is one Q4_K
    // block, 128 is not.
    let dir = temp_dir("rows");
    for (ty, row_len, ok) in [
        (BlockType::Q8_0, 32usize, true),
        (BlockType::Q8_0, 16, false),
        (BlockType::Q8_0, 48, false),
        (BlockType::Q4_K, 256, true),
        (BlockType::Q4_K, 128, false),
        (BlockType::Q4_K, 512 + 128, false),
    ] {
        let g = graph(&json!({
            "format": "polypous.graph", "format_version": 1, "opsets": { "nn": 1 },
            "inputs": [ { "name": "x", "dtype": "float", "shape": [1, row_len] } ],
            "outputs": [ { "name": "y", "value": "fc" } ],
            "params": [ { "name": "w", "dtype": "float", "shape": [2, row_len] } ],
            "nodes": [ { "id": "fc", "op": "nn.linear", "inputs": { "x": "x" }, "params": { "weight": "w" } } ]
        }));
        // The file holds a valid tensor of whole blocks; the map claims `row_len`.
        let stored: usize = row_len.div_ceil(ty.block_size()) * ty.block_size();
        let path = write_gguf(
            &dir,
            &format!("{}_{row_len}.gguf", ty.name()),
            &[GgufTensor {
                name: "w",
                ty: ty.ggml_id(),
                shape: vec![2, stored],
                data: blocks(ty, 2, stored, 5),
            }],
        );
        let mut e = gguf_entry(&path, "w", "w");
        e.shape = vec![2, row_len as u64];
        let result = load(&g, CPU, &map(vec![e]));
        if ok {
            result.unwrap();
        } else {
            let err = result.unwrap_err();
            assert!(
                matches!(problem(&err), ("w", WeightProblem::RowLength { row_len: r, .. }) if *r == row_len),
                "{ty} {row_len}: {err:?}"
            );
            assert_eq!(err.kind(), ErrorKind::InvalidInput);
        }
    }
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn entries_must_fit_their_file() {
    let f = quant_files("fit", BlockType::Q8_0);
    let g = quant_graph();
    let not_in_file = |m: ResolvedWeightMap| {
        let err = load(&g, CPU, &m).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidInput, "{err}");
        assert!(
            matches!(problem(&err).1, WeightProblem::NotInFile { .. }),
            "{err:?}"
        );
    };
    // A tensor the file doesn't hold.
    let mut m = quant_map(&f);
    m.entries[1].tensor = "nope".into();
    not_in_file(m);
    // Another storage dtype than the file's.
    let mut m = quant_map(&f);
    m.entries[1].storage_dtype = StorageDtype::Ggml(GgmlType::Q4_K);
    let err = load(&g, CPU, &m).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::InvalidInput, "{err}");
    // A range past the tensor's end, one before its start, reversed, and not on a row.
    let row = (DIM / 32 * 34) as u64;
    for shift in [row, 0u64.wrapping_sub(row)] {
        let mut m = quant_map(&f);
        let r = m.entries[1].byte_range.clone();
        m.entries[1].byte_range = r.start.wrapping_add(shift)..r.end.wrapping_add(shift);
        not_in_file(m);
    }
    let mut m = quant_map(&f);
    let r = m.entries[1].byte_range.clone();
    m.entries[1].byte_range = r.end..r.start;
    not_in_file(m);
    let mut m = quant_map(&f);
    // Rows 1.. of w1 as a [255, 256] view is fine; starting 34 bytes in is not a row.
    m.entries[1].byte_range = m.entries[1].byte_range.start + 34..m.entries[1].byte_range.end;
    not_in_file(m);
    std::fs::remove_dir_all(&f.dir).ok();
}

#[test]
fn byte_range_length_must_equal_the_stored_size() {
    let f = quant_files("size", BlockType::Q8_0);
    let g = quant_graph();
    let good = quant_map(&f);
    // A view: the last 255 rows of `w1` as a [255, 256] tensor would be fine for its size, but
    // the graph declares [256, 256]. Here: the full range minus one byte, and minus one row.
    for cut in [1u64, (DIM / 32 * 34) as u64] {
        let mut m = good.clone();
        m.entries[1].byte_range.end -= cut;
        let err = load(&g, CPU, &m).unwrap_err();
        assert!(
            matches!(problem(&err), ("w1", WeightProblem::Size { .. })),
            "{err:?}"
        );
        assert_eq!(err.kind(), ErrorKind::InvalidInput);
    }
    // Float: one element more than the tensor holds lies outside it.
    let mut m = good;
    m.entries[2].byte_range.end -= 4;
    let err = load(&g, CPU, &m).unwrap_err();
    assert!(
        matches!(problem(&err), ("b1", WeightProblem::Size { .. })),
        "{err:?}"
    );
    std::fs::remove_dir_all(&f.dir).ok();
}

#[test]
fn hostile_maps_never_panic() {
    let f = quant_files("hostile", BlockType::Q4_K);
    let g = quant_graph();
    let good = quant_map(&f);
    let huge = [
        0,
        1,
        31,
        32,
        255,
        256,
        u32::MAX as u64,
        u64::MAX / 2,
        u64::MAX,
    ];
    let mut tried = 0;
    for k in 0..good.entries.len() {
        for &v in &huge {
            let mut m = good.clone();
            m.entries[k].shape = vec![v, DIM as u64];
            let _ = load(&g, CPU, &m);
            let mut m = good.clone();
            m.entries[k].shape = vec![v; 6];
            let _ = load(&g, CPU, &m);
            let mut m = good.clone();
            m.entries[k].byte_range = v..u64::MAX;
            let _ = load(&g, CPU, &m);
            let mut m = good.clone();
            m.entries[k].byte_range = 0..v;
            let _ = load(&g, CPU, &m);
            let mut m = good.clone();
            m.entries[k].host_transform = vec![
                ResolvedTransform::Reshape { shape: vec![v] },
                ResolvedTransform::Split {
                    dim: 0,
                    sizes: vec![v, 1],
                    index: 1,
                },
            ];
            let _ = load(&g, CPU, &m);
            tried += 5;
        }
        let mut m = good.clone();
        m.entries[k].file = f.dir.join("missing.gguf");
        assert_eq!(load(&g, CPU, &m).unwrap_err().kind(), ErrorKind::Io);
        let mut m = good.clone();
        m.entries[k].shape = vec![];
        let _ = load(&g, CPU, &m);
    }
    assert!(tried > 100);
    std::fs::remove_dir_all(&f.dir).ok();
}

// ---------------------------------------------------------------------------------------------
// Step 8: progress and cancellation.

#[test]
fn progress_reports_every_param_in_declaration_order() {
    let f = quant_files("progress", BlockType::Q8_0);
    let mut seen: Vec<(String, usize, usize, u64, u64)> = Vec::new();
    let mut callback = |p: &LoadProgress<'_>| {
        seen.push((
            p.param.to_owned(),
            p.index,
            p.count,
            p.bytes_done,
            p.bytes_total,
        ))
    };
    let mut options = LoadOptions {
        progress: Some(&mut callback),
        cancel: None,
    };
    Model::from_weight_map(
        plan(&quant_graph(), CPU, ComputeDtype::F32),
        &quant_map(&f),
        &mut options,
    )
    .unwrap();
    // tok: 16 rows of 8 Q8_0 blocks (272 bytes, whole words); w1: 256 rows; b1: 256 f32;
    // unused: 0 bytes.
    let tok = (VOCAB * DIM / 32 * 34) as u64;
    let w1 = (DIM * DIM / 32 * 34) as u64;
    let b1 = (DIM * 4) as u64;
    let total = tok + w1 + b1;
    assert_eq!(
        seen,
        vec![
            ("tok".into(), 0, 4, tok, total),
            ("w1".into(), 1, 4, tok + w1, total),
            ("b1".into(), 2, 4, total, total),
            ("unused".into(), 3, 4, total, total),
        ]
    );
    std::fs::remove_dir_all(&f.dir).ok();
}

#[test]
fn cancellation_before_and_between_params() {
    let f = quant_files("cancel", BlockType::Q8_0);
    let g = quant_graph();
    // Set before the load: nothing is uploaded.
    let token = CancellationToken::new();
    token.cancel();
    let mut options = LoadOptions {
        progress: None,
        cancel: Some(&token),
    };
    let err = Model::from_weight_map(
        plan(&g, CPU, ComputeDtype::F32),
        &quant_map(&f),
        &mut options,
    )
    .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::Cancelled);
    assert!(
        matches!(&err, RuntimeError::LoadCancelled { before } if before == "tok"),
        "{err:?}"
    );

    // Set by the callback after the second param: the load stops before the third.
    let token = CancellationToken::new();
    let mut calls = 0;
    let mut callback = |p: &LoadProgress<'_>| {
        calls += 1;
        if p.index == 1 {
            token.cancel();
        }
    };
    let mut options = LoadOptions {
        progress: Some(&mut callback),
        cancel: Some(&token),
    };
    let err = Model::from_weight_map(
        plan(&g, CPU, ComputeDtype::F32),
        &quant_map(&f),
        &mut options,
    )
    .unwrap_err();
    assert!(
        matches!(&err, RuntimeError::LoadCancelled { before } if before == "b1"),
        "{err:?}"
    );
    assert_eq!(calls, 2);
    std::fs::remove_dir_all(&f.dir).ok();
}

#[test]
fn checks_run_before_anything_is_uploaded() {
    // A bad last param fails the load before the first param's progress callback.
    let f = quant_files("order", BlockType::Q8_0);
    let mut m = quant_map(&f);
    m.entries[3].byte_range.end -= 4;
    let mut calls = 0;
    let mut callback = |_: &LoadProgress<'_>| calls += 1;
    let mut options = LoadOptions {
        progress: Some(&mut callback),
        cancel: None,
    };
    let err = Model::from_weight_map(
        plan(&quant_graph(), CPU, ComputeDtype::F32),
        &m,
        &mut options,
    )
    .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::InvalidInput);
    assert_eq!(calls, 0);
    std::fs::remove_dir_all(&f.dir).ok();
}

// ---------------------------------------------------------------------------------------------
// The GGUF error mapping (formats.md §2.5).

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("../../fixtures/small/gguf/{name}.gguf"))
}

#[test]
fn gguf_errors_map_to_their_kinds() {
    let g = quant_graph();
    let f = quant_files("gguf-errors", BlockType::Q8_0);
    let with_file = |path: PathBuf| {
        let mut m = quant_map(&f);
        m.entries[1].file = path;
        let err = load(&g, CPU, &m).unwrap_err();
        let RuntimeError::GgufFile { source } = &err else {
            panic!("expected a GGUF error, got {err:?}");
        };
        assert_eq!(gguf_error_kind(source), err.kind());
        err
    };
    // Io.
    let err = with_file(f.dir.join("does_not_exist.gguf"));
    assert_eq!(err.kind(), ErrorKind::Io, "{err}");
    // Files Polypous doesn't support: UnsupportedModel, with the file (and the tensor).
    for (name, tensor) in [
        ("err_version_1", None),
        ("err_version_4", None),
        ("err_big_endian", None),
        ("err_type_44", Some("t1")),
        ("err_split_count_2", None),
    ] {
        let err = with_file(fixture(name));
        assert_eq!(err.kind(), ErrorKind::UnsupportedModel, "{name}: {err}");
        let RuntimeError::GgufFile { source } = &err else {
            unreachable!()
        };
        assert_eq!(source.path(), Some(fixture(name).as_path()), "{name}");
        assert_eq!(source.tensor(), tensor, "{name}");
    }
    // Broken files: InvalidInput.
    for name in [
        "err_too_many_tensors",
        "err_data_past_end",
        "err_duplicate_tensor",
        "err_partial_block",
        "err_eof_in_tensor_name",
    ] {
        let err = with_file(fixture(name));
        assert_eq!(err.kind(), ErrorKind::InvalidInput, "{name}: {err}");
    }
    std::fs::remove_dir_all(&f.dir).ok();
}
