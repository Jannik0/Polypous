//! The quant fixtures (`fixtures/small/quant/`, testing-strategy.md §3.12) against the kernels:
//! `dequantize` bit-exact for every type (any NaN matching any NaN), `qmatvec`/`qmatmul` within
//! quantization.md §6's sum-relative tolerance read from each sidecar, `qget_rows` exact.
//!
//! A unit-test module rather than a `tests/` integration test, so that every fixture runs on
//! every CPU kernel variant (quantization.md §5.2, "Testing every variant"; the variants are
//! crate-internal); a variant this CPU can't run is reported as skipped, never as passed. Each
//! native case also runs on host storage, on `cpu` device storage in one chunk and in several
//! chunks (a small injected buffer limit), and the two `nn.linear` kernels run on every matmul
//! case of either kind.
//!
//! With a GPU backend compiled in, the `*_on_gpus` tests (`#[ignore = "gpu"]`) run every native
//! case on every GPU of the enabled backends as well, in one chunk and in three, through the
//! CubeCL kernels of §5.1 (dequantize and `qget_rows` bit-exact, the matmuls within §6). A case
//! whose compute dtype a device doesn't support is reported as skipped (lavapipe has no
//! `bf16`), never as passed.
//!
//! Every file under `fixtures/small/quant/` must belong to a handled case: an unknown directory,
//! an unpaired file, or a sidecar of an unknown kernel, type or dtype fails the test (no silent
//! skip, testing-strategy.md §3.3). Run with `--nocapture` to see the per-variant and per-format
//! counts and the largest error divided by the tolerance.
//!
//! On `cpu`, every run of a case is repeated in thread pools of 1, 2, 3 and 4 threads with every
//! call split into one-row tasks, and must give the same bits (quantization.md §5.2, "Threads").

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use polypous_backend::device::DeviceId;
use polypous_backend::kernel_access;
use polypous_backend::{DType, DynTensor, TensorData};
use polypous_formats::safetensors::SafetensorsFile;
use serde_json::Value;

use crate::cpu::Variant;
use crate::half::{bf16_to_f32, f16_to_f32};
use crate::ops::{self, Linear};
use crate::qtensor::QTensor;
use crate::test_support::{on_every_pool, same_bits};
use crate::{BlockType, HostBlocks};

const KERNELS: [&str; 4] = ["dequantize", "qmatvec", "qmatmul", "qget_rows"];

fn quant_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/small/quant")
}

/// One fixture: its sidecar and its tensors.
struct Case {
    name: String,
    json: Value,
    file: SafetensorsFile,
}

impl Case {
    fn str(&self, key: &str) -> &str {
        self.json[key]
            .as_str()
            .unwrap_or_else(|| panic!("{}: `{key}` is not a string", self.name))
    }

    fn block_type(&self) -> BlockType {
        block_type(self.str("ggml_type"))
            .unwrap_or_else(|| panic!("{}: unknown ggml_type", self.name))
    }

    fn shape(&self) -> Vec<usize> {
        self.json["shape"]
            .as_array()
            .expect("shape")
            .iter()
            .map(|d| d.as_u64().expect("dim") as usize)
            .collect()
    }

    fn compute_dtype(&self) -> DType {
        compute_dtype(self.str("compute_dtype"))
            .unwrap_or_else(|| panic!("{}: unknown compute_dtype", self.name))
    }

    /// The tensor of `role`, if the case has one: its dtype name, shape and bytes.
    fn tensor(&self, role: &str) -> Option<(String, Vec<usize>, &[u8])> {
        let spec = self.json["tensors"]
            .as_array()
            .expect("tensors")
            .iter()
            .find(|t| t["role"] == role)?;
        let name = spec["name"].as_str().expect("name");
        let view = self
            .file
            .tensor(name)
            .unwrap_or_else(|e| panic!("{}: tensor {name}: {e}", self.name));
        let shape: Vec<usize> = spec["shape"]
            .as_array()
            .expect("shape")
            .iter()
            .map(|d| d.as_u64().expect("dim") as usize)
            .collect();
        assert_eq!(view.shape(), shape.as_slice(), "{}: {name}", self.name);
        Some((
            spec["dtype"].as_str().expect("dtype").to_string(),
            shape,
            view.data(),
        ))
    }

    fn required(&self, role: &str) -> (String, Vec<usize>, &[u8]) {
        self.tensor(role)
            .unwrap_or_else(|| panic!("{}: no `{role}` tensor", self.name))
    }

    fn tolerance(&self) -> (bool, f64, f64) {
        let t = &self.json["tolerance"];
        (
            t["exact"].as_bool().expect("exact"),
            t["atol"].as_f64().expect("atol"),
            t["rtol"].as_f64().expect("rtol"),
        )
    }

    /// The case's weight as a host `QTensor`.
    fn weight(&self) -> QTensor {
        let format = self
            .block_type()
            .native()
            .unwrap_or_else(|| panic!("{}: not a native format", self.name));
        let (_, _, blocks) = self.required("blocks");
        QTensor::from_host(format, self.shape(), HostBlocks::Owned(blocks.to_vec()))
            .unwrap_or_else(|e| panic!("{}: {e}", self.name))
    }
}

fn block_type(name: &str) -> Option<BlockType> {
    BlockType::ALL.iter().copied().find(|t| t.name() == name)
}

fn compute_dtype(name: &str) -> Option<DType> {
    match name {
        "f32" => Some(DType::F32),
        "f16" => Some(DType::F16),
        "bf16" => Some(DType::BF16),
        _ => None,
    }
}

/// Every case of `kernel`, sorted by name. Fails on a file that isn't half of a pair.
fn load_cases(kernel: &str) -> Vec<Case> {
    let dir = quant_dir().join(kernel);
    let mut stems: BTreeMap<String, (bool, bool)> = BTreeMap::new();
    for entry in std::fs::read_dir(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display())) {
        let path = entry.expect("entry").path();
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .expect("name")
            .to_string();
        let pair = stems.entry(stem).or_default();
        match path.extension().and_then(|e| e.to_str()) {
            Some("json") => pair.0 = true,
            Some("safetensors") => pair.1 = true,
            _ => panic!("{}: not a fixture file", path.display()),
        }
    }
    stems
        .into_iter()
        .map(|(stem, pair)| {
            assert_eq!(
                pair,
                (true, true),
                "{kernel}/{stem}: sidecar and safetensors must pair"
            );
            let json: Value = serde_json::from_str(
                &std::fs::read_to_string(dir.join(format!("{stem}.json"))).expect("sidecar"),
            )
            .expect("sidecar JSON");
            assert_eq!(json["schema_version"], 1, "{kernel}/{stem}");
            assert_eq!(json["kernel"], kernel, "{kernel}/{stem}");
            assert_eq!(json["case"], stem.as_str(), "{kernel}/{stem}");
            let file = SafetensorsFile::open(dir.join(format!("{stem}.safetensors")))
                .unwrap_or_else(|e| panic!("{kernel}/{stem}: {e}"));
            Case {
                name: format!("{kernel}/{stem}"),
                json,
                file,
            }
        })
        .collect()
}

/// Every file under `fixtures/small/quant/` is part of a case some test here handles.
#[test]
fn every_quant_fixture_is_handled() {
    let mut dirs: Vec<String> = std::fs::read_dir(quant_dir())
        .expect("fixtures/small/quant")
        .map(|e| e.expect("entry").file_name().to_string_lossy().into_owned())
        .collect();
    dirs.sort();
    let mut expected: Vec<String> = KERNELS.iter().map(|k| k.to_string()).collect();
    expected.sort();
    assert_eq!(dirs, expected, "unknown or missing kernel directories");
    for kernel in KERNELS {
        let cases = load_cases(kernel);
        assert!(!cases.is_empty(), "{kernel}: no fixtures");
        for case in &cases {
            let ty = case.block_type();
            let dtype = case.compute_dtype();
            if kernel == "dequantize" {
                assert_eq!(dtype, DType::F32, "{}", case.name);
            } else {
                assert!(
                    ty.native().is_some(),
                    "{}: {ty} has no {kernel} kernel",
                    case.name
                );
            }
            // Every tensor role is one the tests read.
            for t in case.json["tensors"].as_array().expect("tensors") {
                let role = t["role"].as_str().expect("role");
                let known: &[&str] = match kernel {
                    "dequantize" => &["blocks", "expected"],
                    "qget_rows" => &["blocks", "ids", "expected"],
                    _ => &["blocks", "x", "bias", "expected", "scale"],
                };
                assert!(
                    known.contains(&role),
                    "{}: unhandled role {role}",
                    case.name
                );
            }
        }
    }
}

fn floats(dtype: &str, bytes: &[u8]) -> Vec<f32> {
    match dtype {
        "f32" => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect(),
        "f16" => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| f16_to_f32(u16::from_le_bytes([b[0], b[1]])))
            .collect(),
        "bf16" => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| bf16_to_f32(u16::from_le_bytes([b[0], b[1]])))
            .collect(),
        other => panic!("not a float dtype: {other}"),
    }
}

fn tensor_floats(tensor: &DynTensor) -> Vec<f32> {
    let data = tensor.to_data().expect("read back");
    floats(data.dtype.name(), &data.bytes)
}

/// Bit equality with any NaN matching any NaN; returns the index of the first mismatch.
fn first_mismatch(actual: &[f32], expected: &[f32]) -> Option<usize> {
    if actual.len() != expected.len() {
        return Some(actual.len().min(expected.len()));
    }
    actual
        .iter()
        .zip(expected)
        .position(|(a, e)| !(a.to_bits() == e.to_bits() || (a.is_nan() && e.is_nan())))
}

fn upload(dtype: &str, shape: &[usize], bytes: &[u8]) -> DynTensor {
    let dtype = DType::from_name(dtype).expect("dtype");
    let data = TensorData::new(
        dtype,
        shape.iter().map(|&d| d as u64).collect(),
        bytes.to_vec(),
    )
    .expect("tensor data");
    DynTensor::from_data(&data, DeviceId::Cpu).expect("upload")
}

/// The storages a native case runs on, on `device`: on `cpu` the host bytes as well, and on
/// every device one chunk and several (a limit of about a third of the bytes, at least one row).
fn storages(w: &QTensor, device: DeviceId) -> Vec<(String, QTensor)> {
    let one = w.upload(device).expect("upload");
    let limit = (w.storage_bytes() / 3)
        .max(w.row_bytes() + 4)
        .min(kernel_access::max_buffer_bytes(device).expect("the largest buffer"));
    let several = w.upload_with_limit(device, limit).expect("chunked upload");
    let mut out = Vec::new();
    if device == DeviceId::Cpu {
        out.push(("host".to_string(), w.clone()));
    }
    out.push((device.to_string(), one));
    out.push((format!("{device}-chunked"), several));
    out
}

/// A tensor of the fixture's bytes on `device`.
fn upload_to(dtype: &str, shape: &[usize], bytes: &[u8], device: DeviceId) -> DynTensor {
    upload(dtype, shape, bytes)
        .to_device(device)
        .expect("to device")
}

/// The kernel variants a case runs with on `device`: every CPU variant this CPU supports on
/// `cpu`, and one pass on a GPU, where the variant is not used (§5.1's kernels run instead).
fn variants(device: DeviceId) -> Vec<Variant> {
    if device != DeviceId::Cpu {
        return vec![Variant::best()];
    }
    Variant::ALL
        .iter()
        .copied()
        .filter(|v| {
            let available = v.is_available();
            if !available {
                eprintln!("SKIPPED variant {}: not supported by this CPU", v.name());
            }
            available
        })
        .collect()
}

/// On `cpu`: `run` in thread pools of 1–4 threads, with every call split into tasks of one unit
/// of work, must give `reference`'s bits (quantization.md §5.2, "Threads"). Nothing on a GPU,
/// where the CPU's threads are not used.
fn same_on_every_pool(
    device: DeviceId,
    label: &str,
    reference: &[f32],
    failures: &mut Vec<String>,
    run: impl Fn() -> Vec<f32> + Sync,
) {
    if device != DeviceId::Cpu {
        return;
    }
    for (threads, values) in on_every_pool(run) {
        if !same_bits(&values, reference) {
            failures.push(format!("{label}: {threads} threads give other bits"));
        }
    }
}

/// Whether `device` supports `dtype`; a case of a dtype it doesn't is reported as skipped
/// (lavapipe has no `bf16`), never as passed.
fn supports(device: DeviceId, dtype: DType) -> bool {
    let supported = DynTensor::device_supports(device, dtype).unwrap_or(false);
    if !supported {
        eprintln!("SKIPPED {dtype} on {device}: the device does not support the dtype");
    }
    supported
}

#[test]
fn dequantize_fixtures_are_bit_exact() {
    dequantize_fixtures(DeviceId::Cpu);
}

/// Every `dequantize` fixture on `device`: `dequantize_host` (the host reference, every type)
/// and, for the native types, the kernels on every storage of `device`.
fn dequantize_fixtures(device: DeviceId) {
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut runs: BTreeMap<&str, usize> = BTreeMap::new();
    let mut failures = Vec::new();
    for case in load_cases("dequantize") {
        let ty = case.block_type();
        assert!(case.tolerance().0, "{}: dequantize is exact", case.name);
        let (_, _, blocks) = case.required("blocks");
        let (dtype, _, expected) = case.required("expected");
        let expected = floats(&dtype, expected);
        let got = crate::dequantize_host(ty, blocks, &case.shape())
            .unwrap_or_else(|e| panic!("{}: {e}", case.name));
        if let Some(i) = first_mismatch(&got, &expected) {
            failures.push(format!(
                "{} (dequantize_host): element {i}: {:?} vs {:?}",
                case.name,
                got.get(i),
                expected.get(i)
            ));
        }
        *counts.entry(ty.name().to_string()).or_default() += 1;
        if ty.native().is_some() {
            let w = case.weight();
            for variant in variants(device) {
                for (storage, w) in storages(&w, device) {
                    let out = ops::dequantize_with(variant, &w).expect("dequantize");
                    assert_eq!(out.shape(), case.shape());
                    assert_eq!(out.dtype(), DType::F32);
                    let values = tensor_floats(&out);
                    if let Some(i) = first_mismatch(&values, &expected) {
                        failures.push(format!(
                            "{} ({}, {storage}): element {i}",
                            case.name,
                            variant.name()
                        ));
                    }
                    let label = format!("{} ({}, {storage})", case.name, variant.name());
                    same_on_every_pool(device, &label, &values, &mut failures, || {
                        tensor_floats(&ops::dequantize_with(variant, &w).expect("dequantize"))
                    });
                    *runs.entry(variant.name()).or_default() += 1;
                }
            }
        }
    }
    eprintln!("dequantize fixture cases per type on {device}: {counts:?}");
    eprintln!("dequantize native runs (case × storage) per variant on {device}: {runs:?}");
    assert_eq!(
        counts.len(),
        BlockType::ALL.len(),
        "a type without a dequantize fixture"
    );
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The largest `|a − e| / (rtol · |e| + atol · M)` per format and dtype, for the report.
type Ratios = BTreeMap<String, (usize, f64)>;

fn check_linear(
    case: &Case,
    kind: Linear,
    device: DeviceId,
    ratios: &mut Ratios,
    failures: &mut Vec<String>,
) {
    let (exact, atol, rtol) = case.tolerance();
    assert!(!exact, "{}: the matmul class is not exact", case.name);
    assert_eq!(
        case.json["tolerance"]["scale"], "scale_expected",
        "{}: sum-relative tolerance",
        case.name
    );
    let (x_dtype, x_shape, x_bytes) = case.required("x");
    assert_eq!(
        compute_dtype(&x_dtype),
        Some(case.compute_dtype()),
        "{}",
        case.name
    );
    if !supports(device, case.compute_dtype()) {
        return;
    }
    let x = upload_to(&x_dtype, &x_shape, x_bytes, device);
    let bias = case
        .tensor("bias")
        .map(|(dtype, shape, bytes)| upload_to(&dtype, &shape, bytes, device));
    let (e_dtype, e_shape, e_bytes) = case.required("expected");
    let expected = floats(&e_dtype, e_bytes);
    let (s_dtype, _, s_bytes) = case.required("scale");
    let scale = floats(&s_dtype, s_bytes);
    let w = case.weight();
    for variant in variants(device) {
        let key = format!(
            "{} {} {}",
            variant.name(),
            case.str("ggml_type"),
            case.str("compute_dtype")
        );
        for (storage, w) in storages(&w, device) {
            let out = ops::linear(variant, kind, &x, &w, bias.as_ref())
                .unwrap_or_else(|e| panic!("{}: {e}", case.name));
            assert_eq!(out.shape(), e_shape, "{}", case.name);
            assert_eq!(out.dtype(), case.compute_dtype(), "{}", case.name);
            let actual = tensor_floats(&out);
            let label = format!("{} ({kind:?}, {}, {storage})", case.name, variant.name());
            same_on_every_pool(device, &label, &actual, failures, || {
                let out = ops::linear(variant, kind, &x, &w, bias.as_ref()).expect("linear");
                tensor_floats(&out)
            });
            let entry = ratios.entry(key.clone()).or_insert((0, 0.0));
            entry.0 += 1;
            for (i, ((&a, &e), &m)) in actual.iter().zip(&expected).zip(&scale).enumerate() {
                let label = format!(
                    "{} ({:?}, {}, {storage}): element {i}: {a} vs {e}",
                    case.name,
                    kind,
                    variant.name()
                );
                if e.is_nan() || a.is_nan() {
                    if !(e.is_nan() && a.is_nan()) {
                        failures.push(format!("{label}: NaN mismatch"));
                    }
                    continue;
                }
                if e.is_infinite() || a.is_infinite() {
                    if a != e {
                        failures.push(format!("{label}: infinity mismatch"));
                    }
                    continue;
                }
                let (a, e, m) = (f64::from(a), f64::from(e), f64::from(m));
                let tolerance = rtol * e.abs() + atol * m;
                let error = (a - e).abs();
                if error > tolerance {
                    failures.push(format!(
                        "{label}: error {error:e} > tolerance {tolerance:e}"
                    ));
                }
                if tolerance > 0.0 {
                    entry.1 = entry.1.max(error / tolerance);
                }
            }
        }
    }
}

fn run_linear_fixtures(kernel: &str, device: DeviceId) {
    let mut ratios = Ratios::new();
    let mut failures = Vec::new();
    let cases = load_cases(kernel);
    for case in &cases {
        // Both kernels on every case: they compute the same values (§4), so a case of either
        // kind checks both.
        check_linear(case, Linear::MatVec, device, &mut ratios, &mut failures);
        check_linear(case, Linear::MatMul, device, &mut ratios, &mut failures);
    }
    eprintln!("{kernel} on {device}: {} fixture cases", cases.len());
    for (key, (runs, ratio)) in &ratios {
        eprintln!("{kernel} {device} {key}: {runs} runs, largest error / tolerance {ratio:.3e}");
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn qmatvec_fixtures_within_tolerance() {
    run_linear_fixtures("qmatvec", DeviceId::Cpu);
}

#[test]
fn qmatmul_fixtures_within_tolerance() {
    run_linear_fixtures("qmatmul", DeviceId::Cpu);
}

#[test]
fn qget_rows_fixtures_are_exact() {
    qget_rows_fixtures(DeviceId::Cpu);
}

fn qget_rows_fixtures(device: DeviceId) {
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut failures = Vec::new();
    for case in load_cases("qget_rows") {
        assert!(case.tolerance().0, "{}: qget_rows is exact", case.name);
        if !supports(device, case.compute_dtype()) {
            continue;
        }
        let (ids_dtype, ids_shape, ids_bytes) = case.required("ids");
        let ids = upload_to(&ids_dtype, &ids_shape, ids_bytes, device);
        let (e_dtype, e_shape, e_bytes) = case.required("expected");
        let expected = floats(&e_dtype, e_bytes);
        let w = case.weight();
        for variant in variants(device) {
            for (storage, w) in storages(&w, device) {
                let out = ops::qget_rows_with(variant, &w, &ids, case.compute_dtype())
                    .unwrap_or_else(|e| panic!("{}: {e}", case.name));
                assert_eq!(out.shape(), e_shape, "{}", case.name);
                assert_eq!(out.dtype(), case.compute_dtype(), "{}", case.name);
                let values = tensor_floats(&out);
                if let Some(i) = first_mismatch(&values, &expected) {
                    failures.push(format!(
                        "{} ({}, {storage}): element {i}",
                        case.name,
                        variant.name()
                    ));
                }
                let label = format!("{} ({}, {storage})", case.name, variant.name());
                same_on_every_pool(device, &label, &values, &mut failures, || {
                    let out = ops::qget_rows_with(variant, &w, &ids, case.compute_dtype())
                        .expect("qget_rows");
                    tensor_floats(&out)
                });
                *counts
                    .entry(format!(
                        "{} {} {}",
                        variant.name(),
                        case.str("ggml_type"),
                        case.str("compute_dtype")
                    ))
                    .or_default() += 1;
            }
        }
    }
    eprintln!("qget_rows fixture runs (case × storage) on {device}: {counts:?}");
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Every native fixture case on every GPU of the enabled backends, through the CubeCL kernels
/// (§5.1): `dequantize` and `qget_rows` bit-exact, the matmuls within §6's tolerance. Run with
/// `--nocapture` for the per-format counts and the largest error divided by the tolerance.
#[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
#[test]
#[ignore = "gpu"]
fn fixtures_on_gpus() {
    for device in crate::gpu::tests::gpu_devices() {
        dequantize_fixtures(device);
        run_linear_fixtures("qmatvec", device);
        run_linear_fixtures("qmatmul", device);
        qget_rows_fixtures(device);
    }
}
