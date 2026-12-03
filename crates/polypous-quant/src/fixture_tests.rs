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
//! Every file under `fixtures/small/quant/` must belong to a handled case: an unknown directory,
//! an unpaired file, or a sidecar of an unknown kernel, type or dtype fails the test (no silent
//! skip, testing-strategy.md §3.3). Run with `--nocapture` to see the per-format counts and the
//! largest error divided by the tolerance.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use polypous_backend::device::DeviceId;
use polypous_backend::{DType, DynTensor, TensorData};
use polypous_formats::safetensors::SafetensorsFile;
use serde_json::Value;

use crate::cpu::Variant;
use crate::half::{bf16_to_f32, f16_to_f32};
use crate::ops::{self, Linear};
use crate::qtensor::QTensor;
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

/// The storages every native case runs on: host bytes, `cpu` chunks (one), `cpu` chunks (at
/// least two, with a limit of about a third of the bytes, and at least one row).
fn storages(w: &QTensor) -> Vec<(&'static str, QTensor)> {
    let one = w.upload(DeviceId::Cpu).expect("upload");
    let limit = (w.storage_bytes() / 3).max(w.row_bytes() + 4);
    let several = w
        .upload_with_limit(DeviceId::Cpu, limit)
        .expect("chunked upload");
    vec![("host", w.clone()), ("cpu", one), ("cpu-chunked", several)]
}

fn variants() -> Vec<Variant> {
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

#[test]
fn dequantize_fixtures_are_bit_exact() {
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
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
            for variant in variants() {
                for (storage, w) in storages(&w) {
                    let out = ops::dequantize_with(variant, &w).expect("dequantize");
                    assert_eq!(out.shape(), case.shape());
                    assert_eq!(out.dtype(), DType::F32);
                    if let Some(i) = first_mismatch(&tensor_floats(&out), &expected) {
                        failures.push(format!(
                            "{} ({}, {storage}): element {i}",
                            case.name,
                            variant.name()
                        ));
                    }
                }
            }
        }
    }
    eprintln!("dequantize fixture cases per type: {counts:?}");
    assert_eq!(
        counts.len(),
        BlockType::ALL.len(),
        "a type without a dequantize fixture"
    );
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The largest `|a − e| / (rtol · |e| + atol · M)` per format and dtype, for the report.
type Ratios = BTreeMap<String, (usize, f64)>;

fn check_linear(case: &Case, kind: Linear, ratios: &mut Ratios, failures: &mut Vec<String>) {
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
    let x = upload(&x_dtype, &x_shape, x_bytes);
    let bias = case
        .tensor("bias")
        .map(|(dtype, shape, bytes)| upload(&dtype, &shape, bytes));
    let (e_dtype, e_shape, e_bytes) = case.required("expected");
    let expected = floats(&e_dtype, e_bytes);
    let (s_dtype, _, s_bytes) = case.required("scale");
    let scale = floats(&s_dtype, s_bytes);
    let key = format!("{} {}", case.str("ggml_type"), case.str("compute_dtype"));
    let w = case.weight();
    for variant in variants() {
        for (storage, w) in storages(&w) {
            let out = ops::linear(variant, kind, &x, &w, bias.as_ref())
                .unwrap_or_else(|e| panic!("{}: {e}", case.name));
            assert_eq!(out.shape(), e_shape, "{}", case.name);
            assert_eq!(out.dtype(), case.compute_dtype(), "{}", case.name);
            let actual = tensor_floats(&out);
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

fn run_linear_fixtures(kernel: &str) {
    let mut ratios = Ratios::new();
    let mut failures = Vec::new();
    let cases = load_cases(kernel);
    for case in &cases {
        // Both kernels on every case: they compute the same values (§4), so a case of either
        // kind checks both.
        check_linear(case, Linear::MatVec, &mut ratios, &mut failures);
        check_linear(case, Linear::MatMul, &mut ratios, &mut failures);
    }
    eprintln!("{kernel}: {} fixture cases", cases.len());
    for (key, (runs, ratio)) in &ratios {
        eprintln!("{kernel} {key}: {runs} runs, largest error / tolerance {ratio:.3e}");
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn qmatvec_fixtures_within_tolerance() {
    run_linear_fixtures("qmatvec");
}

#[test]
fn qmatmul_fixtures_within_tolerance() {
    run_linear_fixtures("qmatmul");
}

#[test]
fn qget_rows_fixtures_are_exact() {
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut failures = Vec::new();
    for case in load_cases("qget_rows") {
        assert!(case.tolerance().0, "{}: qget_rows is exact", case.name);
        let (ids_dtype, ids_shape, ids_bytes) = case.required("ids");
        let ids = upload(&ids_dtype, &ids_shape, ids_bytes);
        let (e_dtype, e_shape, e_bytes) = case.required("expected");
        let expected = floats(&e_dtype, e_bytes);
        let w = case.weight();
        for variant in variants() {
            for (storage, w) in storages(&w) {
                let out = ops::qget_rows_with(variant, &w, &ids, case.compute_dtype())
                    .unwrap_or_else(|e| panic!("{}: {e}", case.name));
                assert_eq!(out.shape(), e_shape, "{}", case.name);
                assert_eq!(out.dtype(), case.compute_dtype(), "{}", case.name);
                if let Some(i) = first_mismatch(&tensor_floats(&out), &expected) {
                    failures.push(format!(
                        "{} ({}, {storage}): element {i}",
                        case.name,
                        variant.name()
                    ));
                }
            }
        }
        *counts
            .entry(format!(
                "{} {}",
                case.str("ggml_type"),
                case.str("compute_dtype")
            ))
            .or_default() += 1;
    }
    eprintln!("qget_rows fixture cases: {counts:?}");
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
