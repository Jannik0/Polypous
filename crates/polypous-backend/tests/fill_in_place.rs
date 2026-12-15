//! `DynTensor::fill_in_place` (a session's `reset`, runtime.md §7.5): every element becomes the
//! value whatever it held (NaN and infinities included), on every dtype a device supports; the
//! buffer is the same when the tensor held the only reference; with a second reference Burn
//! copies first and the other reference keeps its values.
//!
//! ```text
//! cargo test -p polypous-backend --test fill_in_place
//! POLYPOUS_TEST_SOFTWARE_VULKAN=1 cargo test -p polypous-backend --features vulkan \
//!     --test fill_in_place -- --include-ignored --nocapture
//! ```

#![allow(clippy::unwrap_used, clippy::expect_used)] // Test code: a panic is a test failure.

#[path = "reference/common.rs"]
mod common;

use polypous_backend::device::DeviceId;
use polypous_backend::{DType, DynTensor, Scalar, TensorData, TensorError};

const SHAPE: [usize; 3] = [2, 3, 5];

/// A tensor of `dtype` whose values differ from every fill below: for floats NaN, ±infinity and
/// ordinary values; for integers a ramp; for bools a pattern.
fn initial(dtype: DType, device: DeviceId) -> DynTensor {
    let n: usize = SHAPE.iter().product();
    let shape: Vec<u64> = SHAPE.iter().map(|&d| d as u64).collect();
    let f32_data = |values: Vec<f32>| {
        TensorData::new(
            DType::F32,
            shape.clone(),
            values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        )
        .unwrap()
    };
    match dtype {
        DType::F32 | DType::F16 | DType::BF16 => {
            let values = (0..n)
                .map(|k| match k % 4 {
                    0 => f32::NAN,
                    1 => f32::INFINITY,
                    2 => f32::NEG_INFINITY,
                    _ => k as f32 - 7.5,
                })
                .collect();
            DynTensor::from_data(&f32_data(values), device)
                .unwrap()
                .cast(dtype)
                .unwrap()
        }
        DType::I64 | DType::I32 => {
            let bytes = (0..n as i64).flat_map(|v| (v - 9).to_le_bytes()).collect();
            DynTensor::from_data(&TensorData::new(DType::I64, shape, bytes).unwrap(), device)
                .unwrap()
                .cast(dtype)
                .unwrap()
        }
        DType::Bool => {
            let bytes = (0..n).map(|k| u8::from(k % 3 == 0)).collect();
            DynTensor::from_data(&TensorData::new(DType::Bool, shape, bytes).unwrap(), device)
                .unwrap()
        }
        other => panic!("no initial values for {other}"),
    }
}

/// The fill value of `dtype` used here, and the expected tensor.
fn value(dtype: DType) -> Scalar {
    match dtype {
        DType::Bool => Scalar::Bool(true),
        DType::I64 | DType::I32 => Scalar::Int(-3),
        _ => Scalar::Float(0.0),
    }
}

/// Checks `fill_in_place` on every dtype `device` supports; `identity` gives a tensor's buffer.
fn check(device: DeviceId, identity: fn(&DynTensor) -> String) {
    for dtype in [
        DType::F32,
        DType::F16,
        DType::BF16,
        DType::I64,
        DType::I32,
        DType::Bool,
    ] {
        if !DynTensor::device_supports(device, dtype).unwrap() {
            eprintln!("SKIP fill_in_place {dtype} on {device}: dtype not supported");
            continue;
        }
        let expected = DynTensor::full(&SHAPE, value(dtype), dtype, device)
            .unwrap()
            .to_data()
            .unwrap();

        // The only reference: the same buffer, every element the value.
        let t = initial(dtype, device);
        let before = identity(&t);
        let filled = t.fill_in_place(value(dtype)).unwrap();
        assert_eq!(
            identity(&filled),
            before,
            "{dtype} on {device}: not in place"
        );
        assert_eq!(filled.to_data().unwrap(), expected, "{dtype} on {device}");

        // A second reference: Burn copies first; the other reference keeps its values.
        let t = initial(dtype, device);
        let kept = t.clone();
        let kept_data = kept.to_data().unwrap();
        let filled = t.fill_in_place(value(dtype)).unwrap();
        assert_eq!(
            filled.to_data().unwrap(),
            expected,
            "{dtype} on {device}, shared"
        );
        assert_eq!(
            kept.to_data().unwrap(),
            kept_data,
            "{dtype} on {device}: the other reference changed"
        );
        assert_ne!(
            identity(&filled),
            identity(&kept),
            "{dtype} on {device}: shared buffer written"
        );

        // A value that doesn't fit the dtype is refused.
        let wrong = match dtype {
            DType::Bool => Scalar::Int(1),
            _ => Scalar::Bool(true),
        };
        assert!(matches!(
            initial(dtype, device).fill_in_place(wrong),
            Err(TensorError::InvalidArgument { .. })
        ));
        eprintln!("FILL {dtype} on {device}: in place, buffer {before}");
    }
}

#[test]
fn fill_in_place_on_cpu() {
    fn address(t: &DynTensor) -> String {
        polypous_backend::kernel_access::with_flex_bytes(t, |b| format!("{:p}", b.as_ptr()))
            .unwrap()
    }
    check(DeviceId::Cpu, address);
}

#[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
#[test]
#[ignore = "gpu"]
fn fill_in_place_on_gpus() {
    fn buffer(t: &DynTensor) -> String {
        let parts = polypous_backend::kernel_access::cube_parts(t).unwrap();
        format!(
            "{:?}+{:?}",
            parts.handle.memory.descriptor().id,
            parts.handle.offset_start
        )
    }
    // Every device; the test fails at the end, listing each failing device (its message above).
    let mut failures = Vec::new();
    for device in common::gpu_devices() {
        if std::panic::catch_unwind(|| check(device, buffer)).is_err() {
            failures.push(device.to_string());
        }
    }
    assert!(failures.is_empty(), "failed on: {}", failures.join(", "));
}
