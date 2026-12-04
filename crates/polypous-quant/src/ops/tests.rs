//! Tests of the ops' checks (every error kind before any kernel runs), the compute-dtype paths,
//! and arbitrary block bytes and shapes (fuzz-style, seeded and bounded).

use super::*;
use crate::test_support::{SplitMix64, finite_blocks};
use crate::{HostBlocks, QuantFormat};

fn kind<T: std::fmt::Debug>(result: Result<T>) -> QuantErrorKind {
    result.expect_err("expected an error").kind()
}

fn tensor(dtype: DType, shape: &[usize], bytes: Vec<u8>) -> DynTensor {
    let shape = shape.iter().map(|&d| d as u64).collect();
    DynTensor::from_data(
        &TensorData::new(dtype, shape, bytes).unwrap(),
        DeviceId::Cpu,
    )
    .unwrap()
}

fn f32s(values: &[f32], shape: &[usize]) -> DynTensor {
    tensor(
        DType::F32,
        shape,
        values.iter().flat_map(|v| v.to_le_bytes()).collect(),
    )
}

fn halves(values: &[f32], shape: &[usize], dtype: DType) -> DynTensor {
    let bits: Vec<u8> = values
        .iter()
        .flat_map(|&v| match dtype {
            DType::F16 => f32_to_f16_bits(v).to_le_bytes(),
            _ => f32_to_bf16_bits(v).to_le_bytes(),
        })
        .collect();
    tensor(dtype, shape, bits)
}

fn i64s(values: &[i64], shape: &[usize]) -> DynTensor {
    tensor(
        DType::I64,
        shape,
        values.iter().flat_map(|v| v.to_le_bytes()).collect(),
    )
}

fn read_f32(t: &DynTensor) -> Vec<f32> {
    let data = t.to_data().unwrap();
    data.bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

fn read_u16(t: &DynTensor) -> Vec<u16> {
    let data = t.to_data().unwrap();
    data.bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| u16::from_le_bytes([b[0], b[1]]))
        .collect()
}

/// A `[rows, row_len]` weight of random finite blocks.
fn weight(format: QuantFormat, rows: usize, row_len: usize, seed: u64) -> QTensor {
    let mut rng = SplitMix64::new(seed);
    let bytes = finite_blocks(format, rows * row_len / format.block_size(), &mut rng);
    QTensor::from_host(format, vec![rows, row_len], HostBlocks::Owned(bytes)).unwrap()
}

#[test]
fn linear_checks_inputs_first() {
    let w = weight(QuantFormat::Q8_0, 4, 64, 1);
    let x = f32s(&[0.25; 128], &[2, 64]);
    for op in [qmatvec, qmatmul] {
        // Wrong row length, rank-3 weight, dtypes, bias shape and dtype.
        assert_eq!(
            kind(op(&f32s(&[0.0; 32], &[1, 32]), &w, None)),
            QuantErrorKind::ShapeMismatch
        );
        let w3 = QTensor::from_host(
            QuantFormat::Q8_0,
            vec![2, 2, 64],
            HostBlocks::Owned(vec![0; 272]),
        )
        .unwrap();
        assert_eq!(kind(op(&x, &w3, None)), QuantErrorKind::ShapeMismatch);
        let xi = tensor(DType::I32, &[2, 64], vec![0; 512]);
        assert_eq!(kind(op(&xi, &w, None)), QuantErrorKind::DtypeMismatch);
        assert_eq!(
            kind(op(&x, &w, Some(&f32s(&[0.0; 3], &[3])))),
            QuantErrorKind::ShapeMismatch
        );
        assert_eq!(
            kind(op(&x, &w, Some(&f32s(&[0.0; 4], &[1, 4])))),
            QuantErrorKind::ShapeMismatch
        );
        let b16 = halves(&[0.0; 4], &[4], DType::F16);
        assert_eq!(kind(op(&x, &w, Some(&b16))), QuantErrorKind::DtypeMismatch);
        // Output rank above 6: x of rank 6 is fine ([…, out] keeps the rank).
        let x6 = f32s(&[0.0; 64], &[1, 1, 1, 1, 1, 64]);
        assert_eq!(op(&x6, &w, None).unwrap().shape(), vec![1, 1, 1, 1, 1, 4]);
        // Rank 1 x: the result is [out].
        assert_eq!(
            op(&f32s(&[0.0; 64], &[64]), &w, None).unwrap().shape(),
            vec![4]
        );
        // An empty batch gives an empty result.
        assert_eq!(
            op(&f32s(&[], &[0, 64]), &w, None).unwrap().shape(),
            vec![0, 4]
        );
    }
}

#[test]
fn qget_rows_checks_inputs_first() {
    let w = weight(QuantFormat::Q6_K, 5, 256, 2);
    for bad in [-1i64, 5, i64::MIN, i64::MAX] {
        let err = qget_rows(&w, &i64s(&[0, bad, 4], &[3]), DType::F32).unwrap_err();
        assert_eq!(err.kind(), QuantErrorKind::IndexOutOfRange);
        assert!(err.message().contains(&bad.to_string()), "{err}");
    }
    // The smallest negative id is named first.
    let err = qget_rows(&w, &i64s(&[7, -3, -9, 5], &[4]), DType::F32).unwrap_err();
    assert!(err.message().contains("-9"), "{err}");
    let ids32 = tensor(
        DType::I32,
        &[2],
        [4i32, -1].iter().flat_map(|v| v.to_le_bytes()).collect(),
    );
    assert_eq!(
        kind(qget_rows(&w, &ids32, DType::F32)),
        QuantErrorKind::IndexOutOfRange
    );
    assert_eq!(
        kind(qget_rows(&w, &f32s(&[0.0], &[1]), DType::F32)),
        QuantErrorKind::DtypeMismatch
    );
    assert_eq!(
        kind(qget_rows(&w, &i64s(&[0], &[1]), DType::I64)),
        QuantErrorKind::DtypeMismatch
    );
    // ids of rank 6 would give a rank-7 output.
    assert_eq!(
        kind(qget_rows(&w, &i64s(&[0], &[1, 1, 1, 1, 1, 1]), DType::F32)),
        QuantErrorKind::ShapeMismatch
    );
    let w3 = QTensor::from_host(
        QuantFormat::Q8_0,
        vec![1, 1, 32],
        HostBlocks::Owned(vec![0; 34]),
    )
    .unwrap();
    assert_eq!(
        kind(qget_rows(&w3, &i64s(&[0], &[1]), DType::F32)),
        QuantErrorKind::ShapeMismatch
    );
    // Shape [..., dim], repeats, the first and the last row.
    let out = qget_rows(&w, &i64s(&[4, 0, 4, 2], &[2, 2]), DType::F32).unwrap();
    assert_eq!(out.shape(), vec![2, 2, 256]);
    let all = read_f32(&dequantize(&w).unwrap());
    let got = read_f32(&out);
    for (i, &row) in [4usize, 0, 4, 2].iter().enumerate() {
        assert_eq!(got[i * 256..(i + 1) * 256], all[row * 256..(row + 1) * 256]);
    }
}

#[test]
fn dequantize_host_checks() {
    assert_eq!(
        kind(dequantize_host(BlockType::IQ2_XXS, &[0; 66], &[2, 256])),
        QuantErrorKind::LayoutMismatch
    );
    assert_eq!(
        kind(dequantize_host(BlockType::MXFP4, &[0; 17], &[33])),
        QuantErrorKind::InvalidShape
    );
    assert_eq!(
        kind(dequantize_host(BlockType::MXFP4, &[], &[])),
        QuantErrorKind::InvalidShape
    );
    assert_eq!(
        kind(dequantize_host(BlockType::NVFP4, &[], &[usize::MAX, 64])),
        QuantErrorKind::SizeOverflow
    );
    assert_eq!(
        dequantize_host(BlockType::NVFP4, &[0; 72], &[2, 64])
            .unwrap()
            .len(),
        128
    );
}

/// The f16/bf16 compute dtypes: `x` converted to `f32` exactly, accumulation in `f32`, the bias
/// added in `f32`, one rounding at the end (§4, §5.2). Checked against the `f32` path on the same
/// (exactly representable) values.
#[test]
fn half_compute_dtypes_round_once() {
    let w = weight(QuantFormat::Q5_K, 6, 512, 3);
    let mut rng = SplitMix64::new(4);
    for dtype in [DType::F16, DType::BF16] {
        let round = |v: f32| match dtype {
            DType::F16 => f16_to_f32(f32_to_f16_bits(v)),
            _ => bf16_to_f32(f32_to_bf16_bits(v)),
        };
        let x: Vec<f32> = (0..2 * 512).map(|_| round(rng.unit())).collect();
        let bias: Vec<f32> = (0..6).map(|_| round(rng.unit())).collect();
        let x_half = halves(&x, &[2, 512], dtype);
        let bias_half = halves(&bias, &[6], dtype);
        let reference =
            read_f32(&qmatvec(&f32s(&x, &[2, 512]), &w, Some(&f32s(&bias, &[6]))).unwrap());
        let expected: Vec<u16> = reference
            .iter()
            .map(|&v| match dtype {
                DType::F16 => f32_to_f16_bits(v),
                _ => f32_to_bf16_bits(v),
            })
            .collect();
        for op in [qmatvec, qmatmul] {
            let out = op(&x_half, &w, Some(&bias_half)).unwrap();
            assert_eq!(out.dtype(), dtype);
            assert_eq!(read_u16(&out), expected, "{dtype}");
        }
        // qget_rows: the exact f32 values rounded once.
        let rows = qget_rows(&w, &i64s(&[5, 1], &[2]), dtype).unwrap();
        let exact = read_f32(&qget_rows(&w, &i64s(&[5, 1], &[2]), DType::F32).unwrap());
        let want: Vec<u16> = exact
            .iter()
            .map(|&v| match dtype {
                DType::F16 => f32_to_f16_bits(v),
                _ => f32_to_bf16_bits(v),
            })
            .collect();
        assert_eq!(read_u16(&rows), want);
    }
}

/// §5.2's accumulation order, checked on a tiny case by hand: `acc = 0; acc = acc + w_k · x_k`.
#[test]
fn accumulation_order_is_sequential() {
    // One Q8_0 row, d = 1: w = [1, 1, …]; x = [2^24, 1, 1, 0, …]: sequential f32 sums give
    // (2^24 + 1) + 1 = 2^24 (both additions round down), a pairwise sum would give 2^24 + 2.
    let mut block = vec![0u8; 34];
    block[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
    block[2..].fill(1);
    let w = QTensor::from_host(QuantFormat::Q8_0, vec![1, 32], HostBlocks::Owned(block)).unwrap();
    let mut x = vec![0f32; 32];
    x[0] = 16_777_216.0;
    x[1] = 1.0;
    x[2] = 1.0;
    for op in [qmatvec, qmatmul] {
        assert_eq!(
            read_f32(&op(&f32s(&x, &[1, 32]), &w, None).unwrap()),
            [16_777_216.0]
        );
    }
}

/// Fuzz-style: random shapes and lengths never panic in `from_host` / `dequantize_host`, and
/// random block bytes (any scale bits: NaN, infinities, subnormals) run through every op, with
/// `qmatvec` and `qmatmul` agreeing bit for bit (NaNs equal).
#[test]
fn arbitrary_shapes_and_bytes_never_panic() {
    let mut rng = SplitMix64::new(0xf022_0142);
    for _ in 0..2000 {
        let ty = BlockType::ALL[rng.below(BlockType::ALL.len())];
        let rank = rng.below(4);
        let shape: Vec<usize> = (0..rank)
            .map(|_| match rng.below(4) {
                0 => rng.below(3),
                1 => ty.block_size() * (1 + rng.below(3)),
                2 => usize::MAX - rng.below(3),
                _ => rng.below(600),
            })
            .collect();
        let mut bytes = vec![0u8; rng.below(3 * ty.block_bytes() + 1)];
        rng.fill(&mut bytes);
        let _ = dequantize_host(ty, &bytes, &shape);
        if let Some(format) = ty.native() {
            let _ = QTensor::from_host(format, shape.clone(), HostBlocks::Owned(bytes));
        }
    }
    for round in 0..40 {
        let format = QuantFormat::ALL[round % 4];
        let rows = 1 + rng.below(5);
        let row_len = format.block_size() * (1 + rng.below(2));
        let mut bytes = vec![0u8; rows * row_len / format.block_size() * format.block_bytes()];
        rng.fill(&mut bytes);
        let w = QTensor::from_host(format, vec![rows, row_len], HostBlocks::Owned(bytes)).unwrap();
        let n = 1 + rng.below(3);
        let x: Vec<f32> = (0..n * row_len).map(|_| rng.unit()).collect();
        let x = f32s(&x, &[n, row_len]);
        let a = read_f32(&qmatvec(&x, &w, None).unwrap());
        let b = read_f32(&qmatmul(&x, &w, None).unwrap());
        assert!(
            a.iter()
                .zip(&b)
                .all(|(a, b)| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()))
        );
        let ids = i64s(&[(rows - 1) as i64, 0], &[2]);
        for dtype in [DType::F32, DType::F16, DType::BF16] {
            qget_rows(&w, &ids, dtype).unwrap();
        }
        dequantize(&w).unwrap();
        let on_cpu = w
            .upload_with_limit(DeviceId::Cpu, w.row_bytes() + 4)
            .unwrap();
        let c = read_f32(&qmatvec(&x, &on_cpu, None).unwrap());
        assert!(
            a.iter()
                .zip(&c)
                .all(|(a, c)| a.to_bits() == c.to_bits() || (a.is_nan() && c.is_nan()))
        );
    }
}

#[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
fn gpu_devices() -> Vec<DeviceId> {
    let options = polypous_backend::device::EnumerateOptions {
        software_rasterizers: std::env::var("POLYPOUS_TEST_SOFTWARE_VULKAN")
            .is_ok_and(|v| v == "1"),
    };
    let listed: Vec<DeviceId> = polypous_backend::device::list_devices()
        .into_iter()
        .filter(|&id| id != DeviceId::Cpu)
        .collect();
    assert!(!listed.is_empty(), "no GPU device found");
    let (skipped, devices): (Vec<_>, Vec<_>) =
        listed.into_iter().partition(|&id| options.skips(id));
    for id in skipped {
        eprintln!("skipped {id}: software rasterizer (POLYPOUS_TEST_SOFTWARE_VULKAN=1 tests it)");
    }
    devices
}

/// On every GPU: uploads in chunks keep the bytes; inputs on another device are
/// `DeviceMismatch`; and an output not strictly below the largest buffer is `OutputTooLarge`
/// (checked before anything is allocated). The GPU kernels themselves are `crate::gpu::tests`
/// and the fixtures.
#[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
#[test]
#[ignore = "gpu"]
fn gpu_storage_and_checks() {
    for device in gpu_devices() {
        let w = weight(QuantFormat::Q8_0, 7, 64, 11);
        let host = w.to_host().unwrap();
        for limit in [usize::MAX, 4 * 68 + 1, 69] {
            let limit = limit.min(kernel_access::max_buffer_bytes(device).unwrap());
            let up = w.upload_with_limit(device, limit).unwrap();
            assert_eq!(up.device(), Some(device));
            let back = up.to_host().unwrap();
            let bytes = |t: &QTensor| match t.storage() {
                QStorage::Host(b) => b.as_slice().unwrap().to_vec(),
                QStorage::Device(_) => unreachable!(),
            };
            assert_eq!(bytes(&back), bytes(&host), "{device}, limit {limit}");
        }
        let up = w.upload(device).unwrap();
        let x = f32s(&[0.5; 128], &[2, 64]);
        assert_eq!(kind(qmatvec(&x, &up, None)), QuantErrorKind::DeviceMismatch);
        assert_eq!(
            kind(qget_rows(&up, &i64s(&[0], &[1]), DType::F32)),
            QuantErrorKind::DeviceMismatch
        );
        let x_gpu = x.to_device(device).unwrap();
        assert_eq!(
            kind(qmatvec(&x_gpu, &w, None)),
            QuantErrorKind::DeviceMismatch
        );
        // The kernels run on GPU storage (#144): the outputs are on the weight's device.
        assert_eq!(qmatmul(&x_gpu, &up, None).unwrap().device(), device);
        assert_eq!(dequantize(&up).unwrap().device(), device);
        let limit = kernel_access::max_buffer_bytes(device).unwrap();
        assert_eq!(
            kind(check_output(device, limit / 4, DType::F32)),
            QuantErrorKind::OutputTooLarge
        );
        check_output(device, (limit - 1) / 4, DType::F32).unwrap();
    }
}
