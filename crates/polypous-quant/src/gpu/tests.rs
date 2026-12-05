//! Tests of the CubeCL kernels (`docs/specs/quantization.md` §5.1) on every GPU of the enabled
//! backends (`#[ignore = "gpu"]`, lavapipe only with `POLYPOUS_TEST_SOFTWARE_VULKAN=1`, as the
//! other GPU tests): the kernel helpers against `crate::half` on every f16 bit pattern, the four
//! ops against the scalar CPU kernels on the same blocks (seeded, bounded), and chunking.
//!
//! The fixture tests (`crate::fixture_tests`) run every quant fixture on the GPUs too; these
//! tests cover what no fixture does: every f16 bit pattern, several chunks, and GPU = CPU on
//! random blocks of every format.

use polypous_backend::device::DeviceId;
use polypous_backend::{DType, DynTensor, TensorData};

use super::*;
use crate::half;
use crate::qtensor::HostBlocks;
use crate::test_support::{SplitMix64, finite_blocks};
use crate::{QuantFormat, dequantize, qget_rows, qmatmul, qmatvec};

/// Every GPU of the enabled backends; software rasterizers only with
/// `POLYPOUS_TEST_SOFTWARE_VULKAN=1` (as `crate::ops::tests`).
pub(crate) fn gpu_devices() -> Vec<DeviceId> {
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

/// The compute dtypes `device` supports, reporting the others as skipped (never as passed;
/// lavapipe has no `bf16`, for instance).
fn compute_dtypes(device: DeviceId) -> Vec<DType> {
    [DType::F32, DType::F16, DType::BF16]
        .into_iter()
        .filter(|&dtype| {
            let supported = DynTensor::device_supports(device, dtype).unwrap_or(false);
            if !supported {
                eprintln!("SKIPPED {dtype} on {device}: the device does not support the dtype");
            }
            supported
        })
        .collect()
}

fn read_f32(t: &DynTensor) -> Vec<f32> {
    let data = t.to_data().expect("read back");
    data.bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

fn read_u16(t: &DynTensor) -> Vec<u16> {
    let data = t.to_data().expect("read back");
    data.bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| u16::from_le_bytes(*b))
        .collect()
}

fn upload_f32(values: &[f32], shape: &[usize], device: DeviceId) -> DynTensor {
    let data = TensorData::new(
        DType::F32,
        shape.iter().map(|&d| d as u64).collect(),
        values.iter().flat_map(|v| v.to_le_bytes()).collect(),
    )
    .expect("tensor data");
    DynTensor::from_data(&data, device).expect("upload")
}

fn upload_i32(values: &[i32], shape: &[usize], device: DeviceId) -> DynTensor {
    let data = TensorData::new(
        DType::I32,
        shape.iter().map(|&d| d as u64).collect(),
        values.iter().flat_map(|v| v.to_le_bytes()).collect(),
    )
    .expect("tensor data");
    DynTensor::from_data(&data, device).expect("upload")
}

/// Bit equality with any NaN matching any NaN (§6): the index of the first mismatch.
fn first_mismatch(actual: &[f32], expected: &[f32]) -> Option<usize> {
    if actual.len() != expected.len() {
        return Some(actual.len().min(expected.len()));
    }
    actual
        .iter()
        .zip(expected)
        .position(|(a, e)| !(a.to_bits() == e.to_bits() || (a.is_nan() && e.is_nan())))
}

/// The kernels' f16 decode and their f16/bf16 rounding against `crate::half`, on every one of
/// the 65,536 f16 bit patterns and on the values they decode to plus hard rounding cases.
#[test]
#[ignore = "gpu"]
fn half_conversions_match_the_host() {
    let bits: Vec<u32> = (0..=u16::MAX).map(u32::from).collect();
    let mut values: Vec<f32> = bits.iter().map(|&b| half::f16_to_f32(b as u16)).collect();
    // Rounding cases the f16 values don't cover: ties, overflow, subnormal boundaries, NaNs.
    for extra in [
        0.0f32,
        -0.0,
        65_519.996,
        65_520.0,
        -65_520.0,
        1e30,
        -1e30,
        f32::MAX,
        f32::MIN_POSITIVE,
        f32::from_bits(1),
        2f32.powi(-25),
        -2f32.powi(-25),
        2f32.powi(-25) * 1.000_001,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        -f32::NAN,
        f32::from_bits(0x7f80_0001),
        1.0 + 2f32.powi(-12),
        1.0 + 3.0 * 2f32.powi(-12),
    ] {
        values.push(extra);
    }
    let want_f16: Vec<u16> = values.iter().map(|&v| half::f32_to_f16_bits(v)).collect();
    let want_bf16: Vec<u16> = values.iter().map(|&v| half::f32_to_bf16_bits(v)).collect();
    for device in gpu_devices() {
        let bits_t = upload_i32(
            &bits.iter().map(|&b| b as i32).collect::<Vec<_>>(),
            &[bits.len()],
            device,
        );
        let values_t = upload_f32(&values, &[values.len()], device);
        let bits_parts = kernel_access::cube_parts(&bits_t).expect("bind bits");
        let values_parts = kernel_access::cube_parts(&values_t).expect("bind values");
        let client = &bits_parts.client;
        let decoded = client.empty(bits.len() * 4);
        let to_f16 = client.empty(values.len() * 4);
        let to_bf16 = client.empty(values.len() * 4);
        let (cubes, dim) = elementwise(client, bits.len().max(values.len()));
        kernels::half_probe::launch(
            client,
            cubes,
            dim,
            buffer(&bits_parts.handle, bits.len(), 4, "bits").unwrap(),
            buffer(&decoded, bits.len(), 4, "decoded").unwrap(),
            buffer(&values_parts.handle, values.len(), 4, "values").unwrap(),
            buffer(&to_f16, values.len(), 4, "to_f16").unwrap(),
            buffer(&to_bf16, values.len(), 4, "to_bf16").unwrap(),
        );
        let decoded =
            output_tensor(decoded, &[bits.len()], DType::F32, device).expect("decoded tensor");
        let got_decoded = read_f32(&decoded);
        let want_decoded: Vec<f32> = bits.iter().map(|&b| half::f16_to_f32(b as u16)).collect();
        assert_eq!(
            first_mismatch(&got_decoded, &want_decoded),
            None,
            "{device}: h(x) differs from the host decode"
        );
        for (name, handle, want) in [("f16", to_f16, &want_f16), ("bf16", to_bf16, &want_bf16)] {
            let t = output_tensor(handle, &[values.len()], DType::I32, device).expect("bits");
            let got: Vec<u16> = t
                .to_data()
                .expect("read back")
                .bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| u32::from_le_bytes(*b) as u16)
                .collect();
            for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
                // A NaN may carry a different payload; the host quiets it the same way, so
                // compare NaN to NaN only by being a NaN of the dtype.
                let nan = if name == "f16" {
                    g & 0x7c00 == 0x7c00 && g & 0x3ff != 0 && w & 0x7c00 == 0x7c00 && w & 0x3ff != 0
                } else {
                    g & 0x7f80 == 0x7f80 && g & 0x7f != 0 && w & 0x7f80 == 0x7f80 && w & 0x7f != 0
                };
                assert!(
                    g == w || nan,
                    "{device}: {name} rounding of {} (index {i}): {g:#06x} vs {w:#06x}",
                    values[i]
                );
            }
        }
    }
}

/// The four ops on the GPU against the scalar CPU kernels on the same blocks, for every format:
/// `dequantize` and `qget_rows` bit-exact, the matmuls within §6's tolerance (computed against
/// the `f64` reference of the dequantized weight here, as the fixtures do against the
/// generator's).
#[test]
#[ignore = "gpu"]
fn ops_match_the_cpu_kernels() {
    let mut rng = SplitMix64::new(0x9144);
    for device in gpu_devices() {
        for format in QuantFormat::ALL {
            let row_len = format.block_size() * 3;
            let rows = 9;
            let blocks = finite_blocks(format, rows * 3, &mut rng);
            let w_host = QTensor::from_host(format, vec![rows, row_len], HostBlocks::Owned(blocks))
                .expect("weight");
            let w_gpu = w_host.upload(device).expect("upload");
            // dequantize: bit-exact against the CPU.
            let cpu = read_f32(&dequantize(&w_host).expect("cpu dequantize"));
            let gpu = read_f32(&dequantize(&w_gpu).expect("gpu dequantize"));
            assert_eq!(
                first_mismatch(&gpu, &cpu),
                None,
                "{device} {format}: dequantize differs from the CPU"
            );

            // qget_rows, every compute dtype: the rounded CPU values, exactly.
            let ids = [rows as i32 - 1, 0, 3, 3];
            for dtype in compute_dtypes(device) {
                let ids_cpu = upload_i32(&ids, &[2, 2], DeviceId::Cpu);
                let ids_gpu = upload_i32(&ids, &[2, 2], device);
                let want = qget_rows(&w_host, &ids_cpu, dtype).expect("cpu qget_rows");
                let got = qget_rows(&w_gpu, &ids_gpu, dtype).expect("gpu qget_rows");
                assert_eq!(got.shape(), vec![2, 2, row_len]);
                assert_eq!(got.dtype(), dtype);
                match dtype {
                    DType::F32 => assert_eq!(
                        first_mismatch(&read_f32(&got), &read_f32(&want)),
                        None,
                        "{device} {format}: qget_rows f32"
                    ),
                    _ => {
                        let (g, e) = (read_u16(&got), read_u16(&want));
                        assert_eq!(g.len(), e.len());
                        for (i, (&g, &e)) in g.iter().zip(&e).enumerate() {
                            let nan = |b: u16| match dtype {
                                DType::F16 => b & 0x7c00 == 0x7c00 && b & 0x3ff != 0,
                                _ => b & 0x7f80 == 0x7f80 && b & 0x7f != 0,
                            };
                            assert!(
                                g == e || (nan(g) && nan(e)),
                                "{device} {format}: qget_rows {dtype} element {i}: \
                                 {g:#06x} vs {e:#06x}"
                            );
                        }
                    }
                }
            }

            // The matmuls: the f64 reference of the dequantized weight, §6's tolerance.
            let weights: Vec<f64> = cpu.iter().map(|&v| f64::from(v)).collect();
            for n in [1usize, 9, 33] {
                let x: Vec<f32> = (0..n * row_len).map(|_| rng.unit()).collect();
                let bias: Vec<f32> = (0..rows).map(|_| rng.unit()).collect();
                for dtype in compute_dtypes(device) {
                    let (rtol, atol) = match dtype {
                        DType::F32 => (1e-3, 1e-5),
                        _ => (1e-2, 1e-3),
                    };
                    // The activations as the compute dtype sees them.
                    let x_c: Vec<f32> = x
                        .iter()
                        .map(|&v| match dtype {
                            DType::F16 => half::f16_to_f32(half::f32_to_f16_bits(v)),
                            DType::BF16 => half::bf16_to_f32(half::f32_to_bf16_bits(v)),
                            _ => v,
                        })
                        .collect();
                    let bias_c: Vec<f32> = bias
                        .iter()
                        .map(|&v| match dtype {
                            DType::F16 => half::f16_to_f32(half::f32_to_f16_bits(v)),
                            DType::BF16 => half::bf16_to_f32(half::f32_to_bf16_bits(v)),
                            _ => v,
                        })
                        .collect();
                    let x_t = upload_f32(&x, &[n, row_len], device)
                        .cast(dtype)
                        .expect("cast x");
                    let bias_t = upload_f32(&bias, &[rows], device)
                        .cast(dtype)
                        .expect("cast bias");
                    for use_bias in [false, true] {
                        let bias_arg = use_bias.then_some(&bias_t);
                        for kind in [Linear::MatVec, Linear::MatMul] {
                            let out = match kind {
                                Linear::MatVec => qmatvec(&x_t, &w_gpu, bias_arg),
                                Linear::MatMul => qmatmul(&x_t, &w_gpu, bias_arg),
                            }
                            .unwrap_or_else(|e| panic!("{device} {format} {kind:?}: {e}"));
                            assert_eq!(out.shape(), vec![n, rows]);
                            assert_eq!(out.dtype(), dtype);
                            let got = read_f32(&out.clone().cast(DType::F32).expect("to f32"));
                            for i in 0..n {
                                for r in 0..rows {
                                    let mut exact = 0.0f64;
                                    let mut magnitude = 0.0f64;
                                    for k in 0..row_len {
                                        let term = weights[r * row_len + k]
                                            * f64::from(x_c[i * row_len + k]);
                                        exact += term;
                                        magnitude += term.abs();
                                    }
                                    if use_bias {
                                        exact += f64::from(bias_c[r]);
                                    }
                                    let a = f64::from(got[i * rows + r]);
                                    if !exact.is_finite() || !a.is_finite() {
                                        continue;
                                    }
                                    let tolerance = rtol * exact.abs() + atol * magnitude;
                                    assert!(
                                        (a - exact).abs() <= tolerance,
                                        "{device} {format} {kind:?} {dtype} n={n} \
                                         bias={use_bias}: element ({i}, {r}): {a} vs {exact}, \
                                         error {:e} > tolerance {tolerance:e}",
                                        (a - exact).abs()
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Several chunks on every GPU: a limit that forces at least three chunks gives the same values
/// as one chunk for every op, and a row that doesn't fit is `RowTooLarge` (never a deferred
/// CubeCL failure).
#[test]
#[ignore = "gpu"]
fn chunked_weights_give_the_same_results() {
    let mut rng = SplitMix64::new(0x1444);
    for device in gpu_devices() {
        let format = QuantFormat::Q4_K;
        let (rows, row_len) = (11usize, 512usize);
        let blocks = finite_blocks(format, rows * row_len / format.block_size(), &mut rng);
        let w = QTensor::from_host(format, vec![rows, row_len], HostBlocks::Owned(blocks))
            .expect("weight");
        let one = w.upload(device).expect("upload");
        // Four rows per chunk: three chunks of 4, 4, 3 rows.
        let limit = 4 * w.row_bytes() + 1;
        let many = w.upload_with_limit(device, limit).expect("chunked upload");
        let chunk_count = match many.storage() {
            QStorage::Device(chunks) => chunks.len(),
            QStorage::Host(_) => 0,
        };
        assert_eq!(chunk_count, 3, "{device}: chunk count");
        let x = upload_f32(
            &(0..3 * row_len).map(|_| rng.unit()).collect::<Vec<_>>(),
            &[3, row_len],
            device,
        );
        let ids = upload_i32(&[10, 0, 5], &[3], device);
        /// One op of the chunking comparison: the weight, `x` and the ids of `qget_rows`.
        type Op = fn(&QTensor, &DynTensor, &DynTensor) -> DynTensor;
        let cases: [(&str, Op); 4] = [
            ("dequantize", |w, _, _| dequantize(w).expect("dequantize")),
            ("qmatvec", |w, x, _| qmatvec(x, w, None).expect("qmatvec")),
            ("qmatmul", |w, x, _| qmatmul(x, w, None).expect("qmatmul")),
            ("qget_rows", |w, _, ids| {
                qget_rows(w, ids, DType::F32).expect("qget_rows")
            }),
        ];
        for (name, run) in cases {
            let a = read_f32(&run(&one, &x, &ids));
            let b = read_f32(&run(&many, &x, &ids));
            assert_eq!(
                first_mismatch(&b, &a),
                None,
                "{device}: {name} differs between one chunk and three"
            );
        }
        // A row that doesn't fit: reported before anything is allocated.
        let err = w
            .upload_with_limit(device, w.row_bytes())
            .expect_err("a row that doesn't fit");
        assert_eq!(err.kind(), QuantErrorKind::RowTooLarge, "{device}");
    }
}

/// Several chunks forced by the device's **own** largest buffer (not an injected limit): a weight
/// just above `max_buffer_bytes` is split, and `qget_rows` of ids in different chunks gives the
/// host reference exactly. Skipped, with a message, on a device whose largest buffer is above
/// [`real_limit_cap_bytes`] (the RTX 3060's Vulkan limit is about 6 GiB): the weight would not
/// fit the machine. On lavapipe (128 MiB, M3-4) and the Iris Xe it runs.
#[test]
#[ignore = "gpu"]
fn the_devices_own_buffer_limit_forces_chunks() {
    let mut rng = SplitMix64::new(0x7a31);
    for device in gpu_devices() {
        let limit = kernel_access::max_buffer_bytes(device).expect("the largest buffer");
        let cap = real_limit_cap_bytes();
        if limit > cap {
            eprintln!(
                "SKIPPED {device}: its largest buffer is {} MiB, above the {} MiB this test \
                 allocates (POLYPOUS_TEST_QUANT_LIMIT_MIB raises the cap)",
                limit / (1 << 20),
                cap / (1 << 20)
            );
            continue;
        }
        let format = QuantFormat::Q4_K;
        let row_len = 4096;
        let row_bytes = row_len / format.block_size() * format.block_bytes();
        // Just over the limit, so the rows need at least two chunks.
        let rows = limit / row_bytes + 2;
        let blocks = finite_blocks(format, rows * row_len / format.block_size(), &mut rng);
        let w = QTensor::from_host(format, vec![rows, row_len], HostBlocks::Owned(blocks))
            .expect("weight");
        assert!(
            w.storage_bytes() > limit,
            "{device}: the weight must not fit"
        );
        let up = w.upload(device).expect("chunked upload");
        let chunks = match up.storage() {
            QStorage::Device(chunks) => chunks.len(),
            QStorage::Host(_) => 0,
        };
        assert!(
            chunks >= 2,
            "{device}: {} bytes in {chunks} chunks below a {limit}-byte buffer",
            w.storage_bytes()
        );
        for chunk in match up.storage() {
            QStorage::Device(chunks) => chunks,
            QStorage::Host(_) => unreachable!("device storage"),
        } {
            let bytes = chunk.words().shape()[0] * 4;
            assert!(
                bytes < limit,
                "{device}: a chunk of {bytes} bytes is not strictly below {limit}"
            );
        }
        eprintln!(
            "{device}: {} MiB of {format} rows in {chunks} chunks below its {} MiB buffer",
            w.storage_bytes() / (1 << 20),
            limit / (1 << 20)
        );
        // One id per chunk, plus the last row: the host reference, bit for bit.
        let ids: Vec<i32> = (0..chunks)
            .map(|c| (c * rows / chunks) as i32)
            .chain([rows as i32 - 1])
            .collect();
        let ids_t = upload_i32(&ids, &[ids.len()], device);
        let got = read_f32(&qget_rows(&up, &ids_t, DType::F32).expect("qget_rows"));
        let host = w.to_host().expect("host copy");
        let host_bytes = match host.storage() {
            QStorage::Host(blocks) => blocks.as_slice().expect("bytes").to_vec(),
            QStorage::Device(_) => unreachable!("host storage"),
        };
        for (i, &id) in ids.iter().enumerate() {
            let row = id as usize;
            let want = crate::dequantize_host(
                format.block_type(),
                &host_bytes[row * row_bytes..(row + 1) * row_bytes],
                &[1, row_len],
            )
            .expect("host dequantize");
            assert_eq!(
                first_mismatch(&got[i * row_len..(i + 1) * row_len], &want),
                None,
                "{device}: row {row} of a chunked weight"
            );
        }
    }
}

/// The largest buffer this test allocates for the real-limit chunk test, raised with
/// `POLYPOUS_TEST_QUANT_LIMIT_MIB` (MiB).
fn real_limit_cap_bytes() -> usize {
    std::env::var("POLYPOUS_TEST_QUANT_LIMIT_MIB")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(1536)
        .saturating_mul(1 << 20)
}

/// The M3-7 diagnostic: why a dynamic buffer of exactly CubeCL's `max_page_size` failed on the
/// Iris Xe (`vulkan:integrated_gpu:0`). Prints one `M3-7` line per probe, with the outcome the
/// reading below expects (`expected_ok=`), and the full error of every failed probe on the lines
/// after it. It asserts nothing: it is a report the owner runs on the reference machine (it also
/// runs on lavapipe in CI, where every probe is expected to succeed but `dynamic A+1`).
///
/// Each probe allocates a buffer, binds its whole `u32` words in a kernel that writes and reads its
/// first and last word, and reads the result back, so a deferred allocation failure shows up.
///
/// **The cause** (confirmed on the Iris Xe, PR 170), with `L` = CubeCL's `max_page_size` and `A`
/// = `L` rounded down to the memory alignment (`kernel_access::largest_buffer`):
/// - CubeCL rounds every request **up** to the alignment before reserving it
///   (`cubecl-server-0.11.3/src/allocator.rs:101-102`; `:60` in CUDA's pitched layout).
/// - The default (adaptive) pool rounds the page limit **down** to the alignment
///   (`cubecl-server-0.11.3/src/memory_management/dynamic/arena.rs:88-91`) and refuses a rounded
///   request above it with `BufferTooBig` (`:107-113`, `:249`).
/// - The error is attached to the buffer and reported only at the next read
///   (`cubecl-runtime-0.11.3/src/client.rs:803-816`, `cubecl-wgpu-0.11.3/src/compute/server.rs:378-384`).
/// - The persistent pool has no cap: it rounds the request up and allocates it
///   (`.../memory_pool/persistent_pool.rs:146-153`); whether that works is the driver's call.
///
/// So a dynamic request is expected to succeed iff it rounds up to at most `A`: on a device whose
/// `L` is aligned (lavapipe, `cuda:0`) `A = L` and only `dynamic A+1` fails; on the Iris Xe (`L` =
/// 1,073,741,820, alignment 64, `A` = 1,073,741,760) `dynamic L`, `dynamic L-1B` and `dynamic A+1`
/// fail and every other probe succeeds, `persistent L` included. A result that differs from
/// `expected_ok` says this reading is incomplete.
///
/// Skipped, with a message, where `max_page_size` is above the cap of [`real_limit_cap_bytes`]
/// (the Vulkan RTX 3060 reports about 6 GiB); `POLYPOUS_TEST_QUANT_LIMIT_MIB` raises it.
#[test]
#[ignore = "gpu"]
fn m3_7_buffer_limit_diagnostic() {
    const MIB: u64 = 1 << 20;
    for device in gpu_devices() {
        let probe = DynTensor::zeros(&[1], DType::I32, device).expect("probe tensor");
        let parts = kernel_access::cube_parts(&probe).expect("client");
        let client = parts.client.clone();
        let props = client.properties();
        let page = props.memory.max_page_size;
        let alignment = props.memory.alignment.max(1);
        let aligned = kernel_access::largest_buffer(page, alignment).unwrap_or(0) as u64;
        eprintln!(
            "M3-7 {device} max_page_size={page} ({:.2} MiB) alignment={alignment} \
             aligned_limit={aligned} max_buffer_bytes={:?} max_memory_mib={:?} name=\"{}\"",
            page as f64 / MIB as f64,
            kernel_access::max_buffer_bytes(device).ok(),
            props.memory.max_memory().map(|m| m / MIB),
            props.identity.name.trim(),
        );
        let cap = real_limit_cap_bytes() as u64;
        if page > cap || aligned == 0 {
            eprintln!(
                "M3-7 {device} skipped=true reason=\"max_page_size above the {} MiB cap \
                 (POLYPOUS_TEST_QUANT_LIMIT_MIB raises it)\"",
                cap / MIB
            );
            continue;
        }
        let halves = page / 2 / 4 * 4;
        // A dynamic request succeeds iff CubeCL's rounding up keeps it within `A`.
        let dynamic_ok = |bytes: u64| bytes.next_multiple_of(alignment) <= aligned;
        // (label, requested bytes, persistent, expected outcome)
        let probes: Vec<(&str, u64, bool, bool)> = vec![
            ("dynamic L", page, false, dynamic_ok(page)),
            ("dynamic L-1B", page - 1, false, dynamic_ok(page - 1)),
            ("dynamic A", aligned, false, true),
            ("dynamic A+1", aligned + 1, false, false),
            ("dynamic L-1MiB", page.saturating_sub(MIB), false, true),
            ("dynamic L-2MiB", page.saturating_sub(2 * MIB), false, true),
            ("dynamic L/2", halves, false, true),
            ("persistent L", page, true, true),
            ("persistent L-1MiB", page.saturating_sub(MIB), true, true),
            ("persistent L/2", halves, true, true),
        ];
        for (label, bytes, persistent, expected) in probes {
            let (ok, report) = touch_buffer(&client, bytes as usize, persistent);
            eprintln!(
                "M3-7 {device} probe=\"{label}\" request_bytes={bytes} ({:.2} MiB) \
                 persistent={persistent} expected_ok={expected} as_expected={} {}",
                bytes as f64 / MIB as f64,
                ok == expected,
                report.summary
            );
            print_error_chain(device, &report.error);
            let _ = client.memory_cleanup();
        }
        // Two halves alive at once: `L` bytes in two allocations.
        let first = client.empty(halves as usize);
        let second = client.empty(halves as usize);
        let both = touch_handle(&client, &first, halves as usize).and_then(|a| {
            touch_handle(&client, &second, halves as usize)
                .map(|b| format!("first=[{a}] second=[{b}]"))
        });
        match both {
            Ok(text) => eprintln!(
                "M3-7 {device} probe=\"two L/2 at once\" request_bytes={halves} each \
                 expected_ok=true ok=true {text}"
            ),
            Err(err) => {
                eprintln!(
                    "M3-7 {device} probe=\"two L/2 at once\" request_bytes={halves} each \
                     expected_ok=true ok=false"
                );
                print_error_chain(device, &err);
            }
        }
        drop((first, second));
        let _ = client.memory_cleanup();
    }
}

/// One probe's outcome: a one-line summary and, for a failure, the whole error text.
struct ProbeReport {
    summary: String,
    error: String,
}

/// Prints `error` (every line of its chain) under a probe's line, at most 60 lines.
fn print_error_chain(device: DeviceId, error: &str) {
    const MAX_LINES: usize = 60;
    let lines: Vec<&str> = error.lines().filter(|l| !l.trim().is_empty()).collect();
    for line in lines.iter().take(MAX_LINES) {
        eprintln!("M3-7 {device}   | {line}");
    }
    if lines.len() > MAX_LINES {
        eprintln!(
            "M3-7 {device}   | … {} more lines (a backtrace; RUST_BACKTRACE=0 drops it)",
            lines.len() - MAX_LINES
        );
    }
}

/// Allocates `bytes` on `client` (in the persistent pool if `persistent`) and touches the
/// buffer's ends in a kernel. Returns whether that worked, and the report.
fn touch_buffer(
    client: &cubecl::client::Client,
    bytes: usize,
    persistent: bool,
) -> (bool, ProbeReport) {
    let allocate = || {
        if persistent {
            client.memory_persistent_allocation((), |()| client.empty(bytes))
        } else {
            client.empty(bytes)
        }
    };
    let failed = |kind: &str, error: String| {
        (
            false,
            ProbeReport {
                summary: format!("ok=false {kind}=\"{}\"", first_line(&error)),
                error,
            },
        )
    };
    // A failing allocation may panic inside CubeCL instead of returning, so catch it: this is a
    // diagnostic and must report every probe.
    let handle = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(allocate)) {
        Ok(handle) => handle,
        Err(panic) => return failed("panicked", panic_text(panic)),
    };
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        touch_handle(client, &handle, bytes)
    }));
    match result {
        Ok(Ok(text)) => (
            true,
            ProbeReport {
                summary: format!("ok=true {text}"),
                error: String::new(),
            },
        ),
        Ok(Err(err)) => failed("error", err),
        Err(panic) => failed("panicked", panic_text(panic)),
    }
}

/// Writes and reads the first and last word of `handle` in a kernel and reports what it read.
fn touch_handle(
    client: &cubecl::client::Client,
    handle: &cubecl::server::Handle,
    bytes: usize,
) -> std::result::Result<String, String> {
    let words = bytes / 4;
    if words == 0 {
        return Err("zero words".to_string());
    }
    let out = client.empty(12);
    kernels::touch_ends::launch(
        client,
        CubeCount::Static(1, 1, 1),
        CubeDim::new_1d(1),
        buffer(handle, words, 4, "the probed buffer").map_err(|err| err.to_string())?,
        buffer(&out, 3, 4, "the probe's output").map_err(|err| err.to_string())?,
    );
    let read = client.read_one(out).map_err(|err| format!("{err}"))?;
    let word = |i: usize| {
        u32::from_le_bytes([
            read[4 * i],
            read[4 * i + 1],
            read[4 * i + 2],
            read[4 * i + 3],
        ])
    };
    if read.len() < 12 {
        return Err("short read".to_string());
    }
    let (first, last, kwords) = (word(0), word(1), word(2));
    let ok = first == 0x1234_5678 && last == 0x9abc_def0 && kwords as usize == words / 1024;
    Ok(format!(
        "kernel_wrote_ends={ok} kernel_saw_kwords={kwords} expected_kwords={}",
        words / 1024
    ))
}

/// The first line of a message, for the one-line probe reports.
fn first_line(text: &str) -> String {
    text.lines().next().unwrap_or_default().to_string()
}

/// The message of a caught panic.
fn panic_text(panic: Box<dyn std::any::Any + Send>) -> String {
    match panic.downcast_ref::<&str>() {
        Some(text) => (*text).to_string(),
        None => match panic.downcast_ref::<String>() {
            Some(text) => text.clone(),
            None => "a panic without a message".to_string(),
        },
    }
}
