//! Tests of the CPU kernel variants and threads (`docs/specs/quantization.md` §5.2): every SIMD
//! variant against the scalar kernel on random blocks with edge-case scales and quants
//! (dequantization bit-exact), seeded agreement on odd shapes (§6's tolerance against an `f64`
//! reference, `qmatvec` = `qmatmul` bit for bit per variant), bit-identical results across
//! thread counts, small calls on the calling thread, and the speed measurement of #143
//! (`#[ignore = "bench"]`).
//!
//! The quant fixtures run on every variant and thread count too (`crate::fixture_tests`). A
//! variant this CPU can't run is reported as skipped, never as passed.

use polypous_backend::device::DeviceId;
use polypous_backend::{DType, DynTensor, TensorData};

use super::*;
use crate::ops::{self, Linear};
use crate::qtensor::{HostBlocks, QTensor};
use crate::test_support::{SplitMix64, finite_blocks, on_every_pool, same_bits};

/// The SIMD variants this CPU can run; the others are reported as skipped.
fn simd_variants() -> Vec<Variant> {
    Variant::ALL
        .iter()
        .copied()
        .filter(|&v| v != Variant::Scalar)
        .filter(|v| {
            let available = v.is_available();
            if !available {
                eprintln!("SKIPPED variant {}: not supported by this CPU", v.name());
            }
            available
        })
        .collect()
}

/// Every variant this CPU can run, the scalar one first.
fn variants() -> Vec<Variant> {
    let mut all = vec![Variant::Scalar];
    all.extend(simd_variants());
    all
}

/// The f16 scale patterns of the edge cases: signed zeros, the smallest and largest subnormal,
/// the smallest normal, ±65504, ±1, ±infinity, a quiet, a signaling and a negative NaN.
const SPECIAL_SCALES: [u16; 15] = [
    0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x0400, 0x7bff, 0xfbff, 0x3c00, 0xbc00, 0x7c00, 0xfc00,
    0x7e00, 0x7c01, 0xfe00,
];

/// The byte offsets of the f16 scales of each format (§2.1).
fn scale_offsets(format: QuantFormat) -> &'static [usize] {
    match format {
        QuantFormat::Q8_0 => &[0],
        QuantFormat::Q4_K | QuantFormat::Q5_K => &[0, 2],
        QuantFormat::Q6_K => &[208],
    }
}

/// Blocks of `format` covering the edge cases: every pair of special scales (`d`, `dmin`) over
/// random quants; all-zero and all-one quant bytes (the extreme quants: `Q8_0` 0, −1, and the
/// patterns 0x80/0x7f for −128/127; K-quants 0 and the largest value, `Q6_K` −32 and 31) with
/// zero, maximal and random sub-block scales; and random bytes (any scale bits).
fn edge_blocks(format: QuantFormat, rng: &mut SplitMix64) -> Vec<u8> {
    let size = format.block_bytes();
    let offsets = scale_offsets(format);
    let mut blocks: Vec<Vec<u8>> = Vec::new();
    for &d in &SPECIAL_SCALES {
        for &dmin in &SPECIAL_SCALES {
            if offsets.len() == 1 && dmin != SPECIAL_SCALES[0] {
                continue;
            }
            let mut block = vec![0u8; size];
            rng.fill(&mut block);
            block[offsets[0]..offsets[0] + 2].copy_from_slice(&d.to_le_bytes());
            if let Some(&at) = offsets.get(1) {
                block[at..at + 2].copy_from_slice(&dmin.to_le_bytes());
            }
            blocks.push(block);
        }
    }
    for fill in [0x00u8, 0xff, 0x80, 0x7f, 0x55, 0xaa] {
        for &d in &[0x3c00u16, 0xbc00, 0x0001, 0x7bff] {
            let mut block = vec![fill; size];
            for &at in offsets {
                block[at..at + 2].copy_from_slice(&d.to_le_bytes());
            }
            blocks.push(block.clone());
            // Random sub-block scales with the same quants (bytes 4–15 of Q4_K/Q5_K, 192–207 of
            // Q6_K).
            let scales = match format {
                QuantFormat::Q8_0 => 0..0,
                QuantFormat::Q4_K | QuantFormat::Q5_K => 4..16,
                QuantFormat::Q6_K => 192..208,
            };
            rng.fill(&mut block[scales]);
            blocks.push(block);
        }
    }
    let mut random = vec![0u8; 256 * size];
    rng.fill(&mut random);
    blocks.push(random);
    blocks.concat()
}

/// SIMD dequantization gives the scalar kernel's bits (§5.2) on every edge-case block, on random
/// bytes and on random finite blocks, through `dequantize_rows` and through the per-block path
/// of `qmatvec` (an identity `x` picks single weights out of the dot products).
#[test]
fn simd_dequantize_is_bit_exact_on_edge_cases() {
    let mut rng = SplitMix64::new(0x0001_43d0);
    for variant in simd_variants() {
        for format in QuantFormat::ALL {
            let mut bytes = edge_blocks(format, &mut rng);
            bytes.extend(finite_blocks(format, 64, &mut rng));
            let size = format.block_size();
            let count = bytes.len() / format.block_bytes() * size;
            let mut scalar = vec![0f32; count];
            assert!(dequantize_into(format.block_type(), &bytes, &mut scalar));
            let mut simd = vec![1f32; count];
            dequantize_rows(variant, format, &bytes, size, &mut simd).expect("dequantize");
            let mismatch = scalar
                .iter()
                .zip(&simd)
                .position(|(a, b)| !same_bits(&[*a], &[*b]));
            assert_eq!(
                mismatch,
                None,
                "{} {format}: element {:?}: scalar {:?} vs simd {:?}",
                variant.name(),
                mismatch,
                mismatch.map(|i| scalar[i]),
                mismatch.map(|i| simd[i])
            );
            let negative_zeros = scalar.iter().filter(|v| v.to_bits() == 0x8000_0000).count();
            let specials = scalar.iter().filter(|v| !v.is_finite()).count();
            assert!(
                negative_zeros > 0 && specials > 0,
                "{format}: edge cases present"
            );
            // Whole rows of the same values as one long row (one row per block for Q8_0's
            // 32-element rows too): the result doesn't depend on the row length.
            let row_len = size * 4;
            let rows = count / row_len;
            let mut long = vec![0f32; rows * row_len];
            let row_bytes = rows * 4 * format.block_bytes();
            dequantize_rows(variant, format, &bytes[..row_bytes], row_len, &mut long)
                .expect("dequantize rows");
            assert!(same_bits(&long, &scalar[..rows * row_len]), "{format}");
        }
        // The block path of `qmatvec`: x = e_j picks weight j of each row exactly (a product
        // with 1 and sums with zeros; finite blocks, so no NaN from 0 · inf).
        for format in QuantFormat::ALL {
            let size = format.block_size();
            let bytes = finite_blocks(format, 6, &mut rng);
            let k = size * 2;
            let rows = 3;
            let mut scalar = vec![0f32; rows * k];
            assert!(dequantize_into(format.block_type(), &bytes, &mut scalar));
            for j in [0, 1, 7, 8, 31, k / 2 + 3, k - 1] {
                let mut x = vec![0f32; k];
                x[j] = 1.0;
                let mut out = vec![0f32; rows];
                let seg = Segment {
                    first_row: 0,
                    rows,
                    row_bytes: k / size * format.block_bytes(),
                    bytes: &bytes,
                };
                let shape = MatShape {
                    n: 1,
                    k,
                    out_cols: rows,
                };
                matvec(variant, format, seg, shape, &x, &mut out).expect("matvec");
                for r in 0..rows {
                    // `+ 0.0` is what the sum gives a −0 weight.
                    assert_eq!(out[r], scalar[r * k + j] + 0.0, "{format} row {r} col {j}");
                }
            }
        }
    }
}

fn tensor_f32(values: &[f32], shape: &[usize]) -> DynTensor {
    let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let shape = shape.iter().map(|&d| d as u64).collect();
    DynTensor::from_data(
        &TensorData::new(DType::F32, shape, bytes).expect("data"),
        DeviceId::Cpu,
    )
    .expect("tensor")
}

fn read_f32(tensor: &DynTensor) -> Vec<f32> {
    let data = tensor.to_data().expect("read back");
    data.bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

/// Checks `got` (`n × rows`) against the `f64` product of the dequantized weight `w`
/// (`rows × k`) and `x` (`n × k`) within §6's `f32` tolerance; returns the largest error as a
/// fraction of the tolerance.
fn check_against_f64(
    label: &str,
    got: &[f32],
    w: &[f32],
    x: &[f32],
    (n, k, rows): (usize, usize, usize),
) -> f64 {
    let mut worst = 0f64;
    for i in 0..n {
        for r in 0..rows {
            let (mut exact, mut magnitude) = (0f64, 0f64);
            for j in 0..k {
                let term = f64::from(w[r * k + j]) * f64::from(x[i * k + j]);
                exact += term;
                magnitude += term.abs();
            }
            let tolerance = 1e-3 * exact.abs() + 1e-5 * magnitude;
            let error = (f64::from(got[i * rows + r]) - exact).abs();
            assert!(
                error <= tolerance,
                "{label}: element ({i}, {r}): {} vs {exact}, error {error:e} > {tolerance:e}",
                got[i * rows + r]
            );
            if tolerance > 0.0 {
                worst = worst.max(error / tolerance);
            }
        }
    }
    worst
}

/// Seeded agreement on odd shapes: row lengths of one block and many, output counts that aren't
/// multiples of the SIMD width, of `X_ROWS` or of a task, `n` = 1 and above, calls small enough
/// to stay on the calling thread and large enough to split. Every variant is within §6 of the
/// `f64` reference, `qmatvec` and `qmatmul` give the same bits per variant, `dequantize` and
/// `qget_rows` give the scalar bits, and every thread count gives the same bits.
#[test]
fn variants_agree_on_odd_shapes() {
    let mut rng = SplitMix64::new(0x0014_30dd);
    let mut worst: Vec<(&str, f64)> = Vec::new();
    for format in QuantFormat::ALL {
        let size = format.block_size();
        // (blocks per row, rows, n); the last ones split with the default task size.
        let shapes: &[(usize, usize, usize)] = &[
            (1, 1, 1),
            (1, 7, 2),
            (3, 9, 5),
            (17, 33, 1),
            (2, 13, 9),
            (1, 100, 3),
            (64 * 32 / size, 67, 1),
            (8 * 32 / size, 300, 17),
        ];
        for &(blocks, rows, n) in shapes {
            let k = blocks * size;
            let bytes = finite_blocks(format, blocks * rows, &mut rng);
            let w = QTensor::from_host(format, vec![rows, k], HostBlocks::Owned(bytes.clone()))
                .expect("weight");
            let mut weights = vec![0f32; rows * k];
            assert!(dequantize_into(format.block_type(), &bytes, &mut weights));
            let x: Vec<f32> = (0..n * k).map(|_| rng.unit()).collect();
            let xt = tensor_f32(&x, &[n, k]);
            let ids: Vec<i64> = (0..5).map(|_| rng.below(rows) as i64).collect();
            let ids_t = DynTensor::from_data(
                &TensorData::new(
                    DType::I64,
                    vec![5],
                    ids.iter().flat_map(|v| v.to_le_bytes()).collect(),
                )
                .expect("ids"),
                DeviceId::Cpu,
            )
            .expect("ids");
            for variant in variants() {
                let label = format!("{} {format} k={k} rows={rows} n={n}", variant.name());
                let mv =
                    read_f32(&ops::linear(variant, Linear::MatVec, &xt, &w, None).expect("mv"));
                let mm =
                    read_f32(&ops::linear(variant, Linear::MatMul, &xt, &w, None).expect("mm"));
                assert!(same_bits(&mv, &mm), "{label}: qmatvec and qmatmul differ");
                let ratio = check_against_f64(&label, &mv, &weights, &x, (n, k, rows));
                match worst.iter_mut().find(|(name, _)| *name == variant.name()) {
                    Some((_, w)) => *w = w.max(ratio),
                    None => worst.push((variant.name(), ratio)),
                }
                let dq = read_f32(&ops::dequantize_with(variant, &w).expect("dequantize"));
                assert!(same_bits(&dq, &weights), "{label}: dequantize");
                let rows_out =
                    read_f32(&ops::qget_rows_with(variant, &w, &ids_t, DType::F32).expect("rows"));
                for (j, &id) in ids.iter().enumerate() {
                    let id = id as usize;
                    assert!(
                        same_bits(
                            &rows_out[j * k..(j + 1) * k],
                            &weights[id * k..(id + 1) * k]
                        ),
                        "{label}: qget_rows id {id}"
                    );
                }
                // Every thread count, with one-row tasks: the same bits.
                for (threads, (mv2, mm2, dq2)) in on_every_pool(|| {
                    (
                        read_f32(&ops::linear(variant, Linear::MatVec, &xt, &w, None).expect("mv")),
                        read_f32(&ops::linear(variant, Linear::MatMul, &xt, &w, None).expect("mm")),
                        read_f32(&ops::dequantize_with(variant, &w).expect("dequantize")),
                    )
                }) {
                    assert!(same_bits(&mv2, &mv), "{label}: qmatvec, {threads} threads");
                    assert!(same_bits(&mm2, &mm), "{label}: qmatmul, {threads} threads");
                    assert!(
                        same_bits(&dq2, &dq),
                        "{label}: dequantize, {threads} threads"
                    );
                }
            }
        }
    }
    eprintln!("largest error / tolerance per variant on random shapes: {worst:?}");
}

/// Every thread count gives the same bits with the default task size too, on calls large enough
/// to split into many tasks (for `qmatmul`, one panel each), on host storage and on chunked `cpu`
/// storage.
#[test]
fn thread_counts_give_the_same_bits_on_large_calls() {
    let mut rng = SplitMix64::new(0x0001_437d);
    let format = QuantFormat::Q4_K;
    let (rows, k) = (513, 1024);
    let bytes = finite_blocks(format, rows * k / 256, &mut rng);
    let w = QTensor::from_host(format, vec![rows, k], HostBlocks::Owned(bytes)).expect("weight");
    let chunked = w
        .upload_with_limit(DeviceId::Cpu, w.storage_bytes() / 3)
        .expect("chunked");
    for n in [1usize, 3, 40] {
        let x: Vec<f32> = (0..n * k).map(|_| rng.unit()).collect();
        let xt = tensor_f32(&x, &[n, k]);
        for variant in variants() {
            for (storage, w) in [("host", &w), ("cpu-chunked", &chunked)] {
                let run =
                    |kind| read_f32(&ops::linear(variant, kind, &xt, w, None).expect("linear"));
                let reference = run(Linear::MatVec);
                for (threads, pool) in crate::test_support::pools() {
                    for kind in [Linear::MatVec, Linear::MatMul] {
                        let got = pool.install(|| run(kind));
                        assert!(
                            same_bits(&got, &reference),
                            "{} {storage} n={n} {kind:?}: {threads} threads",
                            variant.name()
                        );
                    }
                }
            }
        }
    }
}

/// A call with one task runs on the calling thread; a call with several runs its tasks on the
/// current pool (§5.2, "Small calls stay on the calling thread").
#[test]
fn small_calls_stay_on_the_calling_thread() {
    let caller = std::thread::current().id();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .expect("pool");
    let threads = std::sync::Mutex::new(Vec::new());
    let mut out = vec![0f32; 100];
    for_each_task(&mut out, 100, |_, chunk| {
        threads
            .lock()
            .expect("lock")
            .push(std::thread::current().id());
        chunk.fill(1.0);
        Ok(())
    })
    .expect("small");
    assert_eq!(*threads.lock().expect("lock"), [caller]);
    threads.lock().expect("lock").clear();
    pool.install(|| {
        for_each_task(&mut out, 10, |t, chunk| {
            assert!(
                rayon::current_thread_index().is_some(),
                "task {t} on the pool"
            );
            threads
                .lock()
                .expect("lock")
                .push(std::thread::current().id());
            chunk.fill(t as f32);
            Ok(())
        })
    })
    .expect("large");
    assert_eq!(threads.lock().expect("lock").len(), 10);
    assert!(!threads.lock().expect("lock").contains(&caller));
    for (t, chunk) in out.chunks(10).enumerate() {
        assert!(chunk.iter().all(|&v| v == t as f32));
    }
    // The task sizes of the kernels: below `MIN_TASK_WORK` of work in total is one task.
    assert_eq!(rows_per_task(MIN_TASK_WORK), 1);
    assert_eq!(rows_per_task(4096), MIN_TASK_WORK / 4096);
    assert_eq!(rows_per_task(0), MIN_TASK_WORK);
}

/// Inconsistent lengths are errors, never panics, for every variant.
#[test]
fn inconsistent_lengths_are_errors() {
    let format = QuantFormat::Q8_0;
    let bytes = vec![0u8; 34 * 4];
    for variant in variants() {
        let mut out = vec![0f32; 128];
        assert_eq!(
            dequantize_rows(variant, format, &bytes[1..], 32, &mut out),
            Err(CpuError::Lengths)
        );
        assert_eq!(
            dequantize_rows(variant, format, &bytes, 33, &mut out),
            Err(CpuError::Lengths)
        );
        assert_eq!(
            dequantize_rows(variant, format, &bytes, 32, &mut out[1..]),
            Err(CpuError::Lengths)
        );
        let seg = Segment {
            first_row: 0,
            rows: 2,
            row_bytes: 68,
            bytes: &bytes,
        };
        let shape = MatShape {
            n: 1,
            k: 64,
            out_cols: 2,
        };
        let x = vec![0f32; 64];
        let mut out = vec![0f32; 2];
        matvec(variant, format, seg, shape, &x, &mut out).expect("consistent");
        matmul(variant, format, seg, shape, &x, &mut out).expect("consistent");
        let bad_shapes = [
            MatShape { n: 0, ..shape },
            MatShape { k: 32, ..shape },
            MatShape {
                out_cols: 1,
                ..shape
            },
        ];
        for bad in bad_shapes {
            assert_eq!(
                matvec(variant, format, seg, bad, &x, &mut out),
                Err(CpuError::Lengths)
            );
            assert_eq!(
                matmul(variant, format, seg, bad, &x, &mut out),
                Err(CpuError::Lengths)
            );
        }
        assert_eq!(
            matvec(variant, format, seg, shape, &x[1..], &mut out),
            Err(CpuError::Lengths)
        );
        let short = Segment {
            bytes: &bytes[..100],
            ..seg
        };
        assert_eq!(
            matmul(variant, format, short, shape, &x, &mut out),
            Err(CpuError::Lengths)
        );
        assert_eq!(
            get_rows(variant, format, short, &[0], 64, &mut out),
            Err(CpuError::Lengths)
        );
    }
}

/// The speed measurement of #143 (information only): a Llama 3-8B FFN matvec in `Q4_K`, scalar
/// against every SIMD variant, on 1 and 4 threads, the median of several runs. Both FFN shapes:
/// `ffn_up`/`ffn_gate` (`out` 14336, `in` 4096) and `ffn_down` (`out` 4096, `in` 14336). Run
/// with `cargo test --release -p polypous-quant -- --ignored bench --nocapture`.
#[test]
#[ignore = "bench"]
fn bench_q4_k_matvec() {
    let mut rng = SplitMix64::new(0x0001_43be);
    let runs = 9;
    for (name, out, k) in [("ffn_up", 14336usize, 4096usize), ("ffn_down", 4096, 14336)] {
        let format = QuantFormat::Q4_K;
        let bytes = finite_blocks(format, out * k / 256, &mut rng);
        let w = QTensor::from_host(format, vec![out, k], HostBlocks::Owned(bytes)).expect("weight");
        let x: Vec<f32> = (0..k).map(|_| rng.unit()).collect();
        let xt = tensor_f32(&x, &[1, k]);
        let mut reference: Option<Vec<f32>> = None;
        for variant in variants() {
            for threads in [1usize, 4] {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .expect("pool");
                let mut times = Vec::new();
                let mut result = Vec::new();
                for _ in 0..runs {
                    let start = std::time::Instant::now();
                    let y = pool.install(|| ops::linear(variant, Linear::MatVec, &xt, &w, None));
                    times.push(start.elapsed().as_secs_f64() * 1e3);
                    result = read_f32(&y.expect("matvec"));
                }
                times.sort_by(f64::total_cmp);
                let median = times[runs / 2];
                let gb = (w.storage_bytes() as f64) / 1e9 / (median / 1e3);
                eprintln!(
                    "BENCH {name} Q4_K out={out} in={k} n=1 {:>8} {threads} thread(s): median \
                     {median:.2} ms (min {:.2}, max {:.2}), {gb:.1} GB/s of weights",
                    variant.name(),
                    times[0],
                    times[runs - 1]
                );
                if let Some(reference) = &reference {
                    // Agreement within §6 is the agreement tests' job; here only a sanity
                    // check against the first variant, relative to the largest output.
                    let largest = reference.iter().fold(0f32, |m, v| m.max(v.abs()));
                    let close = result
                        .iter()
                        .zip(reference)
                        .all(|(a, b)| (a - b).abs() <= 1e-4 * largest);
                    assert!(close, "{name} {}: results differ", variant.name());
                } else {
                    reference = Some(result);
                }
            }
        }
    }
}

/// The task size of #143's decision (information only): the minimum work per task against the
/// time of `Q4_K` matvecs of Llama 3-8B's attention shapes (`attn_k`/`attn_v`: `out` 1024,
/// `attn_q`/`attn_output`: `out` 4096, `in` 4096) and a small one (`out` 64), with the best
/// variant on 4 threads; the median of several runs. Run as [`bench_q4_k_matvec`].
#[test]
#[ignore = "bench"]
fn bench_task_size() {
    let mut rng = SplitMix64::new(0x0001_4375);
    let runs = 15;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .expect("pool");
    for (out, k) in [(64usize, 4096usize), (1024, 4096), (4096, 4096)] {
        let format = QuantFormat::Q4_K;
        let bytes = finite_blocks(format, out * k / 256, &mut rng);
        let w = QTensor::from_host(format, vec![out, k], HostBlocks::Owned(bytes)).expect("weight");
        let x: Vec<f32> = (0..k).map(|_| rng.unit()).collect();
        let xt = tensor_f32(&x, &[1, k]);
        for work in [1usize << 14, 1 << 16, 1 << 17, 1 << 18, 1 << 20, usize::MAX] {
            let mut times: Vec<f64> = (0..runs)
                .map(|_| {
                    pool.install(|| {
                        with_task_work(work, || {
                            let start = std::time::Instant::now();
                            ops::linear(Variant::best(), Linear::MatVec, &xt, &w, None)
                                .expect("matvec");
                            start.elapsed().as_secs_f64() * 1e3
                        })
                    })
                })
                .collect();
            times.sort_by(f64::total_cmp);
            let label = if work == usize::MAX {
                "one task".to_string()
            } else {
                format!("2^{}", work.trailing_zeros())
            };
            eprintln!(
                "BENCH task size out={out} in={k} n=1 {} 4 threads, min work {label}: median \
                 {:.3} ms",
                Variant::best().name(),
                times[runs / 2]
            );
        }
    }
}
