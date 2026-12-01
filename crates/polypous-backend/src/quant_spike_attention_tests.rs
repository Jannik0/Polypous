//! **Spike only (#129), question 6:** Burn's own attention (cubek on CubeCL devices) against
//! attention composed from `DynTensor` ops, and which matmuls of an attention layer lose f32
//! accuracy on `cuda:0` (TF32, #64).
//!
//! Run (release: the f64 references are large):
//!
//! ```text
//! cargo test --release -p polypous-backend --features spike,vulkan -- --ignored spike_q6 --nocapture --test-threads 1
//! ```
//!
//! Each result is one line, `SPIKE q6 <device> key=value …`.

use std::time::{Duration, Instant};

use burn::tensor::module::attention;
use burn::tensor::ops::AttentionModuleOptions;
use burn::tensor::{Float, Tensor};

use super::{cube_memory, spike_devices, sync_device};
use crate::device::DeviceId;
use crate::ops::Scalar;
use crate::tensor::{DType, DynTensor, Inner, Ranked, TensorData};

const HEADS: usize = 32;
const KV_HEADS: usize = 8;
const HEAD_DIM: usize = 128;
const STEADY_RUNS: usize = 5;

/// A deterministic uniform `[-1, 1)` sequence (64-bit LCG, top 24 bits), seeded per tensor.
fn host_values(len: usize, seed: u64) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

fn upload(values: &[f32], shape: &[usize], dtype: DType, device: DeviceId) -> DynTensor {
    let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let data = TensorData::new(DType::F32, shape.iter().map(|&d| d as u64).collect(), bytes)
        .expect("valid data");
    let tensor = DynTensor::from_data(&data, device).expect("upload");
    if dtype == DType::F32 {
        tensor
    } else {
        tensor.cast(dtype).expect("cast")
    }
}

fn read_f32(tensor: &DynTensor) -> Vec<f32> {
    let data = tensor
        .clone()
        .cast(DType::F32)
        .expect("cast")
        .into_data()
        .expect("read");
    data.bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn burn4(tensor: &DynTensor) -> Tensor<4, Float> {
    match tensor.inner_ref() {
        Inner::R4(Ranked::Float(t)) => t.clone(),
        _ => panic!("expected a rank-4 float tensor"),
    }
}

/// Attention from `DynTensor` ops, GQA by grouping the query heads: `q` `[1, 32, lq, 128]`, `k`
/// and `v` `[1, 8, lk, 128]`; a causal mask when `causal` (prefill, `lq == lk`).
fn composed(q: &DynTensor, k: &DynTensor, v: &DynTensor, causal: bool) -> DynTensor {
    let (lq, lk) = (q.shape()[2], k.shape()[2]);
    let group = HEADS / KV_HEADS;
    let dtype = q.dtype();
    let device = q.device();
    let q = q
        .clone()
        .reshape(&[1, KV_HEADS, group * lq, HEAD_DIM])
        .expect("reshape q");
    let scale = DynTensor::full(
        &[1],
        Scalar::Float(1.0 / (HEAD_DIM as f64).sqrt()),
        dtype,
        device,
    )
    .expect("scale");
    let kt = k.clone().transpose(2, 3).expect("transpose");
    let mut scores = q.matmul(kt).expect("qk").mul(scale).expect("scale");
    if causal {
        // Row r of the grouped scores is query position r % lq.
        let rows = DynTensor::arange(0, lq, 1, DType::I64, device)
            .expect("arange")
            .reshape(&[lq, 1])
            .expect("r");
        let rows = DynTensor::concat(&vec![rows; group], 0).expect("concat");
        let cols = DynTensor::arange(0, lk, 1, DType::I64, device)
            .expect("arange")
            .reshape(&[1, lk])
            .expect("r");
        let masked = cols.greater(rows).expect("mask");
        let neg =
            DynTensor::full(&[1], Scalar::Float(f64::NEG_INFINITY), dtype, device).expect("neg");
        scores = DynTensor::where_(masked, neg, scores).expect("where");
    }
    let probs = scores.softmax(3).expect("softmax");
    probs
        .matmul(v.clone())
        .expect("pv")
        .reshape(&[1, HEADS, lq, HEAD_DIM])
        .expect("reshape out")
}

/// Burn's `attention` (cubek's autotuned kernels on CubeCL devices). It needs as many K/V heads as
/// query heads, so K and V are expanded to 32 heads first (a copy).
fn burn_attention(q: &DynTensor, k: &DynTensor, v: &DynTensor, causal: bool) -> DynTensor {
    let lk = k.shape()[2];
    let group = HEADS / KV_HEADS;
    let expand = |t: &DynTensor| {
        t.clone()
            .reshape(&[1, KV_HEADS, 1, lk, HEAD_DIM])
            .expect("r")
            .expand(&[1, KV_HEADS, group, lk, HEAD_DIM])
            .expect("e")
            .reshape(&[1, HEADS, lk, HEAD_DIM])
            .expect("r")
    };
    let (k, v) = (expand(k), expand(v));
    let options = AttentionModuleOptions {
        scale: None,
        softcap: None,
        is_causal: causal,
    };
    let out = attention(burn4(q), burn4(&k), burn4(&v), None, None, options);
    DynTensor::from_parts(Inner::R4(Ranked::Float(out)), q.dtype(), q.device())
}

/// f64 attention on the host from the device's input values (as read back, so f16 rounding of
/// the inputs is not counted as error).
fn reference(q: &[f32], k: &[f32], v: &[f32], lq: usize, lk: usize, causal: bool) -> Vec<f64> {
    let group = HEADS / KV_HEADS;
    let scale = 1.0 / (HEAD_DIM as f64).sqrt();
    let mut out = vec![0.0; HEADS * lq * HEAD_DIM];
    let mut scores = vec![0.0f64; lk];
    for h in 0..HEADS {
        let kvh = h / group;
        for i in 0..lq {
            let qrow = &q[(h * lq + i) * HEAD_DIM..][..HEAD_DIM];
            let visible = if causal { i + 1 } else { lk };
            let mut max = f64::NEG_INFINITY;
            for (j, score) in scores.iter_mut().enumerate().take(visible) {
                let krow = &k[(kvh * lk + j) * HEAD_DIM..][..HEAD_DIM];
                let dot: f64 = qrow
                    .iter()
                    .zip(krow)
                    .map(|(&a, &b)| a as f64 * b as f64)
                    .sum();
                *score = dot * scale;
                max = max.max(*score);
            }
            let mut total = 0.0;
            for score in scores.iter_mut().take(visible) {
                *score = (*score - max).exp();
                total += *score;
            }
            let orow = &mut out[(h * lq + i) * HEAD_DIM..][..HEAD_DIM];
            for (j, &p) in scores.iter().enumerate().take(visible) {
                let vrow = &v[(kvh * lk + j) * HEAD_DIM..][..HEAD_DIM];
                for (o, &x) in orow.iter_mut().zip(vrow) {
                    *o += p / total * x as f64;
                }
            }
        }
    }
    out
}

fn median(mut times: Vec<Duration>) -> Duration {
    times.sort();
    times[times.len() / 2]
}

fn mib(bytes: u64) -> f64 {
    bytes as f64 / (1024.0 * 1024.0)
}

fn reserved(device: DeviceId) -> u64 {
    if device == DeviceId::Cpu {
        return 0;
    }
    cube_memory(device)
        .map(|(_, _, reserved)| reserved)
        .unwrap_or(0)
}

/// Releases the pool's free pages, so that the growth of the reservation during a run is that
/// run's peak.
fn release_free(device: DeviceId) {
    if device != DeviceId::Cpu
        && let Ok(client) = super::cube_client(device)
    {
        let _ = client.memory_cleanup();
    }
}

#[test]
#[ignore = "spike"]
fn spike_q6_attention() {
    type Impl = fn(&DynTensor, &DynTensor, &DynTensor, bool) -> DynTensor;
    let impls: [(&str, Impl); 2] = [("composed", composed), ("burn", burn_attention)];
    let only: Option<String> = std::env::var("POLYPOUS_SPIKE_Q6_IMPL").ok();
    for device in spike_devices() {
        for dtype in [DType::F32, DType::F16] {
            if !DynTensor::device_supports(device, dtype).unwrap_or(false) {
                println!("SPIKE q6 {device} dtype={dtype} skipped=unsupported_dtype");
                continue;
            }
            for (case, lq, lk, causal) in [("decode", 1, 4096, false), ("prefill", 512, 512, true)]
            {
                let q = upload(
                    &host_values(HEADS * lq * HEAD_DIM, 1),
                    &[1, HEADS, lq, HEAD_DIM],
                    dtype,
                    device,
                );
                let k = upload(
                    &host_values(KV_HEADS * lk * HEAD_DIM, 2),
                    &[1, KV_HEADS, lk, HEAD_DIM],
                    dtype,
                    device,
                );
                let v = upload(
                    &host_values(KV_HEADS * lk * HEAD_DIM, 3),
                    &[1, KV_HEADS, lk, HEAD_DIM],
                    dtype,
                    device,
                );
                let expected =
                    reference(&read_f32(&q), &read_f32(&k), &read_f32(&v), lq, lk, causal);
                for (name, run) in impls {
                    if only.as_deref().is_some_and(|o| o != name) {
                        continue;
                    }
                    sync_device(device).expect("sync");
                    release_free(device);
                    let before = reserved(device);
                    let start = Instant::now();
                    let out = run(&q, &k, &v, causal);
                    sync_device(device).expect("sync");
                    let first = start.elapsed();
                    let mut times = Vec::new();
                    for _ in 0..STEADY_RUNS {
                        let start = Instant::now();
                        let again = run(&q, &k, &v, causal);
                        sync_device(device).expect("sync");
                        times.push(start.elapsed());
                        drop(again);
                    }
                    let after = reserved(device);
                    let actual = read_f32(&out);
                    let (mut max_abs, mut max_ref) = (0.0f64, 0.0f64);
                    let mut nonfinite = 0usize;
                    for (&a, &e) in actual.iter().zip(&expected) {
                        if !a.is_finite() {
                            nonfinite += 1;
                            continue;
                        }
                        max_abs = max_abs.max((a as f64 - e).abs());
                        max_ref = max_ref.max(e.abs());
                    }
                    println!(
                        "SPIKE q6 {device} dtype={dtype} case={case} lq={lq} lk={lk} impl={name} \
                         first_ms={:.1} steady_ms={:.2} peak_reserved_delta_mib={:.1} \
                         max_abs_err={max_abs:.3e} max_abs_ref={max_ref:.3e} nonfinite={nonfinite}",
                        first.as_secs_f64() * 1e3,
                        median(times).as_secs_f64() * 1e3,
                        mib(after.saturating_sub(before)),
                    );
                }
            }
        }
    }
}

/// f32 matmuls of an attention layer (and the projections around it) against f64 on the host.
/// `norm_err` is the largest `|actual - exact| / sum_k |a_ik b_kj|`, the error relative to the
/// magnitude of the summed products: about the unit roundoff times a small factor for f32
/// (`u = 6e-8`), about `5e-4` for TF32 inputs (10-bit mantissa). `tol_ratio` is the largest
/// `|actual - exact| / (1e-5 + 1e-3 |exact|)`, the f32 reductions/matmul tolerance of
/// testing-strategy.md §2 (a value above 1 fails it).
#[test]
#[ignore = "spike"]
fn spike_q6_tf32_matmuls() {
    // (name, batch, n, k, m): [batch, n, k] @ [batch, k, m].
    let cases = [
        ("qk_decode", 32, 1, 128, 4096),
        ("pv_decode", 32, 1, 4096, 128),
        ("qk_prefill", 32, 512, 128, 512),
        ("pv_prefill", 32, 512, 512, 128),
        ("q_proj_decode", 1, 1, 4096, 4096),
        ("kv_proj_decode", 1, 1, 4096, 1024),
        ("q_proj_prefill", 1, 512, 4096, 4096),
        ("ffn_up_decode", 1, 1, 4096, 14336),
    ];
    for device in spike_devices() {
        for (index, &(name, batch, n, k, m)) in cases.iter().enumerate() {
            let seed = 10 + 2 * index as u64;
            let a_host = host_values(batch * n * k, seed);
            // pv: probabilities are positive; use |x| for the left operand there.
            let a_host: Vec<f32> = if name.starts_with("pv") {
                a_host.iter().map(|x| x.abs() / k as f32).collect()
            } else {
                a_host
            };
            let b_host = host_values(batch * k * m, seed + 1);
            let start = Instant::now();
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let a = upload(&a_host, &[batch, n, k], DType::F32, device);
                let b = upload(&b_host, &[batch, k, m], DType::F32, device);
                read_f32(&a.matmul(b).expect("matmul"))
            }));
            let elapsed = start.elapsed();
            let actual = match result {
                Ok(actual) => actual,
                Err(_) => {
                    println!(
                        "SPIKE q6 {device} matmul={name} shape=[{batch},{n},{k}]x[{batch},{k},{m}] \
                         failed=true (see the panic above; lavapipe: a buffer above 128 MiB)"
                    );
                    release_free(device);
                    continue;
                }
            };
            let (mut norm_err, mut tol_ratio, mut max_rel) = (0.0f64, 0.0f64, 0.0f64);
            for bi in 0..batch {
                for i in 0..n {
                    let arow = &a_host[(bi * n + i) * k..][..k];
                    for j in 0..m {
                        let (mut exact, mut magnitude) = (0.0f64, 0.0f64);
                        for (kk, &x) in arow.iter().enumerate() {
                            let y = b_host[(bi * k + kk) * m + j] as f64;
                            exact += x as f64 * y;
                            magnitude += (x as f64 * y).abs();
                        }
                        let err = (actual[(bi * n + i) * m + j] as f64 - exact).abs();
                        norm_err = norm_err.max(err / magnitude.max(f64::MIN_POSITIVE));
                        tol_ratio = tol_ratio.max(err / (1e-5 + 1e-3 * exact.abs()));
                        if exact.abs() > 1e-3 {
                            max_rel = max_rel.max(err / exact.abs());
                        }
                    }
                }
            }
            println!(
                "SPIKE q6 {device} matmul={name} shape=[{batch},{n},{k}]x[{batch},{k},{m}] \
                 norm_err={norm_err:.3e} tol_ratio={tol_ratio:.3} max_rel_err={max_rel:.3e} \
                 tf32_like={} ms={:.1}",
                norm_err > 1e-5,
                elapsed.as_secs_f64() * 1e3
            );
        }
    }
}
