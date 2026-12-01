//! The experiments of the spike (#129). Unit tests of the references run with the `spike` feature;
//! the experiments are `#[ignore = "spike"]` and print one `SPIKE <question> <device> key=value …`
//! line per result. Devices: `POLYPOUS_SPIKE_DEVICES` (comma-separated ids), or else the CPU and
//! every GPU (lavapipe only with `POLYPOUS_TEST_SOFTWARE_VULKAN=1`). Exact commands: ADR-0015 and
//! the spike PR.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::time::{Duration, Instant};

use polypous_backend::device::{DeviceId, describe_device};
use polypous_backend::quant_spike::{
    cube_client, cube_memory, cube_parts, from_cube_handle, spike_devices, sync_device,
};
use polypous_backend::{DType, DynTensor, TensorData};

use super::kernels::{self, ScaleRead};
use super::llama::{self, GgufType};
use super::reference::{self, Q8_0_BLOCK_BYTES, QK8_0, SplitMix};
use super::{upload_blocks, with_cpu_blocks};

fn gpu_devices() -> Vec<DeviceId> {
    spike_devices()
        .into_iter()
        .filter(|&id| id != DeviceId::Cpu)
        .collect()
}

fn mib(bytes: u64) -> f64 {
    bytes as f64 / (1024.0 * 1024.0)
}

fn ms(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1e3
}

fn read_f32(tensor: &DynTensor) -> Vec<f32> {
    let data = tensor.to_data().expect("read back");
    data.bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn upload_f32(values: &[f32], device: DeviceId) -> DynTensor {
    let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let data = TensorData::new(DType::F32, vec![values.len() as u64], bytes).expect("data");
    DynTensor::from_data(&data, device).expect("upload")
}

/// Q8_0 blocks with special scales (zero, negative zero, subnormal, largest, ±inf, quiet and
/// signaling NaN) and the quant extremes -128 and 127, followed by `random` random blocks.
fn edge_case_blocks(random: usize) -> Vec<u8> {
    let mut qs = [0i8; QK8_0];
    for (j, q) in qs.iter_mut().enumerate() {
        *q = (j as i32 * 8 - 128).clamp(-128, 127) as i8;
    }
    qs[31] = 127;
    let mut blocks = Vec::new();
    for d_bits in [
        0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x0400, 0x3c00, 0xb555, 0x7bff, 0xfbff, 0x7c00,
        0xfc00, 0x7e00, 0x7c01, 0xfe00,
    ] {
        reference::push_q8_0_block(&mut blocks, d_bits, &qs);
    }
    blocks.extend(reference::random_q8_0_blocks(random, 11));
    blocks
}

/// `(bit mismatches, NaN-vs-NaN payload differences)`; NaN matches any NaN.
fn compare_bits(actual: &[f32], expected: &[f32]) -> (usize, usize) {
    let (mut mismatches, mut nan_payload) = (0, 0);
    for (a, e) in actual.iter().zip(expected) {
        if a.is_nan() && e.is_nan() {
            nan_payload += usize::from(a.to_bits() != e.to_bits());
        } else if a.to_bits() != e.to_bits() {
            mismatches += 1;
        }
    }
    (
        mismatches + actual.len().abs_diff(expected.len()),
        nan_payload,
    )
}

/// Errors of a matvec result against the f64 reference: `(max relative error |a − e| / |e|,
/// max normalized error |a − e| / Σ_j |w_j x_j|, max |a − e| / (1e-5 + 1e-3 |e|))`. The first is
/// what quantization.md §6 names literally; it is large for outputs near zero, where the dot
/// product cancels. The second is the error relative to the size of the summed terms (f32
/// accumulation over n terms: about `n · 6e-8` at worst). The third is the f32 reductions/matmul
/// tolerance of testing-strategy.md §2 (above 1 fails it).
fn matvec_errors(actual: &[f32], expected: &[f64], magnitude: &[f64]) -> (f64, f64, f64) {
    let mut out = (0.0f64, 0.0f64, 0.0f64);
    for ((&a, &e), &m) in actual.iter().zip(expected).zip(magnitude) {
        let err = (f64::from(a) - e).abs();
        out.0 = out.0.max(err / e.abs().max(f64::MIN_POSITIVE));
        out.1 = out.1.max(err / m.max(f64::MIN_POSITIVE));
        out.2 = out.2.max(err / (1e-5 + 1e-3 * e.abs()));
    }
    out
}

/// `Σ_j |w_ij x_j|` per row of a `Q8_0` matrix.
fn row_magnitudes(blocks: &[u8], rows: usize, cols: usize, x: &[f32]) -> Vec<f64> {
    let row_bytes = cols / QK8_0 * Q8_0_BLOCK_BYTES;
    let mut weights = vec![0.0f32; cols];
    (0..rows)
        .map(|row| {
            reference::dequantize_row_q8_0(&blocks[row * row_bytes..][..row_bytes], &mut weights)
                .expect("layout");
            weights
                .iter()
                .zip(x)
                .map(|(&w, &v)| (f64::from(w) * f64::from(v)).abs())
                .sum()
        })
        .collect()
}

/// Question 1: blocks as an `i32` `DynTensor` (option A) and as a raw CubeCL buffer (option B),
/// one kernel each, the outputs used as ordinary `DynTensor`s; same client and memory pool.
#[test]
#[ignore = "spike"]
fn spike_q1_device_storage() {
    let (rows, cols) = (256, 4096);
    let count = rows * cols / QK8_0;
    let blocks = reference::random_q8_0_blocks(count, 1);
    let mut expected = vec![0.0f32; count * QK8_0];
    reference::dequantize_row_q8_0(&blocks, &mut expected).expect("layout");
    for device in gpu_devices() {
        let client = cube_client(device).expect("client");
        let name = kernels::device_name(device, &client);
        sync_device(device).expect("sync");
        let (in_use_0, _, reserved_0) = cube_memory(device).expect("memory");

        // Option A: Burn's own upload of an i32 tensor; the kernel reads its buffer.
        let a = upload_blocks(&blocks, device).expect("upload");
        sync_device(device).expect("sync");
        let (in_use_a, _, reserved_a) = cube_memory(device).expect("memory");
        let parts = cube_parts(&a).expect("parts");
        let out = kernels::dequantize_q8_0(&a, count, ScaleRead::Bits).expect("kernel");
        // An ordinary DynTensor: a Burn op on it, on the same device.
        let doubled = out.clone().add(out.clone()).expect("add");
        let got = read_f32(&doubled);
        let ok_a = got
            .iter()
            .zip(&expected)
            .all(|(g, e)| g.to_bits() == (e * 2.0).to_bits());
        // Round trip through the host and back to the CPU (`to_device`), bytes unchanged.
        let on_cpu = a.to_device(DeviceId::Cpu).expect("to cpu");
        let same_bytes = with_cpu_blocks(&on_cpu, blocks.len(), |bytes| bytes == blocks.as_slice())
            .expect("cpu bytes");
        println!(
            "SPIKE q1 {device} option=A_i32_dyntensor kernel_ok={ok_a} output_device={} \
             to_cpu_bytes_equal={same_bytes} block_bytes={} in_use_delta_mib={:.2} \
             reserved_delta_mib={:.2} same_client_as_device={} name=\"{name}\"",
            doubled.device(),
            blocks.len(),
            mib(in_use_a.saturating_sub(in_use_0)),
            mib(reserved_a.saturating_sub(reserved_0)),
            parts.device == client_device(device),
        );

        // Option B: a raw CubeCL buffer from the device's client, wrapped only for the launch.
        let mut padded = blocks.clone();
        padded.resize(blocks.len().div_ceil(4) * 4, 0);
        let (in_use_b0, _, _) = cube_memory(device).expect("memory");
        let handle = client.create_from_slice(&padded);
        sync_device(device).expect("sync");
        let (in_use_b1, _, _) = cube_memory(device).expect("memory");
        let b = from_cube_handle(handle, &[padded.len() / 4], DType::I32, device).expect("wrap");
        let out_b = kernels::dequantize_q8_0(&b, count, ScaleRead::Bits).expect("kernel");
        let ok_b = compare_bits(&read_f32(&out_b), &expected) == (0, 0);
        println!(
            "SPIKE q1 {device} option=B_raw_cubecl_buffer kernel_ok={ok_b} \
             in_use_delta_mib={:.2} (allocated through the same client: visible in its pool report)",
            mib(in_use_b1.saturating_sub(in_use_b0)),
        );
    }
}

fn client_device(device: DeviceId) -> cubecl::Device {
    // A one-element tensor's CubeCL device, to compare with the block tensor's.
    let probe = DynTensor::zeros(&[1], DType::I32, device).expect("zeros");
    cube_parts(&probe).expect("parts").device
}

/// Question 2: the `Q8_0` prototypes against the scalar reference on the CPU (zero-copy view of
/// `flex` memory) and on every GPU; f16 scales decoded from bits and, where supported, natively.
#[test]
#[ignore = "spike"]
fn spike_q2_q8_0_kernels() {
    let (rows, cols) = (4096, 4096);
    let count = rows * cols / QK8_0;
    let matrix = reference::random_q8_0_blocks(count, 2);
    let mut rng = SplitMix(5);
    let x: Vec<f32> = (0..cols).map(|_| rng.next_f32()).collect();
    let exact = reference::q8_0_matvec_f64(&matrix, rows, cols, &x).expect("layout");
    let magnitude = row_magnitudes(&matrix, rows, cols, &x);
    let edge = edge_case_blocks(4096);
    let edge_count = edge.len() / Q8_0_BLOCK_BYTES;
    let mut edge_expected = vec![0.0f32; edge_count * QK8_0];
    reference::dequantize_row_q8_0(&edge, &mut edge_expected).expect("layout");

    for device in spike_devices() {
        let start = Instant::now();
        let blocks = upload_blocks(&matrix, device).expect("upload");
        sync_device(device).expect("sync");
        let upload = start.elapsed();
        if device == DeviceId::Cpu {
            // The CPU path: the scalar kernels read the flex tensor's memory in place.
            let start = Instant::now();
            let view_len = with_cpu_blocks(&blocks, matrix.len(), <[u8]>::len).expect("view");
            let view = start.elapsed();
            let start = Instant::now();
            let copied = blocks.to_data().expect("copy").bytes.len();
            let copy = start.elapsed();
            let start = Instant::now();
            let y = with_cpu_blocks(&blocks, matrix.len(), |bytes| {
                reference::q8_0_matvec_f32(bytes, rows, cols, &x)
            })
            .expect("view")
            .expect("layout");
            let matvec = start.elapsed();
            let errors = matvec_errors(&y, &exact, &magnitude);
            let edge_tensor = upload_blocks(&edge, device).expect("upload");
            let mut got = vec![0.0f32; edge_count * QK8_0];
            with_cpu_blocks(&edge_tensor, edge.len(), |bytes| {
                reference::dequantize_row_q8_0(bytes, &mut got)
            })
            .expect("view")
            .expect("layout");
            let (mismatch, nan_payload) = compare_bits(&got, &edge_expected);
            println!(
                "SPIKE q2 {device} path=flex_zero_copy matrix={rows}x{cols} bytes={view_len} \
                 view_ms={:.4} copy_bytes={copied} copy_ms={:.2} upload_ms={:.2} \
                 scalar_matvec_ms={:.1} matvec_max_rel_err={:.3e} matvec_norm_err={:.3e} \
                 matvec_tol_ratio={:.3} dequant_mismatch={mismatch} nan_payload_diff={nan_payload}",
                ms(view),
                ms(copy),
                ms(upload),
                ms(matvec),
                errors.0,
                errors.1,
                errors.2,
            );
            continue;
        }
        let client = cube_client(device).expect("client");
        let f16 = kernels::supports_f16(&client);
        let edge_tensor = upload_blocks(&edge, device).expect("upload");
        for read in [ScaleRead::Bits, ScaleRead::Native] {
            if read == ScaleRead::Native && !f16 {
                println!("SPIKE q2 {device} kernel=dequantize scale={read:?} skipped=no_f16");
                continue;
            }
            let start = Instant::now();
            let result = catch_unwind(AssertUnwindSafe(|| {
                kernels::dequantize_q8_0(&edge_tensor, edge_count, read).map(|t| read_f32(&t))
            }));
            let first = start.elapsed();
            match result {
                Ok(Ok(got)) => {
                    let (mismatch, nan_payload) = compare_bits(&got, &edge_expected);
                    println!(
                        "SPIKE q2 {device} kernel=dequantize scale={read:?} values={} \
                         mismatch={mismatch} nan_payload_diff={nan_payload} first_ms={:.1}",
                        got.len(),
                        ms(first)
                    );
                }
                Ok(Err(err)) => {
                    println!("SPIKE q2 {device} kernel=dequantize scale={read:?} error=\"{err}\"")
                }
                Err(_) => {
                    println!("SPIKE q2 {device} kernel=dequantize scale={read:?} panicked=true")
                }
            }
        }
        let x_device = upload_f32(&x, device);
        let mut times = Vec::new();
        let mut y = Vec::new();
        for _ in 0..4 {
            let start = Instant::now();
            let out = kernels::matvec_q8_0(&blocks, rows, cols, &x_device).expect("matvec");
            sync_device(device).expect("sync");
            times.push(start.elapsed());
            y = read_f32(&out);
        }
        let errors = matvec_errors(&y, &exact, &magnitude);
        println!(
            "SPIKE q2 {device} kernel=matvec matrix={rows}x{cols} max_rel_err={:.3e} \
             norm_err={:.3e} tol_ratio={:.3} first_ms={:.1} steady_ms={:.2} upload_ms={:.1} \
             f16_supported={f16}",
            errors.0,
            errors.1,
            errors.2,
            ms(times[0]),
            ms(times[3]),
            ms(upload),
        );
    }
}

/// Question 3: does the GPU compiler contract `a·b − c` into an FMA? And the `Q4_K` expression
/// on real-format inputs, bit for bit.
#[test]
#[ignore = "spike"]
fn spike_q3_fma_contraction() {
    // Inputs where fma(a, b, -c) != a·b - c: a, b in [1, 2), c = round(a·b), so the separately
    // rounded result is 0 and the fused one is the (nonzero) rounding error of the product.
    let mut rng = SplitMix(17);
    let (mut a, mut b, mut c) = (Vec::new(), Vec::new(), Vec::new());
    while a.len() < 65_536 {
        let x = 1.0 + (rng.next_f32() + 1.0) / 2.0;
        let y = 1.0 + (rng.next_f32() + 1.0) / 2.0;
        let z = x * y;
        if x.mul_add(y, -z) != x * y - z {
            a.push(x);
            b.push(y);
            c.push(z);
        }
    }
    let n = a.len();
    let separate: Vec<f32> = (0..n).map(|i| a[i] * b[i] - c[i]).collect();
    let fused: Vec<f32> = (0..n).map(|i| a[i].mul_add(b[i], -c[i])).collect();
    let count = |got: &[f32], want: &[f32]| {
        got.iter()
            .zip(want)
            .filter(|(g, w)| g.to_bits() == w.to_bits())
            .count()
    };

    // Q4_K-style inputs in the real formats: f16 scales, 6-bit sub-scales, 4-bit quants.
    let mut rng = SplitMix(19);
    let (mut d, mut dmin, mut sc, mut m, mut q) = (vec![], vec![], vec![], vec![], vec![]);
    for _ in 0..65_536 {
        let r = rng.next_u64();
        d.push(u32::from((r as u16) & 0x7bff));
        dmin.push(u32::from(((r >> 16) as u16) & 0x7bff));
        sc.push(((r >> 32) & 63) as u32);
        m.push(((r >> 40) & 63) as u32);
        q.push(((r >> 48) & 15) as u32);
    }
    let q4_expected: Vec<f32> = (0..d.len())
        .map(|i| {
            reference::q4_k_style(
                d[i] as u16,
                dmin[i] as u16,
                sc[i] as u8,
                m[i] as u8,
                q[i] as u8,
            )
        })
        .collect();

    for device in gpu_devices() {
        let client = cube_client(device).expect("client");
        let (plain, explicit, laundered) =
            kernels::run_fma_probe(&client, &a, &b, &c).expect("probe");
        println!(
            "SPIKE q3 {device} probe=a*b-c n={n} plain_separate={} plain_fused={} \
             explicit_fma_fused={} explicit_fma_separate={} laundered_separate={} laundered_fused={}",
            count(&plain, &separate),
            count(&plain, &fused),
            count(&explicit, &fused),
            count(&explicit, &separate),
            count(&laundered, &separate),
            count(&laundered, &fused),
        );
        let got = kernels::run_q4_k_style(&client, &d, &dmin, &sc, &m, &q).expect("q4k");
        let (mismatch, nan_payload) = compare_bits(&got, &q4_expected);
        println!(
            "SPIKE q3 {device} probe=q4_k_style n={} mismatch={mismatch} nan_payload_diff={nan_payload}",
            got.len()
        );
    }
}

/// Question 4: the largest buffer each device allocates and binds. Sizes up to
/// `POLYPOUS_SPIKE_Q4_MAX_MIB` (default 4096).
#[test]
#[ignore = "spike"]
fn spike_q4_buffer_limits() {
    let max_mib: usize = std::env::var("POLYPOUS_SPIKE_Q4_MAX_MIB")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4096);
    const MIB: usize = 1 << 20;
    let sizes = [
        64 * MIB,
        128 * MIB,
        128 * MIB + 256,
        256 * MIB,
        430_940_160, // output.weight of Llama-3-8B Q4_K_M (Q6_K)
        512 * MIB,
        1024 * MIB,
        2047 * MIB,
        2048 * MIB,
        4095 * MIB,
        4096 * MIB,
        6144 * MIB,
        8192 * MIB,
    ];
    for device in gpu_devices() {
        let client = cube_client(device).expect("client");
        let props = client.properties();
        println!(
            "SPIKE q4 {device} max_page_size_mib={:.1} alignment={} max_memory_mib={:?} name=\"{}\"",
            mib(props.memory.max_page_size),
            props.memory.alignment,
            props.memory.max_memory().map(mib),
            props.identity.name.trim(),
        );
        for &bytes in sizes.iter().filter(|&&b| b <= max_mib * MIB) {
            let start = Instant::now();
            let result = catch_unwind(AssertUnwindSafe(|| kernels::touch_buffer(&client, bytes)));
            let outcome = match result {
                Ok(Ok([first, last, kwords])) => {
                    let ok = first == 0x1234_5678
                        && last == 0x9abc_def0
                        && kwords as usize == bytes / 4 / 1024;
                    format!("ok={ok} kernel_saw_kwords={kwords}")
                }
                Ok(Err(err)) => format!("ok=false error=\"{}\"", first_line(&err)),
                Err(panic) => format!("ok=false panicked=\"{}\"", first_line(&panic_text(panic))),
            };
            let _ = client.memory_cleanup();
            println!(
                "SPIKE q4 {device} path=cubecl_buffer bytes={bytes} mib={:.1} {outcome} ms={:.0}",
                mib(bytes as u64),
                ms(start.elapsed())
            );
            // The same size as a Burn tensor (an i32 `DynTensor`), read back at one element.
            let result = catch_unwind(AssertUnwindSafe(|| -> Result<(), String> {
                let tensor = DynTensor::zeros(&[bytes / 4], DType::I32, device)
                    .map_err(|e| e.to_string())?;
                let last = tensor
                    .slice(0, bytes / 4 - 1, bytes / 4, 1)
                    .map_err(|e| e.to_string())?;
                last.to_data().map(|_| ()).map_err(|e| e.to_string())
            }));
            let outcome = match result {
                Ok(Ok(())) => "ok=true".to_string(),
                Ok(Err(err)) => format!("ok=false error=\"{}\"", first_line(&err)),
                Err(panic) => format!("ok=false panicked=\"{}\"", first_line(&panic_text(panic))),
            };
            let _ = client.memory_cleanup();
            println!(
                "SPIKE q4 {device} path=burn_tensor bytes={bytes} mib={:.1} {outcome}",
                mib(bytes as u64)
            );
        }
    }
}

fn hold(stage: &str, device: DeviceId) {
    let secs: u64 = std::env::var("POLYPOUS_SPIKE_HOLD_SECS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    if secs > 0 {
        println!("SPIKE q5 {device} stage={stage} holding_secs={secs} (run nvidia-smi now)");
        std::thread::sleep(Duration::from_secs(secs));
    }
}

fn memory_line(device: DeviceId) -> String {
    let (in_use, padding, reserved) = cube_memory(device).unwrap_or((0, 0, 0));
    let free = describe_device(device)
        .free_memory
        .map_or("n/a".to_string(), |free| format!("{:.0}", mib(free)));
    format!(
        "pool_in_use_mib={:.1} pool_padding_mib={:.1} pool_reserved_mib={:.1} driver_free_mib={free}",
        mib(in_use),
        mib(padding),
        mib(reserved)
    )
}

/// The cause of a CubeCL error, without the "Several failures at once" wrapping and backtraces.
fn first_line(text: &str) -> String {
    let text = text.replace('\n', " ");
    match text.find("Caused by:") {
        Some(at) => text[at..].chars().take(240).collect(),
        None => text.chars().take(240).collect(),
    }
}

/// The panic message of a caught panic.
fn panic_text(panic: Box<dyn std::any::Any + Send>) -> String {
    panic
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| panic.downcast_ref::<&str>().map(|s| s.to_string()))
        .unwrap_or_default()
        .replace('\n', " ")
}

/// Question 5: Llama-3-8B `Q4_K_M` (synthetic blocks of the exact sizes), then KV caches and one
/// decode step's activations. `POLYPOUS_SPIKE_Q5_PERSISTENT=1` uploads the weights in CubeCL's
/// persistent pool (exact-fit); `POLYPOUS_SPIKE_HOLD_SECS` pauses after each stage.
#[test]
#[ignore = "spike"]
fn spike_q5_llama3_8b_memory() {
    let tensors = llama::llama3_8b_q4_k_m();
    let total: usize = tensors.iter().map(llama::TensorSpec::bytes).sum();
    let persistent = std::env::var("POLYPOUS_SPIKE_Q5_PERSISTENT").is_ok_and(|v| v == "1");
    for (ty, label) in [
        (GgufType::Q4K, "q4_k"),
        (GgufType::Q6K, "q6_k"),
        (GgufType::F32, "f32"),
    ] {
        let (count, bytes) = tensors
            .iter()
            .filter(|t| t.ty == ty)
            .fold((0, 0), |(c, b), t| (c + 1, b + t.bytes()));
        println!("SPIKE q5 tensor_list type={label} tensors={count} bytes={bytes}");
    }
    println!(
        "SPIKE q5 tensor_list tensors={} total_bytes={total} total_gib={:.3} largest={}",
        tensors.len(),
        total as f64 / (1u64 << 30) as f64,
        tensors
            .iter()
            .map(llama::TensorSpec::bytes)
            .max()
            .unwrap_or(0)
    );
    for device in gpu_devices() {
        println!("SPIKE q5 {device} stage=start {}", memory_line(device));
        let client = cube_client(device).expect("client");
        let start = Instant::now();
        // Tensors larger than the device's largest buffer are split into row chunks.
        let page = usize::try_from(client.properties().memory.max_page_size).unwrap_or(usize::MAX);
        let mut chunked = 0usize;
        let mut buffers = 0usize;
        let mut plan = Vec::new();
        for (index, spec) in tensors.iter().enumerate() {
            let row_bytes = spec.ty.row_bytes(spec.cols);
            let rows_per_chunk = (page / row_bytes).max(1).min(spec.rows);
            let chunks = spec.rows.div_ceil(rows_per_chunk);
            chunked += usize::from(chunks > 1);
            for chunk in 0..chunks {
                let rows = rows_per_chunk.min(spec.rows - chunk * rows_per_chunk);
                plan.push(((index % 251) as u8, rows * row_bytes));
            }
            buffers += chunks;
        }
        let upload = |device| -> Result<Vec<DynTensor>, String> {
            let mut held = Vec::with_capacity(plan.len());
            for &(fill, bytes) in &plan {
                held.push(upload_blocks(&vec![fill; bytes], device)?);
                sync_device(device).map_err(|err| err.to_string())?;
            }
            Ok(held)
        };
        let result = catch_unwind(AssertUnwindSafe(|| {
            if persistent {
                client.memory_persistent_allocation(device, upload)
            } else {
                upload(device)
            }
        }));
        let weights = match result {
            Ok(Ok(weights)) => weights,
            Ok(Err(err)) => {
                println!(
                    "SPIKE q5 {device} stage=weights fits=false error=\"{}\"",
                    first_line(&err)
                );
                continue;
            }
            Err(panic) => {
                println!(
                    "SPIKE q5 {device} stage=weights fits=false panicked=\"{}\"",
                    panic_text(panic)
                );
                continue;
            }
        };
        println!(
            "SPIKE q5 {device} stage=weights fits=true persistent={persistent} bytes={total} \
             buffers={buffers} chunked_tensors={chunked} max_buffer_mib={:.1} upload_s={:.1} {}",
            mib(page as u64),
            start.elapsed().as_secs_f64(),
            memory_line(device)
        );
        hold("weights", device);

        for dtype in [DType::F16, DType::F32] {
            if !DynTensor::device_supports(device, dtype).unwrap_or(false) {
                println!("SPIKE q5 {device} kv_dtype={dtype} skipped=unsupported");
                continue;
            }
            for positions in [512, 2048, 4096] {
                let kv_bytes = llama::kv_cache_bytes(positions, dtype.size_bytes());
                let result =
                    catch_unwind(AssertUnwindSafe(|| -> Result<Vec<DynTensor>, String> {
                        let mut held = Vec::new();
                        for _ in 0..2 * llama::LAYERS {
                            held.push(
                                DynTensor::zeros(&[8, positions, 128], dtype, device)
                                    .map_err(|e| e.to_string())?,
                            );
                        }
                        // One decode step's activations (f32 where the runtime computes in f32).
                        let shapes: [(&[usize], DType); 12] = [
                            (&[1, llama::HIDDEN], DType::F32),
                            (&[1, llama::HIDDEN], DType::F32),
                            (&[1, llama::HIDDEN], dtype),
                            (&[1, llama::HIDDEN], dtype),
                            (&[1, llama::KV_WIDTH], dtype),
                            (&[1, llama::KV_WIDTH], dtype),
                            (&[32, positions], DType::F32),
                            (&[32, positions], DType::F32),
                            (&[1, llama::FFN], dtype),
                            (&[1, llama::FFN], dtype),
                            (&[1, llama::FFN], dtype),
                            (&[1, llama::VOCAB], DType::F32),
                        ];
                        for (shape, dtype) in shapes {
                            held.push(
                                DynTensor::zeros(shape, dtype, device)
                                    .map_err(|e| e.to_string())?,
                            );
                        }
                        sync_device(device).map_err(|e| e.to_string())?;
                        Ok(held)
                    }));
                let stage = format!("kv_{dtype}_{positions}");
                match result {
                    Ok(Ok(held)) => {
                        println!(
                            "SPIKE q5 {device} stage={stage} fits=true kv_mib={:.1} {}",
                            mib(kv_bytes as u64),
                            memory_line(device)
                        );
                        hold(&stage, device);
                        drop(held);
                    }
                    Ok(Err(err)) => println!(
                        "SPIKE q5 {device} stage={stage} fits=false kv_mib={:.1} error=\"{}\"",
                        mib(kv_bytes as u64),
                        first_line(&err)
                    ),
                    Err(panic) => println!(
                        "SPIKE q5 {device} stage={stage} fits=false kv_mib={:.1} panicked=\"{}\"",
                        mib(kv_bytes as u64),
                        panic_text(panic)
                    ),
                }
                let _ = sync_device(device);
                let _ = client.memory_cleanup();
            }
        }
        // The largest buffer through the dequantize kernel's binding path: bind it whole.
        let largest = weights
            .iter()
            .zip(&plan)
            .max_by_key(|(_, (_, bytes))| *bytes)
            .map(|(tensor, &(_, bytes))| (tensor.clone(), bytes));
        if let Some((tensor, bytes)) = largest {
            let blocks = bytes / Q8_0_BLOCK_BYTES;
            let result = catch_unwind(AssertUnwindSafe(|| {
                kernels::dequantize_q8_0(&tensor, blocks.min(1 << 16), ScaleRead::Bits)
                    .and_then(|out| out.to_data().map_err(|e| e.to_string()))
                    .map(|data| data.shape)
            }));
            println!(
                "SPIKE q5 {device} stage=bind_largest bytes={bytes} result=\"{}\"",
                match result {
                    Ok(Ok(shape)) => format!("ok {shape:?}"),
                    Ok(Err(err)) => format!("error {}", first_line(&err)),
                    Err(panic) => format!("panic {}", first_line(&panic_text(panic))),
                }
            );
        }
        drop(weights);
        let _ = client.memory_cleanup();
        println!("SPIKE q5 {device} stage=released {}", memory_line(device));
    }
}
