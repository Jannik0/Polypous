//! CubeCL prototypes (spike of #129, questions 2–4): `Q8_0` `dequantize` and `qmatvec` on the
//! raw block bytes of a `DynTensor`, the FMA-contraction probe and the buffer-size probe.
//!
//! The blocks live in an `i32` `DynTensor` (ADR-0015 option A), which the kernels bind as `u32`
//! words: `Q8_0` blocks are 34 bytes, so they are only 2-byte aligned, and 32-bit words are the one
//! storage type every device has (no `shaderInt8`/`storageBuffer8BitAccess` needed). Bytes are
//! extracted with shifts. The f16 scale is decoded from its bits with integer ops by default
//! ([`ScaleRead::Bits`]); [`ScaleRead::Native`] binds the same buffer a second time as `f16` and
//! converts, which needs f16 support on the device.

// Kernel arguments are built from raw CubeCL buffer handles (`BufferArg::from_raw_parts`), which
// CubeCL marks `unsafe`: a wrong length allows out-of-bounds access. Every call states its
// length check in a SAFETY comment.
#![allow(unsafe_code)]

use cubecl::client::Client;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::prelude::*;
use cubecl::server::Handle;
use polypous_backend::device::DeviceId;
use polypous_backend::quant_spike::{CubeParts, cube_parts, from_cube_handle};
use polypous_backend::{DType, DynTensor};

use super::reference::{Q8_0_BLOCK_BYTES, QK8_0};

/// Threads per cube for the elementwise kernels.
const CUBE_SIZE: u32 = 256;

/// How the kernels read the f16 scale `d`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScaleRead {
    /// Decode the 16 bits with integer ops (works on every device).
    Bits,
    /// Bind the block buffer as `f16` as well and convert (needs f16 on the device).
    Native,
}

/// Byte `index` of a buffer of little-endian `u32` words.
#[cube]
fn byte_at(words: &[u32], index: usize) -> u32 {
    let word = words[index / 4];
    let shift = u32::cast_from(index % 4) * 8;
    (word >> shift) & 0xff
}

/// The i8 at byte `index`, sign-extended.
#[cube]
fn i8_at(words: &[u32], index: usize) -> i32 {
    let byte = i32::cast_from(byte_at(words, index));
    let mut value = byte;
    if byte >= 128 {
        value = byte - 256;
    }
    value
}

/// f16 bits (in the low 16 bits of `h`) → f32, exactly; the same rules as
/// `reference::f16_to_f32` (NaNs are quieted).
#[cube]
fn f16_bits_to_f32(h: u32) -> f32 {
    let sign = (h >> 15) << 31;
    let exponent = (h >> 10) & 0x1f;
    let mantissa = h & 0x3ff;
    let mut out = f32::reinterpret(sign | ((exponent + 112) << 23) | (mantissa << 13));
    if exponent == 0 {
        // mantissa · 2^-24, exact. `0x33800000` is 2^-24.
        let magnitude = f32::cast_from(mantissa) * f32::reinterpret(0x3380_0000u32);
        out = magnitude;
        if sign != 0 {
            out = -magnitude;
        }
    }
    if exponent == 31 {
        let mut bits = sign | 0x7f80_0000 | (mantissa << 13);
        if mantissa != 0 {
            bits |= 0x0040_0000;
        }
        out = f32::reinterpret(bits);
    }
    out
}

/// The f16 scale of the block starting at byte `base`.
#[cube]
fn scale_bits(words: &[u32], base: usize) -> f32 {
    f16_bits_to_f32(byte_at(words, base) | (byte_at(words, base + 1) << 8))
}

/// `out[i] = q[i] · d` for every value of `out.len() / 32` blocks (ggml's order).
#[cube(launch)]
fn q8_0_dequantize_bits(words: &[u32], out: &mut [f32]) {
    let i = ABSOLUTE_POS;
    if i < out.len() {
        let base = (i / 32) * 34;
        let d = scale_bits(words, base);
        out[i] = f32::cast_from(i8_at(words, base + 2 + i % 32)) * d;
    }
}

/// [`q8_0_dequantize_bits`] with the scale read through an `F` (f16) binding of the same buffer.
#[cube(launch)]
fn q8_0_dequantize_native<F: Float>(
    words: &[u32],
    halves: &[F],
    out: &mut [f32],
    #[define(F)] _scale_type: ElemType,
) {
    let i = ABSOLUTE_POS;
    if i < out.len() {
        let base = (i / 32) * 34;
        let d = f32::cast_from(halves[base / 2]);
        out[i] = f32::cast_from(i8_at(words, base + 2 + i % 32)) * d;
    }
}

/// `out[row] = Σ (q · d) · x` over the row's blocks, one thread per row, f32 accumulation.
#[cube(launch)]
fn q8_0_matvec(words: &[u32], x: &[f32], out: &mut [f32], blocks_per_row: u32) {
    let row = ABSOLUTE_POS;
    if row < out.len() {
        let per_row = blocks_per_row as usize;
        let mut acc = 0.0f32;
        for block in 0..per_row {
            let base = (row * per_row + block) * 34;
            let d = scale_bits(words, base);
            for j in 0..32usize {
                let w = f32::cast_from(i8_at(words, base + 2 + j)) * d;
                acc += w * x[block * 32 + j];
            }
        }
        out[row] = acc;
    }
}

/// The FMA probe: `a·b − c` as written, as an explicit `fma`, and with the product passed through
/// a bit reinterpretation first (an attempt to keep a compiler from contracting).
#[cube(launch)]
fn fma_probe(
    a: &[f32],
    b: &[f32],
    c: &[f32],
    plain: &mut [f32],
    fused: &mut [f32],
    laundered: &mut [f32],
) {
    let i = ABSOLUTE_POS;
    if i < plain.len() {
        plain[i] = a[i] * b[i] - c[i];
        fused[i] = fma(a[i], b[i], -c[i]);
        let product = a[i] * b[i];
        laundered[i] = f32::reinterpret(u32::reinterpret(product)) - c[i];
    }
}

/// ggml's `Q4_K` expression `y = (d·sc)·q − dmin·m` on f16-bit scales and integer sub-scales.
#[cube(launch)]
fn q4_k_style(d: &[u32], dmin: &[u32], sc: &[u32], m: &[u32], q: &[u32], out: &mut [f32]) {
    let i = ABSOLUTE_POS;
    if i < out.len() {
        let d1 = f16_bits_to_f32(d[i]) * f32::cast_from(sc[i]);
        let m1 = f16_bits_to_f32(dmin[i]) * f32::cast_from(m[i]);
        out[i] = d1 * f32::cast_from(q[i]) - m1;
    }
}

/// Writes to the first and last word of `buffer` and reads them back into `out`, so a buffer
/// that can't be bound fails visibly.
#[cube(launch)]
fn touch_ends(buffer: &mut [u32], out: &mut [u32]) {
    if ABSOLUTE_POS == 0 {
        let last = buffer.len() - 1;
        buffer[0] = 0x1234_5678;
        buffer[last] = 0x9abc_def0;
        out[0] = buffer[0];
        out[1] = buffer[last];
        out[2] = u32::cast_from(buffer.len() / 1024);
    }
}

/// The CubeCL parts of a block tensor, checked: an `i32`, contiguous, CubeCL tensor holding at
/// least `bytes` bytes.
fn block_parts(blocks: &DynTensor, bytes: usize) -> Result<(CubeParts, usize), String> {
    if blocks.dtype() != DType::I32 {
        return Err(format!(
            "blocks must be an i32 tensor, got {}",
            blocks.dtype()
        ));
    }
    let parts = cube_parts(blocks).map_err(|err| err.to_string())?;
    if !parts.is_contiguous() {
        return Err("the block tensor is not contiguous".to_string());
    }
    let words: usize = parts.shape.iter().product();
    if words.checked_mul(4).is_none_or(|have| have < bytes) {
        return Err(format!("{words} words hold fewer than {bytes} block bytes"));
    }
    Ok((parts, words))
}

fn cube_count(client: &Client, threads: usize) -> (CubeCount, CubeDim) {
    let dim = CubeDim::new_1d(CUBE_SIZE);
    (
        cubecl::calculate_cube_count_elemwise(client, threads, dim),
        dim,
    )
}

/// Whether `client`'s device can bind and convert f16 values.
pub fn supports_f16(client: &Client) -> bool {
    client
        .properties()
        .supports_type(ElemType::Float(FloatKind::F16))
}

/// Dequantizes `count` `Q8_0` blocks held by `blocks` (an `i32` `DynTensor` on a CubeCL device)
/// into an f32 `DynTensor` of `count · 32` values on the same device.
pub fn dequantize_q8_0(
    blocks: &DynTensor,
    count: usize,
    read: ScaleRead,
) -> Result<DynTensor, String> {
    let bytes = count
        .checked_mul(Q8_0_BLOCK_BYTES)
        .ok_or("block count overflows")?;
    let values = count * QK8_0;
    let (parts, words) = block_parts(blocks, bytes)?;
    let client = &parts.client;
    let out = client.empty(values * 4);
    let (count_cubes, dim) = cube_count(client, values);
    // SAFETY: `words` is the element count of the block tensor's own buffer (`block_parts`
    // checked it holds the blocks), `out` was allocated for `values` f32 values, and the f16 view
    // has `2 · words` halves, the same bytes.
    unsafe {
        let words_arg = BufferArg::from_raw_parts(parts.handle.clone(), words);
        let out_arg = BufferArg::from_raw_parts(out.clone(), values);
        match read {
            ScaleRead::Bits => {
                q8_0_dequantize_bits::launch(client, count_cubes, dim, words_arg, out_arg);
            }
            ScaleRead::Native => {
                if !supports_f16(client) {
                    return Err("the device has no f16 support".to_string());
                }
                let halves = BufferArg::from_raw_parts(parts.handle.clone(), words * 2);
                q8_0_dequantize_native::launch(
                    client,
                    count_cubes,
                    dim,
                    words_arg,
                    halves,
                    out_arg,
                    ElemType::Float(FloatKind::F16),
                );
            }
        }
    }
    from_cube_handle(out, &[values], DType::F32, blocks.device()).map_err(|err| err.to_string())
}

/// `y = W x` for the `rows × cols` `Q8_0` matrix in `blocks` and the f32 vector `x` (a
/// `DynTensor` of `cols` values on the same device); `y` is an f32 `DynTensor` of `rows` values.
pub fn matvec_q8_0(
    blocks: &DynTensor,
    rows: usize,
    cols: usize,
    x: &DynTensor,
) -> Result<DynTensor, String> {
    if cols == 0 || !cols.is_multiple_of(QK8_0) {
        return Err(format!("row length {cols} is not a multiple of 32"));
    }
    if x.dtype() != DType::F32 || x.shape() != [cols] || x.device() != blocks.device() {
        return Err("x must be an f32 vector of `cols` values on the blocks' device".to_string());
    }
    let per_row = cols / QK8_0;
    let bytes = rows
        .checked_mul(per_row)
        .and_then(|blocks| blocks.checked_mul(Q8_0_BLOCK_BYTES))
        .ok_or("matrix size overflows")?;
    let per_row_arg = u32::try_from(per_row).map_err(|_| "row too long")?;
    let (parts, words) = block_parts(blocks, bytes)?;
    let x_parts = cube_parts(x).map_err(|err| err.to_string())?;
    if !x_parts.is_contiguous() {
        return Err("x is not contiguous".to_string());
    }
    let client = &parts.client;
    let out = client.empty(rows * 4);
    let (count_cubes, dim) = cube_count(client, rows);
    // SAFETY: as in `dequantize_q8_0`; `x` is a contiguous f32 tensor of `cols` values and `out`
    // holds `rows` f32 values.
    unsafe {
        q8_0_matvec::launch(
            client,
            count_cubes,
            dim,
            BufferArg::from_raw_parts(parts.handle.clone(), words),
            BufferArg::from_raw_parts(x_parts.handle.clone(), cols),
            BufferArg::from_raw_parts(out.clone(), rows),
            per_row_arg,
        );
    }
    from_cube_handle(out, &[rows], DType::F32, blocks.device()).map_err(|err| err.to_string())
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn u32_bytes(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn read_f32(client: &Client, handle: Handle) -> Result<Vec<f32>, String> {
    let bytes = client.read_one(handle).map_err(|err| format!("{err:?}"))?;
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect())
}

/// The outputs of [`fma_probe`]: `(plain, fused, laundered)`.
pub type ProbeOutputs = (Vec<f32>, Vec<f32>, Vec<f32>);

/// Runs [`fma_probe`] on `client`; returns `(plain, fused, laundered)`.
pub fn run_fma_probe(
    client: &Client,
    a: &[f32],
    b: &[f32],
    c: &[f32],
) -> Result<ProbeOutputs, String> {
    let n = a.len();
    if b.len() != n || c.len() != n || n == 0 {
        return Err("inputs of different lengths".to_string());
    }
    let inputs = [a, b, c].map(|values| client.create_from_slice(&f32_bytes(values)));
    let outputs = [(); 3].map(|()| client.empty(n * 4));
    let (count_cubes, dim) = cube_count(client, n);
    // SAFETY: every buffer was created above with `n` f32 values.
    unsafe {
        let arg = |handle: &Handle| BufferArg::from_raw_parts(handle.clone(), n);
        fma_probe::launch(
            client,
            count_cubes,
            dim,
            arg(&inputs[0]),
            arg(&inputs[1]),
            arg(&inputs[2]),
            arg(&outputs[0]),
            arg(&outputs[1]),
            arg(&outputs[2]),
        );
    }
    let [plain, fused, laundered] = outputs;
    Ok((
        read_f32(client, plain)?,
        read_f32(client, fused)?,
        read_f32(client, laundered)?,
    ))
}

/// Runs [`q4_k_style`] on `client`; each input slice has one entry per output.
pub fn run_q4_k_style(
    client: &Client,
    d: &[u32],
    dmin: &[u32],
    sc: &[u32],
    m: &[u32],
    q: &[u32],
) -> Result<Vec<f32>, String> {
    let n = d.len();
    if [dmin.len(), sc.len(), m.len(), q.len()]
        .iter()
        .any(|&len| len != n)
        || n == 0
    {
        return Err("inputs of different lengths".to_string());
    }
    let inputs = [d, dmin, sc, m, q].map(|values| client.create_from_slice(&u32_bytes(values)));
    let out = client.empty(n * 4);
    let (count_cubes, dim) = cube_count(client, n);
    // SAFETY: every buffer was created above with `n` 4-byte values.
    unsafe {
        let arg = |handle: &Handle| BufferArg::from_raw_parts(handle.clone(), n);
        q4_k_style::launch(
            client,
            count_cubes,
            dim,
            arg(&inputs[0]),
            arg(&inputs[1]),
            arg(&inputs[2]),
            arg(&inputs[3]),
            arg(&inputs[4]),
            arg(&out),
        );
    }
    read_f32(client, out)
}

/// Allocates a buffer of `bytes` bytes (a multiple of 4) on `client`, binds it in a kernel that
/// writes and reads its first and last word, and returns what the kernel read: `[first, last,
/// words / 1024]`.
pub fn touch_buffer(client: &Client, bytes: usize) -> Result<[u32; 3], String> {
    if bytes < 4 || !bytes.is_multiple_of(4) {
        return Err(format!("{bytes} is not a positive multiple of 4"));
    }
    let words = bytes / 4;
    let buffer = client.empty(bytes);
    let out = client.empty(12);
    // SAFETY: `buffer` was allocated with `words` words and `out` with 3.
    unsafe {
        touch_ends::launch(
            client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(1),
            BufferArg::from_raw_parts(buffer.clone(), words),
            BufferArg::from_raw_parts(out.clone(), 3),
        );
    }
    let bytes = client.read_one(out).map_err(|err| format!("{err:?}"))?;
    drop(buffer);
    let word = |i: usize| {
        u32::from_le_bytes([
            bytes[4 * i],
            bytes[4 * i + 1],
            bytes[4 * i + 2],
            bytes[4 * i + 3],
        ])
    };
    if bytes.len() < 12 {
        return Err("short read".to_string());
    }
    Ok([word(0), word(1), word(2)])
}

/// The device a kernel on `client` runs on, for messages.
pub fn device_name(device: DeviceId, client: &Client) -> String {
    format!("{device} ({})", client.properties().identity.name.trim())
}
