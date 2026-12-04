//! The CubeCL kernels of `docs/specs/quantization.md` §5.1 for the native formats (ADR-0015
//! decisions 2 and 3).
//!
//! - **Block reads:** a chunk is bound as `u32` words; a byte is `(word >> 8·(i & 3)) & 0xff`
//!   (§3, "Words"). Byte positions are computed per block, `(b / 4)·S + (b % 4·S + off) / 4`
//!   words for byte `off` of block `b` (`S` the bytes per block), so no index overflows 32 bits
//!   for any chunk whose word count does (the launcher checks that).
//! - **f16 scales** are decoded from their bits with integer operations ([`f16_to_f32`]), exact
//!   for every value, subnormals and signed zeros included; a NaN decodes to a NaN.
//! - **Dequantization** ([`dequant_at`]) is §2.3's expressions in §2.3's order: products from left
//!   to right, the integers converted separately, no folded constants, no `f16` arithmetic. Every
//!   product is exact in `f32` (§2.4), so FMA contraction, which CubeCL's CUDA path and the
//!   NVIDIA and Intel Vulkan drivers apply (M3-1, M3-2) and lavapipe doesn't (M3-3), can't change
//!   a value: `fma(d_a, q, −m_a)` and `(d_a · q) − m_a` round the same exact product minus the
//!   same exact `m_a` once.
//! - **Accumulation** of `qmatvec` and `qmatmul` in `f32`, `k` ascending (§5.2's order; any
//!   order is allowed on GPUs, §5.1), `acc = acc + w_k · x_k`, which a GPU may contract into an
//!   FMA (covered by §6's tolerance).
//! - **f16/bf16** inputs are read as bits from `u32` words and decoded exactly; outputs are
//!   rounded once from `f32`, to nearest, ties to even, by integer operations ([`pack_half`]),
//!   so neither needs `shaderFloat16` or depends on a driver's conversion rounding.
//!
//! Every index is in range by construction: the launchers in `super` check the shapes, ids and
//! chunk sizes before launching, and each kernel guards its thread index against its count.

// CubeCL needs a variable initialized before a branch assigns it, which rustc's lint sees as a
// dead store.
#![allow(unused_assignments)]

use cubecl::prelude::*;

/// The native formats, as comptime kernel arguments.
pub(crate) const FORMAT_Q8_0: u32 = 0;
pub(crate) const FORMAT_Q4_K: u32 = 1;
pub(crate) const FORMAT_Q5_K: u32 = 2;
pub(crate) const FORMAT_Q6_K: u32 = 3;

/// The dtypes of `x` (read as bits) and of packed outputs, as comptime kernel arguments.
pub(crate) const DTYPE_F32: u32 = 0;
pub(crate) const DTYPE_F16: u32 = 1;
pub(crate) const DTYPE_BF16: u32 = 2;

/// `qmatmul`'s output tile: `TILE × TILE` outputs per cube, one per unit.
pub(crate) const TILE: u32 = 16;
/// `qmatmul`'s step along `k` (a divisor of every block size, so every `k` is whole steps).
const TILE_K: usize = 32;

/// Byte `off` of block `block` of a chunk of blocks of `size` bytes, as a `u32` in `0..=255`.
#[cube]
fn block_byte(words: &[u32], block: usize, off: usize, #[comptime] size: usize) -> u32 {
    let t = (block % 4) * size + off;
    let word = words[(block / 4) * size + t / 4];
    (word >> (u32::cast_from(t % 4) * 8)) & 0xff
}

/// The little-endian f16 at bytes `off`, `off + 1` of a block, as bits.
#[cube]
fn block_f16_bits(words: &[u32], block: usize, off: usize, #[comptime] size: usize) -> u32 {
    block_byte(words, block, off, size) | (block_byte(words, block, off + 1, size) << 8)
}

/// `h(x)` of §2.2: the f16 bits in the low 16 bits of `bits`, decoded exactly to `f32` (the
/// same rules as `crate::half::f16_to_f32`; a NaN is quieted).
#[cube]
pub(crate) fn f16_to_f32(bits: u32) -> f32 {
    let sign = ((bits >> 15) & 1) << 31;
    let exponent = (bits >> 10) & 0x1f;
    let mantissa = bits & 0x3ff;
    let mut out = f32::reinterpret(sign | ((exponent + 112) << 23) | (mantissa << 13));
    if exponent == 0 {
        // Zero or subnormal: mantissa · 2^-24, exact (`0x3380_0000` is 2^-24).
        let magnitude = f32::cast_from(mantissa) * f32::reinterpret(0x3380_0000u32);
        out = magnitude;
        if sign != 0 {
            out = -magnitude;
        }
    }
    if exponent == 31 {
        let mut special = sign | 0x7f80_0000 | (mantissa << 13);
        if mantissa != 0 {
            special |= 0x0040_0000;
        }
        out = f32::reinterpret(special);
    }
    out
}

/// The 6-bit scale and min of sub-block `j` (0–7) of `Q4_K`/`Q5_K` (ggml's `get_scale_min_k4`,
/// §2.3), from `scales[12]` at byte 4 of the block.
#[cube]
fn scale_min(words: &[u32], block: usize, j: usize, #[comptime] size: usize) -> (u32, u32) {
    let mut sc = 0u32;
    let mut m = 0u32;
    if j < 4 {
        sc = block_byte(words, block, 4 + j, size) & 63;
        m = block_byte(words, block, 8 + j, size) & 63;
    } else {
        let hi = block_byte(words, block, 8 + j, size);
        sc = (hi & 15) | ((block_byte(words, block, j, size) >> 6) << 4);
        m = (hi >> 4) | ((block_byte(words, block, j + 4, size) >> 6) << 4);
    }
    (sc, m)
}

/// Element `j` of block `block` of a chunk in `format`, dequantized exactly as §2.3 writes it.
#[cube]
pub(crate) fn dequant_at(words: &[u32], block: usize, j: usize, #[comptime] format: u32) -> f32 {
    let mut y = 0.0f32;
    if comptime![format == FORMAT_Q8_0] {
        // y[j] = f(qs[j]) · h(d)
        let d = f16_to_f32(block_f16_bits(words, block, 0, 34usize));
        let byte = i32::cast_from(block_byte(words, block, 2 + j, 34usize));
        let mut q = byte;
        if byte >= 128 {
            q = byte - 256;
        }
        y = f32::cast_from(q) * d;
    } else if comptime![format == FORMAT_Q4_K || format == FORMAT_Q5_K] {
        let size = comptime![if format == FORMAT_Q4_K {
            144usize
        } else {
            176usize
        }];
        // Sub-block `sub = 2p + hi` covers y[32·sub …]; l is the position in it.
        let p = j / 64;
        let hi = (j / 32) % 2;
        let l = j % 32;
        let sub = 2 * p + hi;
        let (sc, m) = scale_min(words, block, sub, size);
        let d = f16_to_f32(block_f16_bits(words, block, 0, size));
        let dmin = f16_to_f32(block_f16_bits(words, block, 2, size));
        let d_s = d * f32::cast_from(sc);
        let m_s = dmin * f32::cast_from(m);
        let qs_at = comptime![if format == FORMAT_Q4_K {
            16usize
        } else {
            48usize
        }];
        let byte = block_byte(words, block, qs_at + 32 * p + l, size);
        let mut q = byte & 15;
        if hi == 1 {
            q = byte >> 4;
        }
        if comptime![format == FORMAT_Q5_K] {
            // qh[l] holds the fifth bit of element l of every sub-block: bit `sub`.
            let qh = block_byte(words, block, 16 + l, size);
            q += 16 * ((qh >> u32::cast_from(sub)) & 1);
        }
        y = (d_s * f32::cast_from(q)) - m_s;
    } else {
        // Q6_K: halves t of 128 elements, four groups s of 32 in each.
        let t = j / 128;
        let r = j % 128;
        let s = r / 32;
        let l = r % 32;
        let i = l / 16;
        let d = f16_to_f32(block_f16_bits(words, block, 208, 210usize));
        let low = block_byte(words, block, 64 * t + l + 32 * (s % 2), 210usize);
        let mut nibble = low & 15;
        if s >= 2 {
            nibble = low >> 4;
        }
        let high = block_byte(words, block, 128 + 32 * t + l, 210usize);
        let q = i32::cast_from(nibble | (((high >> u32::cast_from(2 * s)) & 3) << 4)) - 32;
        let sc_byte = i32::cast_from(block_byte(words, block, 192 + 8 * t + i + 2 * s, 210usize));
        let mut sc = sc_byte;
        if sc_byte >= 128 {
            sc = sc_byte - 256;
        }
        y = (d * f32::cast_from(sc)) * f32::cast_from(q);
    }
    y
}

/// Element `k` of row `row` of a chunk: block `row · blocks_per_row + k / B`, element `k % B`.
#[cube]
fn weight_at(
    words: &[u32],
    row: usize,
    k: usize,
    blocks_per_row: usize,
    #[comptime] format: u32,
) -> f32 {
    let block_size = comptime![if format == FORMAT_Q8_0 {
        32usize
    } else {
        256usize
    }];
    dequant_at(
        words,
        row * blocks_per_row + k / block_size,
        k % block_size,
        format,
    )
}

/// Element `e` of `x`, an `f32`, `f16` or `bf16` buffer bound as `u32` words, as `f32` (exact).
#[cube]
fn x_at(x: &[u32], e: usize, #[comptime] dtype: u32) -> f32 {
    let mut value = 0.0f32;
    if comptime![dtype == DTYPE_F32] {
        value = f32::reinterpret(x[e]);
    } else {
        let bits = (x[e / 2] >> (u32::cast_from(e % 2) * 16)) & 0xffff;
        if comptime![dtype == DTYPE_F16] {
            value = f16_to_f32(bits);
        } else {
            value = f32::reinterpret(bits << 16);
        }
    }
    value
}

/// `dequantize` of one chunk: `out[out_offset + e]` for the chunk's `count = rows · row_len`
/// elements, one unit each.
#[cube(launch)]
pub(crate) fn dequantize_kernel(
    words: &[u32],
    out: &mut [f32],
    count: u32,
    row_len: u32,
    blocks_per_row: u32,
    out_offset: u32,
    #[comptime] format: u32,
) {
    let e = ABSOLUTE_POS;
    if e < count as usize {
        let row_len = row_len as usize;
        out[out_offset as usize + e] = weight_at(
            words,
            e / row_len,
            e % row_len,
            blocks_per_row as usize,
            format,
        );
    }
}

/// `qget_rows` of one chunk: `pairs` holds `(output row, chunk row)` for the ids in this chunk,
/// `count = pairs · row_len` units each write one element of an output row.
#[cube(launch)]
pub(crate) fn get_rows_kernel(
    words: &[u32],
    pairs: &[u32],
    out: &mut [f32],
    count: u32,
    row_len: u32,
    blocks_per_row: u32,
    #[comptime] format: u32,
) {
    let e = ABSOLUTE_POS;
    if e < count as usize {
        let row_len = row_len as usize;
        let pair = e / row_len;
        let k = e % row_len;
        let dest = pairs[2 * pair] as usize;
        let row = pairs[2 * pair + 1] as usize;
        out[dest * row_len + k] = weight_at(words, row, k, blocks_per_row as usize, format);
    }
}

/// The geometry of one `nn.linear` launch on one chunk: `x` rows `[x_row0, x_row0 + n)` of `k`
/// elements, the chunk's `chunk_rows` weight rows, which are the output columns
/// `[first_row, first_row + chunk_rows)` of `out_cols`. Output row `i` of the launch is row `i`
/// of `out` (a whole output, or a group of rows of it).
#[derive(CubeLaunch, CubeType, Clone, Copy)]
pub(crate) struct LinearDims {
    pub(crate) n: u32,
    pub(crate) k: u32,
    pub(crate) x_row0: u32,
    pub(crate) chunk_rows: u32,
    pub(crate) first_row: u32,
    pub(crate) out_cols: u32,
    pub(crate) blocks_per_row: u32,
}

/// `qmatvec` on one chunk: one unit per output element, `acc = acc + w_k · x_k` for `k`
/// ascending (§5.2's order), then the bias.
#[cube(launch)]
pub(crate) fn matvec_kernel(
    words: &[u32],
    x: &[u32],
    bias: &[f32],
    out: &mut [f32],
    dims: LinearDims,
    #[comptime] format: u32,
    #[comptime] x_dtype: u32,
    #[comptime] has_bias: bool,
) {
    let t = ABSOLUTE_POS;
    let rows = dims.chunk_rows as usize;
    let n = dims.n as usize;
    if t < n * rows {
        let i = t / rows;
        let r = t % rows;
        let k = dims.k as usize;
        let x_base = (dims.x_row0 as usize + i) * k;
        let per_row = dims.blocks_per_row as usize;
        let mut acc = 0.0f32;
        for kk in 0..k {
            acc += weight_at(words, r, kk, per_row, format) * x_at(x, x_base + kk, x_dtype);
        }
        let col = dims.first_row as usize + r;
        if has_bias {
            acc += bias[col];
        }
        out[i * dims.out_cols as usize + col] = acc;
    }
}

/// `qmatmul` on one chunk: cube `(tc, tn)` computes the `TILE × TILE` outputs of weight rows
/// `tc·TILE …` and `x` rows `tn·TILE …`. Per step of `TILE_K` along `k`, the units dequantize
/// the weight tile into shared memory as `f32` (§4: `f32` tiles for every compute dtype here)
/// and stage the `x` tile, then each accumulates its output, `k` ascending as in
/// [`matvec_kernel`]. Cube `c` of the launch is tile `c` (`tiles_c` tiles along the weight rows),
/// so the launch may spread its cubes over two dimensions.
#[cube(launch)]
pub(crate) fn matmul_kernel(
    words: &[u32],
    x: &[u32],
    bias: &[f32],
    out: &mut [f32],
    dims: LinearDims,
    tiles_c: u32,
    tiles: u32,
    #[comptime] format: u32,
    #[comptime] x_dtype: u32,
    #[comptime] has_bias: bool,
) {
    let tile = CUBE_POS_X as usize + CUBE_POS_Y as usize * CUBE_COUNT_X as usize;
    // The same for every unit of the cube: the whole cube leaves, so no barrier is skipped.
    if tile >= tiles as usize {
        terminate!();
    }
    let tile_size = comptime![TILE as usize];
    let units = comptime![(TILE * TILE) as usize];
    let tile_len = comptime![TILE as usize * TILE_K];
    let tc = tile % tiles_c as usize;
    let tn = tile / tiles_c as usize;
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let unit = ty * tile_size + tx;
    let rows = dims.chunk_rows as usize;
    let n = dims.n as usize;
    let k = dims.k as usize;
    let per_row = dims.blocks_per_row as usize;
    let x_row0 = dims.x_row0 as usize;

    let mut w_tile = Shared::<[f32]>::new_slice(tile_len);
    let mut x_tile = Shared::<[f32]>::new_slice(tile_len);
    let mut acc = 0.0f32;
    let steps = k / TILE_K;
    for step in 0..steps {
        let k0 = step * TILE_K;
        let mut e = unit;
        while e < tile_len {
            let r = e / TILE_K;
            let kk = k0 + e % TILE_K;
            let w_row = tc * tile_size + r;
            let mut w = 0.0f32;
            if w_row < rows {
                w = weight_at(words, w_row, kk, per_row, format);
            }
            w_tile[e] = w;
            let x_row = tn * tile_size + r;
            let mut v = 0.0f32;
            if x_row < n {
                v = x_at(x, (x_row0 + x_row) * k + kk, x_dtype);
            }
            x_tile[e] = v;
            e += units;
        }
        sync_cube();
        for kk in 0..TILE_K {
            acc += w_tile[tx * TILE_K + kk] * x_tile[ty * TILE_K + kk];
        }
        sync_cube();
    }
    let w_row = tc * tile_size + tx;
    let x_row = tn * tile_size + ty;
    if w_row < rows && x_row < n {
        let col = dims.first_row as usize + w_row;
        if has_bias {
            acc += bias[col];
        }
        out[x_row * dims.out_cols as usize + col] = acc;
    }
}

/// `value` rounded to the nearest f16, ties to even, as bits (the same rules as
/// `crate::half::f32_to_f16_bits`: overflow gives ±inf, a NaN a quiet NaN of the same sign).
#[cube]
pub(crate) fn f32_to_f16_bits(value: f32) -> u32 {
    let bits = u32::reinterpret(value);
    let sign = (bits >> 16) & 0x8000;
    let exp = (bits >> 23) & 0xff;
    let man = bits & 0x7f_ffff;
    let mut out = sign;
    if exp == 0xff {
        out = sign | 0x7c00;
        if man != 0 {
            out = sign | 0x7e00 | (man >> 13);
        }
    } else if exp >= 143 {
        // The f16 exponent exp − 112 is 31 or more: infinity.
        out = sign | 0x7c00;
    } else if exp <= 112 {
        // An f16 subnormal or zero: k · 2^-24 with k = m · 2^(exp − 126). f32 subnormals
        // (exp 0) and shifts above 24 round to zero (the sign kept in `out`).
        let shift = 126 - exp;
        if exp != 0 && shift <= 24 {
            let m = man | 0x80_0000;
            let k = m >> shift;
            let rest = m & ((1u32 << shift) - 1);
            let half = 1u32 << (shift - 1);
            let mut rounded = k;
            if rest > half || (rest == half && (k & 1) == 1) {
                rounded = k + 1;
            }
            out = sign | rounded;
        }
    } else {
        // Normal: the carry of the rounding may move into the exponent, up to infinity.
        let k = ((exp - 112) << 10) | (man >> 13);
        let rest = man & 0x1fff;
        let mut rounded = k;
        if rest > 0x1000 || (rest == 0x1000 && (k & 1) == 1) {
            rounded = k + 1;
        }
        out = sign | rounded;
    }
    out
}

/// `value` rounded to the nearest bf16, ties to even, as bits (`crate::half::f32_to_bf16_bits`).
#[cube]
pub(crate) fn f32_to_bf16_bits(value: f32) -> u32 {
    let bits = u32::reinterpret(value);
    let mut out = 0u32;
    if (bits & 0x7f80_0000) == 0x7f80_0000 && (bits & 0x7f_ffff) != 0 {
        out = ((bits >> 16) | 0x0040) & 0xffff;
    } else {
        out = (bits + 0x7fff + ((bits >> 16) & 1)) >> 16;
    }
    out
}

/// Rounds `count` `f32` values of `src` once to `f16` or `bf16` and packs them in pairs: word
/// `w` of the result, `dst[dst_offset + w]`, holds values `2w` (low half) and `2w + 1`.
/// `dst_offset` is in words; the caller keeps groups even, so no word is shared by two launches.
#[cube(launch)]
pub(crate) fn pack_half(
    src: &[f32],
    dst: &mut [u32],
    count: u32,
    dst_offset: u32,
    #[comptime] dtype: u32,
) {
    let w = ABSOLUTE_POS;
    let count = count as usize;
    if 2 * w < count {
        let mut lo = 0u32;
        let mut hi = 0u32;
        if comptime![dtype == DTYPE_F16] {
            lo = f32_to_f16_bits(src[2 * w]);
            if 2 * w + 1 < count {
                hi = f32_to_f16_bits(src[2 * w + 1]);
            }
        } else {
            lo = f32_to_bf16_bits(src[2 * w]);
            if 2 * w + 1 < count {
                hi = f32_to_bf16_bits(src[2 * w + 1]);
            }
        }
        dst[dst_offset as usize + w] = lo | (hi << 16);
    }
}

/// Test only (the M3-7 diagnostic): writes the first and last word of `buffer` and reads them
/// back into `out`, so a buffer that was allocated but can't be bound or written fails visibly.
/// `out` gets `[first, last, words / 1024]`.
#[cfg(test)]
#[cube(launch)]
pub(crate) fn touch_ends(buffer: &mut [u32], out: &mut [u32]) {
    if ABSOLUTE_POS == 0 {
        let last = buffer.len() - 1;
        buffer[0] = 0x1234_5678;
        buffer[last] = 0x9abc_def0;
        out[0] = buffer[0];
        out[1] = buffer[last];
        out[2] = u32::cast_from(buffer.len() / 1024);
    }
}

/// Test only: `h(x)` of every bits value in `bits` (the low 16 bits), and the f16 and bf16
/// rounding of every value in `values`, so the tests compare the kernel functions with
/// `crate::half` on every f16 bit pattern.
#[cfg(test)]
#[cube(launch)]
pub(crate) fn half_probe(
    bits: &[u32],
    decoded: &mut [f32],
    values: &[f32],
    to_f16: &mut [u32],
    to_bf16: &mut [u32],
) {
    let i = ABSOLUTE_POS;
    if i < bits.len() {
        decoded[i] = f16_to_f32(bits[i]);
    }
    if i < values.len() {
        to_f16[i] = f32_to_f16_bits(values[i]);
        to_bf16[i] = f32_to_bf16_bits(values[i]);
    }
}
