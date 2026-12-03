//! Dequantization of the fallback types (`docs/specs/quantization.md` §2.6): host only, scalar.
//!
//! The definition is gguf-py 0.19.0's `gguf.quants.dequantize`; these functions follow ggml's C
//! `dequantize_row_<type>` in `ggml/src/ggml-quants.c` at the reference commit `75bfc7d`, which
//! gives identical bits on every fallback type (§2.5), with the same `f32` operations in the same
//! order (Rust never contracts `a * b + c` into an FMA). The bit-exact fixtures of every type
//! (testing-strategy.md §3.12) are the test. The lookup tables are in [`crate::tables`].
//!
//! Every byte offset is a constant or a loop counter bounded by the block layout, and every
//! table index is masked to the table's length, so no byte pattern can make an index go out of
//! range.

use crate::half::h;
use crate::tables::{
    IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KMASK_IQ2XS,
    KSIGNS_IQ2XS, KVALUES_FP4, KVALUES_IQ4NL,
};

/// An integer converted to `f32` (exact for every integer here).
#[inline]
fn f(n: i32) -> f32 {
    n as f32
}

#[inline]
fn u16_at<const N: usize>(b: &[u8; N], at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}

#[inline]
fn u32_at<const N: usize>(b: &[u8; N], at: usize) -> u32 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

/// `±1.0` for the sign bit `kmask` of `signs` (ggml: `signs & kmask ? -1.f : 1.f`).
#[inline]
fn sign(signs: u8, kmask: u8) -> f32 {
    if signs & kmask != 0 { -1.0 } else { 1.0 }
}

/// Byte `j` (0–7) of grid entry `entry` of a `u64` grid, as an unsigned value.
#[inline]
fn grid8(entry: u64, j: usize) -> i32 {
    i32::from(entry.to_le_bytes()[j & 7])
}

/// Byte `j` (0–3) of grid entry `entry` of a `u32` grid.
#[inline]
fn grid4(entry: u32, j: usize) -> i32 {
    i32::from(entry.to_le_bytes()[j & 3])
}

/// `Q4_0`: `d`, 16 bytes of nibbles; `y = (q − 8) · d`.
pub(crate) fn q4_0(b: &[u8; 18], y: &mut [f32; 32]) {
    let d = h(b, 0);
    for j in 0..16 {
        let q = b[2 + j];
        y[j] = f(i32::from(q & 0x0f) - 8) * d;
        y[j + 16] = f(i32::from(q >> 4) - 8) * d;
    }
}

/// `Q4_1`: `d`, `m`, 16 bytes of nibbles; `y = q · d + m`.
pub(crate) fn q4_1(b: &[u8; 20], y: &mut [f32; 32]) {
    let d = h(b, 0);
    let m = h(b, 2);
    for j in 0..16 {
        let q = b[4 + j];
        y[j] = f(i32::from(q & 0x0f)) * d + m;
        y[j + 16] = f(i32::from(q >> 4)) * d + m;
    }
}

/// The fifth bits of element `j` and `j + 16` of `Q5_0`/`Q5_1`, as `0x10` or 0.
#[inline]
fn q5_high(qh: u32, j: usize) -> (i32, i32) {
    (
        (((qh >> j) << 4) & 0x10) as i32,
        ((qh >> (j + 12)) & 0x10) as i32,
    )
}

/// `Q5_0`: `d`, `qh` (32 fifth bits), 16 bytes of nibbles; `y = (q − 16) · d`.
pub(crate) fn q5_0(b: &[u8; 22], y: &mut [f32; 32]) {
    let d = h(b, 0);
    let qh = u32_at(b, 2);
    for j in 0..16 {
        let q = b[6 + j];
        let (h0, h1) = q5_high(qh, j);
        y[j] = f((i32::from(q & 0x0f) | h0) - 16) * d;
        y[j + 16] = f((i32::from(q >> 4) | h1) - 16) * d;
    }
}

/// `Q5_1`: `d`, `m`, `qh`, 16 bytes of nibbles; `y = q · d + m`.
pub(crate) fn q5_1(b: &[u8; 24], y: &mut [f32; 32]) {
    let d = h(b, 0);
    let m = h(b, 2);
    let qh = u32_at(b, 4);
    for j in 0..16 {
        let q = b[8 + j];
        let (h0, h1) = q5_high(qh, j);
        y[j] = f(i32::from(q & 0x0f) | h0) * d + m;
        y[j + 16] = f(i32::from(q >> 4) | h1) * d + m;
    }
}

/// `Q2_K`: `scales[16]` (4-bit scale, 4-bit min), `qs[64]` (2-bit quants), `d`, `dmin`;
/// `y = (d · sc) · q − dmin · m` per 16 elements.
pub(crate) fn q2_k(b: &[u8; 84], y: &mut [f32; 256]) {
    let d = h(b, 80);
    let dmin = h(b, 82);
    let mut out = 0;
    for n in 0..2 {
        for k in 0..4 {
            let shift = 2 * k;
            for half in 0..2 {
                let sc = b[8 * n + 2 * k + half];
                let dl = d * f(i32::from(sc & 0x0f));
                let ml = dmin * f(i32::from(sc >> 4));
                for l in 0..16 {
                    let q = (b[16 + 32 * n + 16 * half + l] >> shift) & 3;
                    y[out] = dl * f(i32::from(q)) - ml;
                    out += 1;
                }
            }
        }
    }
}

/// `Q3_K`: `hmask[32]`, `qs[64]`, `scales[12]` (sixteen 6-bit scales), `d`;
/// `y = (d · (sc − 32)) · (q − (high bit ? 0 : 4))`.
pub(crate) fn q3_k(b: &[u8; 110], y: &mut [f32; 256]) {
    let d = h(b, 108);
    let s = |i: usize| b[96 + i];
    let mut scales = [0i32; 16];
    for (i, scale) in scales.iter_mut().enumerate() {
        let low = if i < 8 { s(i) & 0x0f } else { s(i - 8) >> 4 };
        let high = (s(8 + i % 4) >> (2 * (i / 4))) & 3;
        *scale = i32::from(low | (high << 4)) - 32;
    }
    let mut out = 0;
    for n in 0..2 {
        for k in 0..4 {
            let shift = 2 * k;
            let mask = 1u8 << (4 * n + k);
            for half in 0..2 {
                let dl = d * f(scales[8 * n + 2 * k + half]);
                for l in 0..16 {
                    let i = 16 * half + l;
                    let low = i32::from((b[32 + 32 * n + i] >> shift) & 3);
                    let high = if b[i] & mask != 0 { 0 } else { 4 };
                    y[out] = dl * f(low - high);
                    out += 1;
                }
            }
        }
    }
}

/// One ternary digit of `TQ1_0`: `((q · 3^n mod 256) · 3) >> 8`, minus 1.
#[inline]
fn tq1_digit(q: u8, pow3: u8) -> i32 {
    let q = q.wrapping_mul(pow3);
    i32::from((u16::from(q) * 3) >> 8) - 1
}

/// `TQ1_0`: `qs[48]` (five ternary digits per byte), `qh[4]` (four per byte), `d`.
pub(crate) fn tq1_0(b: &[u8; 54], y: &mut [f32; 256]) {
    const POW3: [u8; 5] = [1, 3, 9, 27, 81];
    let d = h(b, 52);
    let mut out = 0;
    for &pow3 in &POW3 {
        for &q in &b[..32] {
            y[out] = f(tq1_digit(q, pow3)) * d;
            out += 1;
        }
    }
    for &pow3 in &POW3 {
        for &q in &b[32..48] {
            y[out] = f(tq1_digit(q, pow3)) * d;
            out += 1;
        }
    }
    for &pow3 in &POW3[..4] {
        for &q in &b[48..52] {
            y[out] = f(tq1_digit(q, pow3)) * d;
            out += 1;
        }
    }
}

/// `TQ2_0`: `qs[64]` (four 2-bit digits per byte), `d`; `y = (q − 1) · d`.
pub(crate) fn tq2_0(b: &[u8; 66], y: &mut [f32; 256]) {
    let d = h(b, 64);
    let mut out = 0;
    for j in [0, 32] {
        for l in 0..4 {
            for m in 0..32 {
                let q = (b[j + m] >> (2 * l)) & 3;
                y[out] = f(i32::from(q) - 1) * d;
                out += 1;
            }
        }
    }
}

/// `IQ2_XXS`: `d`, then per 32 elements two `u32`: four grid indices, and four 7-bit sign
/// indices plus a 4-bit scale.
pub(crate) fn iq2_xxs(b: &[u8; 66], y: &mut [f32; 256]) {
    let d = h(b, 0);
    for ib in 0..8 {
        let at = 2 + 8 * ib;
        let aux1 = u32_at(b, at + 4);
        let db = d * (0.5 + (aux1 >> 28) as f32) * 0.25;
        for l in 0..4 {
            let grid = IQ2XXS_GRID[usize::from(b[at + l])];
            let signs = KSIGNS_IQ2XS[((aux1 >> (7 * l)) & 127) as usize];
            for j in 0..8 {
                y[32 * ib + 8 * l + j] = db * f(grid8(grid, j)) * sign(signs, KMASK_IQ2XS[j]);
            }
        }
    }
}

/// `IQ2_XS`: `d`, `qs` (32 `u16`: 9-bit grid index, 7-bit sign index), `scales[8]`.
pub(crate) fn iq2_xs(b: &[u8; 74], y: &mut [f32; 256]) {
    let d = h(b, 0);
    for ib in 0..8 {
        let sc = b[66 + ib];
        let db = [
            d * (0.5 + f(i32::from(sc & 0x0f))) * 0.25,
            d * (0.5 + f(i32::from(sc >> 4))) * 0.25,
        ];
        for l in 0..4 {
            let q = u16_at(b, 2 + 2 * (4 * ib + l));
            let grid = IQ2XS_GRID[usize::from(q & 511)];
            let signs = KSIGNS_IQ2XS[usize::from(q >> 9)];
            for j in 0..8 {
                y[32 * ib + 8 * l + j] =
                    db[l / 2] * f(grid8(grid, j)) * sign(signs, KMASK_IQ2XS[j]);
            }
        }
    }
}

/// `IQ2_S`: `d`, `qs[32]` (low grid index bits), `signs[32]`, `qh[8]` (high bits), `scales[8]`.
pub(crate) fn iq2_s(b: &[u8; 82], y: &mut [f32; 256]) {
    let d = h(b, 0);
    for ib in 0..8 {
        let sc = b[74 + ib];
        let db = [
            d * (0.5 + f(i32::from(sc & 0x0f))) * 0.25,
            d * (0.5 + f(i32::from(sc >> 4))) * 0.25,
        ];
        let qh = u32::from(b[66 + ib]);
        for l in 0..4 {
            let index = u32::from(b[2 + 4 * ib + l]) | ((qh << (8 - 2 * l)) & 0x300);
            let grid = IQ2S_GRID[index as usize];
            let signs = b[34 + 4 * ib + l];
            for j in 0..8 {
                y[32 * ib + 8 * l + j] =
                    db[l / 2] * f(grid8(grid, j)) * sign(signs, KMASK_IQ2XS[j]);
            }
        }
    }
}

/// `IQ3_XXS`: `d`, `qs[64]` (grid indices), then per 32 elements a `u32` of four 7-bit sign
/// indices and a 4-bit scale.
pub(crate) fn iq3_xxs(b: &[u8; 98], y: &mut [f32; 256]) {
    let d = h(b, 0);
    for ib in 0..8 {
        let aux = u32_at(b, 66 + 4 * ib);
        let db = d * (0.5 + (aux >> 28) as f32) * 0.5;
        for l in 0..4 {
            let signs = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
            let grid1 = IQ3XXS_GRID[usize::from(b[2 + 8 * ib + 2 * l])];
            let grid2 = IQ3XXS_GRID[usize::from(b[2 + 8 * ib + 2 * l + 1])];
            let out = 32 * ib + 8 * l;
            for j in 0..4 {
                y[out + j] = db * f(grid4(grid1, j)) * sign(signs, KMASK_IQ2XS[j]);
                y[out + j + 4] = db * f(grid4(grid2, j)) * sign(signs, KMASK_IQ2XS[j + 4]);
            }
        }
    }
}

/// `IQ3_S`: `d`, `qs[64]`, `qh[8]` (ninth index bits), `signs[32]`, `scales[4]`.
pub(crate) fn iq3_s(b: &[u8; 110], y: &mut [f32; 256]) {
    let d = h(b, 0);
    for pair in 0..4 {
        let sc = b[106 + pair];
        let dbs = [
            d * f(1 + 2 * i32::from(sc & 0x0f)),
            d * f(1 + 2 * i32::from(sc >> 4)),
        ];
        for (half, &db) in dbs.iter().enumerate() {
            let qs = 2 + 16 * pair + 8 * half;
            let qh = u32::from(b[66 + 2 * pair + half]);
            let signs = 74 + 8 * pair + 4 * half;
            for l in 0..4 {
                let i1 = u32::from(b[qs + 2 * l]) | ((qh << (8 - 2 * l)) & 256);
                let i2 = u32::from(b[qs + 2 * l + 1]) | ((qh << (7 - 2 * l)) & 256);
                let grid1 = IQ3S_GRID[i1 as usize];
                let grid2 = IQ3S_GRID[i2 as usize];
                let s = b[signs + l];
                let out = 64 * pair + 32 * half + 8 * l;
                for j in 0..4 {
                    y[out + j] = db * f(grid4(grid1, j)) * sign(s, KMASK_IQ2XS[j]);
                    y[out + j + 4] = db * f(grid4(grid2, j)) * sign(s, KMASK_IQ2XS[j + 4]);
                }
            }
        }
    }
}

/// ggml's `IQ1S_DELTA` (also `IQ1M_DELTA`).
const IQ1_DELTA: f32 = 0.125;

/// Byte `j` of an `iq1s_grid` entry, read as `i8` (−1, 0 or 1).
#[inline]
fn grid_i8(entry: u64, j: usize) -> f32 {
    f(i32::from(entry.to_le_bytes()[j & 7] as i8))
}

/// `IQ1_S`: `d`, `qs[32]` (low grid index bits), `qh` (8 `u16`: high index bits, a 3-bit scale,
/// the sign of the delta); `y = dl · (grid + delta)`.
pub(crate) fn iq1_s(b: &[u8; 50], y: &mut [f32; 256]) {
    let d = h(b, 0);
    for ib in 0..8 {
        let qh = u16_at(b, 34 + 2 * ib);
        let dl = d * f(2 * i32::from((qh >> 12) & 7) + 1);
        let delta = if qh & 0x8000 != 0 {
            -IQ1_DELTA
        } else {
            IQ1_DELTA
        };
        for l in 0..4 {
            let index = usize::from(b[2 + 4 * ib + l]) | (usize::from((qh >> (3 * l)) & 7) << 8);
            let grid = IQ1S_GRID[index];
            for j in 0..8 {
                y[32 * ib + 8 * l + j] = dl * (grid_i8(grid, j) + delta);
            }
        }
    }
}

/// `IQ1_M`: `qs[32]`, `qh[16]`, `scales[8]` (four `u16`: 3-bit sub-block scales, and the f16
/// super-block scale spread over their top nibbles).
pub(crate) fn iq1_m(b: &[u8; 56], y: &mut [f32; 256]) {
    let sc = [u16_at(b, 48), u16_at(b, 50), u16_at(b, 52), u16_at(b, 54)];
    let scale_bits =
        (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
    let d = crate::half::f16_to_f32(scale_bits);
    for ib in 0..8 {
        let s = sc[ib / 2];
        let shift = 6 * (ib % 2);
        let dl1 = d * f(2 * i32::from((s >> shift) & 7) + 1);
        let dl2 = d * f(2 * i32::from((s >> (shift + 3)) & 7) + 1);
        let qs = 4 * ib;
        let qh0 = usize::from(b[32 + 2 * ib]);
        let qh1 = usize::from(b[32 + 2 * ib + 1]);
        let index = [
            usize::from(b[qs]) | ((qh0 << 8) & 0x700),
            usize::from(b[qs + 1]) | ((qh0 << 4) & 0x700),
            usize::from(b[qs + 2]) | ((qh1 << 8) & 0x700),
            usize::from(b[qs + 3]) | ((qh1 << 4) & 0x700),
        ];
        let delta = |bits: usize, mask: usize| {
            if bits & mask != 0 {
                -IQ1_DELTA
            } else {
                IQ1_DELTA
            }
        };
        let deltas = [
            delta(qh0, 0x08),
            delta(qh0, 0x80),
            delta(qh1, 0x08),
            delta(qh1, 0x80),
        ];
        for l in 0..4 {
            let dl = if l < 2 { dl1 } else { dl2 };
            let grid = IQ1S_GRID[index[l]];
            for j in 0..8 {
                y[32 * ib + 8 * l + j] = dl * (grid_i8(grid, j) + deltas[l]);
            }
        }
    }
}

/// `IQ4_NL`: `d`, 16 bytes of 4-bit indices into `kvalues_iq4nl`; `y = d · kvalue`.
pub(crate) fn iq4_nl(b: &[u8; 18], y: &mut [f32; 32]) {
    let d = h(b, 0);
    for j in 0..16 {
        let q = b[2 + j];
        y[j] = d * f(i32::from(KVALUES_IQ4NL[usize::from(q & 0x0f)]));
        y[j + 16] = d * f(i32::from(KVALUES_IQ4NL[usize::from(q >> 4)]));
    }
}

/// `IQ4_XS`: `d`, `scales_h` (`u16`), `scales_l[4]`, `qs[128]`; `y = (d · (ls − 32)) · kvalue`.
pub(crate) fn iq4_xs(b: &[u8; 136], y: &mut [f32; 256]) {
    let d = h(b, 0);
    let scales_h = u16_at(b, 2);
    for ib in 0..8 {
        let low = (b[4 + ib / 2] >> (4 * (ib % 2))) & 0x0f;
        let high = ((scales_h >> (2 * ib)) & 3) as u8;
        let dl = d * f(i32::from(low | (high << 4)) - 32);
        for j in 0..16 {
            let q = b[8 + 16 * ib + j];
            y[32 * ib + j] = dl * f(i32::from(KVALUES_IQ4NL[usize::from(q & 0x0f)]));
            y[32 * ib + 16 + j] = dl * f(i32::from(KVALUES_IQ4NL[usize::from(q >> 4)]));
        }
    }
}

/// ggml's `ggml_e8m0_to_fp32_half`: `2^(e − 128)`. Exponents 0 and 1 give the `f32` subnormals
/// `2^-128` and `2^-127` (special-cased in ggml and gguf-py; quantization.md §2.6), 255 gives
/// `2^127` (no NaN).
pub(crate) fn e8m0_to_f32_half(e: u8) -> f32 {
    let bits = if e < 2 {
        0x0020_0000u32 << e
    } else {
        u32::from(e - 1) << 23
    };
    f32::from_bits(bits)
}

/// `MXFP4`: an E8M0 exponent, 16 bytes of 4-bit E2M1 codes (doubled values);
/// `y = kvalue · d` with `d = 2^(e − 128)`.
pub(crate) fn mxfp4(b: &[u8; 17], y: &mut [f32; 32]) {
    let d = e8m0_to_f32_half(b[0]);
    for j in 0..16 {
        let q = b[1 + j];
        y[j] = f(i32::from(KVALUES_FP4[usize::from(q & 0x0f)])) * d;
        y[j + 16] = f(i32::from(KVALUES_FP4[usize::from(q >> 4)])) * d;
    }
}

/// ggml's `ggml_ue4m3_to_fp32` (unsigned E4M3 with bias 7, times 0.5): `0` and `0x7f` give 0,
/// the top bit is ignored. Every result is exact in `f32`.
pub(crate) fn ue4m3_to_f32(x: u8) -> f32 {
    if x == 0 || x == 0x7f {
        return 0.0;
    }
    let exp = u32::from((x >> 3) & 0x0f);
    let man = i32::from(x & 0x07);
    if exp == 0 {
        // man · 2^-9 · 0.5 = man · 2^-10
        f(man) * f32::from_bits((127 - 10) << 23)
    } else {
        // (1 + man/8) · 2^(exp − 7) · 0.5 = (8 + man) · 2^(exp − 11)
        f(8 + man) * f32::from_bits((127 + exp - 11) << 23)
    }
}

/// `NVFP4`: four UE4M3 scales (one per 16 elements), 32 bytes of 4-bit E2M1 codes.
pub(crate) fn nvfp4(b: &[u8; 36], y: &mut [f32; 64]) {
    for s in 0..4 {
        let d = ue4m3_to_f32(b[s]);
        for j in 0..8 {
            let q = b[4 + 8 * s + j];
            y[16 * s + j] = f(i32::from(KVALUES_FP4[usize::from(q & 0x0f)])) * d;
            y[16 * s + 8 + j] = f(i32::from(KVALUES_FP4[usize::from(q >> 4)])) * d;
        }
    }
}
