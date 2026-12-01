//! Scalar CPU references (spike of #129): `Q8_0` dequantization in ggml's operation order, the
//! f16 scale decoding, a `Q4_K`-style expression, and `Q8_0` matrix-vector products in f64.
//!
//! Layout of a `Q8_0` block (quantization.md §2, ggml's `block_q8_0`): 2 bytes f16 scale `d`
//! (little-endian), then 32 × i8 quants. ggml's `dequantize_row_q8_0` computes
//! `y[i*32 + j] = x[i].qs[j] * d` with `d = GGML_FP16_TO_FP32(x[i].d)`: the i8 converted to f32,
//! times `d`, rounded once. The product of an 11-bit f16 significand and an 8-bit integer has at
//! most 19 significant bits, so it is exact in f32 and the result can't depend on how a device
//! rounds.

/// Elements per `Q8_0` block.
pub const QK8_0: usize = 32;
/// Bytes per `Q8_0` block.
pub const Q8_0_BLOCK_BYTES: usize = 34;

/// 2^-24, the value of the f16 subnormal unit.
const F16_SUBNORMAL_UNIT: f32 = 1.0 / 16_777_216.0;

/// f16 bits → f32, exactly (every f16 value is an f32 value). NaNs keep sign and payload; the
/// quiet bit is set, as x86 F16C (`vcvtph2ps`) and ggml's software conversion (a float
/// multiply) do, so a signaling-NaN scale gives the NaN ggml gives.
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exponent = u32::from((bits >> 10) & 0x1f);
    let mantissa = u32::from(bits & 0x3ff);
    match exponent {
        0 => {
            // Zero or subnormal: mantissa · 2^-24, exact (an integer below 2^10 times a power
            // of two).
            let magnitude = mantissa as f32 * F16_SUBNORMAL_UNIT;
            if sign != 0 { -magnitude } else { magnitude }
        }
        31 if mantissa == 0 => f32::from_bits(sign | 0x7f80_0000),
        31 => f32::from_bits(sign | 0x7fc0_0000 | (mantissa << 13)),
        _ => f32::from_bits(sign | ((exponent + 112) << 23) | (mantissa << 13)),
    }
}

/// Why a block buffer can't be read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayoutError(pub String);

impl std::fmt::Display for LayoutError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

/// The number of `Q8_0` blocks in `bytes`, or an error if it is not a whole number of blocks.
pub fn q8_0_blocks(bytes: usize) -> Result<usize, LayoutError> {
    if !bytes.is_multiple_of(Q8_0_BLOCK_BYTES) {
        return Err(LayoutError(format!(
            "{bytes} bytes are not a whole number of {Q8_0_BLOCK_BYTES}-byte Q8_0 blocks"
        )));
    }
    Ok(bytes / Q8_0_BLOCK_BYTES)
}

/// ggml's `dequantize_row_q8_0`: `blocks` (whole blocks) into `out` (32 values per block).
pub fn dequantize_row_q8_0(blocks: &[u8], out: &mut [f32]) -> Result<(), LayoutError> {
    let count = q8_0_blocks(blocks.len())?;
    if out.len() != count * QK8_0 {
        return Err(LayoutError(format!(
            "{count} Q8_0 blocks need {} outputs, got {}",
            count * QK8_0,
            out.len()
        )));
    }
    let blocks = blocks.as_chunks::<Q8_0_BLOCK_BYTES>().0;
    for (block, y) in blocks.iter().zip(out.as_chunks_mut::<QK8_0>().0) {
        let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        for (value, &q) in y.iter_mut().zip(&block[2..]) {
            *value = f32::from(q as i8) * d;
        }
    }
    Ok(())
}

/// `y = W x` with `W` the `rows × cols` `Q8_0` matrix in `blocks` (row-major, `cols / 32` blocks
/// per row), in f64 on the dequantized f32 weights: the reference of quantization.md §6
/// ("Dequantize → f64 matmul").
pub fn q8_0_matvec_f64(
    blocks: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
) -> Result<Vec<f64>, LayoutError> {
    check_matrix(blocks.len(), rows, cols, x.len())?;
    let row_bytes = cols / QK8_0 * Q8_0_BLOCK_BYTES;
    let mut weights = vec![0.0f32; cols];
    let mut out = Vec::with_capacity(rows);
    for row in blocks.chunks_exact(row_bytes) {
        dequantize_row_q8_0(row, &mut weights)?;
        out.push(
            weights
                .iter()
                .zip(x)
                .map(|(&w, &v)| f64::from(w) * f64::from(v))
                .sum(),
        );
    }
    Ok(out)
}

/// The scalar CPU `qmatvec` prototype: f32 accumulation, dequantized value by value from the
/// block bytes (`blocks` may point straight into a `flex` tensor's memory).
pub fn q8_0_matvec_f32(
    blocks: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
) -> Result<Vec<f32>, LayoutError> {
    check_matrix(blocks.len(), rows, cols, x.len())?;
    let row_bytes = cols / QK8_0 * Q8_0_BLOCK_BYTES;
    Ok(blocks
        .chunks_exact(row_bytes)
        .map(|row| {
            let mut acc = 0.0f32;
            let blocks = row.as_chunks::<Q8_0_BLOCK_BYTES>().0;
            for (block, xs) in blocks.iter().zip(x.as_chunks::<QK8_0>().0) {
                let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
                for (&q, &v) in block[2..].iter().zip(xs) {
                    acc += f32::from(q as i8) * d * v;
                }
            }
            acc
        })
        .collect())
}

fn check_matrix(bytes: usize, rows: usize, cols: usize, x: usize) -> Result<(), LayoutError> {
    if cols == 0 || !cols.is_multiple_of(QK8_0) {
        return Err(LayoutError(format!(
            "row length {cols} is not a positive multiple of {QK8_0}"
        )));
    }
    let expected = rows
        .checked_mul(cols / QK8_0)
        .and_then(|blocks| blocks.checked_mul(Q8_0_BLOCK_BYTES));
    if expected != Some(bytes) || x != cols {
        return Err(LayoutError(format!(
            "a {rows} × {cols} Q8_0 matrix with a {x}-vector doesn't fit {bytes} block bytes"
        )));
    }
    Ok(())
}

/// The `Q4_K` dequantization expression of ggml's `dequantize_row_q4_K`, in f32 with separate
/// rounding (Rust never contracts to FMA): `d1 = d · sc`, `m1 = dmin · m`, `y = d1 · q − m1`, with
/// `d`, `dmin` f16 scales, `sc`, `m` 6-bit sub-block scale and min, `q` a 4-bit quant.
pub fn q4_k_style(d_bits: u16, dmin_bits: u16, sc: u8, m: u8, q: u8) -> f32 {
    let d1 = f16_to_f32(d_bits) * f32::from(sc);
    let m1 = f16_to_f32(dmin_bits) * f32::from(m);
    d1 * f32::from(q) - m1
}

/// Appends one `Q8_0` block with scale bits `d_bits` and quants `qs`.
pub fn push_q8_0_block(out: &mut Vec<u8>, d_bits: u16, qs: &[i8; QK8_0]) {
    out.extend_from_slice(&d_bits.to_le_bytes());
    out.extend(qs.iter().map(|&q| q as u8));
}

/// Deterministic pseudo-random bytes (SplitMix64), for synthetic blocks and inputs.
pub struct SplitMix(pub u64);

impl SplitMix {
    /// The next 64 random bits.
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// A uniform value in `[-1, 1)` with 24 random bits.
    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32 / 16_777_216.0) * 2.0 - 1.0
    }
}

/// `count` random `Q8_0` blocks with finite, normal f16 scales of magnitude about 2^-10..2^-4
/// and quants over the whole i8 range.
pub fn random_q8_0_blocks(count: usize, seed: u64) -> Vec<u8> {
    let mut rng = SplitMix(seed);
    let mut out = Vec::with_capacity(count * Q8_0_BLOCK_BYTES);
    for _ in 0..count {
        let r = rng.next_u64();
        // sign random, exponent 5..=11 (2^-10..2^-4), mantissa random.
        let d_bits =
            (((r >> 63) as u16) << 15) | ((5 + (r % 7) as u16) << 10) | ((r >> 8) as u16 & 0x3ff);
        let mut qs = [0i8; QK8_0];
        for q in &mut qs {
            *q = rng.next_u64() as i8;
        }
        push_q8_0_block(&mut out, d_bits, &qs);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_decoding_matches_hand_computed_values() {
        let cases: [(u16, f32); 10] = [
            (0x3c00, 1.0),
            (0xc000, -2.0),
            (0x3555, 0.333_251_95), // 0x3555 = 1365/4096
            (0x7bff, 65504.0),
            (0x0400, 6.103_515_6e-5), // smallest normal, 2^-14
            (0x0001, 5.960_464_5e-8), // smallest subnormal, 2^-24
            (0x03ff, 6.097_555e-5),   // largest subnormal, 1023 · 2^-24
            (0x8001, -5.960_464_5e-8),
            (0x0000, 0.0),
            (0x7c00, f32::INFINITY),
        ];
        for (bits, expected) in cases {
            assert_eq!(
                f16_to_f32(bits).to_bits(),
                expected.to_bits(),
                "{bits:#06x}"
            );
        }
        assert_eq!(f16_to_f32(0x8000).to_bits(), (-0.0f32).to_bits());
        assert_eq!(f16_to_f32(0xfc00), f32::NEG_INFINITY);
        // NaNs: quiet NaN with the payload in the top mantissa bits; signaling NaNs are quieted.
        assert_eq!(f16_to_f32(0x7e00).to_bits(), 0x7fc0_0000);
        assert_eq!(f16_to_f32(0x7c01).to_bits(), 0x7fc0_2000);
        assert_eq!(f16_to_f32(0xfd00).to_bits(), 0xffe0_0000);
    }

    #[test]
    fn f16_decoding_is_exact_for_every_finite_value() {
        // Every finite f16 value, checked against an independent formula in f64.
        for bits in 0..=u16::MAX {
            let exponent = i32::from((bits >> 10) & 0x1f);
            if exponent == 31 {
                continue;
            }
            let mantissa = f64::from(bits & 0x3ff);
            let magnitude = if exponent == 0 {
                mantissa * 2f64.powi(-24)
            } else {
                (1.0 + mantissa / 1024.0) * 2f64.powi(exponent - 15)
            };
            let value = if bits >> 15 == 1 {
                -magnitude
            } else {
                magnitude
            };
            assert_eq!(f64::from(f16_to_f32(bits)), value, "{bits:#06x}");
        }
    }

    #[test]
    fn q8_0_dequantization_matches_hand_computed_blocks() {
        let mut blocks = Vec::new();
        let mut qs = [0i8; QK8_0];
        for (j, q) in qs.iter_mut().enumerate() {
            *q = j as i8 - 16;
        }
        qs[0] = -128;
        qs[31] = 127;
        push_q8_0_block(&mut blocks, 0x3800, &qs); // d = 0.5
        push_q8_0_block(&mut blocks, 0xb555, &qs); // d = -0.333251953125
        let mut out = vec![0.0; 64];
        dequantize_row_q8_0(&blocks, &mut out).expect("whole blocks");
        assert_eq!(out[0], -64.0);
        assert_eq!(out[1], -7.5);
        assert_eq!(out[16], 0.0);
        assert_eq!(out[31], 63.5);
        // -128 · -0.333251953125 = 42.65625 exactly (1365 · 2^-12 · 2^7).
        assert_eq!(out[32], 42.656_25);
        assert_eq!(out[32 + 31], 127.0 * -0.333_251_95);
        assert_eq!(out[32 + 17], -0.333_251_95);
    }

    #[test]
    fn q8_0_dequantization_edge_cases() {
        let mut qs = [0i8; QK8_0];
        qs[0] = -128;
        qs[1] = 127;
        qs[2] = -1;
        qs[3] = 0;
        let decode = |d_bits: u16| {
            let mut blocks = Vec::new();
            push_q8_0_block(&mut blocks, d_bits, &qs);
            let mut out = vec![0.0; 32];
            dequantize_row_q8_0(&blocks, &mut out).expect("whole block");
            out
        };
        // Zero scale: ±0 by the sign of q·d (ggml multiplies; -1 · +0 = -0).
        let out = decode(0x0000);
        assert_eq!(out[0].to_bits(), (-0.0f32).to_bits());
        assert_eq!(out[1].to_bits(), 0.0f32.to_bits());
        assert_eq!(out[2].to_bits(), (-0.0f32).to_bits());
        let out = decode(0x8000);
        assert_eq!(out[0].to_bits(), 0.0f32.to_bits());
        assert_eq!(out[1].to_bits(), (-0.0f32).to_bits());
        // Subnormal scale: exact multiples of 2^-24.
        let out = decode(0x0001);
        assert_eq!(out[0], -128.0 * 2f32.powi(-24));
        assert_eq!(out[1], 127.0 * 2f32.powi(-24));
        // Largest scale: -128 · 65504 = -8384512, exact.
        let out = decode(0x7bff);
        assert_eq!(out[0], -8_384_512.0);
        assert_eq!(out[1], 8_319_008.0);
        // inf: ±inf, and 0 · inf = NaN.
        let out = decode(0x7c00);
        assert_eq!(out[0], f32::NEG_INFINITY);
        assert_eq!(out[1], f32::INFINITY);
        assert!(out[3].is_nan());
        // NaN: NaN everywhere.
        let out = decode(0x7e00);
        assert!(out.iter().all(|v| v.is_nan()));
    }

    #[test]
    fn layout_errors_are_reported_not_panicked() {
        let mut out = vec![0.0; 32];
        assert!(dequantize_row_q8_0(&[0; 33], &mut out).is_err());
        assert!(dequantize_row_q8_0(&[0; 34], &mut out[..31]).is_err());
        assert!(q8_0_matvec_f64(&[0; 34], 1, 33, &[0.0; 33]).is_err());
        assert!(q8_0_matvec_f64(&[0; 34], 2, 32, &[0.0; 32]).is_err());
        assert!(q8_0_matvec_f32(&[0; 34], 1, 32, &[0.0; 31]).is_err());
        assert!(q8_0_matvec_f64(&[0; 34], usize::MAX, 32, &[0.0; 32]).is_err());
    }

    #[test]
    fn q8_0_matvec_references_agree() {
        let (rows, cols) = (8, 256);
        let blocks = random_q8_0_blocks(rows * cols / QK8_0, 7);
        let mut rng = SplitMix(9);
        let x: Vec<f32> = (0..cols).map(|_| rng.next_f32()).collect();
        let exact = q8_0_matvec_f64(&blocks, rows, cols, &x).expect("layout");
        let approx = q8_0_matvec_f32(&blocks, rows, cols, &x).expect("layout");
        for (e, a) in exact.iter().zip(&approx) {
            assert!(
                (f64::from(*a) - e).abs() <= 1e-3 * e.abs() + 1e-5,
                "{a} vs {e}"
            );
        }
    }

    #[test]
    fn q4_k_style_products_are_exact() {
        // d1 = d · sc (≤ 11 + 6 bits) and d1 · q (≤ 17 + 4 bits) are exact in f32, so only the
        // subtraction rounds and an FMA can't change the result: fma(d1, q, -m1) == d1·q - m1.
        let mut rng = SplitMix(3);
        for _ in 0..100_000 {
            let r = rng.next_u64();
            let d_bits = (r as u16) & 0x7bff;
            let dmin_bits = ((r >> 16) as u16) & 0x7bff;
            let (sc, m, q) = (
                (r >> 32) as u8 & 63,
                (r >> 40) as u8 & 63,
                (r >> 48) as u8 & 15,
            );
            let d1 = f16_to_f32(d_bits) * f32::from(sc);
            let m1 = f16_to_f32(dmin_bits) * f32::from(m);
            assert_eq!(
                f64::from(d1),
                f64::from(f16_to_f32(d_bits)) * f64::from(sc),
                "d·sc exact"
            );
            assert_eq!(f64::from(d1 * f32::from(q)), f64::from(d1) * f64::from(q));
            let separate = q4_k_style(d_bits, dmin_bits, sc, m, q);
            let fused = d1.mul_add(f32::from(q), -m1);
            assert_eq!(separate.to_bits(), fused.to_bits());
        }
    }
}
