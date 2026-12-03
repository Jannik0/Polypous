//! Half-precision conversions: the exact f16 decode of quantization.md §2.2 (`h(x)`), and the
//! single rounding of an `f32` result to `f16` or `bf16` (round to nearest, ties to even) for the
//! `f16`/`bf16` compute dtypes (§4).

/// Decodes the IEEE binary16 bits `bits` to `f32`, exactly: every f16 value (subnormals, signed
/// zeros, infinities) is an `f32` value. A NaN decodes to a quiet NaN with the payload shifted
/// up (any NaN matches any NaN, §6).
pub(crate) fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1f);
    let man = u32::from(bits & 0x3ff);
    let magnitude = match exp {
        0 => {
            // Zero or subnormal: man · 2^-24, exact in f32 (`man` < 2^10).
            let magnitude = (man as f32) * POW2_M24;
            return if sign != 0 { -magnitude } else { magnitude };
        }
        0x1f => 0x7f80_0000 | (man << 13) | if man != 0 { 0x0040_0000 } else { 0 },
        _ => ((exp + 127 - 15) << 23) | (man << 13),
    };
    f32::from_bits(sign | magnitude)
}

/// `2^-24`, the smallest f16 subnormal.
const POW2_M24: f32 = f32::from_bits(0x3380_0000);

/// Reads the little-endian f16 at `bytes[at], bytes[at + 1]` and decodes it (`h(x)`).
#[inline]
pub(crate) fn h<const N: usize>(bytes: &[u8; N], at: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([bytes[at], bytes[at + 1]]))
}

/// Rounds `value` to the nearest IEEE binary16 value, ties to even, and returns its bits.
/// Overflow gives ±infinity, a NaN gives a quiet NaN of the same sign.
pub(crate) fn f32_to_f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let man = bits & 0x7f_ffff;
    if exp == 0xff {
        return if man == 0 {
            sign | 0x7c00
        } else {
            sign | 0x7e00 | (man >> 13) as u16
        };
    }
    // The f16 biased exponent of a normal result.
    let e = exp - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    if e <= 0 {
        // Subnormal (or zero) f16: k · 2^-24 with k = m · 2^(exp − 126), m the 24-bit
        // significand. f32 subnormals (exp 0) are far below half of 2^-24 and round to zero.
        if exp == 0 {
            return sign;
        }
        let shift = (14 - e) as u32; // ≥ 14
        if shift > 24 {
            return sign; // below half of the smallest subnormal
        }
        let m = man | 0x80_0000;
        return sign | round_shift(m, shift) as u16;
    }
    // Normal: the carry of the rounding may move into the exponent, up to infinity; both are
    // correct results.
    let k = ((e as u32) << 10) | (man >> 13);
    let rest = man & 0x1fff;
    let k = if rest > 0x1000 || (rest == 0x1000 && k & 1 == 1) {
        k + 1
    } else {
        k
    };
    sign | k as u16
}

/// `m >> shift`, rounded to nearest, ties to even (`1 ≤ shift ≤ 24`, `m < 2^24`).
fn round_shift(m: u32, shift: u32) -> u32 {
    let k = m >> shift;
    let rest = m & ((1 << shift) - 1);
    let half = 1 << (shift - 1);
    if rest > half || (rest == half && k & 1 == 1) {
        k + 1
    } else {
        k
    }
}

/// Rounds `value` to the nearest bfloat16 value, ties to even, and returns its bits. Overflow
/// gives ±infinity, a NaN gives a quiet NaN of the same sign.
pub(crate) fn f32_to_bf16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    if value.is_nan() {
        return ((bits >> 16) | 0x0040) as u16;
    }
    let rounding = 0x7fff + ((bits >> 16) & 1);
    (bits.wrapping_add(rounding) >> 16) as u16
}

/// Decodes bfloat16 bits to `f32` (exact: the upper half of an `f32`).
pub(crate) fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reference decode in f64 from the definition of binary16.
    fn f16_reference(bits: u16) -> f64 {
        let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
        let exp = i32::from((bits >> 10) & 0x1f);
        let man = f64::from(bits & 0x3ff);
        match exp {
            0 => sign * man * 2f64.powi(-24),
            0x1f if man == 0.0 => sign * f64::INFINITY,
            0x1f => f64::NAN,
            _ => sign * (1.0 + man / 1024.0) * 2f64.powi(exp - 15),
        }
    }

    #[test]
    fn f16_decode_is_exact_for_every_bit_pattern() {
        for bits in 0..=u16::MAX {
            let got = f16_to_f32(bits);
            let want = f16_reference(bits);
            if want.is_nan() {
                assert!(got.is_nan(), "{bits:#06x}");
            } else {
                assert_eq!(f64::from(got), want, "{bits:#06x}");
                assert_eq!(got.is_sign_negative(), bits & 0x8000 != 0, "{bits:#06x}");
            }
        }
    }

    #[test]
    fn f16_decode_known_values() {
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0x7bff), 65504.0);
        assert_eq!(f16_to_f32(0x0001).to_bits(), 0x3380_0000); // 2^-24
        assert_eq!(f16_to_f32(0x03ff).to_bits(), 0x387f_c000); // largest subnormal
        assert_eq!(f16_to_f32(0x0400).to_bits(), 0x3880_0000); // 2^-14
        assert_eq!(f16_to_f32(0x8000).to_bits(), 0x8000_0000);
        assert_eq!(f16_to_f32(0xfc00), f32::NEG_INFINITY);
        assert!(f16_to_f32(0x7c01).is_nan());
        assert!(f16_to_f32(0xfd00).is_nan());
    }

    /// Every finite f16 value round-trips, and every midpoint between neighbours (exact in f32)
    /// rounds to the even one, while the f32 values just beside it round to the nearer one.
    #[test]
    fn f16_rounding_round_trips_and_ties_to_even() {
        for bits in 0..=u16::MAX {
            let value = f16_to_f32(bits);
            if value.is_nan() {
                assert_eq!(f32_to_f16_bits(value) & 0x7e00, 0x7e00, "{bits:#06x}");
                continue;
            }
            assert_eq!(f32_to_f16_bits(value), bits, "{bits:#06x}");
            // Neighbours with the same sign; skip the top of the range and the zeros' boundary.
            let magnitude = bits & 0x7fff;
            if magnitude >= 0x7bff {
                continue;
            }
            let next = bits + 1;
            let mid = (f64::from(value) + f64::from(f16_to_f32(next))) / 2.0;
            let mid32 = mid as f32;
            assert_eq!(f64::from(mid32), mid, "midpoint of {bits:#06x} is exact");
            let even = if bits & 1 == 0 { bits } else { next };
            assert_eq!(f32_to_f16_bits(mid32), even, "tie above {bits:#06x}");
            let toward_zero = f32::from_bits(mid32.to_bits() - 1);
            let away = f32::from_bits(mid32.to_bits() + 1);
            assert_eq!(
                f32_to_f16_bits(toward_zero),
                bits,
                "below the tie of {bits:#06x}"
            );
            assert_eq!(f32_to_f16_bits(away), next, "above the tie of {bits:#06x}");
        }
        // Overflow and the largest finite value.
        assert_eq!(f32_to_f16_bits(65504.0), 0x7bff);
        assert_eq!(f32_to_f16_bits(65519.996), 0x7bff);
        assert_eq!(f32_to_f16_bits(65520.0), 0x7c00); // the tie rounds to even: infinity
        assert_eq!(f32_to_f16_bits(-1e10), 0xfc00);
        // Below half of the smallest subnormal: zero; exactly half: ties to even (zero).
        assert_eq!(f32_to_f16_bits(2f32.powi(-25)), 0x0000);
        assert_eq!(f32_to_f16_bits(-2f32.powi(-25) * 1.000_001), 0x8001);
        assert_eq!(f32_to_f16_bits(f32::from_bits(1)), 0x0000);
        assert_eq!(f32_to_f16_bits(-0.0), 0x8000);
    }

    #[test]
    fn bf16_rounding_round_trips_and_ties_to_even() {
        for bits in 0..=u16::MAX {
            let value = bf16_to_f32(bits);
            if value.is_nan() {
                assert!(bf16_to_f32(f32_to_bf16_bits(value)).is_nan(), "{bits:#06x}");
                continue;
            }
            assert_eq!(f32_to_bf16_bits(value), bits, "{bits:#06x}");
            if bits & 0x7fff >= 0x7f7f {
                continue;
            }
            let tie = f32::from_bits((u32::from(bits) << 16) | 0x8000);
            let even = if bits & 1 == 0 { bits } else { bits + 1 };
            assert_eq!(f32_to_bf16_bits(tie), even, "tie above {bits:#06x}");
            let below = f32::from_bits(tie.to_bits() - 1);
            let above = f32::from_bits(tie.to_bits() + 1);
            assert_eq!(f32_to_bf16_bits(below), bits);
            assert_eq!(f32_to_bf16_bits(above), bits + 1);
        }
        assert_eq!(f32_to_bf16_bits(f32::MAX), 0x7f80); // rounds up to infinity
    }
}
