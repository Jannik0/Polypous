//! Dequantization of the native formats, element by element exactly as
//! `docs/specs/quantization.md` §2.3 writes it: products from left to right, integers converted
//! separately, no folded constants, no reordering (§2.4 says why the order is binding).
//!
//! Every index below is a constant or a loop counter bounded by the block layout of §2.1, so no
//! byte pattern can make one go out of range.

use crate::half::h;

/// `f(n)`: an integer converted to `f32` (exact: every integer here is below `2^24`).
#[inline]
fn f(n: i32) -> f32 {
    n as f32
}

/// `Q8_0`: `y[j] = f(qs[j]) · h(d)`.
pub(crate) fn q8_0(b: &[u8; 34], y: &mut [f32; 32]) {
    let d = h(b, 0);
    for (j, out) in y.iter_mut().enumerate() {
        *out = f(i32::from(b[2 + j] as i8)) * d;
    }
}

/// ggml's `get_scale_min_k4`: the 6-bit scale and min of sub-block `j` (0–7) of `Q4_K`/`Q5_K`.
#[inline]
pub(crate) fn scale_min(j: usize, s: &[u8; 12]) -> (i32, i32) {
    if j < 4 {
        (i32::from(s[j] & 63), i32::from(s[j + 4] & 63))
    } else {
        (
            i32::from((s[j + 4] & 15) | ((s[j - 4] >> 6) << 4)),
            i32::from((s[j + 4] >> 4) | ((s[j] >> 6) << 4)),
        )
    }
}

fn scales_of<const N: usize>(b: &[u8; N]) -> [u8; 12] {
    let mut s = [0u8; 12];
    s.copy_from_slice(&b[4..16]);
    s
}

/// `Q4_K` (§2.3).
pub(crate) fn q4_k(b: &[u8; 144], y: &mut [f32; 256]) {
    let d = h(b, 0);
    let dmin = h(b, 2);
    let s = scales_of(b);
    for p in 0..4 {
        let (sc_a, m_a) = scale_min(2 * p, &s);
        let (sc_b, m_b) = scale_min(2 * p + 1, &s);
        let d_a = d * f(sc_a);
        let m_a = dmin * f(m_a);
        let d_b = d * f(sc_b);
        let m_b = dmin * f(m_b);
        for l in 0..32 {
            let q = b[16 + 32 * p + l];
            y[64 * p + l] = (d_a * f(i32::from(q & 15))) - m_a;
            y[64 * p + 32 + l] = (d_b * f(i32::from(q >> 4))) - m_b;
        }
    }
}

/// `Q5_K` (§2.3): `Q4_K` with a fifth bit from `qh`, which comes before `qs`.
pub(crate) fn q5_k(b: &[u8; 176], y: &mut [f32; 256]) {
    let d = h(b, 0);
    let dmin = h(b, 2);
    let s = scales_of(b);
    for p in 0..4 {
        let (sc_a, m_a) = scale_min(2 * p, &s);
        let (sc_b, m_b) = scale_min(2 * p + 1, &s);
        let d_a = d * f(sc_a);
        let m_a = dmin * f(m_a);
        let d_b = d * f(sc_b);
        let m_b = dmin * f(m_b);
        for l in 0..32 {
            let q = b[48 + 32 * p + l];
            let qh = b[16 + l];
            let q_lo = i32::from(q & 15) + 16 * i32::from((qh >> (2 * p)) & 1);
            let q_hi = i32::from(q >> 4) + 16 * i32::from((qh >> (2 * p + 1)) & 1);
            y[64 * p + l] = (d_a * f(q_lo)) - m_a;
            y[64 * p + 32 + l] = (d_b * f(q_hi)) - m_b;
        }
    }
}

/// `Q6_K` (§2.3): two halves of 128 elements; `d` is the last field.
pub(crate) fn q6_k(b: &[u8; 210], y: &mut [f32; 256]) {
    let d = h(b, 208);
    for t in 0..2 {
        let ql = 64 * t; // L = ql[64t …], bytes 0–127
        let qh = 128 + 32 * t; // H = qh[32t …], bytes 128–191
        let sc = 192 + 8 * t; // S = scales[8t …], bytes 192–207, i8
        let scale = |k: usize| f(i32::from(b[sc + k] as i8));
        for l in 0..32 {
            let i = l / 16;
            let lo = b[ql + l];
            let hi = b[ql + l + 32];
            let hb = b[qh + l];
            let q1 = i32::from((lo & 15) | ((hb & 3) << 4)) - 32;
            let q2 = i32::from((hi & 15) | (((hb >> 2) & 3) << 4)) - 32;
            let q3 = i32::from((lo >> 4) | (((hb >> 4) & 3) << 4)) - 32;
            let q4 = i32::from((hi >> 4) | (((hb >> 6) & 3) << 4)) - 32;
            y[128 * t + l] = (d * scale(i)) * f(q1);
            y[128 * t + 32 + l] = (d * scale(i + 2)) * f(q2);
            y[128 * t + 64 + l] = (d * scale(i + 4)) * f(q3);
            y[128 * t + 96 + l] = (d * scale(i + 6)) * f(q4);
        }
    }
}
