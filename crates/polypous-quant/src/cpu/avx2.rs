//! The AVX2 + FMA CPU kernels (`docs/specs/quantization.md` §5.2, "SIMD"; owner decision D9).
//!
//! - **Detection.** [`Token::get`] checks `avx2` and `fma` once per process; a [`Token`] exists
//!   only if both are present, and every safe entry point here takes one. So the
//!   `#[target_feature(enable = "avx2,fma")]` functions are only ever called on a CPU that has
//!   the features.
//! - **Dequantization** gives the scalar kernel's bits (§2.3, §2.4): the same `f32` operations
//!   in the same order, eight lanes at a time. The integers are extracted and converted exactly
//!   (`vpmovzxbd`/`vpmovsxbd`, `vcvtdq2ps`); the f16 scales are decoded by the scalar exact
//!   decode (`crate::half`, a few per block, so no F16C); the per-sub-block factors
//!   (`h(d) · f(sc)`, `h(dmin) · f(m)`) are the scalar kernel's own products. The one fused
//!   operation is `Q4_K`/`Q5_K`'s `fmsub(d_a, f(q), m_a)`, which §2.4 shows equals
//!   `(d_a · f(q)) − m_a`: the product is exact, so rounding once after the subtraction is the
//!   scalar kernel's one rounding, including signed zeros, infinities and NaNs.
//! - **Dot products** accumulate in four eight-lane `f32` accumulators (lane `l` of accumulator
//!   `j` takes the terms `k ≡ 8j + l (mod 32)`, with `vfmadd`), then sum them in a fixed order
//!   ([`finish`]). `qmatvec` (per block) and `qmatmul` (per panel row) run the same sequence of
//!   operations per output element, so they give the same bits; the order is free (§5.2) and
//!   within §6's tolerance.
//! - **`unsafe`** is limited to this module (`#[allow(unsafe_code)]` on the module): the calls
//!   into the target-feature functions (sound because of the token) and the unaligned loads and
//!   stores, each from a fixed-size array reference, so the bytes read or written are in bounds
//!   by type. Block data has no alignment (formats.md §2.6), so every load is unaligned.

use std::arch::x86_64::{
    __m128i, __m256, __m256i, _mm_add_ps, _mm_add_ss, _mm_cvtss_f32, _mm_loadl_epi64,
    _mm_movehl_ps, _mm_shuffle_ps, _mm256_add_epi32, _mm256_add_ps, _mm256_and_si256,
    _mm256_castps256_ps128, _mm256_cvtepi8_epi32, _mm256_cvtepi32_ps, _mm256_cvtepu8_epi32,
    _mm256_extractf128_ps, _mm256_fmadd_ps, _mm256_fmsub_ps, _mm256_loadu_ps, _mm256_mul_ps,
    _mm256_or_si256, _mm256_set1_epi32, _mm256_set1_ps, _mm256_setzero_ps, _mm256_slli_epi32,
    _mm256_srli_epi32, _mm256_srlv_epi32, _mm256_storeu_ps, _mm256_sub_epi32,
};
use std::sync::OnceLock;

use crate::block_type::QuantFormat;
use crate::dequant::{MAX_NATIVE_BLOCK, scale_min};
use crate::half::h;

/// Proof that this CPU has AVX2 and FMA: only [`Token::get`] makes one, after detecting both.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Token(());

impl Token {
    /// The token, if this CPU reports `avx2` and `fma`; detected once per process.
    pub(crate) fn get() -> Option<Token> {
        static DETECTED: OnceLock<bool> = OnceLock::new();
        let detected = *DETECTED.get_or_init(|| {
            std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
        });
        detected.then_some(Token(()))
    }
}

/// Dequantizes `bytes`, whole blocks of `format`, into `out` (`block_size` values per block),
/// with the scalar kernel's bits. Returns `false`, writing nothing, on other lengths.
pub(crate) fn dequantize(_: Token, format: QuantFormat, bytes: &[u8], out: &mut [f32]) -> bool {
    // SAFETY: a `Token` exists only after `avx2` and `fma` were detected on this CPU.
    unsafe { dequantize_impl(format, bytes, out) }
}

/// `qmatvec` on whole rows (`crate::cpu::Engine::matvec_rows`): `bytes` holds `out_t.len() / n`
/// rows of `k` elements of `format`; `out_t[r · n + i]` becomes row `r` · row `i` of `x`.
/// Returns `false`, writing nothing, on inconsistent lengths.
pub(crate) fn matvec_rows(
    _: Token,
    format: QuantFormat,
    bytes: &[u8],
    (n, k): (usize, usize),
    x: &[f32],
    out_t: &mut [f32],
) -> bool {
    let size = format.block_size();
    if n == 0
        || !k.is_multiple_of(size)
        || !out_t.len().is_multiple_of(n)
        || n.checked_mul(k) != Some(x.len())
        || (out_t.len() / n).checked_mul(k / size * format.block_bytes()) != Some(bytes.len())
    {
        return false;
    }
    // SAFETY: a `Token` exists only after `avx2` and `fma` were detected; the lengths
    // `matvec_impl` relies on were checked above.
    unsafe { matvec_impl(format, bytes, n, k, x, out_t) }
}

/// The dot products of a dequantized panel (`out_t.len() / n` rows of `k` values) with the `n`
/// rows of `x`, in [`matvec_rows`]'s order. Returns `false`, writing nothing, on inconsistent
/// lengths (`k` must be a multiple of 32, as every native row length is).
pub(crate) fn dots(
    _: Token,
    panel: &[f32],
    (n, k): (usize, usize),
    x: &[f32],
    out_t: &mut [f32],
) -> bool {
    if n == 0
        || k == 0
        || !k.is_multiple_of(32)
        || !out_t.len().is_multiple_of(n)
        || n.checked_mul(k) != Some(x.len())
        || (out_t.len() / n).checked_mul(k) != Some(panel.len())
    {
        return false;
    }
    // SAFETY: a `Token` exists only after `avx2` and `fma` were detected; lengths checked above.
    unsafe { dots_impl(panel, n, k, x, out_t) };
    true
}

// ---------------------------------------------------------------------------------------------
// Loads and stores
// ---------------------------------------------------------------------------------------------

/// Eight bytes, zero-extended to eight `i32` lanes.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn u8x8(bytes: &[u8; 8]) -> __m256i {
    _mm256_cvtepu8_epi32(load8(bytes))
}

/// Eight bytes read as `i8`, sign-extended to eight `i32` lanes.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn i8x8(bytes: &[u8; 8]) -> __m256i {
    _mm256_cvtepi8_epi32(load8(bytes))
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn load8(bytes: &[u8; 8]) -> __m128i {
    // SAFETY: `bytes` is 8 readable bytes and `_mm_loadl_epi64` reads exactly 8, unaligned.
    unsafe { _mm_loadl_epi64(bytes.as_ptr().cast()) }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn load_f32(values: &[f32; 8]) -> __m256 {
    // SAFETY: `values` is 32 readable bytes and `_mm256_loadu_ps` reads exactly 32, unaligned.
    unsafe { _mm256_loadu_ps(values.as_ptr()) }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn store_f32(out: &mut [f32; 8], v: __m256) {
    // SAFETY: `out` is 32 writable bytes and `_mm256_storeu_ps` writes exactly 32, unaligned.
    unsafe { _mm256_storeu_ps(out.as_mut_ptr(), v) }
}

/// `f(n)` for eight `i32` lanes: exact, every integer here is below `2^24`.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn f(v: __m256i) -> __m256 {
    _mm256_cvtepi32_ps(v)
}

// ---------------------------------------------------------------------------------------------
// Dequantization (§2.3, in §2.3's order)
// ---------------------------------------------------------------------------------------------

/// Runs a block function over whole blocks; `false`, writing nothing, on other lengths.
macro_rules! per_block {
    ($bytes:expr, $out:expr, $s:literal, $b:literal, $block:ident) => {{
        let (blocks, rest) = $bytes.as_chunks::<$s>();
        let (outs, out_rest) = $out.as_chunks_mut::<$b>();
        if !rest.is_empty() || !out_rest.is_empty() || blocks.len() != outs.len() {
            return false;
        }
        for (block, out) in blocks.iter().zip(outs) {
            $block(block, out);
        }
        true
    }};
}

#[target_feature(enable = "avx2,fma")]
fn dequantize_impl(format: QuantFormat, bytes: &[u8], out: &mut [f32]) -> bool {
    match format {
        QuantFormat::Q8_0 => per_block!(bytes, out, 34, 32, q8_0),
        QuantFormat::Q4_K => per_block!(bytes, out, 144, 256, q4_k),
        QuantFormat::Q5_K => per_block!(bytes, out, 176, 256, q5_k),
        QuantFormat::Q6_K => per_block!(bytes, out, 210, 256, q6_k),
    }
}

/// One block of `format` (exactly `block_bytes` bytes) into `out[..block_size]`.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn dequantize_block(format: QuantFormat, block: &[u8], out: &mut [f32; MAX_NATIVE_BLOCK]) -> bool {
    match format {
        QuantFormat::Q8_0 => match (
            <&[u8; 34]>::try_from(block).ok(),
            out.first_chunk_mut::<32>(),
        ) {
            (Some(block), Some(out)) => q8_0(block, out),
            _ => return false,
        },
        QuantFormat::Q4_K => match <&[u8; 144]>::try_from(block).ok() {
            Some(block) => q4_k(block, out),
            None => return false,
        },
        QuantFormat::Q5_K => match <&[u8; 176]>::try_from(block).ok() {
            Some(block) => q5_k(block, out),
            None => return false,
        },
        QuantFormat::Q6_K => match <&[u8; 210]>::try_from(block).ok() {
            Some(block) => q6_k(block, out),
            None => return false,
        },
    }
    true
}

/// `Q8_0`: `y[j] = f(qs[j]) · h(d)`.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn q8_0(b: &[u8; 34], y: &mut [f32; 32]) {
    let d = _mm256_set1_ps(h(b, 0));
    let (qs, _) = b[2..].as_chunks::<8>();
    let (ys, _) = y.as_chunks_mut::<8>();
    for (q, y) in qs.iter().zip(ys) {
        store_f32(y, _mm256_mul_ps(f(i8x8(q)), d));
    }
}

/// The sub-block factors of `Q4_K`/`Q5_K` pair `p`, as the scalar kernel computes them:
/// `(d_a, m_a, d_b, m_b)` broadcast to eight lanes.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn pair_factors(d: f32, dmin: f32, s: &[u8; 12], p: usize) -> [__m256; 4] {
    let (sc_a, m_a) = scale_min(2 * p, s);
    let (sc_b, m_b) = scale_min(2 * p + 1, s);
    [
        _mm256_set1_ps(d * sc_a as f32),
        _mm256_set1_ps(dmin * m_a as f32),
        _mm256_set1_ps(d * sc_b as f32),
        _mm256_set1_ps(dmin * m_b as f32),
    ]
}

/// The packed scales of a `Q4_K`/`Q5_K` block (bytes 4–15).
#[inline]
fn scales<const N: usize>(b: &[u8; N]) -> [u8; 12] {
    let mut s = [0u8; 12];
    s.copy_from_slice(&b[4..16]);
    s
}

/// `Q4_K` (§2.3): `y = fmsub(d_a, f(q), m_a)`, equal to `(d_a · f(q)) − m_a` (§2.4).
#[inline]
#[target_feature(enable = "avx2,fma")]
fn q4_k(b: &[u8; 144], y: &mut [f32; 256]) {
    let (d, dmin, s) = (h(b, 0), h(b, 2), scales(b));
    let (qs, _) = b[16..].as_chunks::<8>(); // 16 groups of 8 bytes
    let (ys, _) = y.as_chunks_mut::<8>(); // 32 groups of 8 values
    let low = _mm256_set1_epi32(15);
    for p in 0..4 {
        let [d_a, m_a, d_b, m_b] = pair_factors(d, dmin, &s, p);
        for g in 0..4 {
            // Elements l = 8g … 8g + 7 of sub-blocks 2p (low nibbles) and 2p + 1 (high).
            let q = u8x8(&qs[4 * p + g]);
            let lo = f(_mm256_and_si256(q, low));
            let hi = f(_mm256_srli_epi32::<4>(q));
            store_f32(&mut ys[8 * p + g], _mm256_fmsub_ps(d_a, lo, m_a));
            store_f32(&mut ys[8 * p + 4 + g], _mm256_fmsub_ps(d_b, hi, m_b));
        }
    }
}

/// `Q5_K` (§2.3): `Q4_K` with the fifth bit of element `l` of sub-block `j` in bit `j` of
/// `qh[l]`.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn q5_k(b: &[u8; 176], y: &mut [f32; 256]) {
    let (d, dmin, s) = (h(b, 0), h(b, 2), scales(b));
    let (qh, _) = b[16..48].as_chunks::<8>(); // 4 groups
    let (qs, _) = b[48..].as_chunks::<8>(); // 16 groups
    let (ys, _) = y.as_chunks_mut::<8>();
    let (low, one) = (_mm256_set1_epi32(15), _mm256_set1_epi32(1));
    for p in 0..4 {
        let [d_a, m_a, d_b, m_b] = pair_factors(d, dmin, &s, p);
        let shift_a = _mm256_set1_epi32(2 * p as i32);
        let shift_b = _mm256_set1_epi32(2 * p as i32 + 1);
        for g in 0..4 {
            let q = u8x8(&qs[4 * p + g]);
            let hb = u8x8(&qh[g]);
            let high_a =
                _mm256_slli_epi32::<4>(_mm256_and_si256(_mm256_srlv_epi32(hb, shift_a), one));
            let high_b =
                _mm256_slli_epi32::<4>(_mm256_and_si256(_mm256_srlv_epi32(hb, shift_b), one));
            let q_lo = f(_mm256_add_epi32(_mm256_and_si256(q, low), high_a));
            let q_hi = f(_mm256_add_epi32(_mm256_srli_epi32::<4>(q), high_b));
            store_f32(&mut ys[8 * p + g], _mm256_fmsub_ps(d_a, q_lo, m_a));
            store_f32(&mut ys[8 * p + 4 + g], _mm256_fmsub_ps(d_b, q_hi, m_b));
        }
    }
}

/// `Q6_K` (§2.3): `y = (h(d) · f(S)) · f(q)`, the scale product computed as the scalar kernel
/// does, then one multiplication per lane.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn q6_k(b: &[u8; 210], y: &mut [f32; 256]) {
    let d = h(b, 208);
    let (ys, _) = y.as_chunks_mut::<8>();
    let (low, three, bias) = (
        _mm256_set1_epi32(15),
        _mm256_set1_epi32(3),
        _mm256_set1_epi32(32),
    );
    for t in 0..2 {
        let (ls, _) = b[64 * t..64 * t + 64].as_chunks::<8>(); // L: 8 groups
        let (hs, _) = b[128 + 32 * t..160 + 32 * t].as_chunks::<8>(); // H: 4 groups
        let scale = |k: usize| _mm256_set1_ps(d * f32::from(b[192 + 8 * t + k] as i8));
        for g in 0..4 {
            let i = g / 2; // l / 16 for l = 8g … 8g + 7
            let lo = u8x8(&ls[g]); // L[l]
            let hi = u8x8(&ls[4 + g]); // L[l + 32]
            let hb = u8x8(&hs[g]); // H[l]
            let bits = |v: __m256i| _mm256_slli_epi32::<4>(_mm256_and_si256(v, three));
            let q1 = _mm256_or_si256(_mm256_and_si256(lo, low), bits(hb));
            let q2 = _mm256_or_si256(_mm256_and_si256(hi, low), bits(_mm256_srli_epi32::<2>(hb)));
            let q3 = _mm256_or_si256(_mm256_srli_epi32::<4>(lo), bits(_mm256_srli_epi32::<4>(hb)));
            let q4 = _mm256_or_si256(_mm256_srli_epi32::<4>(hi), bits(_mm256_srli_epi32::<6>(hb)));
            let out = [(q1, 0), (q2, 4), (q3, 8), (q4, 12)];
            for (j, (q, at)) in out.into_iter().enumerate() {
                let q = f(_mm256_sub_epi32(q, bias));
                store_f32(&mut ys[16 * t + at + g], _mm256_mul_ps(scale(i + 2 * j), q));
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Dot products
// ---------------------------------------------------------------------------------------------

/// Four eight-lane accumulators of one output element.
type Acc = [__m256; 4];

/// Adds the terms `w[k] · x[k]` to `acc`, 32 at a time (`w` and `x` of the same length, a
/// multiple of 32; the caller checks).
#[inline]
#[target_feature(enable = "avx2,fma")]
fn accumulate(acc: &mut Acc, w: &[f32], x: &[f32]) {
    let (w, _) = w.as_chunks::<32>();
    let (x, _) = x.as_chunks::<32>();
    for (w, x) in w.iter().zip(x) {
        let (w, _) = w.as_chunks::<8>();
        let (x, _) = x.as_chunks::<8>();
        for j in 0..4 {
            acc[j] = _mm256_fmadd_ps(load_f32(&w[j]), load_f32(&x[j]), acc[j]);
        }
    }
}

/// The sum of the accumulators' 32 lanes, in a fixed order.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn finish(acc: &Acc) -> f32 {
    let s = _mm256_add_ps(_mm256_add_ps(acc[0], acc[1]), _mm256_add_ps(acc[2], acc[3]));
    let q = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps::<1>(s));
    let q = _mm_add_ps(q, _mm_movehl_ps(q, q));
    _mm_cvtss_f32(_mm_add_ss(q, _mm_shuffle_ps::<0b01>(q, q)))
}

/// Rows of `x` per pass over a weight row in `qmatvec`: each pass dequantizes the row's blocks
/// once for up to this many rows of `x`.
const X_ROWS: usize = 4;

/// The `qmatvec` rows; lengths checked by [`matvec_rows`].
#[target_feature(enable = "avx2,fma")]
fn matvec_impl(
    format: QuantFormat,
    bytes: &[u8],
    n: usize,
    k: usize,
    x: &[f32],
    out_t: &mut [f32],
) -> bool {
    let size = format.block_size();
    let row_bytes = k / size * format.block_bytes();
    let mut block = [0f32; MAX_NATIVE_BLOCK];
    for (row, outs) in bytes.chunks_exact(row_bytes).zip(out_t.chunks_exact_mut(n)) {
        for (i0, outs) in (0..n).step_by(X_ROWS).zip(outs.chunks_mut(X_ROWS)) {
            let mut acc = [[_mm256_setzero_ps(); 4]; X_ROWS];
            for (b, bytes) in row.chunks_exact(format.block_bytes()).enumerate() {
                if !dequantize_block(format, bytes, &mut block) {
                    return false;
                }
                let w = &block[..size];
                for (g, acc) in acc.iter_mut().enumerate().take(outs.len()) {
                    accumulate(acc, w, &x[(i0 + g) * k + b * size..][..size]);
                }
            }
            for (out, acc) in outs.iter_mut().zip(&acc) {
                *out = finish(acc);
            }
        }
    }
    true
}

/// Rows of `x` per block of the panel's dot products: the block stays in cache while every row
/// of the panel passes over it.
const X_BLOCK: usize = 16;

/// The panel's dot products; lengths checked by [`dots`].
#[target_feature(enable = "avx2,fma")]
fn dots_impl(panel: &[f32], n: usize, k: usize, x: &[f32], out_t: &mut [f32]) {
    for (i0, xs) in (0..n).step_by(X_BLOCK).zip(x.chunks(X_BLOCK * k)) {
        for (w, outs) in panel.chunks_exact(k).zip(out_t.chunks_exact_mut(n)) {
            for (out, x) in outs[i0..].iter_mut().zip(xs.chunks_exact(k)) {
                let mut acc = [_mm256_setzero_ps(); 4];
                accumulate(&mut acc, w, x);
                *out = finish(&acc);
            }
        }
    }
}
