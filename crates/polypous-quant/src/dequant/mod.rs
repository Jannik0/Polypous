//! Scalar dequantization of every [`BlockType`] into a caller-provided `f32` buffer
//! (`docs/specs/quantization.md` §2.3 for the native formats, §2.6 for the fallback types).

mod fallback;
mod native;

#[cfg(target_arch = "x86_64")]
pub(crate) use native::scale_min; // the AVX2 kernels' sub-block scales

use crate::block_type::{BlockType, QuantFormat};

/// Runs the block function `f` over whole blocks. Returns `false`, writing nothing, unless
/// `bytes` is whole blocks of `S` bytes and `out` holds exactly `B` values per block.
fn blocks<const S: usize, const B: usize>(
    bytes: &[u8],
    out: &mut [f32],
    f: fn(&[u8; S], &mut [f32; B]),
) -> bool {
    let (blocks, rest) = bytes.as_chunks::<S>();
    let (outs, out_rest) = out.as_chunks_mut::<B>();
    if !rest.is_empty() || !out_rest.is_empty() || blocks.len() != outs.len() {
        return false;
    }
    for (block, out) in blocks.iter().zip(outs) {
        f(block, out);
    }
    true
}

/// Dequantizes `bytes`, whole blocks of `ty`, into `out` (`ty.block_size()` values per block),
/// bit-exactly as §2.3/§2.6 define. Any byte pattern is valid input: NaN and infinite scales
/// propagate as IEEE 754 says (§2.4), nothing panics.
///
/// Returns `false`, writing nothing, if `bytes` is not whole blocks or `out` has the wrong length.
pub(crate) fn dequantize_into(ty: BlockType, bytes: &[u8], out: &mut [f32]) -> bool {
    match ty {
        BlockType::Q8_0 => blocks(bytes, out, native::q8_0),
        BlockType::Q4_K => blocks(bytes, out, native::q4_k),
        BlockType::Q5_K => blocks(bytes, out, native::q5_k),
        BlockType::Q6_K => blocks(bytes, out, native::q6_k),
        BlockType::Q4_0 => blocks(bytes, out, fallback::q4_0),
        BlockType::Q4_1 => blocks(bytes, out, fallback::q4_1),
        BlockType::Q5_0 => blocks(bytes, out, fallback::q5_0),
        BlockType::Q5_1 => blocks(bytes, out, fallback::q5_1),
        BlockType::Q2_K => blocks(bytes, out, fallback::q2_k),
        BlockType::Q3_K => blocks(bytes, out, fallback::q3_k),
        BlockType::IQ2_XXS => blocks(bytes, out, fallback::iq2_xxs),
        BlockType::IQ2_XS => blocks(bytes, out, fallback::iq2_xs),
        BlockType::IQ3_XXS => blocks(bytes, out, fallback::iq3_xxs),
        BlockType::IQ1_S => blocks(bytes, out, fallback::iq1_s),
        BlockType::IQ4_NL => blocks(bytes, out, fallback::iq4_nl),
        BlockType::IQ3_S => blocks(bytes, out, fallback::iq3_s),
        BlockType::IQ2_S => blocks(bytes, out, fallback::iq2_s),
        BlockType::IQ4_XS => blocks(bytes, out, fallback::iq4_xs),
        BlockType::IQ1_M => blocks(bytes, out, fallback::iq1_m),
        BlockType::TQ1_0 => blocks(bytes, out, fallback::tq1_0),
        BlockType::TQ2_0 => blocks(bytes, out, fallback::tq2_0),
        BlockType::MXFP4 => blocks(bytes, out, fallback::mxfp4),
        BlockType::NVFP4 => blocks(bytes, out, fallback::nvfp4),
    }
}

/// The largest block size of the native formats: the stack buffer of one dequantized block.
pub(crate) const MAX_NATIVE_BLOCK: usize = 256;

/// Dequantizes one block of a native format into `out[..format.block_size()]`. `block` must be
/// exactly one block; returns `false` otherwise (callers pass whole blocks of a checked row).
#[inline]
pub(crate) fn dequantize_native_block(
    format: QuantFormat,
    block: &[u8],
    out: &mut [f32; MAX_NATIVE_BLOCK],
) -> bool {
    let size = format.block_size();
    dequantize_into(format.block_type(), block, &mut out[..size])
}

#[cfg(test)]
mod tests;
