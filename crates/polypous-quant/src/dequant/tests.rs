//! Unit tests of the dequantizers. The bit-exact comparison with gguf-py on every type is the
//! fixture test (`tests/fixtures.rs`); these cover what the fixtures can't (MXFP4 subnormals,
//! quantization.md §2.6), hand-computed blocks, and arbitrary bytes.

use super::fallback::{e8m0_to_f32_half, ue4m3_to_f32};
use super::*;
use crate::test_support::SplitMix64;

fn dequant(ty: BlockType, bytes: &[u8]) -> Vec<f32> {
    let mut out = vec![0.0; bytes.len() / ty.block_bytes() * ty.block_size()];
    assert!(dequantize_into(ty, bytes, &mut out), "{ty}");
    out
}

/// MXFP4 with E8M0 exponents 0 and 1: scales `2^-128` and `2^-127`, so some outputs are `f32`
/// subnormals. ggml special-cases these exponents; a naive `f32::from_bits(e << 23)` would give
/// 0 and `2^-126` instead. The fixtures exclude these exponents (no subnormal fixtures), so this
/// test is their only coverage (#142).
///
/// The expected bits are written by hand: the codes 0–15 stand for the doubled E2M1 values
/// `0, 1, 2, 3, 4, 6, 8, 12, 0, −1, −2, −3, −4, −6, −8, −12` (ggml's `kvalues_mxfp4`), and the
/// value is `kvalue · 2^(e − 128)`:
/// - `e = 0`, scale `2^-128` = subnormal bits `0x0020_0000`: `1 → 2^-128` (`0x0020_0000`),
///   `2 → 2^-127` (`0x0040_0000`), `3 → 3·2^-128` (`0x0060_0000`), all subnormal;
///   `4 → 2^-126` (`0x0080_0000`, the smallest normal), `6 → 1.5·2^-126` (`0x00c0_0000`),
///   `8 → 2^-125` (`0x0100_0000`), `12 → 1.5·2^-125` (`0x0140_0000`).
/// - `e = 1`, scale `2^-127` = `0x0040_0000`: `1 → 2^-127` (`0x0040_0000`, subnormal),
///   `2 → 2^-126` (`0x0080_0000`), `3 → 1.5·2^-126` (`0x00c0_0000`), `4 → 2^-125`
///   (`0x0100_0000`), `6 → 1.5·2^-125` (`0x0140_0000`), `8 → 2^-124` (`0x0180_0000`),
///   `12 → 1.5·2^-124` (`0x01c0_0000`).
///
/// Negative codes have the sign bit (`0x8000_0000`) added; codes 0 and 8 give `+0.0`
/// (`0 · d` with a positive `d`).
#[test]
fn mxfp4_subnormal_scales_hand_computed() {
    const E0: [u32; 8] = [
        0x0000_0000,
        0x0020_0000,
        0x0040_0000,
        0x0060_0000,
        0x0080_0000,
        0x00c0_0000,
        0x0100_0000,
        0x0140_0000,
    ];
    const E1: [u32; 8] = [
        0x0000_0000,
        0x0040_0000,
        0x0080_0000,
        0x00c0_0000,
        0x0100_0000,
        0x0140_0000,
        0x0180_0000,
        0x01c0_0000,
    ];
    for (e, positive) in [(0u8, E0), (1u8, E1)] {
        // Byte j holds code j in its low nibble (elements 0–15) and code 15 − j in its high
        // nibble (elements 16–31), so every code appears in both halves of the block.
        let mut block = [0u8; 17];
        block[0] = e;
        for j in 0..16u8 {
            block[1 + usize::from(j)] = j | ((15 - j) << 4);
        }
        let got = dequant(BlockType::MXFP4, &block);
        let expected_code = |code: usize| -> u32 {
            if code == 8 {
                0 // kvalue 0 (not −0): +0.0
            } else if code < 8 {
                positive[code]
            } else {
                0x8000_0000 | positive[code - 8]
            }
        };
        for j in 0..16 {
            assert_eq!(got[j].to_bits(), expected_code(j), "e={e} code {j}");
            assert_eq!(
                got[16 + j].to_bits(),
                expected_code(15 - j),
                "e={e} code {}",
                15 - j
            );
        }
        let subnormals = got.iter().filter(|v| v.is_subnormal()).count();
        // Each code appears twice; e = 0: codes 1, 2, 3, 9, 10, 11; e = 1: codes 1 and 9.
        assert_eq!(subnormals, if e == 0 { 12 } else { 4 }, "e={e}");
    }
}

#[test]
fn e8m0_and_ue4m3_scales() {
    assert_eq!(e8m0_to_f32_half(0).to_bits(), 0x0020_0000);
    assert_eq!(e8m0_to_f32_half(1).to_bits(), 0x0040_0000);
    assert_eq!(e8m0_to_f32_half(2).to_bits(), 0x0080_0000); // 2^-126
    assert_eq!(e8m0_to_f32_half(128), 1.0);
    assert_eq!(e8m0_to_f32_half(127), 0.5);
    assert_eq!(e8m0_to_f32_half(255).to_bits(), 0x7f00_0000); // 2^127, finite
    // UE4M3 · 0.5, by hand: 0x38 is exp 7, man 0: 1.0 · 0.5; 0x01 is man 1 · 2^-9 · 0.5;
    // 0x7e is exp 15, man 6: 1.75 · 2^8 · 0.5 = 224; 0x7f and 0 are zero; the top bit is ignored.
    assert_eq!(ue4m3_to_f32(0x38), 0.5);
    assert_eq!(ue4m3_to_f32(0x01), 2f32.powi(-10));
    assert_eq!(ue4m3_to_f32(0x7e), 224.0);
    assert_eq!(ue4m3_to_f32(0x7f), 0.0);
    assert_eq!(ue4m3_to_f32(0x00), 0.0);
    assert_eq!(ue4m3_to_f32(0xb8), 0.5);
    assert_eq!(ue4m3_to_f32(0xff), 240.0);
}

/// A `Q8_0` and a `Q4_K` block computed by hand from §2.3's formulas.
#[test]
fn native_blocks_hand_computed() {
    // Q8_0, d = 0.5 (0x3800): y[j] = qs[j] · 0.5.
    let mut block = [0u8; 34];
    block[..2].copy_from_slice(&0x3800u16.to_le_bytes());
    for j in 0..32 {
        block[2 + j] = (j as i8 - 16) as u8;
    }
    let y = dequant(BlockType::Q8_0, &block);
    for (j, &v) in y.iter().enumerate() {
        assert_eq!(v, (j as f32 - 16.0) * 0.5);
    }

    // Q4_K, d = 2 (0x4000), dmin = 1 (0x3c00); sub-block 0 scale 3, min 5; sub-block 1 scale 1,
    // min 2; sub-block 4 scale 0b01_0110 = 22 (low 4 bits in byte 8, top 2 bits in byte 0),
    // min 0b10_0001 = 33 (low 4 bits in byte 8's high nibble, top 2 bits in byte 4). Quants:
    // qs[l] = l & 15 in the low nibble (sub-block 0), 15 − (l & 15) in the high one (sub-block 1).
    let mut block = [0u8; 144];
    block[..2].copy_from_slice(&0x4000u16.to_le_bytes());
    block[2..4].copy_from_slice(&0x3c00u16.to_le_bytes());
    let s = &mut block[4..16];
    s[0] = 3 | (0b01 << 6); // scale 0 = 3; top bits of scale 4
    s[1] = 1; // scale 1
    s[4] = 5 | (0b10 << 6); // min 0 = 5; top bits of min 4
    s[5] = 2; // min 1
    s[8] = 0b0110 | (0b0001 << 4); // scale 4 low bits, min 4 low bits
    for l in 0..32 {
        let lo = (l & 15) as u8;
        block[16 + l] = lo | ((15 - lo) << 4);
        block[16 + 64 + l] = lo; // pair 2: sub-block 4 (low nibbles), 5 (high nibbles, 0)
    }
    let y = dequant(BlockType::Q4_K, &block);
    for l in 0..32 {
        let q = (l & 15) as f32;
        assert_eq!(y[l], 2.0 * 3.0 * q - 5.0, "sub-block 0, {l}");
        assert_eq!(y[32 + l], 2.0 * 1.0 * (15.0 - q) - 2.0, "sub-block 1, {l}");
        assert_eq!(y[128 + l], 2.0 * 22.0 * q - 33.0, "sub-block 4, {l}");
        assert_eq!(y[160 + l], 0.0, "sub-block 5 (scale 0, min 0), {l}");
    }
}

/// §2.4: a zero `Q6_K` scale with a negative quant gives `−0` (the order is binding), and a
/// NaN or infinite `Q8_0` scale propagates.
#[test]
fn signed_zeros_and_special_scales() {
    let mut block = [0u8; 210];
    block[208..].copy_from_slice(&0x3c00u16.to_le_bytes()); // d = 1
    // Everything zero: scales 0, quants 0 − 32 = −32: (1 · 0) · −32 = −0.
    let y = dequant(BlockType::Q6_K, &block);
    assert!(y.iter().all(|v| v.to_bits() == 0x8000_0000));

    let mut block = [1u8; 34];
    block[..2].copy_from_slice(&0x7e00u16.to_le_bytes());
    assert!(dequant(BlockType::Q8_0, &block).iter().all(|v| v.is_nan()));
    block[..2].copy_from_slice(&0x7c00u16.to_le_bytes());
    block[2] = 0;
    block[3] = 0xff; // −1
    let y = dequant(BlockType::Q8_0, &block);
    assert!(y[0].is_nan()); // 0 · inf
    assert_eq!(y[1], f32::NEG_INFINITY);
    assert_eq!(y[2], f32::INFINITY);
}

#[test]
fn wrong_lengths_are_refused_without_writing() {
    for &ty in BlockType::ALL {
        let block = vec![0x55u8; ty.block_bytes()];
        let mut out = vec![7.0f32; ty.block_size()];
        // Bytes not whole blocks, output too short or too long.
        assert!(!dequantize_into(ty, &block[1..], &mut out), "{ty}");
        assert!(!dequantize_into(ty, &block, &mut out[1..]), "{ty}");
        let mut long = vec![7.0f32; ty.block_size() + 1];
        assert!(!dequantize_into(ty, &block, &mut long), "{ty}");
        assert!(out.iter().all(|&v| v == 7.0), "{ty}: nothing written");
        // Zero blocks into an empty output is fine.
        assert!(dequantize_into(ty, &[], &mut []), "{ty}");
    }
}

/// Fuzz-style (seeded, bounded): every type on random bytes, on blocks of all-zero and all-one
/// bytes, and with every f16 scale field set to special values, dequantizes without a panic,
/// and twice gives the same bits.
#[test]
fn any_bytes_dequantize_without_panic() {
    let mut rng = SplitMix64::new(0x5eed_0142);
    for &ty in BlockType::ALL {
        let size = ty.block_bytes();
        let blocks = 64;
        let mut bytes = vec![0u8; size * blocks];
        rng.fill(&mut bytes);
        bytes[..size].fill(0x00);
        bytes[size..2 * size].fill(0xff);
        // Special f16 patterns at every even offset of a few blocks (scales sit at different
        // offsets per type; this reaches all of them).
        let specials = [
            0x7c00u16, 0xfc00, 0x7e00, 0x7c01, 0xfd00, 0x8000, 0x0001, 0x7bff,
        ];
        for (k, &special) in specials.iter().enumerate() {
            let block = &mut bytes[(2 + k) * size..(3 + k) * size];
            for pair in block.as_chunks_mut::<2>().0 {
                pair.copy_from_slice(&special.to_le_bytes());
            }
        }
        let first = dequant(ty, &bytes);
        let second = dequant(ty, &bytes);
        assert_eq!(
            first.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            second.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "{ty}"
        );
    }
}
