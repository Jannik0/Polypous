//! Unit tests of `transformer.rs`: the error cases of testing-strategy.md §3.11 (none may panic),
//! argument checks, inference only, and the host-side table and mask. Results against the
//! reference functions are in `tests/reference_transformer.rs`; the in-place cache write is
//! checked there on every device (`cache_write_is_in_place`).

#![cfg(feature = "cpu")]

use super::*;
use crate::device::DeviceId;

fn data(dtype: DType, shape: &[u64], bytes: Vec<u8>) -> DynTensor {
    DynTensor::from_data(
        &TensorData::new(dtype, shape.to_vec(), bytes).unwrap(),
        DeviceId::Cpu,
    )
    .unwrap()
}

fn f32s(shape: &[u64], values: &[f32]) -> DynTensor {
    data(
        DType::F32,
        shape,
        values.iter().flat_map(|v| v.to_le_bytes()).collect(),
    )
}

/// A float tensor of `shape` with small distinct values.
fn ramp(dtype: DType, shape: &[u64]) -> DynTensor {
    let n: u64 = shape.iter().product();
    let values: Vec<f32> = (0..n).map(|i| ((i % 17) as f32 - 8.0) / 8.0).collect();
    f32s(shape, &values).cast(dtype).unwrap()
}

fn i64s(shape: &[u64], values: &[i64]) -> DynTensor {
    data(
        DType::I64,
        shape,
        values.iter().flat_map(|v| v.to_le_bytes()).collect(),
    )
}

fn i32s(shape: &[u64], values: &[i32]) -> DynTensor {
    data(
        DType::I32,
        shape,
        values.iter().flat_map(|v| v.to_le_bytes()).collect(),
    )
}

fn read_f32(t: &DynTensor) -> Vec<f32> {
    let data = t.clone().cast(DType::F32).unwrap().into_data().unwrap();
    data.bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| f32::from_le_bytes(b))
        .collect()
}

fn rope_options(rotary_dim: usize) -> RopeOptions {
    RopeOptions {
        style: RopeStyle::RotateHalf,
        theta: 10000.0,
        rotary_dim,
        scaling: RopeScaling::None,
    }
}

fn is_invalid_value(r: Result<DynTensor>) -> bool {
    matches!(r, Err(TensorError::InvalidValue { .. }))
}

// ---- rope ----

#[test]
fn positions_outside_the_range_are_invalid_values() {
    let x = ramp(DType::F32, &[1, 2, 3, 8]);
    let run = |p: DynTensor| x.clone().rope(&p, None, &rope_options(8));
    assert!(run(i64s(&[1, 3], &[0, 5, MAX_POSITION])).is_ok());
    for bad in [-1, MAX_POSITION + 1, i64::MAX, i64::MIN] {
        let err = run(i64s(&[1, 3], &[0, bad, 2]));
        assert!(
            matches!(&err, Err(TensorError::InvalidValue { reason, .. }) if reason.contains("[0, 1]")),
            "{bad}: {err:?}"
        );
    }
    assert!(is_invalid_value(run(i32s(&[1, 3], &[0, 1, -5]))));
    assert!(is_invalid_value(run(i32s(&[1, 3], &[i32::MIN, 1, 2]))));
    assert!(run(i32s(&[1, 3], &[0, 1, i32::MAX])).is_ok());
}

#[test]
fn freq_factors_values_are_checked_given_and_at_load() {
    let x = ramp(DType::F16, &[1, 1, 2, 8]);
    let positions = i64s(&[1, 2], &[0, 7]);
    let good = f32s(&[4], &[1.0, 2.0, 0.5, 8.0]);
    assert!(
        x.clone()
            .rope(&positions, Some(&good), &rope_options(8))
            .is_ok()
    );
    assert_eq!(good.read_freq_factors().unwrap(), [1.0, 2.0, 0.5, 8.0]);
    for bad in [0.0, -0.0, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let ff = f32s(&[4], &[1.0, 2.0, bad, 8.0]);
        // As a param given to a call.
        let err = x.clone().rope(&positions, Some(&ff), &rope_options(8));
        assert!(
            matches!(&err, Err(TensorError::InvalidValue { reason, .. }) if reason.contains("[2]")),
            "{bad}: {err:?}"
        );
        // At load (the runtime's check of a loaded weight).
        assert!(
            matches!(
                ff.read_freq_factors(),
                Err(TensorError::InvalidValue { .. })
            ),
            "{bad}"
        );
    }
    // f32 whatever x's dtype; [rotary_dim / 2]; only with scaling "none".
    let f16 = good.clone().cast(DType::F16).unwrap();
    assert!(matches!(
        x.clone().rope(&positions, Some(&f16), &rope_options(8)),
        Err(TensorError::DTypeMismatch { .. })
    ));
    assert!(matches!(
        f16.read_freq_factors(),
        Err(TensorError::DTypeMismatch { .. })
    ));
    assert!(matches!(
        x.clone().rope(&positions, Some(&good), &rope_options(6)),
        Err(TensorError::ShapeMismatch { .. })
    ));
    let linear = RopeOptions {
        scaling: RopeScaling::Linear { factor: 2.0 },
        ..rope_options(8)
    };
    assert!(matches!(
        x.rope(&positions, Some(&good), &linear),
        Err(TensorError::InvalidArgument { .. })
    ));
}

#[test]
fn rope_arguments_are_checked() {
    let x = ramp(DType::F32, &[2, 1, 3, 8]);
    let p = i64s(&[1, 3], &[0, 1, 2]);
    let bad = |x: DynTensor, p: &DynTensor, o: RopeOptions| x.rope(p, None, &o).unwrap_err();
    assert!(matches!(
        bad(ramp(DType::F32, &[2, 3, 8]), &p, rope_options(8)),
        TensorError::InvalidArgument { .. }
    ));
    assert!(matches!(
        bad(i64s(&[1, 1, 1, 2], &[1, 2]), &p, rope_options(2)),
        TensorError::UnsupportedOperation { .. }
    ));
    assert!(matches!(
        bad(x.clone(), &f32s(&[1, 3], &[0.0; 3]), rope_options(8)),
        TensorError::UnsupportedOperation { .. }
    ));
    // positions [pb, seq]: pb 1 or batch, seq equal.
    assert!(matches!(
        bad(x.clone(), &i64s(&[1, 2], &[0, 1]), rope_options(8)),
        TensorError::ShapeMismatch { .. }
    ));
    assert!(matches!(
        bad(x.clone(), &i64s(&[3, 3], &[0; 9]), rope_options(8)),
        TensorError::ShapeMismatch { .. }
    ));
    assert!(
        x.clone()
            .rope(&i64s(&[2, 3], &[0; 6]), None, &rope_options(8))
            .is_ok()
    );
    for r in [0, 3, 10] {
        assert!(matches!(
            bad(x.clone(), &p, rope_options(r)),
            TensorError::InvalidArgument { .. }
        ));
    }
    for theta in [0.0, -1.0, f64::INFINITY, f64::NAN] {
        let o = RopeOptions {
            theta,
            ..rope_options(8)
        };
        assert!(matches!(
            bad(x.clone(), &p, o),
            TensorError::InvalidArgument { .. }
        ));
    }
    let ntk_by_parts = |low: f64, high: f64, omp: u64| RopeOptions {
        scaling: RopeScaling::NtkByParts {
            factor: 8.0,
            low_freq_factor: low,
            high_freq_factor: high,
            original_max_position: omp,
        },
        ..rope_options(8)
    };
    assert!(
        x.clone()
            .rope(&p, None, &ntk_by_parts(1.0, 4.0, 64))
            .is_ok()
    );
    for o in [
        ntk_by_parts(4.0, 1.0, 64),
        ntk_by_parts(1.0, 4.0, 0),
        ntk_by_parts(0.0, 4.0, 64),
    ] {
        assert!(matches!(
            bad(x.clone(), &p, o),
            TensorError::InvalidArgument { .. }
        ));
    }
}

#[test]
fn pass_through_features_are_copied_bit_for_bit() {
    // NaN, -0 and a value that f32 → f16 → f32 would not change: the bits must survive.
    let bits: [u16; 4] = [0x7E01, 0x8000, 0x3C01, 0xFC00];
    let mut bytes = Vec::new();
    for t in 0..2 {
        for j in 0..8u16 {
            let v: u16 = if j >= 4 {
                bits[usize::from(j - 4)]
            } else {
                0x3C00 + j + t
            };
            bytes.extend(v.to_le_bytes());
        }
    }
    let x = data(DType::F16, &[1, 1, 2, 8], bytes.clone());
    let out = x
        .rope(&i64s(&[1, 2], &[3, 9]), None, &rope_options(4))
        .unwrap()
        .into_data()
        .unwrap();
    for t in 0..2 {
        for j in 4..8 {
            let k = (t * 8 + j) * 2;
            assert_eq!(out.bytes[k..k + 2], bytes[k..k + 2], "row {t} feature {j}");
        }
    }
}

#[test]
fn position_zero_is_the_identity_and_styles_agree() {
    // At position 0 every angle is 0: cos 1, sin 0, so the rotation returns x.
    let x = ramp(DType::F32, &[1, 2, 1, 8]);
    let out = x
        .clone()
        .rope(&i64s(&[1, 1], &[0]), None, &rope_options(8))
        .unwrap();
    assert_eq!(read_f32(&out), read_f32(&x));
    // Both styles rotate the pair of frequency 0 by the angle 5 · ω_0 = 5 (§3.4.1).
    let p = i64s(&[1, 1], &[5]);
    let v = read_f32(&x);
    let rotate_half = read_f32(&x.clone().rope(&p, None, &rope_options(8)).unwrap());
    let interleaved = RopeOptions {
        style: RopeStyle::Interleaved,
        ..rope_options(8)
    };
    let interleaved = read_f32(&x.rope(&p, None, &interleaved).unwrap());
    // interleaved: features 0 and 1.
    let (c, s) = (5f64.cos() as f32, 5f64.sin() as f32);
    let (a, b) = (v[0], v[1]);
    assert!((interleaved[0] - (a * c - b * s)).abs() < 1e-6);
    assert!((interleaved[1] - (b * c + a * s)).abs() < 1e-6);
    // and rotate_half rotates features 0 and 4 by the same angle.
    let (a, b) = (v[0], v[4]);
    assert!((rotate_half[0] - (a * c - b * s)).abs() < 1e-6);
    assert!((rotate_half[4] - (b * c + a * s)).abs() < 1e-6);
}

#[test]
fn frequencies_and_table() {
    // ntk_by_parts with Llama 3.1's parameters: 29 high, 6 medium and 29 low frequencies (§3.11).
    let options = RopeOptions {
        style: RopeStyle::RotateHalf,
        theta: 500000.0,
        rotary_dim: 128,
        scaling: RopeScaling::NtkByParts {
            factor: 8.0,
            low_freq_factor: 1.0,
            high_freq_factor: 4.0,
            original_max_position: 8192,
        },
    };
    let omega = rope_frequencies(&options, None);
    let plain = rope_frequencies(
        &RopeOptions {
            scaling: RopeScaling::None,
            ..options
        },
        None,
    );
    let high = omega.iter().zip(&plain).filter(|(w, p)| w == p).count();
    let low = omega
        .iter()
        .zip(&plain)
        .filter(|(w, p)| (**w - **p / 8.0).abs() <= 1e-18 * **p)
        .count();
    assert_eq!((high, 64 - high - low, low), (29, 6, 29));
    // freq_factors divide ω in f64.
    let ff = [2.0f32, 4.0, 0.5, 1.0];
    let with_ff = rope_frequencies(&rope_options(8), Some(&ff));
    let base = rope_frequencies(&rope_options(8), None);
    for i in 0..4 {
        assert_eq!(with_ff[i], base[i] / f64::from(ff[i]));
    }
    // The table: f64 angles rounded once, also at 2^31 − 1.
    let (cos, sin) = rope_table(&[MAX_POSITION], &[1.0]);
    let angle = MAX_POSITION as f64;
    assert_eq!((cos[0], sin[0]), (angle.cos() as f32, angle.sin() as f32));
}

// ---- attention ----

fn causal() -> AttentionOptions {
    AttentionOptions {
        mask: AttentionMask::Causal,
        scale: None,
        softcap: None,
    }
}

fn cache(past: i64, max_ctx: u64) -> KvCache {
    KvCache {
        k_cache: ramp(DType::F16, &[1, 2, max_ctx, 4]),
        v_cache: ramp(DType::F16, &[1, 2, max_ctx, 4]),
        past,
    }
}

fn qkv(seq: u64) -> (DynTensor, DynTensor, DynTensor) {
    (
        ramp(DType::F32, &[1, 4, seq, 4]),
        ramp(DType::F32, &[1, 2, seq, 4]),
        ramp(DType::F32, &[1, 2, seq, 4]),
    )
}

#[test]
fn past_is_checked_before_anything_is_written() {
    let (q, k, v) = qkv(3);
    for (past, max_ctx) in [(-1, 8), (6, 8), (i64::MAX, 8), (i64::MIN, 8), (0, 2)] {
        let c = cache(past, max_ctx);
        let before = read_f32(&c.k_cache);
        let kept = c.k_cache.clone();
        let err = q
            .clone()
            .attention(k.clone(), v.clone(), Some(c), &causal())
            .unwrap_err();
        assert!(
            matches!(&err, TensorError::InvalidValue { reason, .. }
                if reason.contains("`past`") && reason.contains("max_ctx")),
            "{past} {max_ctx}: {err:?}"
        );
        assert_eq!(read_f32(&kept), before, "the cache was written");
    }
    // The last fitting position.
    assert!(q.attention(k, v, Some(cache(5, 8)), &causal()).is_ok());
}

#[test]
fn cache_write_rounds_and_keeps_other_positions() {
    let (q, k, v) = qkv(2);
    let c = cache(3, 8);
    let before = read_f32(&c.k_cache);
    let new_k = read_f32(&k);
    let out = q.attention(k, v, Some(c), &causal()).unwrap();
    let (k_cache, _) = out.cache.unwrap();
    assert_eq!(k_cache.dtype(), DType::F16);
    let after = read_f32(&k_cache);
    for h in 0..2 {
        for pos in 0..8 {
            for d in 0..4 {
                let at = (h * 8 + pos) * 4 + d;
                let want = if (3..5).contains(&pos) {
                    new_k[(h * 2 + pos - 3) * 4 + d]
                } else {
                    before[at]
                };
                assert_eq!(after[at], want, "head {h} position {pos} dim {d}");
            }
        }
    }
}

#[test]
fn read_past_checks_dtype_and_shape() {
    assert_eq!(i64s(&[1], &[7]).read_past().unwrap(), 7);
    assert_eq!(i32s(&[1], &[-2]).read_past().unwrap(), -2);
    assert!(matches!(
        i64s(&[2], &[1, 2]).read_past(),
        Err(TensorError::ShapeMismatch { .. })
    ));
    assert!(matches!(
        f32s(&[1], &[1.0]).read_past(),
        Err(TensorError::UnsupportedOperation { .. })
    ));
}

#[test]
fn attention_arguments_are_checked() {
    let (q, k, v) = qkv(3);
    let bad =
        |q: DynTensor, k: DynTensor, v: DynTensor, c: Option<KvCache>, o: AttentionOptions| {
            q.attention(k, v, c, &o).unwrap_err()
        };
    // n_kv_heads must divide n_heads.
    assert!(matches!(
        bad(
            ramp(DType::F32, &[1, 3, 3, 4]),
            k.clone(),
            v.clone(),
            None,
            causal()
        ),
        TensorError::ShapeMismatch { .. }
    ));
    // Dtypes: k and v like q.
    assert!(matches!(
        bad(
            q.clone(),
            k.clone().cast(DType::F16).unwrap(),
            v.clone(),
            None,
            causal()
        ),
        TensorError::DTypeMismatch { .. }
    ));
    // Causal without the cache: kv_seq = seq; `none` allows another kv_seq.
    let (k5, v5) = (
        ramp(DType::F32, &[1, 2, 5, 4]),
        ramp(DType::F32, &[1, 2, 5, 4]),
    );
    assert!(matches!(
        bad(q.clone(), k5.clone(), v5.clone(), None, causal()),
        TensorError::ShapeMismatch { .. }
    ));
    let none = AttentionOptions {
        mask: AttentionMask::None,
        ..causal()
    };
    assert_eq!(
        q.clone()
            .attention(k5, v5, None, &none)
            .unwrap()
            .out
            .shape(),
        [1, 4, 3, 4]
    );
    // Cache shapes.
    let mut c = cache(0, 8);
    c.v_cache = ramp(DType::F16, &[1, 2, 7, 4]);
    assert!(matches!(
        bad(q.clone(), k.clone(), v.clone(), Some(c), causal()),
        TensorError::ShapeMismatch { .. }
    ));
    let mut c = cache(0, 8);
    c.k_cache = i64s(&[1, 2, 8, 4], &[0; 64]);
    assert!(matches!(
        bad(q.clone(), k.clone(), v.clone(), Some(c), causal()),
        TensorError::UnsupportedOperation { .. }
    ));
    // Attributes.
    for o in [
        AttentionOptions {
            mask: AttentionMask::Sliding { window: 0 },
            ..causal()
        },
        AttentionOptions {
            scale: Some(0.0),
            ..causal()
        },
        AttentionOptions {
            softcap: Some(f64::INFINITY),
            ..causal()
        },
        AttentionOptions {
            scale: Some(f64::NAN),
            ..causal()
        },
    ] {
        assert!(matches!(
            bad(q.clone(), k.clone(), v.clone(), None, o),
            TensorError::InvalidArgument { .. }
        ));
    }
}

#[test]
fn sliding_window_one_returns_each_rows_own_value() {
    // With window 1 every row attends only to itself, so out = V of the row's key/value head.
    let (q, k, v) = qkv(3);
    let o = AttentionOptions {
        mask: AttentionMask::Sliding { window: 1 },
        ..causal()
    };
    let out = read_f32(&q.attention(k, v.clone(), None, &o).unwrap().out);
    let v = read_f32(&v);
    for h in 0..4 {
        for i in 0..3 {
            for d in 0..4 {
                assert_eq!(out[(h * 3 + i) * 4 + d], v[((h / 2) * 3 + i) * 4 + d]);
            }
        }
    }
}

#[test]
fn tracked_inputs_are_refused() {
    let x = ramp(DType::F32, &[1, 1, 2, 4]);
    let p = i64s(&[1, 2], &[0, 1]);
    let ff = f32s(&[2], &[1.0, 2.0]);
    assert_eq!(
        x.clone()
            .require_grad()
            .unwrap()
            .rope(&p, None, &rope_options(4))
            .unwrap_err(),
        TensorError::InferenceOnly {
            op: "transformer.rope",
            input: "x"
        }
    );
    assert_eq!(
        x.rope(&p, Some(&ff.require_grad().unwrap()), &rope_options(4))
            .unwrap_err(),
        TensorError::InferenceOnly {
            op: "transformer.rope",
            input: "freq_factors"
        }
    );
    let (q, k, v) = qkv(2);
    assert!(matches!(
        q.clone().attention(
            k.clone(),
            v.clone().require_grad().unwrap(),
            None,
            &causal()
        ),
        Err(TensorError::InferenceOnly { input: "v", .. })
    ));
    let mut c = cache(0, 4);
    c.k_cache = c.k_cache.cast(DType::F32).unwrap().require_grad().unwrap();
    assert!(matches!(
        q.attention(k, v, Some(c), &causal()),
        Err(TensorError::InferenceOnly {
            input: "k_cache",
            ..
        })
    ));
}

#[test]
fn masks() {
    // seq 2 at index 3 (past 3), 5 keys.
    let causal = attention_mask(AttentionMask::Causal, 2, 5, 3).unwrap();
    assert_eq!(causal, [1, 1, 1, 1, 0, 1, 1, 1, 1, 1]);
    let sliding = attention_mask(AttentionMask::Sliding { window: 2 }, 2, 5, 3).unwrap();
    assert_eq!(sliding, [0, 0, 1, 1, 0, 0, 0, 0, 1, 1]);
    assert!(attention_mask(AttentionMask::None, 2, 5, 3).is_none());
}
