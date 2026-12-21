//! `transformer.rope` and `transformer.attention`: graph-ir.md §3.4 (M3), composed of existing
//! [`DynTensor`] ops (owner decision, PR 131). General rules: §3.1, with §3.1.2's KV cache
//! exception, §3.1.8's "`transformer` ops compute in `f32` in every dtype" and §3.1.11's
//! "Inference-only ops".
//!
//! # `rope` (§3.4.1)
//!
//! 1. **Checks first**, before anything runs: dtypes, ranks, shapes and devices of `x`,
//!    `positions` and `freq_factors`, the attributes, and no tracked input
//!    ([`TensorError::InferenceOnly`]). Then the **position values** are read to the host (one
//!    device sync) and checked against `[0, 2^31 − 1]`, and the `freq_factors` values against
//!    "finite and `> 0`" ([`TensorError::InvalidValue`], naming the first bad index). Nothing is
//!    uploaded or computed before these pass.
//! 2. **The table, on the host in `f64`:** `inv_i = 1 / theta^((2i) / R)`, the scaling (`none`
//!    with optional `freq_factors` divisors widened from `f32`, `linear`, `ntk_by_parts`), the
//!    angles `p · ω_i` and their `cos` and `sin`, each rounded once to `f32` (§3.4.1, steps 1–3).
//!    The table depends on the positions and attributes only; it is computed per call, with no
//!    global state (an f32 angle misses the f32 tolerance from about position 500 on, and Vulkan's
//!    `cos`/`sin` are defined only on `[−π, π]`, so it never runs on the device). It is uploaded
//!    as two `f32` tensors `[pb, 1, seq, R/2]` that broadcast over the batch (when `pb = 1`) and
//!    the heads.
//! 3. **The rotation, in `f32`:** `x[..., :R]` is cast to `f32` (exact), split into the pairs of
//!    the style (`rotate_half`: halves; `interleaved`: a `[…, R/2, 2]` reshape), rotated with
//!    separate `f32` multiplications and additions (a device may contract them into FMA, which the
//!    tolerance covers), put back in the style's order and rounded once to `x`'s dtype.
//! 4. **Pass-through:** `x[..., R:]` is concatenated unchanged in `x`'s dtype, so those features
//!    are copied bit for bit (a NaN stays a NaN), never cast or recomputed.
//!
//! # `attention` (§3.4.2)
//!
//! 1. **Checks first:** dtypes (`k`, `v` like `q`; each cache any float dtype), ranks, the shape
//!    rules of §3.4.2, devices, the attributes, no tracked input, and with the cache `0 ≤ past`
//!    and `past + seq ≤ max_ctx` ([`TensorError::InvalidValue`] naming `past`, `seq` and
//!    `max_ctx`). Nothing is written before they pass.
//! 2. **The cache write, in place:** `k` and `v` are rounded once to each cache's dtype (through
//!    `f32` when both are half types, so the rounding is single) and written at positions
//!    `[past, past + seq)` with Burn's `slice_assign`, which writes into the cache's own buffer
//!    when the caller hands over the only reference to it (`flex`: a uniquely owned contiguous
//!    buffer, `burn-flex` `slice_write_impl`; CubeCL: `can_mut() && is_nonoverlapping()`,
//!    `burn-cubecl` `kernel/index/slice_assign.rs`); otherwise Burn copies the cache first, which
//!    is correct but costs a copy. The unit test `cache_write_is_in_place` checks on every device
//!    that the buffer is the same before and after. Keys and values are then read back from the
//!    cache, positions `[0, past + seq)` only, and cast to `f32` (exact), so the new tokens are
//!    also used at the cache's precision. Positions `≥ past + seq` are never read.
//! 3. **Grouped query heads without copies:** `q` `[b, n_heads, s, d]` is reshaped to
//!    `[b, n_kv_heads, g · s, d]` (`g = n_heads / n_kv_heads`; consecutive query heads share a
//!    key/value head, so this is a plain reshape), and one batched `matmul` per key/value head
//!    multiplies it with `Kᵀ` `[b, n_kv_heads, d, L]`. Keys and values are never repeated per query
//!    head (§3.4.3). Row `r` of a group is query position `r mod s`.
//! 4. **Scores, in `f32`:** `z = scale · (q · k)` (`scale` rounded once to `f32`; default
//!    `1/sqrt(head_dim)` computed in `f64`), then `softcap · tanh(z / softcap)`, then the mask:
//!    a host-built `bool` table `[s, L]` (`causal`: `j ≤ t_i`; `sliding`: also `t_i − j <
//!    window`; `t_i = past + i`) selects `z` or `−inf` with `where`, on the scores viewed as
//!    `[b, n_kv_heads, g, s, L]`, so the table is shared by every head. `none` has no table.
//!    No row has every key masked (§3.4.2), so the softmax never sees a row of `−inf`.
//! 5. **Softmax and output, in `f32`:** `core.softmax`'s max-subtracted form over the keys, then
//!    `p · V` (`matmul`), reshaped back to `[b, n_heads, s, v_dim]` and rounded once to `q`'s
//!    dtype. A non-finite value in an allowed key or value gives NaN in the row; one in a
//!    disallowed **key** is masked out by `where`; one in a disallowed **value** within
//!    `[0, past + seq)` reaches the row through `0 · inf`/`0 · NaN` (unspecified, §3.4.2).
//!
//! # Dtypes and devices
//!
//! Both ops compute in `f32` and need nothing else from the device: positions are read on the
//! host, the table and the mask are built there (`f32` and `bool`, which every device supports),
//! and the caches are written in their own dtype. So each op works for every dtype the device
//! supports, and [`DynTensor::device_supports`] (per dtype) is the whole answer for the (op,
//! dtype) pairs of graph-ir.md §2.2: `bf16` inputs or caches need a device with `bf16`
//! (lavapipe has none), nothing more. `positions` and `past` may be `i32` on devices without
//! `i64`.
//!
//! # Inference only (§3.1.11)
//!
//! A tracked input, param or cache is [`TensorError::InferenceOnly`], before anything runs: there
//! is no gradient, and a result computed from detached copies would stop the gradient silently.
//! The runtime refuses such calls before any node runs (`UnsupportedOperation`).
//!
//! # Cost
//!
//! `rope` reads the positions back (one sync) and uploads `2 · pb · seq · R/2` `f32` values per
//! call; the runtime may share one table between nodes with the same positions (§3.4.1), which is
//! later work. `attention` builds an `s × L` mask on the host per call and keeps the `f32` scores
//! `[b, n_kv_heads, g · s, L]` (a fused kernel is later performance work, §3.4.2).

use burn::tensor::Slice;

use super::{DTypeClass, Scalar, check_same_device, check_shape};
use crate::tensor::{DType, DynTensor, Inner, Ranked, Result, TensorData, TensorError};

const ROPE: &str = "transformer.rope";
const ATTENTION: &str = "transformer.attention";

/// Largest `transformer.rope` position (§3.4.1).
pub const MAX_POSITION: i64 = (1 << 31) - 1;

/// How `transformer.rope` pairs the features (§3.4.1, `style`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum RopeStyle {
    /// Halves: feature `j` with `j + R/2` (transformers' `rotate_half`).
    RotateHalf,
    /// Adjacent pairs: feature `2i` with `2i + 1` (llama.cpp's mode 0).
    Interleaved,
}

/// The frequency scaling of `transformer.rope` (§3.4.1, `scaling` and its attributes).
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum RopeScaling {
    /// No scaling (the only kind that takes `freq_factors`).
    None,
    /// `ω_i = inv_i / factor`.
    Linear {
        /// `> 0`, finite.
        factor: f64,
    },
    /// NTK-by-parts interpolation over three wavelength bands (transformers' `rope_type: "llama3"`,
    /// `_compute_llama3_parameters`).
    NtkByParts {
        /// `> 0`, finite.
        factor: f64,
        /// `> 0`, finite.
        low_freq_factor: f64,
        /// `> low_freq_factor`, finite.
        high_freq_factor: f64,
        /// `≥ 1`.
        original_max_position: u64,
    },
}

/// The attributes of `transformer.rope` (§3.4.1), with `rotary_dim` filled in.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RopeOptions {
    /// `style`.
    pub style: RopeStyle,
    /// `theta`: finite, `> 0`.
    pub theta: f64,
    /// `rotary_dim`: even, `2 ≤ rotary_dim ≤ head_dim`.
    pub rotary_dim: usize,
    /// `scaling` and its attributes.
    pub scaling: RopeScaling,
}

/// The mask of `transformer.attention` (§3.4.2, `mask` and `window`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum AttentionMask {
    /// Every key.
    None,
    /// Key `j ≤ t_i`.
    Causal,
    /// Key `j ≤ t_i` and `t_i − j < window` (`window ≥ 1`).
    Sliding {
        /// Keys a row attends to at most, itself included.
        window: usize,
    },
}

/// The attributes of `transformer.attention` (§3.4.2).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AttentionOptions {
    /// `mask` (with `window`).
    pub mask: AttentionMask,
    /// `scale`: finite, `> 0`; `None` is `1/sqrt(head_dim)`, computed in `f64`.
    pub scale: Option<f64>,
    /// `softcap`: finite, `> 0`.
    pub softcap: Option<f64>,
}

/// The KV cache of one `transformer.attention` call (§3.4.2): the `k_cache` and `v_cache`
/// inputs, handed over so that the write can be in place, and the value of `past`.
#[derive(Clone, Debug)]
pub struct KvCache {
    /// `[batch, n_kv_heads, max_ctx, head_dim]`, any float dtype.
    pub k_cache: DynTensor,
    /// `[batch, n_kv_heads, max_ctx, v_dim]`, any float dtype.
    pub v_cache: DynTensor,
    /// `past`, read with [`DynTensor::read_past`].
    pub past: i64,
}

/// The outputs of `transformer.attention`.
#[derive(Clone, Debug)]
pub struct AttentionOutput {
    /// `out`: `[batch, n_heads, seq, v_dim]`, `q`'s dtype.
    pub out: DynTensor,
    /// The `k_cache` and `v_cache` ports, when the call had a cache: the caches after the write.
    pub cache: Option<(DynTensor, DynTensor)>,
}

impl DynTensor {
    /// `transformer.rope` on `x` (`[batch, heads, seq, head_dim]`, float) at `positions`
    /// (`[pb, seq]`, `i64` or `i32`, `pb` = 1 or `batch`), with the optional `freq_factors` param
    /// (`f32` `[rotary_dim / 2]` whatever `x`'s dtype; only with [`RopeScaling::None`]).
    ///
    /// See the module documentation for the steps. Errors: argument checks
    /// ([`TensorError::UnsupportedOperation`], `DTypeMismatch`, `ShapeMismatch`,
    /// `InvalidArgument`, `DeviceMismatch`), [`TensorError::InferenceOnly`], and
    /// [`TensorError::InvalidValue`] for a position outside `[0, 2^31 − 1]` or a bad
    /// `freq_factors` value; nothing has run then.
    pub fn rope(
        self,
        positions: &DynTensor,
        freq_factors: Option<&DynTensor>,
        options: &RopeOptions,
    ) -> Result<Self> {
        let x = self;
        DTypeClass::Float.check(ROPE, x.dtype())?;
        DTypeClass::Index.check(ROPE, positions.dtype())?;
        check_rank(ROPE, "x", &x, 4)?;
        check_rank(ROPE, "positions", positions, 2)?;
        check_same_device(ROPE, x.device(), positions.device())?;
        let shape = x.shape();
        let (batch, seq, head_dim) = (shape[0], shape[2], shape[3]);
        let pshape = positions.shape();
        if pshape[1] != seq || (pshape[0] != 1 && pshape[0] != batch) {
            return Err(TensorError::ShapeMismatch {
                op: ROPE,
                lhs: shape,
                rhs: pshape,
            });
        }
        let r = options.rotary_dim;
        if r < 2 || !r.is_multiple_of(2) || r > head_dim {
            return invalid(
                ROPE,
                format!("`rotary_dim` {r} must be even and between 2 and `head_dim` = {head_dim}"),
            );
        }
        check_rope_attributes(options)?;
        if let Some(ff) = freq_factors {
            if options.scaling != RopeScaling::None {
                return invalid(
                    ROPE,
                    "`freq_factors` is allowed only with `scaling: \"none\"`".into(),
                );
            }
            if ff.dtype() != DType::F32 {
                return Err(TensorError::DTypeMismatch {
                    op: ROPE,
                    lhs: ff.dtype(),
                    rhs: DType::F32,
                });
            }
            if ff.shape() != [r / 2] {
                return Err(TensorError::ShapeMismatch {
                    op: ROPE,
                    lhs: ff.shape(),
                    rhs: vec![r / 2],
                });
            }
            check_same_device(ROPE, x.device(), ff.device())?;
        }
        check_untracked(ROPE, &[("x", &x), ("positions", positions)])?;
        if let Some(ff) = freq_factors {
            check_untracked(ROPE, &[("freq_factors", ff)])?;
        }
        // The f32 copy of x and the table: at most four times x's size, plus the table.
        let half = r / 2;
        let table_shape = [pshape[0], 1, seq, half];
        check_shape(ROPE, &shape, DType::F32)?;
        check_shape(ROPE, &table_shape, DType::F32)?;

        // Values, on the host, before anything runs.
        let positions = read_positions(positions)?;
        let factors = match freq_factors {
            Some(ff) => Some(ff.read_freq_factors()?),
            None => None,
        };

        let omega = rope_frequencies(options, factors.as_deref());
        let (cos, sin) = rope_table(&positions, &omega);
        let device = x.device();
        let upload = |values: Vec<f32>| {
            let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            let dims = table_shape.iter().map(|&d| d as u64).collect();
            DynTensor::from_data(&TensorData::new(DType::F32, dims, bytes)?, device)
        };
        let (cos, sin) = (upload(cos)?, upload(sin)?);

        let dtype = x.dtype();
        let rotated_part = if r < head_dim {
            x.clone().slice(3, 0, r, 1)?
        } else {
            x.clone()
        };
        let xr = rotated_part.cast(DType::F32)?;
        let (a, b) = match options.style {
            RopeStyle::RotateHalf => (xr.clone().slice(3, 0, half, 1)?, xr.slice(3, half, r, 1)?),
            RopeStyle::Interleaved => {
                let pairs = xr.reshape(&[batch, shape[1], seq, half, 2])?;
                let a = pairs.clone().slice(4, 0, 1, 1)?;
                let b = pairs.slice(4, 1, 2, 1)?;
                let flat = [batch, shape[1], seq, half];
                (a.reshape(&flat)?, b.reshape(&flat)?)
            }
        };
        let ra = a
            .clone()
            .mul(cos.clone())?
            .sub(b.clone().mul(sin.clone())?)?;
        let rb = b.mul(cos)?.add(a.mul(sin)?)?;
        let rotated = match options.style {
            RopeStyle::RotateHalf => DynTensor::concat(&[ra, rb], 3)?,
            RopeStyle::Interleaved => DynTensor::concat(&[ra.unsqueeze(4)?, rb.unsqueeze(4)?], 4)?
                .reshape(&[batch, shape[1], seq, r])?,
        }
        .cast(dtype)?;
        if r == head_dim {
            return Ok(rotated);
        }
        // Features ≥ rotary_dim: copied bit for bit (§3.4.1).
        let passed = x.slice(3, r, head_dim, 1)?;
        DynTensor::concat(&[rotated, passed], 3)
    }

    /// The values of a `transformer.rope` `freq_factors` tensor (§3.4.1), checked: `f32`, rank 1,
    /// every value finite and `> 0`, else [`TensorError::InvalidValue`] naming the first bad
    /// index. One device sync. [`DynTensor::rope`] calls it for the param given to a call; the
    /// runtime calls it when it loads a model's weights (the stored values widened to `f32`), so a
    /// bad file fails at load, before anything is uploaded or run (runtime.md §2).
    pub fn read_freq_factors(&self) -> Result<Vec<f32>> {
        if self.dtype() != DType::F32 {
            return Err(TensorError::DTypeMismatch {
                op: ROPE,
                lhs: self.dtype(),
                rhs: DType::F32,
            });
        }
        check_rank(ROPE, "freq_factors", self, 1)?;
        let data = self.to_data()?;
        let values: Vec<f32> = data
            .bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect();
        check_freq_factors(&values)?;
        Ok(values)
    }

    /// The value of a `past` input (§3.4.2): an `i64` or `i32` tensor of shape `[1]`. One device
    /// sync. The range check against a cache is [`DynTensor::attention`]'s.
    pub fn read_past(&self) -> Result<i64> {
        DTypeClass::Index.check(ATTENTION, self.dtype())?;
        if self.shape() != [1] {
            return Err(TensorError::ShapeMismatch {
                op: ATTENTION,
                lhs: self.shape(),
                rhs: vec![1],
            });
        }
        let values = ints(&self.to_data()?);
        values.first().copied().ok_or_else(|| TensorError::Backend {
            message: "`past` read back empty".into(),
        })
    }

    /// `transformer.attention` (§3.4.2): `q` (`self`, `[batch, n_heads, seq, head_dim]`, float),
    /// `k` (`[batch, n_kv_heads, kv_seq, head_dim]`) and `v` (`[batch, n_kv_heads, kv_seq,
    /// v_dim]`) of `q`'s dtype, and optionally the KV cache.
    ///
    /// See the module documentation for the steps. Errors: argument checks (as for
    /// [`DynTensor::rope`]), [`TensorError::InferenceOnly`], and [`TensorError::InvalidValue`]
    /// for `past < 0` or `past + seq > max_ctx`; nothing has been written then.
    pub fn attention(
        self,
        k: DynTensor,
        v: DynTensor,
        cache: Option<KvCache>,
        options: &AttentionOptions,
    ) -> Result<AttentionOutput> {
        let q = self;
        let dtype = q.dtype();
        DTypeClass::Float.check(ATTENTION, dtype)?;
        for t in [&k, &v] {
            if t.dtype() != dtype {
                return Err(TensorError::DTypeMismatch {
                    op: ATTENTION,
                    lhs: dtype,
                    rhs: t.dtype(),
                });
            }
        }
        check_rank(ATTENTION, "q", &q, 4)?;
        check_rank(ATTENTION, "k", &k, 4)?;
        check_rank(ATTENTION, "v", &v, 4)?;
        let device = q.device();
        check_same_device(ATTENTION, device, k.device())?;
        check_same_device(ATTENTION, device, v.device())?;
        let (qs, ks, vs) = (q.shape(), k.shape(), v.shape());
        let [batch, n_heads, seq, head_dim] = [qs[0], qs[1], qs[2], qs[3]];
        let [n_kv_heads, kv_seq, v_dim] = [ks[1], ks[2], vs[3]];
        let mismatch = |lhs: &[usize], rhs: &[usize]| TensorError::ShapeMismatch {
            op: ATTENTION,
            lhs: lhs.to_vec(),
            rhs: rhs.to_vec(),
        };
        if ks[0] != batch || ks[3] != head_dim || !n_heads.is_multiple_of(n_kv_heads) {
            return Err(mismatch(&qs, &ks));
        }
        if vs[..3] != ks[..3] {
            return Err(mismatch(&ks, &vs));
        }
        check_attention_attributes(options)?;
        check_untracked(ATTENTION, &[("q", &q), ("k", &k), ("v", &v)])?;
        let group = n_heads / n_kv_heads;

        // Keys and values as read by the scores, in f32, and the query index of row 0.
        let (keys, values, len, first, ports) = match cache {
            None => {
                if options.mask != AttentionMask::None && kv_seq != seq {
                    return Err(mismatch(&qs, &ks));
                }
                (k.cast(DType::F32)?, v.cast(DType::F32)?, kv_seq, 0, None)
            }
            Some(KvCache {
                k_cache,
                v_cache,
                past,
            }) => {
                DTypeClass::Float.check(ATTENTION, k_cache.dtype())?;
                DTypeClass::Float.check(ATTENTION, v_cache.dtype())?;
                check_rank(ATTENTION, "k_cache", &k_cache, 4)?;
                check_rank(ATTENTION, "v_cache", &v_cache, 4)?;
                check_same_device(ATTENTION, device, k_cache.device())?;
                check_same_device(ATTENTION, device, v_cache.device())?;
                let (kc, vc) = (k_cache.shape(), v_cache.shape());
                let max_ctx = kc[2];
                if kv_seq != seq {
                    return Err(mismatch(&qs, &ks));
                }
                if kc != [batch, n_kv_heads, max_ctx, head_dim] {
                    return Err(mismatch(&ks, &kc));
                }
                if vc != [batch, n_kv_heads, max_ctx, v_dim] {
                    return Err(mismatch(&kc, &vc));
                }
                check_untracked(ATTENTION, &[("k_cache", &k_cache), ("v_cache", &v_cache)])?;
                let end = usize::try_from(past)
                    .ok()
                    .and_then(|p| p.checked_add(seq))
                    .filter(|&end| end <= max_ctx);
                let Some(len) = end else {
                    return Err(TensorError::InvalidValue {
                        op: ATTENTION,
                        reason: format!(
                            "`past` is {past} with `seq` {seq} and `max_ctx` {max_ctx}; it must satisfy 0 <= past and past + seq <= max_ctx"
                        ),
                    });
                };
                let start = len - seq;
                let new_k = to_cache_dtype(k, k_cache.dtype())?;
                let new_v = to_cache_dtype(v, v_cache.dtype())?;
                let k_cache = k_cache.write_rows(start, new_k)?;
                let v_cache = v_cache.write_rows(start, new_v)?;
                let keys = k_cache.clone().slice(2, 0, len, 1)?.cast(DType::F32)?;
                let values = v_cache.clone().slice(2, 0, len, 1)?.cast(DType::F32)?;
                (keys, values, len, start, Some((k_cache, v_cache)))
            }
        };
        // Scores [b, n_kv_heads, g·s, L] and the f32 copies: checked before they are allocated.
        let rows = group.checked_mul(seq).ok_or_else(|| too_large(ATTENTION))?;
        check_shape(ATTENTION, &[batch, n_kv_heads, rows, len], DType::F32)?;
        check_shape(ATTENTION, &[seq, len], DType::Bool)?;

        // Grouped query heads: a reshape of q, no copy of K or V.
        let q = q
            .cast(DType::F32)?
            .reshape(&[batch, n_kv_heads, rows, head_dim])?;
        let scores = q.matmul(keys.transpose(2, 3)?)?;
        let scale = options
            .scale
            .unwrap_or_else(|| 1.0 / (head_dim as f64).sqrt());
        let mut z = scores.mul(f32_scalar(scale, device)?)?;
        if let Some(cap) = options.softcap {
            let cap = f32_scalar(cap, device)?;
            z = z.div(cap.clone())?.tanh()?.mul(cap)?;
        }
        let z = z.reshape(&[batch, n_kv_heads, group, seq, len])?;
        let z = match attention_mask(options.mask, seq, len, first) {
            None => z,
            Some(allowed) => {
                let dims = vec![seq as u64, len as u64];
                let allowed =
                    DynTensor::from_data(&TensorData::new(DType::Bool, dims, allowed)?, device)?;
                DynTensor::where_(allowed, z, f32_scalar(f64::NEG_INFINITY, device)?)?
            }
        };
        let p = z.softmax(4)?.reshape(&[batch, n_kv_heads, rows, len])?;
        let out = p
            .matmul(values)?
            .reshape(&[batch, n_heads, seq, v_dim])?
            .cast(dtype)?;
        Ok(AttentionOutput { out, cache: ports })
    }

    /// Writes `values` into positions `[start, start + values.dim(2))` of dim 2 (Burn's
    /// `slice_assign`; in place when `self` holds the only reference to a contiguous buffer, see
    /// the module documentation). The caller checked dtypes, ranks and that the rows fit.
    fn write_rows(self, start: usize, values: DynTensor) -> Result<Self> {
        let rows = values.shape()[2];
        let slices: Vec<Slice> = (0..self.rank())
            .map(|d| {
                if d == 2 {
                    Ok(Slice::new(
                        to_isize(start)?,
                        Some(to_isize(start + rows)?),
                        1,
                    ))
                } else {
                    Ok(Slice::new(0, None, 1))
                }
            })
            .collect::<Result<_>>()?;
        let (inner, dtype, device) = self.into_parts();
        let (values, _, _) = values.into_parts();
        let inner = match (inner, values) {
            (Inner::R4(t), Inner::R4(v)) => Inner::R4(t.slice_assign(&slices, v)?),
            (inner, _) => {
                return Err(TensorError::UnsupportedRank {
                    rank: inner.dims().len(),
                });
            }
        };
        Ok(DynTensor::from_parts(inner, dtype, device))
    }
}

impl<const D: usize> Ranked<D> {
    /// The caller checked kinds and shapes.
    fn slice_assign(self, slices: &Vec<Slice>, values: Self) -> Result<Self> {
        match (self, values) {
            (Ranked::Float(t), Ranked::Float(v)) => Ok(Ranked::Float(t.slice_assign(slices, v))),
            (t, _) => Err(t.kind_error("slice_assign")),
        }
    }
}

fn to_isize(v: usize) -> Result<isize> {
    isize::try_from(v).map_err(|_| too_large(ATTENTION))
}

fn too_large(op: &'static str) -> TensorError {
    TensorError::InvalidArgument {
        op,
        reason: "the result is too large".into(),
    }
}

fn invalid<T>(op: &'static str, reason: String) -> Result<T> {
    Err(TensorError::InvalidArgument { op, reason })
}

fn check_rank(op: &'static str, name: &str, t: &DynTensor, rank: usize) -> Result<()> {
    if t.rank() == rank {
        Ok(())
    } else {
        invalid(
            op,
            format!(
                "`{name}` has rank {} (shape {:?}); it needs rank {rank}",
                t.rank(),
                t.shape()
            ),
        )
    }
}

fn check_untracked(op: &'static str, inputs: &[(&'static str, &DynTensor)]) -> Result<()> {
    match inputs.iter().find(|(_, t)| t.is_tracked()) {
        Some((input, _)) => Err(TensorError::InferenceOnly { op, input }),
        None => Ok(()),
    }
}

fn finite_positive(op: &'static str, name: &str, v: f64) -> Result<()> {
    if v.is_finite() && v > 0.0 {
        Ok(())
    } else {
        invalid(op, format!("`{name}` is {v}; it must be finite and > 0"))
    }
}

fn check_rope_attributes(options: &RopeOptions) -> Result<()> {
    finite_positive(ROPE, "theta", options.theta)?;
    match options.scaling {
        RopeScaling::None => Ok(()),
        RopeScaling::Linear { factor } => finite_positive(ROPE, "factor", factor),
        RopeScaling::NtkByParts {
            factor,
            low_freq_factor,
            high_freq_factor,
            original_max_position,
        } => {
            finite_positive(ROPE, "factor", factor)?;
            finite_positive(ROPE, "low_freq_factor", low_freq_factor)?;
            finite_positive(ROPE, "high_freq_factor", high_freq_factor)?;
            if high_freq_factor <= low_freq_factor {
                return invalid(
                    ROPE,
                    "`high_freq_factor` must be greater than `low_freq_factor`".into(),
                );
            }
            if original_max_position == 0 {
                return invalid(ROPE, "`original_max_position` must be >= 1".into());
            }
            Ok(())
        }
    }
}

fn check_attention_attributes(options: &AttentionOptions) -> Result<()> {
    if let AttentionMask::Sliding { window: 0 } = options.mask {
        return invalid(ATTENTION, "`window` must be >= 1".into());
    }
    if let Some(scale) = options.scale {
        finite_positive(ATTENTION, "scale", scale)?;
    }
    if let Some(cap) = options.softcap {
        finite_positive(ATTENTION, "softcap", cap)?;
    }
    Ok(())
}

/// Integer elements of an `i64` or `i32` tensor's data.
fn ints(data: &TensorData) -> Vec<i64> {
    match data.dtype {
        DType::I32 => data
            .bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| i64::from(i32::from_le_bytes(b)))
            .collect(),
        _ => data
            .bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&b| i64::from_le_bytes(b))
            .collect(),
    }
}

/// The positions `[pb, seq]` (row-major), checked against `[0, 2^31 − 1]` (§3.4.1).
fn read_positions(positions: &DynTensor) -> Result<Vec<i64>> {
    let shape = positions.shape();
    let values = ints(&positions.to_data()?);
    if let Some(k) = values.iter().position(|p| !(0..=MAX_POSITION).contains(p)) {
        let seq = shape.get(1).copied().unwrap_or(1).max(1);
        return Err(TensorError::InvalidValue {
            op: ROPE,
            reason: format!(
                "`positions`[{}, {}] is {}; positions must be in [0, 2^31 - 1]",
                k / seq,
                k % seq,
                values[k]
            ),
        });
    }
    Ok(values)
}

/// `freq_factors` values must be finite and `> 0` (§3.4.1).
pub(crate) fn check_freq_factors(values: &[f32]) -> Result<()> {
    match values.iter().position(|v| !(v.is_finite() && *v > 0.0)) {
        Some(k) => Err(TensorError::InvalidValue {
            op: ROPE,
            reason: format!(
                "`freq_factors`[{k}] is {}; every factor must be finite and > 0",
                values[k]
            ),
        }),
        None => Ok(()),
    }
}

/// `ω_i` of §3.4.1, steps 1–2, in `f64`.
pub(crate) fn rope_frequencies(options: &RopeOptions, freq_factors: Option<&[f32]>) -> Vec<f64> {
    let r = options.rotary_dim as f64;
    (0..options.rotary_dim / 2)
        .map(|i| {
            let inv = 1.0 / options.theta.powf((2 * i) as f64 / r);
            match options.scaling {
                RopeScaling::None => match freq_factors.and_then(|f| f.get(i)) {
                    Some(&f) => inv / f64::from(f),
                    None => inv,
                },
                RopeScaling::Linear { factor } => inv / factor,
                RopeScaling::NtkByParts {
                    factor,
                    low_freq_factor: low,
                    high_freq_factor: high,
                    original_max_position,
                } => {
                    let omp = original_max_position as f64;
                    let wavelength = 2.0 * std::f64::consts::PI / inv;
                    if wavelength < omp / high {
                        inv
                    } else if wavelength > omp / low {
                        inv / factor
                    } else {
                        let s = (omp / wavelength - low) / (high - low);
                        (1.0 - s) * inv / factor + s * inv
                    }
                }
            }
        })
        .collect()
}

/// The `f32` table of §3.4.1, step 3: `cos` and `sin` of `p · ω_i` in `f64`, rounded once, laid
/// out `[pb, 1, seq, R/2]` (`positions` row-major `[pb, seq]`).
pub(crate) fn rope_table(positions: &[i64], omega: &[f64]) -> (Vec<f32>, Vec<f32>) {
    let n = positions.len() * omega.len();
    let (mut cos, mut sin) = (Vec::with_capacity(n), Vec::with_capacity(n));
    for &p in positions {
        let p = p as f64;
        for &w in omega {
            let angle = p * w;
            cos.push(angle.cos() as f32);
            sin.push(angle.sin() as f32);
        }
    }
    (cos, sin)
}

/// The allowed keys `[seq, len]` as `bool` bytes, for query `i` at index `first + i`; `None` for
/// [`AttentionMask::None`] (§3.4.2, step 2).
pub(crate) fn attention_mask(
    mask: AttentionMask,
    seq: usize,
    len: usize,
    first: usize,
) -> Option<Vec<u8>> {
    let window = match mask {
        AttentionMask::None => return None,
        AttentionMask::Causal => usize::MAX,
        AttentionMask::Sliding { window } => window,
    };
    let mut allowed = Vec::with_capacity(seq * len);
    for i in 0..seq {
        let t = first + i;
        for j in 0..len {
            allowed.push(u8::from(j <= t && t - j < window));
        }
    }
    Some(allowed)
}

/// An `f32` `[1]` tensor holding `v` rounded once to `f32`.
fn f32_scalar(v: f64, device: crate::device::DeviceId) -> Result<DynTensor> {
    DynTensor::full(&[1], Scalar::Float(v), DType::F32, device)
}

/// New keys or values rounded once to the cache's dtype (§3.1.2): directly from `f32`, and through
/// `f32` (exact) between half types.
fn to_cache_dtype(t: DynTensor, cache: DType) -> Result<DynTensor> {
    if t.dtype() == cache || t.dtype() == DType::F32 {
        t.cast(cache)
    } else {
        t.cast(DType::F32)?.cast(cache)
    }
}

#[cfg(test)]
#[path = "transformer_tests.rs"]
mod tests;
