//! The CPU kernels on whole rows of block bytes (`docs/specs/quantization.md` §5.2): the scalar
//! reference of every native format. The kernel variant is an argument of every kernel function,
//! so the tests run the scalar kernel and every variant the CPU supports on the same inputs
//! ("Testing every variant"); SIMD variants and threads come with #143.
//!
//! The kernels take `&[u8]` of whole rows, so they run on host storage and on the `cpu` device's
//! zero-copy view alike (§3). Every length they rely on is checked by the caller (`crate::ops`)
//! from a `QTensor` whose invariants hold; a length that is off anyway makes a kernel return
//! `false`, never panic.

use crate::block_type::QuantFormat;
use crate::dequant::{MAX_NATIVE_BLOCK, dequantize_into, dequantize_native_block};

/// A CPU kernel variant (§5.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub(crate) enum Variant {
    /// The scalar reference: dequantization element by element as §2.3, accumulation in the
    /// order of §5.2. Available on every CPU.
    Scalar,
}

impl Variant {
    /// Every variant, available here or not.
    #[cfg(test)]
    pub(crate) const ALL: &'static [Variant] = &[Variant::Scalar];

    /// Whether this CPU can run the variant.
    #[cfg(test)]
    pub(crate) fn is_available(self) -> bool {
        match self {
            Variant::Scalar => true,
        }
    }

    /// The best variant this CPU supports (what the ops use).
    pub(crate) fn best() -> Variant {
        Variant::Scalar
    }

    /// The variant's name, for test reports.
    #[cfg(test)]
    pub(crate) fn name(self) -> &'static str {
        match self {
            Variant::Scalar => "scalar",
        }
    }
}

/// The geometry of one call: `x` is `n × k` (`k` the row length), the output `n × out_cols`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct MatShape {
    /// Rows of `x`.
    pub(crate) n: usize,
    /// The row length `in` of `x` and of the weight.
    pub(crate) k: usize,
    /// Rows of the weight: the output's last dim.
    pub(crate) out_cols: usize,
}

/// Rows of a weight segment: `bytes` holds `rows` rows of `row_bytes` bytes, the first of which is
/// row `first_row` of the weight.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Segment<'a> {
    pub(crate) first_row: usize,
    pub(crate) rows: usize,
    pub(crate) row_bytes: usize,
    pub(crate) bytes: &'a [u8],
}

impl<'a> Segment<'a> {
    /// Row `r` of the segment (`r < rows`).
    fn row(&self, r: usize) -> Option<&'a [u8]> {
        let start = r.checked_mul(self.row_bytes)?;
        self.bytes.get(start..start.checked_add(self.row_bytes)?)
    }

    /// Whether the segment's lengths are consistent: `rows · row_bytes` bytes, and the output
    /// rows `[first_row, first_row + rows)` within `out_cols`.
    fn fits(&self, out_cols: usize) -> bool {
        self.rows.checked_mul(self.row_bytes) == Some(self.bytes.len())
            && self
                .first_row
                .checked_add(self.rows)
                .is_some_and(|end| end <= out_cols)
    }
}

/// `qmatvec` on one segment: for every row `r` of the segment and every row `i` of `x`,
/// `out[i · out_cols + first_row + r] = Σ_k w[r][k] · x[i][k]`, accumulated as §5.2 says:
/// `acc = 0; acc = acc + w_k · x_k` for `k` from 0 to `in − 1`, in `f32`. No scratch memory: one
/// dequantized block on the stack, and the output elements are the accumulators (the caller
/// passes them zeroed).
pub(crate) fn matvec(
    variant: Variant,
    format: QuantFormat,
    seg: Segment<'_>,
    shape: MatShape,
    x: &[f32],
    out: &mut [f32],
) -> bool {
    match variant {
        Variant::Scalar => matvec_scalar(format, seg, shape, x, out),
    }
}

fn matvec_scalar(
    format: QuantFormat,
    seg: Segment<'_>,
    shape: MatShape,
    x: &[f32],
    out: &mut [f32],
) -> bool {
    let MatShape { n, k, out_cols } = shape;
    let block_size = format.block_size();
    let block_bytes = format.block_bytes();
    if !seg.fits(out_cols)
        || k % block_size != 0
        || seg.row_bytes != k / block_size * block_bytes
        || n.checked_mul(k) != Some(x.len())
        || n.checked_mul(out_cols) != Some(out.len())
    {
        return false;
    }
    let mut block_values = [0f32; MAX_NATIVE_BLOCK];
    for r in 0..seg.rows {
        let Some(row) = seg.row(r) else {
            return false;
        };
        for (b, block) in row.chunks_exact(block_bytes).enumerate() {
            if !dequantize_native_block(format, block, &mut block_values) {
                return false;
            }
            let w = &block_values[..block_size];
            for i in 0..n {
                let xs = &x[i * k + b * block_size..][..block_size];
                let acc = &mut out[i * out_cols + seg.first_row + r];
                for (&w_k, &x_k) in w.iter().zip(xs) {
                    *acc += w_k * x_k;
                }
            }
        }
    }
    true
}

/// The `f32` scratch of one `qmatmul` row panel: at most this many bytes, and at least one row
/// (§5.2, "Memory": one dequantized row panel per thread).
pub(crate) const PANEL_BYTES: usize = 1 << 20;

/// The rows of a `qmatmul` panel for rows of `k` elements.
pub(crate) fn panel_rows(k: usize, rows: usize) -> usize {
    (PANEL_BYTES / 4 / k.max(1)).clamp(1, rows.max(1))
}

/// `qmatmul` on one segment: dequantizes row panels of the weight into `panel` (scratch of at
/// least `panel_rows(k, seg.rows) · k` values, reused across segments), then per output element
/// the `f32` dot product in §5.2's order (`acc = 0; acc = acc + w_k · x_k`, `k` ascending), so the
/// result equals [`matvec`]'s bit for bit.
pub(crate) fn matmul(
    variant: Variant,
    format: QuantFormat,
    seg: Segment<'_>,
    shape: MatShape,
    x: &[f32],
    out: &mut [f32],
    panel: &mut [f32],
) -> bool {
    match variant {
        Variant::Scalar => matmul_scalar(format, seg, shape, x, out, panel),
    }
}

fn matmul_scalar(
    format: QuantFormat,
    seg: Segment<'_>,
    shape: MatShape,
    x: &[f32],
    out: &mut [f32],
    panel: &mut [f32],
) -> bool {
    let MatShape { n, k, out_cols } = shape;
    let per_panel = panel_rows(k, seg.rows);
    if !seg.fits(out_cols)
        || k % format.block_size() != 0
        || seg.row_bytes != k / format.block_size() * format.block_bytes()
        || n.checked_mul(k) != Some(x.len())
        || n.checked_mul(out_cols) != Some(out.len())
        || per_panel.checked_mul(k).is_none_or(|len| panel.len() < len)
    {
        return false;
    }
    let mut start = 0;
    while start < seg.rows {
        let rows = per_panel.min(seg.rows - start);
        let panel = &mut panel[..rows * k];
        let Some(bytes) = seg
            .bytes
            .get(start * seg.row_bytes..(start + rows) * seg.row_bytes)
        else {
            return false;
        };
        if !dequantize_into(format.block_type(), bytes, panel) {
            return false;
        }
        for i in 0..n {
            let xs = &x[i * k..][..k];
            for (r, w) in panel.chunks_exact(k).enumerate() {
                let mut acc = 0f32;
                for (&w_k, &x_k) in w.iter().zip(xs) {
                    acc += w_k * x_k;
                }
                out[i * out_cols + seg.first_row + start + r] = acc;
            }
        }
        start += rows;
    }
    true
}

/// Dequantizes `rows` whole rows (`bytes`) of `format` into `out` (`rows · row_len` values).
/// `qget_rows` and `dequantize` on the CPU.
pub(crate) fn dequantize_rows(
    variant: Variant,
    format: QuantFormat,
    bytes: &[u8],
    out: &mut [f32],
) -> bool {
    match variant {
        Variant::Scalar => dequantize_into(format.block_type(), bytes, out),
    }
}
