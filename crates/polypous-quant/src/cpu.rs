//! The CPU kernels on whole rows of block bytes (`docs/specs/quantization.md` §5.2): the scalar
//! reference of every native format, the AVX2 + FMA variant on x86-64 (`avx2`, selected at run
//! time), and the split of the work over the current `rayon` pool.
//!
//! - **Variants.** The kernel variant is an argument of every kernel function, so the tests run
//!   the scalar kernel and every variant the CPU supports on the same inputs ("Testing every
//!   variant"). The ops use [`Variant::best`], detected once per process. Asking for a variant
//!   this CPU can't run is an error ([`CpuError::Unavailable`]), never undefined behavior.
//! - **Threads.** Each kernel splits the output rows into tasks of a fixed number of rows that
//!   depends only on the call's shape ([`MIN_TASK_WORK`]), and each output element is computed by
//!   one task in an order fixed by the variant alone, so the results are bit-identical across
//!   thread counts, schedules and runs. A call with one task runs on the calling thread.
//! - **Layout of the matmul outputs.** [`matvec`] and [`matmul`] write `out_t`, the output
//!   transposed (`out_cols × n`, element `(r, i)` at `r · n + i`), so the rows of a task are one
//!   contiguous slice; the caller transposes it back (`crate::ops`). For `n = 1` both layouts
//!   are the same.
//! - **Memory.** No allocation proportional to the weight: `qmatvec` uses one dequantized block
//!   on the stack, `qmatmul` one dequantized row panel of at most [`PANEL_BYTES`] per worker.
//!
//! The kernels take `&[u8]` of whole rows, so they run on host storage and on the `cpu` device's
//! zero-copy view alike (§3). Every length they rely on is checked by the caller (`crate::ops`)
//! from a `QTensor` whose invariants hold; a length that is off anyway makes a kernel return
//! [`CpuError::Lengths`], never panic.

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)] // quantization.md §5.2: `unsafe` only in the SIMD module.
mod avx2;

use rayon::prelude::*;

use crate::block_type::QuantFormat;
use crate::dequant::{MAX_NATIVE_BLOCK, dequantize_into, dequantize_native_block};

/// A CPU kernel variant (§5.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub(crate) enum Variant {
    /// The scalar reference: dequantization element by element as §2.3, accumulation in the
    /// order of §5.2. Available on every CPU.
    Scalar,
    /// AVX2 + FMA (owner decision D9): the dequantization gives the scalar kernel's bits, the
    /// dot products accumulate in eight-lane vectors. x86-64 CPUs that report `avx2` and `fma`.
    #[cfg(target_arch = "x86_64")]
    Avx2Fma,
}

impl Variant {
    /// Every variant, available here or not.
    #[cfg(all(test, target_arch = "x86_64"))]
    pub(crate) const ALL: &'static [Variant] = &[Variant::Scalar, Variant::Avx2Fma];
    #[cfg(all(test, not(target_arch = "x86_64")))]
    pub(crate) const ALL: &'static [Variant] = &[Variant::Scalar];

    /// Whether this CPU can run the variant.
    #[cfg(test)]
    pub(crate) fn is_available(self) -> bool {
        self.engine().is_ok()
    }

    /// The best variant this CPU supports (what the ops use), detected once per process.
    pub(crate) fn best() -> Variant {
        #[cfg(target_arch = "x86_64")]
        if avx2::Token::get().is_some() {
            return Variant::Avx2Fma;
        }
        Variant::Scalar
    }

    /// The variant's name, for test reports and error messages.
    pub(crate) fn name(self) -> &'static str {
        match self {
            Variant::Scalar => "scalar",
            #[cfg(target_arch = "x86_64")]
            Variant::Avx2Fma => "avx2+fma",
        }
    }

    /// The variant with the proof that this CPU can run it.
    fn engine(self) -> Result<Engine, CpuError> {
        match self {
            Variant::Scalar => Ok(Engine::Scalar),
            #[cfg(target_arch = "x86_64")]
            Variant::Avx2Fma => avx2::Token::get()
                .map(Engine::Avx2)
                .ok_or(CpuError::Unavailable(self)),
        }
    }
}

/// Why a CPU kernel did not run. `crate::ops` maps these to its errors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CpuError {
    /// Lengths that the caller's checks should have made consistent were not: a bug.
    Lengths,
    /// The variant can't run on this CPU (only tests ask for a specific variant).
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))] // only SIMD variants
    Unavailable(Variant),
    /// The scratch memory of a task (bytes) could not be allocated.
    Allocation(usize),
}

/// A variant that this CPU can run: for the SIMD variants, it holds the detection's proof.
#[derive(Clone, Copy, Debug)]
enum Engine {
    Scalar,
    #[cfg(target_arch = "x86_64")]
    Avx2(avx2::Token),
}

impl Engine {
    /// Dequantizes `bytes`, whole blocks of `format`, into `out` (§2.3, bit-exact).
    fn dequantize(self, format: QuantFormat, bytes: &[u8], out: &mut [f32]) -> bool {
        match self {
            Engine::Scalar => dequantize_into(format.block_type(), bytes, out),
            #[cfg(target_arch = "x86_64")]
            Engine::Avx2(token) => avx2::dequantize(token, format, bytes, out),
        }
    }

    /// `qmatvec` on whole rows: `bytes` holds `out_t.len() / n` rows of `k` elements, and
    /// `out_t[r · n + i]` becomes the dot product of row `r` with row `i` of `x` (`n × k`).
    fn matvec_rows(
        self,
        format: QuantFormat,
        bytes: &[u8],
        shape: (usize, usize),
        x: &[f32],
        out_t: &mut [f32],
    ) -> bool {
        match self {
            Engine::Scalar => matvec_rows_scalar(format, bytes, shape, x, out_t),
            #[cfg(target_arch = "x86_64")]
            Engine::Avx2(token) => avx2::matvec_rows(token, format, bytes, shape, x, out_t),
        }
    }

    /// The dot products of a dequantized panel (`out_t.len() / n` rows of `k` values) with the
    /// rows of `x`: `out_t[r · n + i] = Σ_k panel[r][k] · x[i][k]`, in the same order as
    /// [`Engine::matvec_rows`], so `qmatmul` gives `qmatvec`'s bits.
    fn dots(self, panel: &[f32], shape: (usize, usize), x: &[f32], out_t: &mut [f32]) -> bool {
        match self {
            Engine::Scalar => dots_scalar(panel, shape, x, out_t),
            #[cfg(target_arch = "x86_64")]
            Engine::Avx2(token) => avx2::dots(token, panel, shape, x, out_t),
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
    /// Rows `[start, start + count)` of the segment.
    fn rows_bytes(&self, start: usize, count: usize) -> Option<&'a [u8]> {
        let from = start.checked_mul(self.row_bytes)?;
        let len = count.checked_mul(self.row_bytes)?;
        self.bytes.get(from..from.checked_add(len)?)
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

    /// Whether the rows are rows of `k` elements of `format`.
    fn has_row_len(&self, format: QuantFormat, k: usize) -> bool {
        k.is_multiple_of(format.block_size())
            && self.row_bytes == k / format.block_size() * format.block_bytes()
    }
}

/// The least work of one task, in multiply-adds (`qmatvec`, `qmatmul`) or dequantized values
/// (`dequantize`, `qget_rows`): a call with less work than this in total runs on the calling
/// thread. A performance choice (§5.2, "Small calls stay on the calling thread"); the results
/// don't depend on it. At about 2–8 values per nanosecond per core, a task takes at least
/// 10–30 µs, well above `rayon`'s cost of a few µs per task.
pub(crate) const MIN_TASK_WORK: usize = 1 << 16;

/// The rows of one task when one row is `work_per_row` units of work.
fn rows_per_task(work_per_row: usize) -> usize {
    min_task_work().div_ceil(work_per_row.max(1))
}

#[cfg(not(test))]
fn min_task_work() -> usize {
    MIN_TASK_WORK
}

#[cfg(test)]
thread_local! {
    /// The tests' override of [`MIN_TASK_WORK`] on this thread (`with_task_work`).
    static TASK_WORK: std::cell::Cell<usize> = const { std::cell::Cell::new(MIN_TASK_WORK) };
}

#[cfg(test)]
fn min_task_work() -> usize {
    TASK_WORK.get()
}

/// Runs `f` with [`MIN_TASK_WORK`] replaced by `work` on the calling thread (where the kernels
/// split their work), so that tests can split small calls into many tasks.
#[cfg(test)]
pub(crate) fn with_task_work<T>(work: usize, f: impl FnOnce() -> T) -> T {
    let previous = TASK_WORK.replace(work.max(1));
    let result = f();
    TASK_WORK.set(previous);
    result
}

/// Runs `task(t, chunk)` on the chunks of `task_len` values of `out` (the last one shorter), on
/// the current `rayon` pool, or on the calling thread if there is only one chunk.
fn for_each_task<F>(out: &mut [f32], task_len: usize, task: F) -> Result<(), CpuError>
where
    F: Fn(usize, &mut [f32]) -> Result<(), CpuError> + Sync + Send,
{
    if task_len == 0 {
        return Err(CpuError::Lengths);
    }
    if out.len() <= task_len {
        return task(0, out);
    }
    out.par_chunks_mut(task_len)
        .enumerate()
        .try_for_each(|(t, chunk)| task(t, chunk))
}

/// Dequantizes `rows` whole rows (`bytes`) of `format` into `out` (`rows · row_len` values).
/// `dequantize` on the CPU.
pub(crate) fn dequantize_rows(
    variant: Variant,
    format: QuantFormat,
    bytes: &[u8],
    row_len: usize,
    out: &mut [f32],
) -> Result<(), CpuError> {
    let engine = variant.engine()?;
    let size = format.block_size();
    if row_len == 0 || !row_len.is_multiple_of(size) {
        return Err(CpuError::Lengths);
    }
    let row_bytes = row_len / size * format.block_bytes();
    if !out.len().is_multiple_of(row_len) || out.len() / row_len * row_bytes != bytes.len() {
        return Err(CpuError::Lengths);
    }
    let per_task = rows_per_task(row_len);
    for_each_task(out, per_task * row_len, |t, out| {
        let start = t * per_task * row_bytes;
        let bytes = bytes
            .get(start..start + out.len() / row_len * row_bytes)
            .ok_or(CpuError::Lengths)?;
        ok(engine.dequantize(format, bytes, out))
    })
}

/// `qget_rows` on one segment: for every `i` with `rows[i]` in the segment, dequantizes that row
/// into `out[i · row_len ..][..row_len]`; the other rows of `out` are left as they are.
pub(crate) fn get_rows(
    variant: Variant,
    format: QuantFormat,
    seg: Segment<'_>,
    rows: &[usize],
    row_len: usize,
    out: &mut [f32],
) -> Result<(), CpuError> {
    let engine = variant.engine()?;
    if row_len == 0
        || !seg.has_row_len(format, row_len)
        || seg.rows.checked_mul(seg.row_bytes) != Some(seg.bytes.len())
        || rows.len().checked_mul(row_len) != Some(out.len())
    {
        return Err(CpuError::Lengths);
    }
    let per_task = rows_per_task(row_len);
    for_each_task(out, per_task * row_len, |t, out| {
        for (j, dest) in out.chunks_exact_mut(row_len).enumerate() {
            let row = rows.get(t * per_task + j).ok_or(CpuError::Lengths)?;
            let Some(r) = row.checked_sub(seg.first_row).filter(|&r| r < seg.rows) else {
                continue;
            };
            let bytes = seg.rows_bytes(r, 1).ok_or(CpuError::Lengths)?;
            ok(engine.dequantize(format, bytes, dest))?;
        }
        Ok(())
    })
}

/// `qmatvec` on one segment: for every row `r` of the segment and every row `i` of `x`,
/// `out_t[(first_row + r) · n + i] = Σ_k w[r][k] · x[i][k]` (`out_t` is the output transposed,
/// `out_cols × n`). The scalar variant accumulates as §5.2 says (`acc = 0; acc = acc + w_k · x_k`
/// for `k` from 0 to `in − 1`, in `f32`); the SIMD variants in their own fixed order. No scratch
/// memory: one dequantized block on the stack.
pub(crate) fn matvec(
    variant: Variant,
    format: QuantFormat,
    seg: Segment<'_>,
    shape: MatShape,
    x: &[f32],
    out_t: &mut [f32],
) -> Result<(), CpuError> {
    let engine = variant.engine()?;
    let MatShape { n, k, .. } = shape;
    let out_t = segment_output(format, seg, shape, x, out_t)?;
    let per_task = rows_per_task(k.saturating_mul(n));
    for_each_task(out_t, per_task * n, |t, out_t| {
        let rows = out_t.len() / n;
        let bytes = seg
            .rows_bytes(t * per_task, rows)
            .ok_or(CpuError::Lengths)?;
        ok(engine.matvec_rows(format, bytes, (n, k), x, out_t))
    })
}

/// The `f32` scratch of one `qmatmul` row panel: at most this many bytes, and at least one row
/// (§5.2, "Memory": one dequantized row panel per thread).
pub(crate) const PANEL_BYTES: usize = 1 << 20;

/// The rows of a `qmatmul` panel for rows of `k` elements (at most `rows`, at least 1).
pub(crate) fn panel_rows(k: usize, rows: usize) -> usize {
    (PANEL_BYTES / 4 / k.max(1)).clamp(1, rows.max(1))
}

/// `qmatmul` on one segment: each task dequantizes its rows of the weight (at most
/// [`panel_rows`] rows, one panel) into a scratch panel (one per `rayon` worker, allocated
/// fallibly), then computes every output element of those rows as one dot product in the order
/// of [`matvec`], so the result equals `matvec`'s bit for bit. `out_t` as in [`matvec`].
pub(crate) fn matmul(
    variant: Variant,
    format: QuantFormat,
    seg: Segment<'_>,
    shape: MatShape,
    x: &[f32],
    out_t: &mut [f32],
) -> Result<(), CpuError> {
    let engine = variant.engine()?;
    let MatShape { n, k, .. } = shape;
    let out_t = segment_output(format, seg, shape, x, out_t)?;
    let per_panel = panel_rows(k, seg.rows);
    // Tasks of `MIN_TASK_WORK` and at most one panel: a small weight with many rows of `x`
    // still splits.
    let per_task = rows_per_task(k.saturating_mul(n)).min(per_panel);
    let panel_len = per_task.checked_mul(k).ok_or(CpuError::Lengths)?;
    let task = |panel: &mut Result<Vec<f32>, CpuError>, t: usize, out_t: &mut [f32]| {
        let panel = panel.as_mut().map_err(|err| *err)?;
        let rows = out_t.len() / n;
        let bytes = seg
            .rows_bytes(t * per_task, rows)
            .ok_or(CpuError::Lengths)?;
        let panel = panel.get_mut(..rows * k).ok_or(CpuError::Lengths)?;
        ok(engine.dequantize(format, bytes, panel))?;
        ok(engine.dots(panel, (n, k), x, out_t))
    };
    let task_len = per_task * n;
    if out_t.len() <= task_len {
        return task(&mut scratch(panel_len), 0, out_t);
    }
    out_t
        .par_chunks_mut(task_len)
        .enumerate()
        .try_for_each_init(
            || scratch(panel_len),
            |panel, (t, out_t)| task(panel, t, out_t),
        )
}

/// A zeroed scratch buffer of `len` values, allocated fallibly.
fn scratch(len: usize) -> Result<Vec<f32>, CpuError> {
    let mut panel = Vec::new();
    panel
        .try_reserve_exact(len)
        .map_err(|_| CpuError::Allocation(len.saturating_mul(4)))?;
    panel.resize(len, 0.0);
    Ok(panel)
}

/// Checks the lengths of a `qmatvec`/`qmatmul` call on one segment and returns the segment's
/// rows of `out_t`.
fn segment_output<'o>(
    format: QuantFormat,
    seg: Segment<'_>,
    shape: MatShape,
    x: &[f32],
    out_t: &'o mut [f32],
) -> Result<&'o mut [f32], CpuError> {
    let MatShape { n, k, out_cols } = shape;
    if n == 0
        || k == 0
        || !seg.fits(out_cols)
        || !seg.has_row_len(format, k)
        || n.checked_mul(k) != Some(x.len())
        || n.checked_mul(out_cols) != Some(out_t.len())
    {
        return Err(CpuError::Lengths);
    }
    out_t
        .get_mut(seg.first_row * n..(seg.first_row + seg.rows) * n)
        .ok_or(CpuError::Lengths)
}

fn ok(done: bool) -> Result<(), CpuError> {
    if done { Ok(()) } else { Err(CpuError::Lengths) }
}

/// The scalar `qmatvec` rows (§5.2's order): per output element, `acc = 0; acc = acc + w_k · x_k`
/// for `k` ascending, block by block, with the output elements as the accumulators.
fn matvec_rows_scalar(
    format: QuantFormat,
    bytes: &[u8],
    (n, k): (usize, usize),
    x: &[f32],
    out_t: &mut [f32],
) -> bool {
    let block_size = format.block_size();
    let block_bytes = format.block_bytes();
    if n == 0 || !k.is_multiple_of(block_size) || !out_t.len().is_multiple_of(n) || x.len() != n * k
    {
        return false;
    }
    let row_bytes = k / block_size * block_bytes;
    if bytes.len() != out_t.len() / n * row_bytes {
        return false;
    }
    let mut block_values = [0f32; MAX_NATIVE_BLOCK];
    for (row, accs) in bytes.chunks_exact(row_bytes).zip(out_t.chunks_exact_mut(n)) {
        accs.fill(0.0);
        for (b, block) in row.chunks_exact(block_bytes).enumerate() {
            if !dequantize_native_block(format, block, &mut block_values) {
                return false;
            }
            let w = &block_values[..block_size];
            for (acc, x) in accs.iter_mut().zip(x.chunks_exact(k)) {
                for (&w_k, &x_k) in w.iter().zip(&x[b * block_size..][..block_size]) {
                    *acc += w_k * x_k;
                }
            }
        }
    }
    true
}

/// The scalar dot products of a dequantized panel, in [`matvec_rows_scalar`]'s order.
fn dots_scalar(panel: &[f32], (n, k): (usize, usize), x: &[f32], out_t: &mut [f32]) -> bool {
    if n == 0
        || k == 0
        || !out_t.len().is_multiple_of(n)
        || x.len() != n * k
        || panel.len() != out_t.len() / n * k
    {
        return false;
    }
    for (w, outs) in panel.chunks_exact(k).zip(out_t.chunks_exact_mut(n)) {
        for (out, x) in outs.iter_mut().zip(x.chunks_exact(k)) {
            let mut acc = 0f32;
            for (&w_k, &x_k) in w.iter().zip(x) {
                acc += w_k * x_k;
            }
            *out = acc;
        }
    }
    true
}

#[cfg(test)]
mod tests;
