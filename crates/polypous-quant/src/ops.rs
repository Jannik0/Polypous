//! The operations on quantized tensors (`docs/specs/quantization.md` §3 "Operations", §4):
//! [`dequantize`], [`dequantize_host`], [`qmatvec`], [`qmatmul`] and [`qget_rows`].
//!
//! Every input is checked before a kernel runs: shapes, dtypes, devices, ids and output sizes.
//! Then the op runs where the weight is: the CPU kernels (§5.2) for host storage and `cpu`
//! device storage (read in place through the backend's zero-copy view), the CubeCL kernels
//! (§5.1, `crate::gpu`) for device storage on a GPU.

use polypous_backend::device::DeviceId;
use polypous_backend::kernel_access;
use polypous_backend::{DType, DynTensor, TensorData};

use crate::block_type::BlockType;
use crate::cpu::{self, MatShape, Segment, Variant};
use crate::error::{Error, QuantErrorKind, Result};
use crate::half::{bf16_to_f32, f16_to_f32, f32_to_bf16_bits, f32_to_f16_bits};
use crate::qtensor::{Layout, QStorage, QTensor};

/// Dequantizes host block bytes of any [`BlockType`] (native, §2.3, or fallback, §2.6) to `f32`,
/// bit-exactly as quantization.md defines it (gguf-py 0.19.0's `gguf.quants.dequantize`).
///
/// `shape` is the tensor's shape in graph order, checked like a [`QTensor`]'s (`InvalidShape`,
/// `SizeOverflow`, `LayoutMismatch`); the output (`rows · row_len` values, row-major) is
/// allocated fallibly after the check (`AllocationFailed`). Any byte pattern is valid block data.
pub fn dequantize_host(ty: BlockType, blocks: &[u8], shape: &[usize]) -> Result<Vec<f32>> {
    let layout = Layout::new(ty, shape)?;
    layout.check_len(ty, shape, blocks.len())?;
    let mut out = zeroed(element_count(&layout)?, "the dequantized values")?;
    if !crate::dequant::dequantize_into(ty, blocks, &mut out) {
        return Err(internal(
            "dequantize_host: block and output lengths disagree",
        ));
    }
    Ok(out)
}

/// Dequantizes `w` to an `f32` `DynTensor` of `w`'s shape on the storage's device (`cpu` for host
/// storage), bit-exactly (quantization.md §4, §6).
///
/// `OutputTooLarge` if the output is not strictly below the device's largest buffer.
pub fn dequantize(w: &QTensor) -> Result<DynTensor> {
    dequantize_with(Variant::best(), w)
}

pub(crate) fn dequantize_with(variant: Variant, w: &QTensor) -> Result<DynTensor> {
    let device = weight_device(w);
    let layout = *w.layout();
    let count = element_count(&layout)?;
    check_output(device, count, DType::F32)?;
    if is_gpu(device) {
        return gpu_dequantize(w, device);
    }
    let mut out = zeroed(count, "the dequantized values")?;
    for_each_segment(w, |seg| {
        let start = seg.first_row * layout.row_len;
        let len = seg.rows * layout.row_len;
        let out = out
            .get_mut(start..start + len)
            .ok_or_else(|| internal("dequantize: segment lengths disagree"))?;
        cpu::dequantize_rows(variant, w.format(), seg.bytes, layout.row_len, out)
            .map_err(|err| cpu_error("dequantize", err))
    })?;
    to_tensor(&out, w.shape(), DType::F32, device)
}

/// `y = x · dequant(W)ᵀ (+ bias)` for few rows of activations (quantization.md §4): `x` of shape
/// `[…, in]` with `in = w.row_len()` and dtype `f32`, `f16` or `bf16` (the compute dtype), `w` of
/// shape `[out, in]`, `bias` of shape `[out]` in `x`'s dtype. The result is `[…, out]` in `x`'s
/// dtype, accumulated in `f32` and rounded once (§5.2).
///
/// The runtime picks `qmatvec` for at most 8 activation rows and [`qmatmul`] above; both accept
/// any row count and give the same values on the CPU.
pub fn qmatvec(x: &DynTensor, w: &QTensor, bias: Option<&DynTensor>) -> Result<DynTensor> {
    linear(Variant::best(), Linear::MatVec, x, w, bias)
}

/// As [`qmatvec`], for many rows of activations (prompt prefill, ASR, diffusion): on the CPU,
/// dequantized row panels of the weight times `x` (quantization.md §4, §5.2).
pub fn qmatmul(x: &DynTensor, w: &QTensor, bias: Option<&DynTensor>) -> Result<DynTensor> {
    linear(Variant::best(), Linear::MatMul, x, w, bias)
}

/// Which `nn.linear` kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Linear {
    MatVec,
    MatMul,
}

impl Linear {
    fn name(self) -> &'static str {
        match self {
            Linear::MatVec => "qmatvec",
            Linear::MatMul => "qmatmul",
        }
    }
}

pub(crate) fn linear(
    variant: Variant,
    kind: Linear,
    x: &DynTensor,
    w: &QTensor,
    bias: Option<&DynTensor>,
) -> Result<DynTensor> {
    let op = kind.name();
    let device = weight_device(w);
    let layout = *w.layout();
    if w.shape().len() != 2 {
        return Err(Error::new(
            QuantErrorKind::ShapeMismatch,
            format!(
                "{op}: the weight must have shape [out, in], got {:?}",
                w.shape()
            ),
        ));
    }
    let dtype = x.dtype();
    check_compute_dtype(op, "x", dtype)?;
    check_device(op, "x", x.device(), device)?;
    let x_shape = x.shape();
    let Some((&k, batch)) = x_shape.split_last() else {
        return Err(Error::new(
            QuantErrorKind::ShapeMismatch,
            format!("{op}: x has no dims"),
        ));
    };
    if k != layout.row_len {
        return Err(Error::new(
            QuantErrorKind::ShapeMismatch,
            format!(
                "{op}: x has shape {x_shape:?}, but its last dim must be the weight's row length \
                 {} (weight shape {:?})",
                layout.row_len,
                w.shape()
            ),
        ));
    }
    let out_cols = layout.rows;
    if let Some(bias) = bias {
        if bias.dtype() != dtype {
            return Err(Error::new(
                QuantErrorKind::DtypeMismatch,
                format!("{op}: bias has dtype {}, x has {dtype}", bias.dtype()),
            ));
        }
        check_device(op, "bias", bias.device(), device)?;
        if bias.shape() != [out_cols] {
            return Err(Error::new(
                QuantErrorKind::ShapeMismatch,
                format!(
                    "{op}: bias has shape {:?}, but must be [{out_cols}]",
                    bias.shape()
                ),
            ));
        }
    }
    let n = batch
        .iter()
        .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
        .ok_or_else(|| Error::overflow(format!("{op}: the row count of x {x_shape:?}")))?;
    let out_count = n
        .checked_mul(out_cols)
        .ok_or_else(|| Error::overflow(format!("{op}: the output size")))?;
    let mut out_shape = batch.to_vec();
    out_shape.push(out_cols);
    check_output(device, out_count, dtype)?;
    if out_count == 0 {
        return to_tensor(&[], &out_shape, dtype, device);
    }
    if is_gpu(device) {
        return gpu_linear(kind, x, w, bias, n, &out_shape, device);
    }

    let xs = read_floats(x, op, "x")?;
    let bias = bias.map(|bias| read_floats(bias, op, "bias")).transpose()?;
    let shape = MatShape { n, k, out_cols };
    // The CPU kernels write the output transposed (`out_cols × n`, crate::cpu); for one row of
    // `x` that is the output itself.
    let mut out_t = zeroed(out_count, "the output")?;
    for_each_segment(w, |seg| {
        match kind {
            Linear::MatVec => cpu::matvec(variant, w.format(), seg, shape, &xs, &mut out_t),
            Linear::MatMul => cpu::matmul(variant, w.format(), seg, shape, &xs, &mut out_t),
        }
        .map_err(|err| cpu_error(op, err))
    })?;
    let mut out = if n == 1 {
        out_t
    } else {
        let mut out = zeroed(out_count, "the output")?;
        for (r, column) in out_t.chunks_exact(n).enumerate() {
            for (i, &v) in column.iter().enumerate() {
                out[i * out_cols + r] = v;
            }
        }
        out
    };
    if let Some(bias) = &bias {
        for row in out.chunks_exact_mut(out_cols) {
            for (y, &b) in row.iter_mut().zip(bias) {
                *y += b;
            }
        }
    }
    to_tensor(&out, &out_shape, dtype, device)
}

/// `out = dequant(W)[ids]` for `nn.embedding` (quantization.md §4): `w` of shape `[rows, dim]`,
/// `ids` of dtype `i32` or `i64` and any shape `[…]`, the result `[…, dim]` in `dtype` (`f32`,
/// `f16` or `bf16`, the compute dtype), each value rounded once from its exact `f32`
/// dequantization (exact for `f32`). Only the selected rows are dequantized.
///
/// Ids outside `[0, rows)` are `IndexOutOfRange`, checked before any row is read.
pub fn qget_rows(w: &QTensor, ids: &DynTensor, dtype: DType) -> Result<DynTensor> {
    qget_rows_with(Variant::best(), w, ids, dtype)
}

pub(crate) fn qget_rows_with(
    variant: Variant,
    w: &QTensor,
    ids: &DynTensor,
    dtype: DType,
) -> Result<DynTensor> {
    const OP: &str = "qget_rows";
    let device = weight_device(w);
    let layout = *w.layout();
    if w.shape().len() != 2 {
        return Err(Error::new(
            QuantErrorKind::ShapeMismatch,
            format!(
                "{OP}: the weight must have shape [rows, dim], got {:?}",
                w.shape()
            ),
        ));
    }
    check_compute_dtype(OP, "the output", dtype)?;
    if !matches!(ids.dtype(), DType::I32 | DType::I64) {
        return Err(Error::new(
            QuantErrorKind::DtypeMismatch,
            format!("{OP}: ids must be i32 or i64, got {}", ids.dtype()),
        ));
    }
    check_device(OP, "ids", ids.device(), device)?;
    let ids_shape = ids.shape();
    let mut out_shape = ids_shape.clone();
    out_shape.push(layout.row_len);
    let count = ids_shape
        .iter()
        .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
        .ok_or_else(|| Error::overflow(format!("{OP}: the id count of {ids_shape:?}")))?;
    let out_count = count
        .checked_mul(layout.row_len)
        .ok_or_else(|| Error::overflow(format!("{OP}: the output size")))?;
    check_output(device, out_count, dtype)?;
    let rows = read_ids(ids, layout.rows)?;
    if out_count == 0 {
        return to_tensor(&[], &out_shape, dtype, device);
    }
    if is_gpu(device) {
        return gpu_get_rows(w, &rows, &out_shape, dtype, device);
    }

    let mut out = zeroed(out_count, "the output")?;
    for_each_segment(w, |seg| {
        cpu::get_rows(variant, w.format(), seg, &rows, layout.row_len, &mut out)
            .map_err(|err| cpu_error(OP, err))
    })?;
    to_tensor(&out, &out_shape, dtype, device)
}

// ---------------------------------------------------------------------------------------------
// Checks and helpers
// ---------------------------------------------------------------------------------------------

/// The device a weight's kernels run on: its chunks' device, or `cpu` for host storage (the CPU
/// kernels read host memory directly, §3).
fn weight_device(w: &QTensor) -> DeviceId {
    w.device().unwrap_or(DeviceId::Cpu)
}

fn check_compute_dtype(op: &str, what: &str, dtype: DType) -> Result<()> {
    if matches!(dtype, DType::F32 | DType::F16 | DType::BF16) {
        Ok(())
    } else {
        Err(Error::new(
            QuantErrorKind::DtypeMismatch,
            format!("{op}: {what} must be f32, f16 or bf16 (the compute dtype), got {dtype}"),
        ))
    }
}

fn check_device(op: &str, what: &str, got: DeviceId, weight: DeviceId) -> Result<()> {
    if got == weight {
        Ok(())
    } else {
        Err(Error::new(
            QuantErrorKind::DeviceMismatch,
            format!("{op}: {what} is on {got}, the weight on {weight}"),
        ))
    }
}

fn element_count(layout: &Layout) -> Result<usize> {
    layout
        .rows
        .checked_mul(layout.row_len)
        .ok_or_else(|| Error::overflow("the element count"))
}

/// `OutputTooLarge` unless `count` values of `dtype` are strictly below `device`'s largest
/// buffer (§3).
fn check_output(device: DeviceId, count: usize, dtype: DType) -> Result<()> {
    let bytes = count
        .checked_mul(dtype.size_bytes())
        .ok_or_else(|| Error::overflow(format!("an output of {count} {dtype} values")))?;
    let limit = kernel_access::max_buffer_bytes(device)
        .map_err(|err| Error::backend(format!("the largest buffer of {device}"), err))?;
    if bytes >= limit {
        return Err(Error::new(
            QuantErrorKind::OutputTooLarge,
            format!(
                "an output of {bytes} bytes is not strictly below the largest buffer of {device} \
                 ({limit} bytes)"
            ),
        ));
    }
    Ok(())
}

/// Whether the op runs on the GPU kernels: `device` (the weight's) is not the CPU. Host storage
/// counts as `cpu` (§3).
fn is_gpu(device: DeviceId) -> bool {
    device != DeviceId::Cpu
}

#[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
fn gpu_dequantize(w: &QTensor, device: DeviceId) -> Result<DynTensor> {
    crate::gpu::dequantize(w, device)
}

#[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
fn gpu_linear(
    kind: Linear,
    x: &DynTensor,
    w: &QTensor,
    bias: Option<&DynTensor>,
    n: usize,
    out_shape: &[usize],
    device: DeviceId,
) -> Result<DynTensor> {
    crate::gpu::linear(crate::gpu::LinearCall {
        kind,
        x,
        w,
        bias,
        n,
        out_shape,
        device,
    })
}

#[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
fn gpu_get_rows(
    w: &QTensor,
    rows: &[usize],
    out_shape: &[usize],
    dtype: DType,
    device: DeviceId,
) -> Result<DynTensor> {
    crate::gpu::get_rows(w, rows, out_shape, dtype, device)
}

/// Without a GPU backend compiled in, no tensor can be on a GPU; reported, never assumed.
#[cfg(not(any(feature = "cuda", feature = "vulkan", feature = "metal")))]
fn no_gpu_kernels(device: DeviceId) -> Error {
    Error::new(
        QuantErrorKind::Backend,
        format!("{device}: polypous-quant was built without a GPU backend (cuda, vulkan, metal)"),
    )
}

#[cfg(not(any(feature = "cuda", feature = "vulkan", feature = "metal")))]
fn gpu_dequantize(_: &QTensor, device: DeviceId) -> Result<DynTensor> {
    Err(no_gpu_kernels(device))
}

#[cfg(not(any(feature = "cuda", feature = "vulkan", feature = "metal")))]
fn gpu_linear(
    _: Linear,
    _: &DynTensor,
    _: &QTensor,
    _: Option<&DynTensor>,
    _: usize,
    _: &[usize],
    device: DeviceId,
) -> Result<DynTensor> {
    Err(no_gpu_kernels(device))
}

#[cfg(not(any(feature = "cuda", feature = "vulkan", feature = "metal")))]
fn gpu_get_rows(
    _: &QTensor,
    _: &[usize],
    _: &[usize],
    _: DType,
    device: DeviceId,
) -> Result<DynTensor> {
    Err(no_gpu_kernels(device))
}

/// Runs `f` on every segment of `w`'s rows, in row order: the host bytes as one segment, or each
/// `cpu` chunk through the backend's zero-copy view (valid only during the call).
fn for_each_segment(w: &QTensor, mut f: impl FnMut(Segment<'_>) -> Result<()>) -> Result<()> {
    let layout = w.layout();
    match w.storage() {
        QStorage::Host(blocks) => f(Segment {
            first_row: 0,
            rows: layout.rows,
            row_bytes: layout.row_bytes,
            bytes: blocks.bytes()?,
        }),
        QStorage::Device(chunks) => {
            for chunk in chunks {
                let len = chunk
                    .rows()
                    .checked_mul(layout.row_bytes)
                    .ok_or_else(|| Error::overflow("a chunk's size"))?;
                kernel_access::with_flex_bytes(chunk.words(), |bytes| {
                    let bytes = bytes.get(..len).ok_or_else(|| {
                        Error::new(
                            QuantErrorKind::LayoutMismatch,
                            format!("a chunk holds {} bytes, not {len}", bytes.len()),
                        )
                    })?;
                    f(Segment {
                        first_row: chunk.first_row(),
                        rows: chunk.rows(),
                        row_bytes: layout.row_bytes,
                        bytes,
                    })
                })
                .map_err(|err| Error::backend("reading a chunk's bytes in place", err))??;
            }
            Ok(())
        }
    }
}

/// The values of a float tensor on the CPU, converted to `f32` exactly.
fn read_floats(tensor: &DynTensor, op: &str, what: &str) -> Result<Vec<f32>> {
    let data = tensor
        .to_data()
        .map_err(|err| Error::backend(format!("{op}: reading {what}"), err))?;
    let width = data.dtype.size_bytes();
    let count = data.bytes.len() / width;
    let mut out = Vec::new();
    out.try_reserve_exact(count)
        .map_err(|_| Error::allocation(what, count.saturating_mul(4)))?;
    match data.dtype {
        DType::F32 => out.extend(
            data.bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])),
        ),
        DType::F16 => out.extend(
            data.bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| f16_to_f32(u16::from_le_bytes([b[0], b[1]]))),
        ),
        DType::BF16 => out.extend(
            data.bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| bf16_to_f32(u16::from_le_bytes([b[0], b[1]]))),
        ),
        other => {
            return Err(Error::new(
                QuantErrorKind::DtypeMismatch,
                format!("{op}: {what} must be f32, f16 or bf16, got {other}"),
            ));
        }
    }
    Ok(out)
}

/// The ids of `qget_rows` as row indices, after checking every one is in `[0, rows)`
/// (`IndexOutOfRange` names the smallest negative id, else the largest one out of range).
fn read_ids(ids: &DynTensor, rows: usize) -> Result<Vec<usize>> {
    let data = ids
        .to_data()
        .map_err(|err| Error::backend("qget_rows: reading ids", err))?;
    let values: Vec<i64> = match data.dtype {
        DType::I32 => data
            .bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| i64::from(i32::from_le_bytes([b[0], b[1], b[2], b[3]])))
            .collect(),
        DType::I64 => data
            .bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| i64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
            .collect(),
        other => {
            return Err(Error::new(
                QuantErrorKind::DtypeMismatch,
                format!("qget_rows: ids must be i32 or i64, got {other}"),
            ));
        }
    };
    let in_range = |id: i64| usize::try_from(id).ok().filter(|&r| r < rows);
    if let Some(&bad) = values
        .iter()
        .filter(|&&id| id < 0)
        .min()
        .or_else(|| values.iter().filter(|&&id| in_range(id).is_none()).max())
    {
        return Err(Error::new(
            QuantErrorKind::IndexOutOfRange,
            format!("qget_rows: id {bad} is out of range: valid ids are 0 to {rows} (exclusive)"),
        ));
    }
    // Every id is in range: the `filter_map` keeps them all.
    Ok(values.into_iter().filter_map(in_range).collect())
}

/// A zeroed `f32` buffer of `count` values, allocated fallibly.
fn zeroed(count: usize, what: &str) -> Result<Vec<f32>> {
    let mut out = Vec::new();
    out.try_reserve_exact(count)
        .map_err(|_| Error::allocation(what, count.saturating_mul(4)))?;
    out.resize(count, 0.0);
    Ok(out)
}

/// Rounds `values` once to `dtype` and uploads them as a `DynTensor` of `shape` on `device`.
fn to_tensor(values: &[f32], shape: &[usize], dtype: DType, device: DeviceId) -> Result<DynTensor> {
    if shape.len() > DynTensor::MAX_RANK {
        return Err(Error::new(
            QuantErrorKind::ShapeMismatch,
            format!(
                "the output shape {shape:?} has rank {}, above the largest supported rank {}",
                shape.len(),
                DynTensor::MAX_RANK
            ),
        ));
    }
    let len = values
        .len()
        .checked_mul(dtype.size_bytes())
        .ok_or_else(|| Error::overflow("the output's bytes"))?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(len)
        .map_err(|_| Error::allocation("the output's bytes", len))?;
    match dtype {
        DType::F16 => {
            for &v in values {
                bytes.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
            }
        }
        DType::BF16 => {
            for &v in values {
                bytes.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
            }
        }
        _ => {
            for &v in values {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
    let shape = shape.iter().map(|&dim| dim as u64).collect();
    let data = TensorData::new(dtype, shape, bytes)
        .map_err(|err| Error::backend("building the output", err))?;
    DynTensor::from_data(&data, device)
        .map_err(|err| Error::backend(format!("uploading the output to {device}"), err))
}

/// A CPU kernel's error as the op's error.
fn cpu_error(op: &str, err: cpu::CpuError) -> Error {
    match err {
        cpu::CpuError::Lengths => internal(&format!("{op}: kernel lengths disagree")),
        cpu::CpuError::Allocation(bytes) => Error::allocation("a dequantized row panel", bytes),
        cpu::CpuError::Unavailable(variant) => Error::new(
            QuantErrorKind::Backend,
            format!(
                "{op}: the CPU kernel variant {} is not supported by this CPU",
                variant.name()
            ),
        ),
    }
}

/// An invariant that the checks above guarantee did not hold: a bug, reported as an error rather
/// than a panic.
fn internal(what: &str) -> Error {
    Error::new(
        QuantErrorKind::Backend,
        format!("internal error (a bug in polypous-quant): {what}"),
    )
}

#[cfg(test)]
mod tests;
