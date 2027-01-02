//! The GPU side of the quantized ops (`docs/specs/quantization.md` §5.1, ADR-0015 decision 2):
//! launches of the CubeCL kernels of [`kernels`] on weights in [`QStorage::Device`] on a CubeCL
//! device (CUDA, Vulkan, Metal).
//!
//! `crate::ops` checks every input first (shapes, dtypes, devices, ids, output sizes) and calls
//! these functions only for device storage on a GPU; they check what the launches need on top:
//! the buffers' dtypes and lengths, and that every count fits a kernel's 32-bit indices.
//!
//! - **One launch per chunk** (§5.1, "Launch"), on the CubeCL client of the chunk being read,
//!   from the calling thread, so the kernels are ordered after the ops before them. Every launch
//!   writes its own rows of the output (`dequantize`, `qmatvec`, `qmatmul`) or the outputs of the
//!   ids in its rows (`qget_rows`) into one buffer allocated before the first launch.
//! - **f16/bf16 outputs** are computed in `f32` and rounded once by [`kernels::pack_half`] into
//!   the output's words. The `f32` values go to a scratch buffer, filled and packed in groups of
//!   output rows so that it stays strictly below the device's largest buffer and every group
//!   starts on a whole output word.
//! - Every output is an ordinary `DynTensor` on the weight's device, built from the kernel's
//!   buffer by `polypous-backend`'s kernel-access helper.

mod kernels;

#[cfg(test)]
pub(crate) mod tests;

use cubecl::client::Client;
use cubecl::prelude::*;
use cubecl::server::Handle;
use polypous_backend::device::DeviceId;
use polypous_backend::kernel_access::{self, CubeParts};
use polypous_backend::{DType, DynTensor};

use crate::block_type::QuantFormat;
use crate::error::{Error, QuantErrorKind, Result};
use crate::ops::Linear;
use crate::qtensor::{QChunk, QStorage, QTensor};

/// Units per cube of the element-wise kernels.
const CUBE_UNITS: u32 = 256;

/// The cubes of one launch dimension: at most this many, then a second dimension (65,535 is the
/// smallest `maxComputeWorkGroupCount` Vulkan allows and CUDA's limit for `y`).
const MAX_CUBES_PER_DIM: u32 = 65_535;

/// The comptime code of `format` for the kernels.
fn format_code(format: QuantFormat) -> u32 {
    match format {
        QuantFormat::Q8_0 => kernels::FORMAT_Q8_0,
        QuantFormat::Q4_K => kernels::FORMAT_Q4_K,
        QuantFormat::Q5_K => kernels::FORMAT_Q5_K,
        QuantFormat::Q6_K => kernels::FORMAT_Q6_K,
    }
}

/// The comptime code of a compute dtype, for reading `x` and for packing outputs.
fn dtype_code(dtype: DType) -> Result<u32> {
    match dtype {
        DType::F32 => Ok(kernels::DTYPE_F32),
        DType::F16 => Ok(kernels::DTYPE_F16),
        DType::BF16 => Ok(kernels::DTYPE_BF16),
        other => Err(internal(&format!("{other} is not a compute dtype"))),
    }
}

/// A count or offset as a kernel's `u32` argument; one that doesn't fit is reported, never
/// truncated.
fn arg(value: usize, what: &str) -> Result<u32> {
    u32::try_from(value).map_err(|_| {
        Error::new(
            QuantErrorKind::Backend,
            format!(
                "{what} ({value}) is above the 32-bit range of the GPU kernels' indices (the \
                 largest buffer of this device allows it, the kernels don't)"
            ),
        )
    })
}

/// A buffer argument of `len` elements of `width` bytes on `handle`, after checking that the
/// handle holds them.
#[allow(unsafe_code)]
fn buffer(handle: &Handle, len: usize, width: usize, what: &str) -> Result<BufferArg> {
    let bytes = len
        .checked_mul(width)
        .ok_or_else(|| Error::overflow(format!("the bytes of {what}")))?;
    let have = handle.size_in_used();
    if u64::try_from(bytes).map_or(true, |bytes| bytes > have) || len == 0 {
        return Err(internal(&format!(
            "{what}: a binding of {len} elements of {width} bytes on a buffer of {have} bytes"
        )));
    }
    // SAFETY: the binding covers `len · width` bytes, which the check above shows lie within the
    // handle's buffer; the kernels index it only below `len` (their counts come from the same
    // checked shapes).
    Ok(unsafe { BufferArg::from_raw_parts(handle.clone(), len) })
}

/// The chunks of device storage.
fn chunks(w: &QTensor) -> Result<&[QChunk]> {
    match w.storage() {
        QStorage::Device(chunks) => Ok(chunks),
        QStorage::Host(_) => Err(internal("a GPU kernel on host storage")),
    }
}

/// A chunk's words as a kernel input: `i32`, contiguous, on a CubeCL device, holding the chunk's
/// rows. Returns the parts and the number of words.
fn chunk_parts(chunk: &QChunk, row_bytes: usize) -> Result<(CubeParts, usize)> {
    let words = chunk.words();
    if words.dtype() != DType::I32 || words.rank() != 1 {
        return Err(internal("a chunk's words are not a rank-1 i32 tensor"));
    }
    let parts = kernel_access::cube_parts(words)
        .map_err(|err| Error::backend("binding a weight chunk", err))?;
    if !parts.is_contiguous() {
        return Err(internal("a chunk's words are not contiguous"));
    }
    let count = parts.shape.first().copied().unwrap_or(0);
    let need = chunk
        .rows()
        .checked_mul(row_bytes)
        .ok_or_else(|| Error::overflow("a chunk's bytes"))?
        .div_ceil(4);
    if count < need || count == 0 {
        return Err(internal(&format!(
            "a chunk of {} rows has {count} words, not {need}",
            chunk.rows()
        )));
    }
    arg(count, "a chunk's word count")?;
    Ok((parts, count))
}

/// The cube count of an element-wise launch of `units` units.
fn elementwise(client: &Client, units: usize) -> (CubeCount, CubeDim) {
    let dim = CubeDim::new_1d(CUBE_UNITS);
    (
        cubecl::calculate_cube_count_elemwise(client, units, dim),
        dim,
    )
}

/// The cube count for `cubes` cubes, spread over two dimensions above [`MAX_CUBES_PER_DIM`].
fn spread(cubes: u32) -> CubeCount {
    let x = cubes.clamp(1, MAX_CUBES_PER_DIM);
    CubeCount::Static(x, cubes.div_ceil(x), 1)
}

/// An `f32` output buffer of `count` values on `client`.
fn empty_f32(client: &Client, count: usize) -> Result<Handle> {
    let bytes = count
        .checked_mul(4)
        .ok_or_else(|| Error::overflow("an output's bytes"))?;
    Ok(client.empty(bytes.max(4)))
}

/// The output of `count` values of `dtype` (`shape`) as a `DynTensor`: `f32` values as they are,
/// `f16`/`bf16` packed two per word.
fn output_tensor(
    handle: Handle,
    shape: &[usize],
    dtype: DType,
    device: DeviceId,
) -> Result<DynTensor> {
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
    kernel_access::from_cube_handle(handle, shape, dtype, device)
        .map_err(|err| Error::backend("wrapping a kernel's output", err))
}

/// The buffer of a `count`-value output in `dtype`: `count` `f32`s, or `ceil(count / 2)` words
/// of packed halves.
fn empty_output(client: &Client, count: usize, dtype: DType) -> Result<Handle> {
    match dtype {
        DType::F32 => empty_f32(client, count),
        _ => {
            let bytes = count
                .div_ceil(2)
                .checked_mul(4)
                .ok_or_else(|| Error::overflow("an output's bytes"))?;
            Ok(client.empty(bytes.max(4)))
        }
    }
}

/// Rows per group of the `f32` scratch of an `f16`/`bf16` output whose rows have `row_elems`
/// values: the most rows whose `f32` values stay strictly below `limit` bytes, an even number
/// unless `row_elems` is, so every group but the last covers whole output words.
fn group_rows(rows: usize, row_elems: usize, limit: usize) -> Result<usize> {
    let row_bytes = row_elems
        .checked_mul(4)
        .ok_or_else(|| Error::overflow("an output row's bytes"))?;
    let mut per_group = (limit.saturating_sub(1) / row_bytes.max(1)).min(rows);
    if per_group < rows && row_elems % 2 == 1 {
        per_group -= per_group % 2;
    }
    if per_group == 0 {
        return Err(Error::new(
            QuantErrorKind::OutputTooLarge,
            format!(
                "the f32 values of one or two output rows ({row_elems} values each) are not \
                 strictly below the device's largest buffer ({limit} bytes)"
            ),
        ));
    }
    Ok(per_group)
}

/// Rounds `count` `f32` values of `src` to `dtype` into `dst` from word `dst_offset` on.
fn pack(
    client: &Client,
    src: &Handle,
    dst: &Handle,
    dst_words: usize,
    count: usize,
    dst_offset: usize,
    dtype: DType,
) -> Result<()> {
    let words = count.div_ceil(2);
    let (cubes, dim) = elementwise(client, words);
    kernels::pack_half::launch(
        client,
        cubes,
        dim,
        buffer(src, count, 4, "the f32 scratch")?,
        buffer(dst, dst_words, 4, "the packed output")?,
        arg(count, "a packed group")?,
        arg(dst_offset, "a packed group's offset")?,
        dtype_code(dtype)?,
    );
    Ok(())
}

/// `dequantize` (§4) on device storage: one launch per chunk into one `f32` output.
pub(crate) fn dequantize(w: &QTensor, device: DeviceId) -> Result<DynTensor> {
    let layout = *w.layout();
    let count = layout
        .rows
        .checked_mul(layout.row_len)
        .ok_or_else(|| Error::overflow("the element count"))?;
    arg(count, "the output's element count")?;
    let chunks = chunks(w)?;
    let blocks_per_row = layout.row_len / w.format().block_size();
    let mut out: Option<(Client, Handle)> = None;
    for chunk in chunks {
        let (parts, words) = chunk_parts(chunk, layout.row_bytes)?;
        let client = &parts.client;
        let (_, out_handle) = out.get_or_insert_with(|| (client.clone(), client.empty(count * 4)));
        let elems = chunk.rows() * layout.row_len;
        let (cubes, dim) = elementwise(client, elems);
        kernels::dequantize_kernel::launch(
            client,
            cubes,
            dim,
            buffer(&parts.handle, words, 4, "a weight chunk")?,
            buffer(out_handle, count, 4, "the output")?,
            arg(elems, "a chunk's element count")?,
            arg(layout.row_len, "the row length")?,
            arg(blocks_per_row, "the blocks per row")?,
            arg(
                chunk.first_row() * layout.row_len,
                "a chunk's output offset",
            )?,
            format_code(w.format()),
        );
    }
    let (_, handle) = out.ok_or_else(|| internal("dequantize: no chunks"))?;
    output_tensor(handle, w.shape(), DType::F32, device)
}

/// The inputs of one `nn.linear` call on the GPU, checked by `crate::ops::linear`.
pub(crate) struct LinearCall<'a> {
    pub(crate) kind: Linear,
    pub(crate) x: &'a DynTensor,
    pub(crate) w: &'a QTensor,
    pub(crate) bias: Option<&'a DynTensor>,
    /// Rows of `x` (the product of all dims but the last).
    pub(crate) n: usize,
    pub(crate) out_shape: &'a [usize],
    pub(crate) device: DeviceId,
}

/// `qmatvec`/`qmatmul` (§4) on device storage: `x` and the bias read in place (made contiguous
/// first if they are strided), one launch per chunk and group of output rows.
pub(crate) fn linear(call: LinearCall<'_>) -> Result<DynTensor> {
    let LinearCall {
        kind,
        x,
        w,
        bias,
        n,
        out_shape,
        device,
    } = call;
    let layout = *w.layout();
    let k = layout.row_len;
    let out_cols = layout.rows;
    let dtype = x.dtype();
    let count = n
        .checked_mul(out_cols)
        .ok_or_else(|| Error::overflow("the output size"))?;
    arg(count, "the output's element count")?;
    let x_elems = n
        .checked_mul(k)
        .ok_or_else(|| Error::overflow("the element count of x"))?;
    // `k` is a multiple of 32, so the halves of `x` fill whole words.
    let x_words = match dtype {
        DType::F32 => x_elems,
        _ => x_elems / 2,
    };
    // The kernels index `x` by element, not by word, so the element count must fit as well.
    arg(x_elems, "the element count of x")?;
    let x_parts =
        kernel_access::flat_cube_parts(x).map_err(|err| Error::backend("binding x", err))?;
    let bias_f32 = bias
        .map(|bias| bias.clone().cast(DType::F32))
        .transpose()
        .map_err(|err| Error::backend("converting the bias to f32", err))?;
    let bias_parts = bias_f32
        .as_ref()
        .map(kernel_access::flat_cube_parts)
        .transpose()
        .map_err(|err| Error::backend("binding the bias", err))?;
    let client = &x_parts.client;
    // Kernels need a bias binding even without a bias; it is never read then.
    let no_bias = client.empty(4);
    let bias_handle = bias_parts.as_ref().map_or(&no_bias, |parts| &parts.handle);
    let bias_len = if bias_parts.is_some() { out_cols } else { 1 };

    let out = empty_output(client, count, dtype)?;
    let out_words = match dtype {
        DType::F32 => count,
        _ => count.div_ceil(2),
    };
    let limit = kernel_access::max_buffer_bytes(device)
        .map_err(|err| Error::backend(format!("the largest buffer of {device}"), err))?;
    // f32 outputs are written in place, in one group; f16/bf16 through the f32 scratch.
    let per_group = match dtype {
        DType::F32 => n.max(1),
        _ => group_rows(n, out_cols, limit)?,
    };
    let scratch = match dtype {
        DType::F32 => None,
        _ => Some(empty_f32(client, per_group * out_cols)?),
    };
    let x_code = dtype_code(dtype)?;
    let format = format_code(w.format());
    let blocks_per_row = layout.row_len / w.format().block_size();
    let mut row0 = 0;
    while row0 < n {
        let rows = per_group.min(n - row0);
        let (target, target_len) = match &scratch {
            None => (&out, count),
            Some(scratch) => (scratch, per_group * out_cols),
        };
        for chunk in chunks(w)? {
            let (parts, words) = chunk_parts(chunk, layout.row_bytes)?;
            let dims = kernels::LinearDimsLaunch::new(
                arg(rows, "the rows of x")?,
                arg(k, "the row length")?,
                arg(row0, "a group's first row")?,
                arg(chunk.rows(), "a chunk's rows")?,
                arg(chunk.first_row(), "a chunk's first row")?,
                arg(out_cols, "the output columns")?,
                arg(blocks_per_row, "the blocks per row")?,
            );
            let words_arg = buffer(&parts.handle, words, 4, "a weight chunk")?;
            let x_arg = buffer(&x_parts.handle, x_words, 4, "x")?;
            let bias_arg = buffer(bias_handle, bias_len, 4, "the bias")?;
            let out_arg = buffer(target, target_len, 4, "the output")?;
            match kind {
                Linear::MatVec => {
                    let units = rows
                        .checked_mul(chunk.rows())
                        .ok_or_else(|| Error::overflow("a launch's units"))?;
                    arg(units, "a launch's units")?;
                    let (cubes, dim) = elementwise(&parts.client, units);
                    kernels::matvec_kernel::launch(
                        &parts.client,
                        cubes,
                        dim,
                        words_arg,
                        x_arg,
                        bias_arg,
                        out_arg,
                        dims,
                        format,
                        x_code,
                        bias.is_some(),
                    );
                }
                Linear::MatMul => {
                    let tile = kernels::TILE as usize;
                    let tiles_c = chunk.rows().div_ceil(tile);
                    let tiles = tiles_c
                        .checked_mul(rows.div_ceil(tile))
                        .ok_or_else(|| Error::overflow("a launch's tiles"))?;
                    let tiles = arg(tiles, "a launch's tiles")?;
                    kernels::matmul_kernel::launch(
                        &parts.client,
                        spread(tiles),
                        CubeDim::new_2d(kernels::TILE, kernels::TILE),
                        words_arg,
                        x_arg,
                        bias_arg,
                        out_arg,
                        dims,
                        arg(tiles_c, "a launch's tiles")?,
                        tiles,
                        format,
                        x_code,
                        bias.is_some(),
                    );
                }
            }
        }
        if let Some(scratch) = &scratch {
            // `row0 · out_cols` is even whenever `out_cols` is odd (`group_rows`), so the
            // group starts on a whole word.
            pack(
                client,
                scratch,
                &out,
                out_words,
                rows * out_cols,
                row0 * out_cols / 2,
                dtype,
            )?;
        }
        row0 += rows;
    }
    output_tensor(out, out_shape, dtype, device)
}

/// `qget_rows` (§4) on device storage for `rows`, the checked ids as row indices: per chunk, the
/// ids whose rows it holds are uploaded as `(output row, chunk row)` pairs and dequantized.
pub(crate) fn get_rows(
    w: &QTensor,
    rows: &[usize],
    out_shape: &[usize],
    dtype: DType,
    device: DeviceId,
) -> Result<DynTensor> {
    let layout = *w.layout();
    let row_len = layout.row_len;
    let count = rows
        .len()
        .checked_mul(row_len)
        .ok_or_else(|| Error::overflow("the output size"))?;
    arg(count, "the output's element count")?;
    if !DynTensor::device_supports(device, dtype)
        .map_err(|err| Error::backend(format!("the dtypes of {device}"), err))?
    {
        return Err(Error::new(
            QuantErrorKind::Backend,
            format!("qget_rows: {device} does not support {dtype} tensors"),
        ));
    }
    let chunks = chunks(w)?;
    let first = chunks
        .first()
        .ok_or_else(|| internal("qget_rows: no chunks"))?;
    let (first_parts, _) = chunk_parts(first, layout.row_bytes)?;
    let client = first_parts.client.clone();
    let out = empty_output(&client, count, dtype)?;
    let out_words = match dtype {
        DType::F32 => count,
        _ => count.div_ceil(2),
    };
    let limit = kernel_access::max_buffer_bytes(device)
        .map_err(|err| Error::backend(format!("the largest buffer of {device}"), err))?;
    // `row_len` is a multiple of 32: every group of ids covers whole words.
    let per_group = match dtype {
        DType::F32 => rows.len().max(1),
        _ => group_rows(rows.len(), row_len, limit)?,
    };
    let scratch = match dtype {
        DType::F32 => None,
        _ => Some(empty_f32(&client, per_group * row_len)?),
    };
    let format = format_code(w.format());
    let blocks_per_row = row_len / w.format().block_size();
    let mut id0 = 0;
    while id0 < rows.len() {
        let ids = per_group.min(rows.len() - id0);
        let (target, target_len) = match &scratch {
            None => (&out, count),
            Some(scratch) => (scratch, per_group * row_len),
        };
        for chunk in chunks {
            let mut pairs: Vec<u32> = Vec::new();
            for (i, &row) in rows[id0..id0 + ids].iter().enumerate() {
                if let Some(local) = row
                    .checked_sub(chunk.first_row())
                    .filter(|&local| local < chunk.rows())
                {
                    pairs
                        .try_reserve(2)
                        .map_err(|_| Error::allocation("the id pairs", 8))?;
                    // In a group, `i < ids`, so the destination is relative to the target.
                    let dest = match &scratch {
                        None => id0 + i,
                        Some(_) => i,
                    };
                    pairs.push(arg(dest, "an output row")?);
                    pairs.push(arg(local, "a chunk row")?);
                }
            }
            if pairs.is_empty() {
                continue;
            }
            let (parts, words) = chunk_parts(chunk, layout.row_bytes)?;
            let units = (pairs.len() / 2)
                .checked_mul(row_len)
                .ok_or_else(|| Error::overflow("a launch's units"))?;
            let (cubes, dim) = elementwise(&parts.client, units);
            // Every fallible check before the pairs' upload, so that no error frees the upload
            // before the kernel reads it (upstream register M3-17: on a Vulkan integrated GPU a
            // queued upload freed unused can land on a later upload into the same memory).
            let weights = buffer(&parts.handle, words, 4, "a weight chunk")?;
            let output = buffer(target, target_len, 4, "the output")?;
            let units_arg = arg(units, "a launch's units")?;
            let row_len_arg = arg(row_len, "the row length")?;
            let blocks_arg = arg(blocks_per_row, "the blocks per row")?;
            let pair_bytes: Vec<u8> = pairs.iter().flat_map(|p| p.to_le_bytes()).collect();
            let pair_handle = parts.client.create_from_slice(&pair_bytes);
            // The handle holds exactly the pairs' bytes and `pairs` is not empty, so this check
            // can't fail; if it did (a bug), the barrier orders the upload before it is freed.
            let pair_arg = match buffer(&pair_handle, pairs.len(), 4, "the id pairs") {
                Ok(pair_arg) => pair_arg,
                Err(err) => {
                    let _ = kernel_access::upload_barrier(device);
                    return Err(err);
                }
            };
            kernels::get_rows_kernel::launch(
                &parts.client,
                cubes,
                dim,
                weights,
                pair_arg,
                output,
                units_arg,
                row_len_arg,
                blocks_arg,
                format,
            );
        }
        if let Some(scratch) = &scratch {
            pack(
                &client,
                scratch,
                &out,
                out_words,
                ids * row_len,
                id0 * row_len / 2,
                dtype,
            )?;
        }
        id0 += ids;
    }
    output_tensor(out, out_shape, dtype, device)
}

/// An invariant that the checks guarantee did not hold: a bug, reported as an error.
fn internal(what: &str) -> Error {
    Error::new(
        QuantErrorKind::Backend,
        format!("internal error (a bug in polypous-quant's GPU kernels): {what}"),
    )
}
