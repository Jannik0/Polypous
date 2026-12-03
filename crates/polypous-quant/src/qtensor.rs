//! [`QTensor`]: a quantized parameter, its storage on a device or in host memory, and the row
//! chunks of device storage (`docs/specs/quantization.md` §3, ADR-0015).

use std::fmt;
use std::ops::Range;
use std::sync::Arc;

use polypous_backend::DynTensor;
use polypous_backend::device::DeviceId;
use polypous_backend::kernel_access;

use crate::block_type::{BlockType, QuantFormat};
use crate::error::{Error, QuantErrorKind, Result};

/// Block bytes in host memory (quantization.md §3, "Host storage"): owned, or a shared read-only
/// range of a buffer that outlives the tensor, for example a memory-mapped file, without copying.
///
/// The bytes are untrusted: [`QTensor::from_host`] checks their length against the shape and
/// format, and a `Shared` range against its buffer.
#[derive(Clone)]
pub enum HostBlocks {
    /// Bytes owned by the tensor.
    Owned(Vec<u8>),
    /// `range` of `buffer`. The buffer must return the same bytes on every `as_ref` call (a
    /// memory map of a file that isn't modified meanwhile, as formats.md §1.4 requires); a
    /// buffer that shrinks is reported as [`QuantErrorKind::LayoutMismatch`], never read out of
    /// bounds.
    Shared {
        /// The buffer, shared.
        buffer: Arc<dyn AsRef<[u8]> + Send + Sync>,
        /// The byte range of the blocks in the buffer.
        range: Range<usize>,
    },
}

impl HostBlocks {
    /// The block bytes, or `None` if a `Shared` range lies outside its buffer.
    pub fn as_slice(&self) -> Option<&[u8]> {
        match self {
            HostBlocks::Owned(bytes) => Some(bytes),
            HostBlocks::Shared { buffer, range } => (**buffer).as_ref().get(range.clone()),
        }
    }

    /// The bytes, or a [`QuantErrorKind::LayoutMismatch`] error.
    pub(crate) fn bytes(&self) -> Result<&[u8]> {
        self.as_slice().ok_or_else(|| {
            let (range, len) = match self {
                HostBlocks::Shared { buffer, range } => (range.clone(), (**buffer).as_ref().len()),
                HostBlocks::Owned(bytes) => (0..bytes.len(), bytes.len()),
            };
            Error::new(
                QuantErrorKind::LayoutMismatch,
                format!("the block range {range:?} lies outside its buffer of {len} bytes"),
            )
        })
    }
}

impl fmt::Debug for HostBlocks {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            HostBlocks::Owned(bytes) => write!(f, "HostBlocks::Owned({} bytes)", bytes.len()),
            HostBlocks::Shared { range, .. } => write!(f, "HostBlocks::Shared({range:?})"),
        }
    }
}

/// One row chunk of a quantized tensor on a device (quantization.md §3, "Device storage"):
/// rows `[first_row, first_row + rows)` as `i32` words, `ceil(rows · row_bytes / 4)` of them,
/// the bytes packed little-endian and zero-padded. Built only by [`QTensor::upload`].
#[derive(Clone, Debug)]
pub struct QChunk {
    first_row: usize,
    rows: usize,
    words: DynTensor,
}

impl QChunk {
    /// The first row the chunk holds.
    pub fn first_row(&self) -> usize {
        self.first_row
    }

    /// The number of rows the chunk holds.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// The chunk's words: a rank-1 `i32` `DynTensor` on the tensor's device.
    pub fn words(&self) -> &DynTensor {
        &self.words
    }
}

/// Where a [`QTensor`]'s blocks live (quantization.md §3).
#[derive(Clone, Debug)]
pub enum QStorage {
    /// On a device (`cpu` included): the rows in chunks, in row order, each chunk's word buffer
    /// strictly below the device's largest buffer.
    Device(Vec<QChunk>),
    /// In host memory: all rows, contiguous (`rows · row_bytes` bytes).
    Host(HostBlocks),
}

/// A quantized parameter, the weight of `nn.linear` or `nn.embedding`
/// (`docs/specs/quantization.md` §3, §4): a native format, a logical shape in graph order (for
/// example `[out_features, in_features]`) and the unchanged GGUF blocks.
///
/// Every invariant of §3 holds for every `QTensor`: it is checked when one is built
/// ([`QTensor::from_host`]) and kept by [`QTensor::upload`].
#[derive(Clone, Debug)]
pub struct QTensor {
    format: QuantFormat,
    shape: Vec<usize>,
    layout: Layout,
    storage: QStorage,
}

/// The row geometry of a quantized tensor (quantization.md §2, §3), computed with checked
/// arithmetic.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Layout {
    /// `d0 · … · d(n−1)` (1 for rank 1).
    pub(crate) rows: usize,
    /// The last dim.
    pub(crate) row_len: usize,
    /// `(row_len / block_size) · block_bytes`.
    pub(crate) row_bytes: usize,
    /// `rows · row_bytes`.
    pub(crate) total_bytes: usize,
}

impl Layout {
    /// Checks `shape` against the shape invariants of §3 for blocks of `ty`.
    pub(crate) fn new(ty: BlockType, shape: &[usize]) -> Result<Layout> {
        let Some((&row_len, outer)) = shape.split_last() else {
            return Err(Error::new(
                QuantErrorKind::InvalidShape,
                format!("a {ty} tensor needs rank at least 1, got shape []"),
            ));
        };
        if shape.contains(&0) {
            return Err(Error::new(
                QuantErrorKind::InvalidShape,
                format!("every dim of a {ty} tensor must be at least 1, got shape {shape:?}"),
            ));
        }
        if row_len % ty.block_size() != 0 {
            return Err(Error::new(
                QuantErrorKind::InvalidShape,
                format!(
                    "the row length {row_len} of shape {shape:?} is not a multiple of {ty}'s \
                     block size {}",
                    ty.block_size()
                ),
            ));
        }
        let rows = outer
            .iter()
            .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
            .ok_or_else(|| Error::overflow(format!("the row count of shape {shape:?}")))?;
        let row_bytes = (row_len / ty.block_size())
            .checked_mul(ty.block_bytes())
            .ok_or_else(|| Error::overflow(format!("the row size of shape {shape:?} in {ty}")))?;
        let total_bytes = rows
            .checked_mul(row_bytes)
            .ok_or_else(|| Error::overflow(format!("the byte size of shape {shape:?} in {ty}")))?;
        Ok(Layout {
            rows,
            row_len,
            row_bytes,
            total_bytes,
        })
    }

    /// Checks that `len` given bytes are exactly the tensor's bytes.
    pub(crate) fn check_len(&self, ty: BlockType, shape: &[usize], len: usize) -> Result<()> {
        if len != self.total_bytes {
            return Err(Error::new(
                QuantErrorKind::LayoutMismatch,
                format!(
                    "a {ty} tensor of shape {shape:?} has {} bytes ({} rows of {} bytes), but \
                     {len} bytes were given",
                    self.total_bytes, self.rows, self.row_bytes
                ),
            ));
        }
        Ok(())
    }
}

/// The chunk rule of quantization.md §3: the rows per chunk for rows of `row_bytes` bytes and a
/// largest buffer of `limit` bytes, `R = floor(4 · floor((L − 1) / 4) / row_bytes)`: the largest
/// `R` whose word buffer, `4 · ceil(R · row_bytes / 4)` bytes, is strictly below `L`.
pub(crate) fn rows_per_chunk(row_bytes: usize, limit: usize) -> usize {
    if row_bytes == 0 || limit == 0 {
        return 0;
    }
    (limit - 1) / 4 * 4 / row_bytes
}

/// One planned chunk: rows `[first_row, first_row + rows)`, `bytes` of words (a multiple of 4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ChunkPlan {
    pub(crate) first_row: usize,
    pub(crate) rows: usize,
    pub(crate) word_bytes: usize,
}

/// Splits `layout`'s rows into chunks for a device whose largest buffer is `limit` bytes
/// (quantization.md §3, "Chunks"). `RowTooLarge` if one row doesn't fit.
pub(crate) fn plan_chunks(layout: &Layout, limit: usize) -> Result<Vec<ChunkPlan>> {
    let per_chunk = rows_per_chunk(layout.row_bytes, limit);
    if per_chunk == 0 {
        return Err(Error::new(
            QuantErrorKind::RowTooLarge,
            format!(
                "a row of {} bytes does not fit in a buffer strictly below the device's largest \
                 buffer of {limit} bytes",
                layout.row_bytes
            ),
        ));
    }
    let count = layout.rows.div_ceil(per_chunk);
    let mut plan = Vec::new();
    plan.try_reserve_exact(count)
        .map_err(|_| Error::allocation("the chunk plan", count))?;
    let mut first_row = 0;
    while first_row < layout.rows {
        let rows = per_chunk.min(layout.rows - first_row);
        // rows · row_bytes ≤ R · row_bytes ≤ 4 · floor((L − 1) / 4): no overflow, and the
        // rounded-up word size stays at or below that bound.
        let bytes = rows * layout.row_bytes;
        plan.push(ChunkPlan {
            first_row,
            rows,
            word_bytes: bytes.div_ceil(4) * 4,
        });
        first_row += rows;
    }
    Ok(plan)
}

impl QTensor {
    /// A quantized tensor of `format` and `shape` (graph order, the row is the last dim) whose
    /// blocks are `blocks` in host memory, without copying them.
    ///
    /// Checks the invariants of quantization.md §3 before anything else: rank ≥ 1 and every dim
    /// ≥ 1, the row length a multiple of the block size (`InvalidShape`), the sizes computed with
    /// checked arithmetic (`SizeOverflow`), and exactly `rows · row_bytes` bytes
    /// (`LayoutMismatch`).
    pub fn from_host(format: QuantFormat, shape: Vec<usize>, blocks: HostBlocks) -> Result<Self> {
        let ty = format.block_type();
        let layout = Layout::new(ty, &shape)?;
        layout.check_len(ty, &shape, blocks.bytes()?.len())?;
        Ok(QTensor {
            format,
            shape,
            layout,
            storage: QStorage::Host(blocks),
        })
    }

    /// The tensor on `device` as [`QStorage::Device`]: the rows split into chunks strictly below
    /// the device's largest buffer (one chunk on `cpu`), each uploaded as `i32` words
    /// (quantization.md §3, ADR-0015 decisions 1, 4 and 5). Every size is checked before the
    /// first chunk is allocated; one row too large for the device is `RowTooLarge`.
    ///
    /// A tensor already on a device is read back to host memory first.
    pub fn upload(&self, device: DeviceId) -> Result<QTensor> {
        let limit = kernel_access::max_buffer_bytes(device)
            .map_err(|err| Error::backend(format!("the largest buffer of {device}"), err))?;
        self.upload_with_limit(device, limit)
    }

    /// [`QTensor::upload`] with the largest buffer `limit` given, so the tests can split a tensor
    /// on any device (testing-strategy.md §3.12, "Chunking").
    pub(crate) fn upload_with_limit(&self, device: DeviceId, limit: usize) -> Result<QTensor> {
        let plan = plan_chunks(&self.layout, limit)?;
        let host;
        let bytes = match &self.storage {
            QStorage::Host(blocks) => blocks.bytes()?,
            QStorage::Device(_) => {
                host = self.to_host()?;
                match &host.storage {
                    QStorage::Host(blocks) => blocks.bytes()?,
                    QStorage::Device(_) => {
                        return Err(Error::new(
                            QuantErrorKind::Backend,
                            "reading the tensor back gave device storage",
                        ));
                    }
                }
            }
        };
        let mut chunks = Vec::new();
        chunks
            .try_reserve_exact(plan.len())
            .map_err(|_| Error::allocation("the chunk list", plan.len()))?;
        for chunk in &plan {
            let start = chunk.first_row * self.layout.row_bytes;
            let len = chunk.rows * self.layout.row_bytes;
            let rows = bytes.get(start..start + len).ok_or_else(|| {
                Error::new(
                    QuantErrorKind::LayoutMismatch,
                    "the block bytes changed length while uploading",
                )
            })?;
            let mut staging = Vec::new();
            staging
                .try_reserve_exact(chunk.word_bytes)
                .map_err(|_| Error::allocation("a chunk's staging buffer", chunk.word_bytes))?;
            staging.extend_from_slice(rows);
            staging.resize(chunk.word_bytes, 0);
            let words = kernel_access::upload_words(staging, device).map_err(|err| {
                Error::backend(
                    format!("uploading rows {}.. to {device}", chunk.first_row),
                    err,
                )
            })?;
            chunks.push(QChunk {
                first_row: chunk.first_row,
                rows: chunk.rows,
                words,
            });
        }
        Ok(QTensor {
            format: self.format,
            shape: self.shape.clone(),
            layout: self.layout,
            storage: QStorage::Device(chunks),
        })
    }

    /// The tensor in host memory ([`QStorage::Host`], owned bytes): device chunks are read back
    /// and their padding dropped; host storage is copied.
    pub fn to_host(&self) -> Result<QTensor> {
        let total = self.layout.total_bytes;
        let mut out = Vec::new();
        out.try_reserve_exact(total)
            .map_err(|_| Error::allocation("the tensor's host bytes", total))?;
        match &self.storage {
            QStorage::Host(blocks) => out.extend_from_slice(blocks.bytes()?),
            QStorage::Device(chunks) => {
                for chunk in chunks {
                    let data = chunk.words.to_data().map_err(|err| {
                        Error::backend(format!("reading rows {}..", chunk.first_row), err)
                    })?;
                    let len = chunk.rows * self.layout.row_bytes;
                    let rows = data.bytes.get(..len).ok_or_else(|| {
                        Error::new(
                            QuantErrorKind::LayoutMismatch,
                            format!("a chunk holds {} bytes, not {len}", data.bytes.len()),
                        )
                    })?;
                    out.extend_from_slice(rows);
                }
            }
        }
        QTensor::from_host(self.format, self.shape.clone(), HostBlocks::Owned(out))
    }

    /// The native format.
    pub fn format(&self) -> QuantFormat {
        self.format
    }

    /// The logical shape in graph order.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// The number of rows: the product of all dims but the last (1 for rank 1).
    pub fn rows(&self) -> usize {
        self.layout.rows
    }

    /// The row length: the last dim.
    pub fn row_len(&self) -> usize {
        self.layout.row_len
    }

    /// The bytes of one row: `(row_len / block_size) · block_bytes`.
    pub fn row_bytes(&self) -> usize {
        self.layout.row_bytes
    }

    /// The bytes of all rows: `rows · row_bytes` (without the padding of device words).
    pub fn storage_bytes(&self) -> usize {
        self.layout.total_bytes
    }

    /// Where the blocks live.
    pub fn storage(&self) -> &QStorage {
        &self.storage
    }

    /// The device of device storage, or `None` for host storage.
    pub fn device(&self) -> Option<DeviceId> {
        match &self.storage {
            QStorage::Device(chunks) => chunks.first().map(|chunk| chunk.words.device()),
            QStorage::Host(_) => None,
        }
    }

    pub(crate) fn layout(&self) -> &Layout {
        &self.layout
    }
}

#[cfg(test)]
mod tests;
