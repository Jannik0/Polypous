//! Tensor infos and views (`docs/specs/formats.md` §2.1, §2.2, §2.5).

use std::ops::Range;
use std::path::Path;

use super::{Error, ErrorKind, GgmlType, MAX_DIMS};
use crate::values::{TensorValues, bf16_to_f32, decode, f16_to_f32};

/// A tensor's info from the GGUF header, validated (`docs/specs/formats.md` §2.1, §2.4).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufTensorInfo {
    pub(crate) name: Box<str>,
    pub(crate) ggml_type: GgmlType,
    pub(crate) n_dims: usize,
    /// `ne[..n_dims]` as stored, innermost first.
    pub(crate) ne: [u64; MAX_DIMS],
    /// `shape[..n_dims]`: `reverse(ne)`.
    pub(crate) shape: [usize; MAX_DIMS],
    pub(crate) numel: usize,
    pub(crate) nbytes: usize,
    pub(crate) offset: u64,
    /// Absolute start of the data: `data_offset + offset` (set after the header is read).
    pub(crate) start: u64,
}

impl GgufTensorInfo {
    /// The tensor's name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The ggml type.
    pub fn ggml_type(&self) -> GgmlType {
        self.ggml_type
    }

    /// The dims as stored, innermost first (ggml's `ne`; `ne[0]` is the row length).
    pub fn ne(&self) -> &[u64] {
        self.ne.get(..self.n_dims).unwrap_or_default()
    }

    /// The shape in graph order, outermost first: `reverse(ne)`. Empty for `n_dims = 0`.
    pub fn shape(&self) -> &[usize] {
        self.shape.get(..self.n_dims).unwrap_or_default()
    }

    /// Number of elements: the product of the dims (1 for `n_dims = 0`).
    pub fn numel(&self) -> usize {
        self.numel
    }

    /// Bytes of data: `numel / B · S` (§2.1).
    pub fn nbytes(&self) -> usize {
        self.nbytes
    }

    /// Start of the data, relative to the data section.
    pub fn offset(&self) -> u64 {
        self.offset
    }

    /// The data's absolute byte range in the file: `[data_offset + offset, … + nbytes)`.
    pub fn byte_range(&self) -> Range<u64> {
        // Rule 19 checked that the end fits in `usize`; widening `nbytes` to `u64` is lossless on
        // every supported target and saturation only keeps this panic-free.
        let len = u64::try_from(self.nbytes).unwrap_or(u64::MAX);
        self.start..self.start.saturating_add(len)
    }
}

/// A tensor of a [`GgufFile`](super::GgufFile): its info and raw bytes, borrowed from the file
/// without copying.
///
/// For block types the bytes are ggml's `block_*` structs (`polypous-quant` decodes them). The
/// bytes are not necessarily aligned (§2.6).
#[derive(Debug, Clone, Copy)]
pub struct GgufTensorView<'a> {
    info: &'a GgufTensorInfo,
    data: &'a [u8],
    path: Option<&'a Path>,
}

impl<'a> GgufTensorView<'a> {
    pub(crate) fn new(info: &'a GgufTensorInfo, data: &'a [u8], path: Option<&'a Path>) -> Self {
        GgufTensorView { info, data, path }
    }

    /// The tensor's info.
    pub fn info(&self) -> &'a GgufTensorInfo {
        self.info
    }

    /// The tensor's name.
    pub fn name(&self) -> &'a str {
        &self.info.name
    }

    /// The ggml type.
    pub fn ggml_type(&self) -> GgmlType {
        self.info.ggml_type
    }

    /// The shape in graph order (outermost first).
    pub fn shape(&self) -> &'a [usize] {
        self.info.shape()
    }

    /// Number of elements.
    pub fn numel(&self) -> usize {
        self.info.numel
    }

    /// The raw bytes (blocks for block types), borrowed from the file.
    pub fn data(&self) -> &'a [u8] {
        self.data
    }

    /// Decodes the values of an `F32`, `F16`, `BF16`, `I32` or `I64` tensor (copying, independent
    /// of alignment and host endianness). Other types fail with [`ErrorKind::UnsupportedDtype`].
    pub fn values(&self) -> Result<TensorValues, Error> {
        let d = self.data;
        let values = match self.ggml_type() {
            GgmlType::F32 => decode(d, f32::from_le_bytes).map(TensorValues::F32),
            GgmlType::F16 => decode(d, u16::from_le_bytes).map(TensorValues::F16),
            GgmlType::BF16 => decode(d, u16::from_le_bytes).map(TensorValues::BF16),
            GgmlType::I32 => decode(d, i32::from_le_bytes).map(TensorValues::I32),
            GgmlType::I64 => decode(d, i64::from_le_bytes).map(TensorValues::I64),
            ggml_type => return Err(self.error(ErrorKind::UnsupportedDtype { ggml_type })),
        };
        values.map_err(|bytes| self.error(ErrorKind::AllocationFailed { bytes }))
    }

    /// Decodes an `F32`, `F16` or `BF16` tensor to `f32` (`F16` and `BF16` widen exactly). Other
    /// types fail with [`ErrorKind::UnsupportedDtype`].
    pub fn to_f32_vec(&self) -> Result<Vec<f32>, Error> {
        let d = self.data;
        let values = match self.ggml_type() {
            GgmlType::F32 => decode(d, f32::from_le_bytes),
            GgmlType::F16 => decode(d, |b| f16_to_f32(u16::from_le_bytes(b))),
            GgmlType::BF16 => decode(d, |b| bf16_to_f32(u16::from_le_bytes(b))),
            ggml_type => return Err(self.error(ErrorKind::UnsupportedDtype { ggml_type })),
        };
        values.map_err(|bytes| self.error(ErrorKind::AllocationFailed { bytes }))
    }

    fn error(&self, kind: ErrorKind) -> Error {
        let err = Error::from(kind).with_tensor(&self.info.name);
        match self.path {
            Some(p) => err.with_path(p),
            None => err,
        }
    }
}
