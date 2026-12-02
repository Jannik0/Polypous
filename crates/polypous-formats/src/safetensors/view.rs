//! Tensor views and value decoding (`docs/specs/formats.md` §1.1, §1.3).

use std::path::Path;

use super::{Dtype, Error, ErrorKind, TensorInfo};
use crate::values::{TensorValues, alloc, bf16_to_f32, decode, f16_to_f32};

/// A tensor of a [`SafetensorsFile`](super::SafetensorsFile): dtype, shape and bytes, borrowed
/// from the file without copying.
///
/// The bytes are little-endian, row-major, and not necessarily aligned to the element size.
#[derive(Debug, Clone, Copy)]
pub struct TensorView<'a> {
    name: &'a str,
    info: &'a TensorInfo,
    data: &'a [u8],
    path: Option<&'a Path>,
}

impl<'a> TensorView<'a> {
    pub(crate) fn new(
        name: &'a str,
        info: &'a TensorInfo,
        data: &'a [u8],
        path: Option<&'a Path>,
    ) -> Self {
        TensorView {
            name,
            info,
            data,
            path,
        }
    }

    /// The tensor's name.
    pub fn name(&self) -> &'a str {
        self.name
    }

    /// The tensor's metadata.
    pub fn info(&self) -> &'a TensorInfo {
        self.info
    }

    /// The element type.
    pub fn dtype(&self) -> Dtype {
        self.info.dtype()
    }

    /// The shape, outermost dimension first. Empty for a scalar.
    pub fn shape(&self) -> &'a [usize] {
        self.info.shape()
    }

    /// Number of elements.
    pub fn numel(&self) -> usize {
        self.info.numel()
    }

    /// The raw little-endian bytes, borrowed from the file.
    pub fn data(&self) -> &'a [u8] {
        self.data
    }

    /// Decodes the values. Supported for F32, F16, BF16, I64, I32 and BOOL; other dtypes fail with
    /// [`ErrorKind::UnsupportedDtype`]. `BOOL` bytes other than 0 and 1 fail with
    /// [`ErrorKind::InvalidBoolValue`]. Copies the data.
    pub fn values(&self) -> Result<TensorValues, Error> {
        let d = self.data;
        let values = match self.dtype() {
            Dtype::F32 => TensorValues::F32(decode(d, f32::from_le_bytes).map_err(alloc_failed)?),
            Dtype::F16 => TensorValues::F16(decode(d, u16::from_le_bytes).map_err(alloc_failed)?),
            Dtype::BF16 => TensorValues::BF16(decode(d, u16::from_le_bytes).map_err(alloc_failed)?),
            Dtype::I64 => TensorValues::I64(decode(d, i64::from_le_bytes).map_err(alloc_failed)?),
            Dtype::I32 => TensorValues::I32(decode(d, i32::from_le_bytes).map_err(alloc_failed)?),
            Dtype::Bool => {
                let mut out = alloc::<bool>(d.len()).map_err(alloc_failed)?;
                for (index, &value) in d.iter().enumerate() {
                    match value {
                        0 => out.push(false),
                        1 => out.push(true),
                        _ => return Err(self.error(ErrorKind::InvalidBoolValue { index, value })),
                    }
                }
                TensorValues::Bool(out)
            }
            dtype => return Err(self.error(ErrorKind::UnsupportedDtype { dtype })),
        };
        Ok(values)
    }

    /// Decodes F32, F16 or BF16 values to `f32`. F16 and BF16 widen exactly. Other dtypes fail
    /// with [`ErrorKind::UnsupportedDtype`]. Copies the data.
    pub fn to_f32_vec(&self) -> Result<Vec<f32>, Error> {
        let d = self.data;
        match self.dtype() {
            Dtype::F32 => decode(d, f32::from_le_bytes).map_err(alloc_failed),
            Dtype::F16 => decode(d, |b| f16_to_f32(u16::from_le_bytes(b))).map_err(alloc_failed),
            Dtype::BF16 => decode(d, |b| bf16_to_f32(u16::from_le_bytes(b))).map_err(alloc_failed),
            dtype => Err(self.error(ErrorKind::UnsupportedDtype { dtype })),
        }
        .map_err(|e| self.context(e))
    }

    fn error(&self, kind: ErrorKind) -> Error {
        self.context(kind.into())
    }

    fn context(&self, err: Error) -> Error {
        let err = err.with_tensor(self.name);
        match self.path {
            Some(p) => err.with_path(p),
            None => err,
        }
    }
}

fn alloc_failed(bytes: usize) -> Error {
    ErrorKind::AllocationFailed { bytes }.into()
}
