//! Errors of the GGUF reader (`docs/specs/formats.md` §2.4, §2.5).

use std::fmt;
use std::path::{Path, PathBuf};

use super::{GgmlType, ValueType};

/// An error from reading a GGUF file.
///
/// Carries the reason ([`ErrorKind`]) and, where known, the file, the metadata key and the tensor
/// it concerns, so a caller can report "file X, key K / tensor Y: reason".
///
/// One pointer wide (the contents are boxed), so `Result<T, Error>` stays small on every
/// platform.
#[derive(Debug)]
pub struct Error(Box<Inner>);

#[derive(Debug)]
struct Inner {
    kind: ErrorKind,
    path: Option<PathBuf>,
    key: Option<String>,
    tensor: Option<String>,
}

impl Error {
    /// The reason for the error.
    pub fn kind(&self) -> &ErrorKind {
        &self.0.kind
    }

    /// The file the error concerns, if known.
    pub fn path(&self) -> Option<&Path> {
        self.0.path.as_deref()
    }

    /// The metadata key the error concerns, if any.
    pub fn key(&self) -> Option<&str> {
        self.0.key.as_deref()
    }

    /// The tensor the error concerns, if any.
    pub fn tensor(&self) -> Option<&str> {
        self.0.tensor.as_deref()
    }

    /// Consumes the error and returns its reason.
    pub fn into_kind(self) -> ErrorKind {
        self.0.kind
    }

    pub(crate) fn with_path(mut self, path: &Path) -> Self {
        if self.0.path.is_none() {
            self.0.path = Some(path.to_path_buf());
        }
        self
    }

    pub(crate) fn with_key(mut self, key: &str) -> Self {
        if self.0.key.is_none() {
            self.0.key = Some(key.to_owned());
        }
        self
    }

    pub(crate) fn with_tensor(mut self, name: &str) -> Self {
        if self.0.tensor.is_none() {
            self.0.tensor = Some(name.to_owned());
        }
        self
    }
}

impl From<ErrorKind> for Error {
    fn from(kind: ErrorKind) -> Self {
        Error(Box::new(Inner {
            kind,
            path: None,
            key: None,
            tensor: None,
        }))
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(path) = &self.0.path {
            write!(f, "{}: ", path.display())?;
        }
        if let Some(key) = &self.0.key {
            write!(f, "key {key:?}: ")?;
        }
        if let Some(tensor) = &self.0.tensor {
            write!(f, "tensor {tensor:?}: ")?;
        }
        write!(f, "{}", self.0.kind)
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        std::error::Error::source(&self.0.kind)
    }
}

/// The reason for an [`Error`]. Rule numbers refer to `docs/specs/formats.md` §2.4.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ErrorKind {
    /// Reading the file failed.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// The file is shorter than the 24 bytes of magic, version and counts (rule 1).
    #[error("file is {len} bytes long, shorter than the 24-byte GGUF header")]
    FileTooSmall {
        /// File length in bytes.
        len: u64,
    },
    /// The file doesn't fit in this platform's address space (copy fallback, §2.6).
    #[error("file is {len} bytes long, too large for this platform")]
    FileTooLarge {
        /// File length in bytes.
        len: u64,
    },
    /// The file doesn't start with `GGUF` (rule 2).
    #[error("file does not start with the GGUF magic (found {found:02x?})")]
    InvalidMagic {
        /// The first four bytes.
        found: [u8; 4],
    },
    /// Version 0, 1 or ≥ 4 (rule 3).
    #[error("unsupported GGUF version {version} (2 and 3 are supported)")]
    UnsupportedVersion {
        /// The version as read (little-endian).
        version: u32,
    },
    /// The version's low 16 bits are 0: a big-endian file (rule 3).
    #[error("version {version:#010x} looks byte-swapped: big-endian GGUF files are not supported")]
    BigEndian {
        /// The version as read (little-endian).
        version: u32,
    },
    /// `tensor_count` exceeds [`MAX_TENSORS`](super::MAX_TENSORS) (rule 4).
    #[error("{count} tensors exceed the limit of {max}")]
    TooManyTensors {
        /// The count in the file.
        count: u64,
        /// The limit.
        max: u64,
    },
    /// `metadata_kv_count` exceeds [`MAX_METADATA`](super::MAX_METADATA) (rule 4).
    #[error("{count} metadata key-value pairs exceed the limit of {max}")]
    TooManyMetadata {
        /// The count in the file.
        count: u64,
        /// The limit.
        max: u64,
    },
    /// A field, or what a count or length promises, extends past the end of the file (rules 4, 5
    /// and 9). The key or tensor is in the [`Error`]'s context when known.
    #[error(
        "unexpected end of file reading {what}: needs {needed} bytes at offset {offset}, {available} left"
    )]
    UnexpectedEof {
        /// What was being read (`"value type"`, `"name of tensor 3"`, `"ne[1]"`, …).
        what: String,
        /// File offset of the read.
        offset: u64,
        /// Bytes needed (at least).
        needed: u64,
        /// Bytes left in the file.
        available: u64,
    },
    /// A key is empty, longer than [`MAX_KEY_LEN`](super::MAX_KEY_LEN), not UTF-8 or contains NUL
    /// (rule 6).
    #[error("key of metadata pair {index} is invalid: {reason}")]
    InvalidKey {
        /// Index of the key-value pair in the file.
        index: usize,
        /// What is wrong with it.
        reason: &'static str,
    },
    /// A key appears twice (rule 6).
    #[error("duplicate metadata key")]
    DuplicateKey,
    /// A value type or array element type is not a GGUF value type (rule 7).
    #[error("invalid value type id {id}")]
    InvalidValueType {
        /// The id.
        id: u32,
    },
    /// An array of arrays (rule 7).
    #[error("nested arrays are not supported")]
    NestedArray,
    /// A string longer than [`MAX_STRING_LEN`](super::MAX_STRING_LEN) (rule 8).
    #[error("string{} of {len} bytes exceeds the limit of {max}", element_suffix(*.element))]
    StringTooLong {
        /// The declared length.
        len: u64,
        /// The limit.
        max: u64,
        /// The array element index, for a string array.
        element: Option<usize>,
    },
    /// An array with more than [`MAX_ARRAY_LEN`](super::MAX_ARRAY_LEN) elements (rule 9).
    #[error("array of {len} elements exceeds the limit of {max}")]
    ArrayTooLong {
        /// The declared element count.
        len: u64,
        /// The limit.
        max: u64,
    },
    /// A `BOOL` byte other than 0 or 1 (rule 10).
    #[error("BOOL{} has byte value {value}, expected 0 or 1", element_suffix(*.element))]
    InvalidBool {
        /// The byte.
        value: u8,
        /// The array element index, for a `BOOL` array.
        element: Option<usize>,
    },
    /// A string value or string array element is not valid UTF-8 (rule 11).
    #[error("string{} is not valid UTF-8", element_suffix(*.element))]
    InvalidUtf8 {
        /// The array element index, for a string array.
        element: Option<usize>,
    },
    /// `general.alignment` is not a `UINT32` power of two from 1 to
    /// [`MAX_ALIGNMENT`](super::MAX_ALIGNMENT) (rule 12).
    #[error("general.alignment must be a UINT32 power of two from 1 to {max}, found {found}")]
    InvalidAlignment {
        /// The value type and value found (`"UINT32 3"`, `"UINT64 64"`).
        found: String,
        /// The upper limit.
        max: u64,
    },
    /// `split.count` is above 1 or not an integer: a shard of a split file (rule 13).
    #[error("split.count is {count}: split GGUF files are not supported")]
    SplitFile {
        /// The value found (`"2"`, or the type for a non-integer).
        count: String,
    },
    /// A tensor name is longer than [`MAX_TENSOR_NAME_LEN`](super::MAX_TENSOR_NAME_LEN), not
    /// UTF-8 or contains NUL (rule 14).
    #[error("name of tensor {index} is invalid: {reason}")]
    InvalidTensorName {
        /// Index of the tensor info in the file.
        index: usize,
        /// What is wrong with it.
        reason: &'static str,
    },
    /// A tensor name appears twice (rule 14).
    #[error("duplicate tensor name")]
    DuplicateTensor,
    /// More than [`MAX_DIMS`](super::MAX_DIMS) dims (rule 15).
    #[error("{n_dims} dims exceed the limit of {max}")]
    RankTooLarge {
        /// The `n_dims` in the file.
        n_dims: u32,
        /// The limit.
        max: u32,
    },
    /// A dim, the element count, the byte size or an offset exceeds `2^63 − 1` or doesn't fit in
    /// `usize` (rules 16 and 19).
    #[error("size or offset overflows (2^63 - 1 or this platform's address space)")]
    SizeOverflow,
    /// A ggml type id that ggml doesn't define (rule 17).
    #[error("unknown ggml type id {id}")]
    UnknownGgmlType {
        /// The id.
        id: u32,
    },
    /// The row length is not a multiple of the type's block size (rule 18).
    #[error("row length {row_len} is not a multiple of {ggml_type}'s block size {block_size}")]
    PartialBlock {
        /// The tensor's type.
        ggml_type: GgmlType,
        /// The row length `ne[0]`.
        row_len: u64,
        /// The block size `B`.
        block_size: usize,
    },
    /// A tensor offset is not a multiple of the alignment (rule 20).
    #[error("offset {offset} is not a multiple of the alignment {alignment}")]
    MisalignedTensor {
        /// The offset (relative to the data section).
        offset: u64,
        /// The file's alignment.
        alignment: u64,
    },
    /// Tensor data is not packed in file order (rule 21).
    #[error("offset {offset}, expected {expected} (tensor data must be packed in file order)")]
    NonContiguous {
        /// The offset in the file.
        offset: u64,
        /// The offset rule 21 requires.
        expected: u64,
    },
    /// A tensor's data ends beyond the end of the file (rule 22).
    #[error("tensor data ends at byte {end}, beyond the end of the {file_len}-byte file")]
    DataOutOfBounds {
        /// Absolute end of the tensor's data.
        end: u64,
        /// File length.
        file_len: u64,
    },
    /// No tensor with this name exists.
    #[error("tensor not found")]
    TensorNotFound,
    /// The tensor's type can't be decoded to values (`docs/specs/formats.md` §2.2, §2.5).
    #[error("ggml type {ggml_type} can't be read as values")]
    UnsupportedDtype {
        /// The type.
        ggml_type: GgmlType,
    },
    /// Memory could not be allocated (decoded values, or the reader's own tables).
    #[error("could not allocate {bytes} bytes")]
    AllocationFailed {
        /// Requested size.
        bytes: usize,
    },
}

fn element_suffix(element: Option<usize>) -> String {
    match element {
        Some(i) => format!(" (array element {i})"),
        None => String::new(),
    }
}

/// `"UINT32 3"`: a value type and a printed value, for messages.
pub(crate) fn describe(value_type: ValueType, value: impl fmt::Display) -> String {
    format!("{value_type} {value}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn error_is_one_pointer() {
        // `clippy::result_large_err` fails on Windows (larger `PathBuf`) without the box.
        assert_eq!(size_of::<Error>(), size_of::<usize>());
    }

    #[test]
    fn display_includes_path_key_and_tensor() {
        let e = Error::from(ErrorKind::DuplicateKey)
            .with_key("a.b")
            .with_path(Path::new("m.gguf"));
        assert_eq!(e.to_string(), "m.gguf: key \"a.b\": duplicate metadata key");
        assert_eq!(e.key(), Some("a.b"));
        assert_eq!(e.tensor(), None);
        let e = Error::from(ErrorKind::InvalidUtf8 { element: Some(7) }).with_tensor("t");
        assert_eq!(
            e.to_string(),
            "tensor \"t\": string (array element 7) is not valid UTF-8"
        );
        // The first context wins.
        let e = e.with_tensor("u");
        assert_eq!(e.tensor(), Some("t"));
    }
}
