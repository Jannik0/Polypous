//! GGUF reader (memory-mapped): metadata, tensor infos and tensor views.
//!
//! Implements `docs/specs/formats.md` §2. A file is the magic `GGUF`, a version (2 or 3), the
//! tensor and metadata counts, the metadata key-value pairs, the tensor infos and the aligned data
//! section (§2.1). [`GgufFile`] checks every rule of §2.4, in the order of the file, before it
//! exposes anything; metadata values ([`MetadataValue`], [`MetadataArray`]) and tensor data
//! ([`GgufTensorView`]) borrow from the file's bytes without copying. Block contents are not
//! interpreted: [`GgmlType`] gives the block geometry, `polypous-quant` decodes the blocks.
//!
//! ```no_run
//! use polypous_formats::gguf::GgufFile;
//!
//! # fn main() -> Result<(), polypous_formats::gguf::Error> {
//! let file = GgufFile::open("model.gguf")?;
//! if let Some(tokens) = file.get("tokenizer.ggml.tokens").and_then(|v| v.as_array()) {
//!     println!("{} tokens", tokens.len());
//! }
//! for info in file.tensors() {
//!     println!("{}: {} {:?} at {:?}", info.name(), info.ggml_type(), info.shape(), info.byte_range());
//! }
//! # Ok(())
//! # }
//! ```

mod error;
mod file;
mod metadata;
mod parse;
mod tensor;
mod types;

pub use error::{Error, ErrorKind};
pub use file::GgufFile;
pub use metadata::{MetadataArray, MetadataValue};
pub use tensor::{GgufTensorInfo, GgufTensorView};
pub use types::{GgmlType, ValueType};

/// Largest accepted `tensor_count` (`docs/specs/formats.md` §2.4, rule 4).
pub const MAX_TENSORS: u64 = 1_048_576;

/// Largest accepted `metadata_kv_count` (rule 4).
pub const MAX_METADATA: u64 = 65_536;

/// Longest accepted metadata key in bytes (rule 6).
pub const MAX_KEY_LEN: u64 = 65_535;

/// Longest accepted string value or string array element in bytes, 64 MiB (rule 8).
pub const MAX_STRING_LEN: u64 = 67_108_864;

/// Largest accepted number of array elements (rule 9).
pub const MAX_ARRAY_LEN: u64 = 16_777_216;

/// Longest accepted tensor name in bytes, ggml's `GGML_MAX_NAME − 1` (rule 14).
pub const MAX_TENSOR_NAME_LEN: u64 = 63;

/// Largest accepted `n_dims`, ggml's `GGML_MAX_DIMS` (rule 15).
pub const MAX_DIMS: usize = 4;

/// Largest accepted `general.alignment`, 2^20 (rule 12).
pub const MAX_ALIGNMENT: u64 = 1_048_576;

/// The alignment without a `general.alignment` key (§2.1).
pub const DEFAULT_ALIGNMENT: u64 = 32;
