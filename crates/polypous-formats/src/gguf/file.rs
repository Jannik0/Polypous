//! A GGUF file, memory-mapped or in memory (`docs/specs/formats.md` §2.5, §2.6).

use std::path::{Path, PathBuf};

use super::metadata::MetadataValue;
use super::parse::{self, HEADER_LEN, Header};
use super::{Error, ErrorKind, GgufTensorInfo, GgufTensorView};
use crate::mmap::{self, LoadError, Storage};

/// A validated GGUF file (`docs/specs/formats.md` §2).
///
/// [`open`](Self::open) memory-maps the file; metadata values and tensor data are then borrowed
/// from the map without copying. Every rule of §2.4 is checked before the value is returned.
pub struct GgufFile {
    storage: Storage,
    path: Option<PathBuf>,
    header: Header,
    /// Indices into `header.kvs`, sorted by key bytes (for `get`).
    key_index: Vec<u32>,
    /// Indices into `header.tensors`, sorted by name (for `info`).
    tensor_index: Vec<u32>,
}

impl std::fmt::Debug for GgufFile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GgufFile")
            .field("path", &self.path)
            .field("memory_mapped", &self.is_memory_mapped())
            .field("version", &self.header.version)
            .field("metadata", &self.header.kvs.len())
            .field("tensors", &self.header.tensors.len())
            .finish_non_exhaustive()
    }
}

impl GgufFile {
    /// Opens and validates the file at `path`, memory-mapped read-only.
    ///
    /// If mapping fails, the file is read into memory instead (§2.6). The file must not be
    /// modified while the returned value exists.
    pub fn open(path: impl AsRef<Path>) -> Result<GgufFile, Error> {
        let path = path.as_ref();
        Self::open_inner(path).map_err(|e| e.with_path(path))
    }

    fn open_inner(path: &Path) -> Result<GgufFile, Error> {
        let storage = mmap::load(path, HEADER_LEN as u64).map_err(|e| match e {
            LoadError::Io(err) => ErrorKind::Io(err),
            LoadError::TooSmall { len } => ErrorKind::FileTooSmall { len },
            LoadError::TooLarge { len } => ErrorKind::FileTooLarge { len },
        })?;
        Self::new(storage, Some(path.to_path_buf()))
    }

    /// Validates a complete GGUF file held in memory.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<GgufFile, Error> {
        Self::new(Storage::Owned(bytes), None)
    }

    fn new(storage: Storage, path: Option<PathBuf>) -> Result<GgufFile, Error> {
        let bytes = storage.bytes();
        let header = parse::parse(bytes)?;
        // Counts are bounded by MAX_METADATA and MAX_TENSORS (rule 4), so indices fit in u32.
        let mut key_index = sorted_index(header.kvs.len())?;
        key_index.sort_unstable_by(|&a, &b| {
            key_bytes(bytes, &header, a).cmp(key_bytes(bytes, &header, b))
        });
        let mut tensor_index = sorted_index(header.tensors.len())?;
        tensor_index
            .sort_unstable_by(|&a, &b| tensor_name(&header, a).cmp(tensor_name(&header, b)));
        Ok(GgufFile {
            storage,
            path,
            header,
            key_index,
            tensor_index,
        })
    }

    /// The path the file was opened from; `None` for [`from_bytes`](Self::from_bytes).
    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    /// Whether the data is memory-mapped (`false` after the copy fallback or for `from_bytes`).
    pub fn is_memory_mapped(&self) -> bool {
        self.storage.is_memory_mapped()
    }

    /// The GGUF version, 2 or 3.
    pub fn version(&self) -> u32 {
        self.header.version
    }

    /// The alignment: `general.alignment`, or 32 without it (§2.1).
    pub fn alignment(&self) -> u64 {
        self.header.alignment
    }

    /// The absolute file offset of the data section (§2.1); `header_end` if there are no tensors.
    pub fn data_offset(&self) -> u64 {
        self.header.data_offset
    }

    /// Number of metadata key-value pairs.
    pub fn metadata_len(&self) -> usize {
        self.header.kvs.len()
    }

    /// Every metadata pair in file order (§2.3), decoded on access.
    pub fn metadata(&self) -> impl Iterator<Item = (&str, MetadataValue<'_>)> + '_ {
        let bytes = self.storage.bytes();
        self.header.kvs.iter().filter_map(move |kv| {
            // Validated at open (rules 6–11), so both decode; `filter_map` only keeps this
            // panic-free.
            let key = std::str::from_utf8(bytes.get(kv.key.clone())?).ok()?;
            Some((key, kv.value.decode(bytes)?))
        })
    }

    /// The value of `key`, or `None` if the file has no such key. Keys compare byte for byte.
    pub fn get(&self, key: &str) -> Option<MetadataValue<'_>> {
        let bytes = self.storage.bytes();
        let pos = self
            .key_index
            .binary_search_by(|&i| key_bytes(bytes, &self.header, i).cmp(key.as_bytes()))
            .ok()?;
        let i = usize::try_from(*self.key_index.get(pos)?).ok()?;
        self.header.kvs.get(i)?.value.decode(bytes)
    }

    /// Number of tensors.
    pub fn tensor_count(&self) -> usize {
        self.header.tensors.len()
    }

    /// Every tensor info, in file order.
    pub fn tensors(&self) -> impl Iterator<Item = &GgufTensorInfo> + '_ {
        self.header.tensors.iter()
    }

    /// Whether a tensor with this name exists.
    pub fn contains(&self, name: &str) -> bool {
        self.info(name).is_some()
    }

    /// The info of the named tensor, or `None` if it doesn't exist.
    pub fn info(&self, name: &str) -> Option<&GgufTensorInfo> {
        let pos = self
            .tensor_index
            .binary_search_by(|&i| tensor_name(&self.header, i).cmp(name))
            .ok()?;
        let i = usize::try_from(*self.tensor_index.get(pos)?).ok()?;
        self.header.tensors.get(i)
    }

    /// A view of the named tensor, borrowing its bytes from the file.
    ///
    /// Fails with [`ErrorKind::TensorNotFound`] if no tensor has this name.
    pub fn tensor(&self, name: &str) -> Result<GgufTensorView<'_>, Error> {
        let info = self
            .info(name)
            .ok_or_else(|| self.error(ErrorKind::TensorNotFound, name))?;
        // Rules 19 and 22 guarantee that the range fits in `usize` and lies inside the file; the
        // checked conversions and `get` only keep this path panic-free.
        let range = info.byte_range();
        let data = usize::try_from(range.start)
            .ok()
            .zip(usize::try_from(range.end).ok())
            .and_then(|(s, e)| self.storage.bytes().get(s..e))
            .ok_or_else(|| self.error(ErrorKind::SizeOverflow, name))?;
        Ok(GgufTensorView::new(info, data, self.path.as_deref()))
    }

    fn error(&self, kind: ErrorKind, tensor: &str) -> Error {
        let err = Error::from(kind).with_tensor(tensor);
        match &self.path {
            Some(p) => err.with_path(p),
            None => err,
        }
    }
}

/// `0..n` as `u32` indices, allocated fallibly.
fn sorted_index(n: usize) -> Result<Vec<u32>, Error> {
    let end = u32::try_from(n).map_err(|_| ErrorKind::SizeOverflow)?;
    let mut v = Vec::new();
    v.try_reserve_exact(n)
        .map_err(|_| ErrorKind::AllocationFailed {
            bytes: n.saturating_mul(4),
        })?;
    v.extend(0..end);
    Ok(v)
}

fn key_bytes<'b>(bytes: &'b [u8], header: &Header, i: u32) -> &'b [u8] {
    usize::try_from(i)
        .ok()
        .and_then(|i| header.kvs.get(i))
        .and_then(|kv| bytes.get(kv.key.clone()))
        .unwrap_or_default()
}

fn tensor_name(header: &Header, i: u32) -> &str {
    usize::try_from(i)
        .ok()
        .and_then(|i| header.tensors.get(i))
        .map(|t| &*t.name)
        .unwrap_or_default()
}
