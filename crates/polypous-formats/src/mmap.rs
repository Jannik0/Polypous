//! Read-only memory maps of model files with a copy fallback, shared by the safetensors and GGUF
//! readers (`docs/specs/formats.md` §1.4, §2.6).

use std::fs::File;
use std::io::Read;
use std::path::Path;

/// The bytes of a file: memory-mapped, or owned (copy fallback, `from_bytes`).
pub(crate) enum Storage {
    Mapped(memmap2::Mmap),
    Owned(Vec<u8>),
}

impl Storage {
    pub(crate) fn bytes(&self) -> &[u8] {
        match self {
            Storage::Mapped(map) => map,
            Storage::Owned(vec) => vec,
        }
    }

    pub(crate) fn is_memory_mapped(&self) -> bool {
        matches!(self, Storage::Mapped(_))
    }
}

/// Why [`load`] failed; each reader maps it to its own error kind.
#[derive(Debug)]
pub(crate) enum LoadError {
    /// Opening, inspecting or (fallback) reading the file failed.
    Io(std::io::Error),
    /// The file is shorter than `min_len` (and is not mapped).
    TooSmall { len: u64 },
    /// The file's length doesn't fit in `usize`, or the copy fallback couldn't allocate it.
    TooLarge { len: u64 },
}

/// Opens `path` and maps it read-only, or reads it into memory if mapping fails.
///
/// A file shorter than `min_len` fails with [`LoadError::TooSmall`] before anything is mapped
/// (mapping an empty file fails on some platforms). The file must not be modified while the
/// returned storage exists (`docs/specs/formats.md` §1.4).
pub(crate) fn load(path: &Path, min_len: u64) -> Result<Storage, LoadError> {
    let mut file = File::open(path).map_err(LoadError::Io)?;
    let len = file.metadata().map_err(LoadError::Io)?.len();
    if len < min_len {
        return Err(LoadError::TooSmall { len });
    }
    let len_usize = usize::try_from(len).map_err(|_| LoadError::TooLarge { len })?;
    match map_file(&file) {
        Ok(map) => Ok(Storage::Mapped(map)),
        Err(err) => {
            tracing::warn!(
                path = %path.display(),
                error = %err,
                "memory-mapping failed; reading the file into memory instead"
            );
            // Copy fallback: the length fits in `usize`; read at most that many bytes, so a file
            // that grows meanwhile can't make us allocate more.
            let mut buf = Vec::new();
            buf.try_reserve_exact(len_usize)
                .map_err(|_| LoadError::TooLarge { len })?;
            (&mut file)
                .take(len)
                .read_to_end(&mut buf)
                .map_err(LoadError::Io)?;
            Ok(Storage::Owned(buf))
        }
    }
}

/// Maps `file` read-only.
///
/// The only `unsafe` code in this crate (`docs/specs/formats.md` §1.4, §2.6).
#[allow(unsafe_code)]
fn map_file(file: &File) -> std::io::Result<memmap2::Mmap> {
    // SAFETY: `Mmap::map` is unsafe because the mapping aliases the file: if the file is modified
    // or truncated while mapped, the `&[u8]` views handed out by the readers change under the
    // borrow checker or (truncation) fault on access. We assume, and docs/specs/formats.md §1.4
    // documents as the caller's contract, that the file is not modified while mapped. The map is
    // read-only, owned by the `SafetensorsFile` or `GgufFile`, and outlives every view borrowed
    // from it.
    unsafe { memmap2::Mmap::map(file) }
}
