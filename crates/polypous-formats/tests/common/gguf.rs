//! A byte-level GGUF writer for tests (`docs/specs/formats.md` §2.1). It writes exactly what it is
//! given, so tests can build malformed files too.

/// Value type ids (§2.3).
pub mod vt {
    pub const UINT8: u32 = 0;
    pub const INT8: u32 = 1;
    pub const UINT16: u32 = 2;
    pub const INT16: u32 = 3;
    pub const UINT32: u32 = 4;
    pub const INT32: u32 = 5;
    pub const FLOAT32: u32 = 6;
    pub const BOOL: u32 = 7;
    pub const STRING: u32 = 8;
    pub const ARRAY: u32 = 9;
    pub const UINT64: u32 = 10;
    pub const INT64: u32 = 11;
    pub const FLOAT64: u32 = 12;
}

/// A GGUF string: `u64` length and bytes.
pub fn string(s: &[u8]) -> Vec<u8> {
    let mut out = (s.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(s);
    out
}

/// A key-value pair: key, value type, encoded value.
pub fn kv(key: &str, value_type: u32, value: &[u8]) -> Vec<u8> {
    let mut out = string(key.as_bytes());
    out.extend_from_slice(&value_type.to_le_bytes());
    out.extend_from_slice(value);
    out
}

/// The encoding of an array value: element type, count, then `elements` (already encoded).
pub fn array(element_type: u32, count: u64, elements: &[u8]) -> Vec<u8> {
    let mut out = element_type.to_le_bytes().to_vec();
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(elements);
    out
}

/// A tensor info: name, dims (innermost first), type id, offset.
pub fn tensor(name: &str, ne: &[u64], type_id: u32, offset: u64) -> Vec<u8> {
    let mut out = string(name.as_bytes());
    out.extend_from_slice(&(ne.len() as u32).to_le_bytes());
    for d in ne {
        out.extend_from_slice(&d.to_le_bytes());
    }
    out.extend_from_slice(&type_id.to_le_bytes());
    out.extend_from_slice(&offset.to_le_bytes());
    out
}

/// The 24-byte header: magic, version, tensor count, metadata count.
pub fn header(version: u32, tensor_count: u64, kv_count: u64) -> Vec<u8> {
    let mut out = b"GGUF".to_vec();
    out.extend_from_slice(&version.to_le_bytes());
    out.extend_from_slice(&tensor_count.to_le_bytes());
    out.extend_from_slice(&kv_count.to_le_bytes());
    out
}

/// A complete version-3 file: header with the given counts, pairs, infos, then (if there are
/// tensors) zero padding to `alignment` and `data`.
pub fn file(kvs: &[Vec<u8>], tensors: &[Vec<u8>], alignment: usize, data: &[u8]) -> Vec<u8> {
    let mut out = header(3, tensors.len() as u64, kvs.len() as u64);
    for k in kvs {
        out.extend_from_slice(k);
    }
    for t in tensors {
        out.extend_from_slice(t);
    }
    if !tensors.is_empty() {
        out.resize(out.len().next_multiple_of(alignment), 0);
        out.extend_from_slice(data);
    }
    out
}
