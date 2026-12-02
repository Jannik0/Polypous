//! Header parsing and validation: every rule of `docs/specs/formats.md` §2.4, in its order.
//!
//! The parser reads the file once, front to back, and reports the first violation. It keeps only
//! byte ranges for metadata values (arrays are walked once to check rules 8–11, never copied) and
//! one small entry per key-value pair and per tensor. Every count and length is checked against
//! its limit, then against the bytes left, before it is used (the "limits before bytes left" note
//! of §2.4). All arithmetic on file values is checked, including the conversion to `usize`.

use std::collections::HashSet;
use std::ops::Range;

use super::metadata::{MetadataArray, MetadataValue, scalar};
use super::tensor::GgufTensorInfo;
use super::{
    DEFAULT_ALIGNMENT, Error, ErrorKind, GgmlType, MAX_ALIGNMENT, MAX_ARRAY_LEN, MAX_DIMS,
    MAX_KEY_LEN, MAX_METADATA, MAX_STRING_LEN, MAX_TENSOR_NAME_LEN, MAX_TENSORS, ValueType,
    error::describe,
};

/// Bytes of magic, version and both counts (rule 1).
pub(crate) const HEADER_LEN: usize = 24;
/// The smallest tensor info: name length (8), `n_dims` (4), type (4), offset (8) (rule 4).
const MIN_TENSOR_INFO_LEN: u64 = 24;
/// The smallest key-value pair: key length (8), one key byte, value type (4), one value byte
/// (rule 4).
const MIN_KV_LEN: u64 = 14;
/// Rule 16's bound on dims and `numel`, ggml's `INT64_MAX`.
const MAX_ELEMENTS: u64 = i64::MAX as u64;

/// The validated header of a GGUF file.
#[derive(Debug)]
pub(crate) struct Header {
    pub(crate) version: u32,
    pub(crate) alignment: u64,
    pub(crate) data_offset: u64,
    pub(crate) kvs: Vec<Kv>,
    pub(crate) tensors: Vec<GgufTensorInfo>,
}

/// A key-value pair: byte ranges into the file.
#[derive(Debug)]
pub(crate) struct Kv {
    pub(crate) key: Range<usize>,
    pub(crate) value: RawValue,
}

/// A validated value, as byte ranges into the file.
#[derive(Debug)]
pub(crate) enum RawValue {
    /// A fixed-size scalar: its bytes.
    Scalar(ValueType, Range<usize>),
    /// A string: its UTF-8 bytes (after the length).
    String(Range<usize>),
    /// An array: its encoded elements (after the element type and count).
    Array {
        element_type: ValueType,
        len: usize,
        elements: Range<usize>,
    },
}

impl RawValue {
    /// Decodes the value from the file bytes it was validated in. `None` only if `bytes` is not
    /// that file (never for a parsed file).
    pub(crate) fn decode<'a>(&self, bytes: &'a [u8]) -> Option<MetadataValue<'a>> {
        match self {
            RawValue::Scalar(t, r) => scalar(*t, bytes.get(r.clone())?),
            RawValue::String(r) => Some(MetadataValue::String(
                std::str::from_utf8(bytes.get(r.clone())?).ok()?,
            )),
            RawValue::Array {
                element_type,
                len,
                elements,
            } => Some(MetadataValue::Array(MetadataArray::new(
                *element_type,
                *len,
                bytes.get(elements.clone())?,
            ))),
        }
    }
}

/// Validates `bytes` as a GGUF file (`docs/specs/formats.md` §2.4).
pub(crate) fn parse(bytes: &[u8]) -> Result<Header, Error> {
    // `usize` is at most 64 bits on every supported target.
    let usize_max = u64::try_from(usize::MAX).unwrap_or(u64::MAX);
    parse_with_usize_max(bytes, usize_max)
}

/// [`parse`] with the largest `usize` as a parameter, so tests on 64-bit hosts can check the
/// 32-bit behavior of rules 16 and 19.
pub(crate) fn parse_with_usize_max(bytes: &[u8], usize_max: u64) -> Result<Header, Error> {
    Parser {
        c: Cursor { bytes, pos: 0 },
        usize_max,
    }
    .run()
}

struct Cursor<'a> {
    bytes: &'a [u8],
    /// Invariant: `pos <= bytes.len()`.
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn left(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }

    fn eof(&self, what: String, needed: u64) -> Error {
        ErrorKind::UnexpectedEof {
            what,
            offset: self.pos as u64,
            needed,
            available: self.left() as u64,
        }
        .into()
    }

    /// Checks that `n` more bytes exist (rule 5, and the bytes-left checks of rules 4 and 9).
    fn need(&self, n: u64, what: impl FnOnce() -> String) -> Result<usize, Error> {
        match usize::try_from(n) {
            Ok(n) if n <= self.left() => Ok(n),
            _ => Err(self.eof(what(), n)),
        }
    }

    /// Takes `n` bytes and returns their range.
    fn take(&mut self, n: u64, what: impl FnOnce() -> String) -> Result<Range<usize>, Error> {
        let n = self.need(n, what)?;
        let start = self.pos;
        // `n <= left`, so this neither overflows nor passes the end.
        self.pos += n;
        Ok(start..self.pos)
    }

    fn array<const N: usize>(&mut self, what: impl FnOnce() -> String) -> Result<[u8; N], Error> {
        let r = self.take(N as u64, what)?;
        self.bytes
            .get(r)
            .and_then(|b| b.first_chunk::<N>())
            .copied()
            .ok_or_else(|| self.eof(String::from("internal range"), N as u64))
    }

    fn u32(&mut self, what: impl FnOnce() -> String) -> Result<u32, Error> {
        self.array::<4>(what).map(u32::from_le_bytes)
    }

    fn u64(&mut self, what: impl FnOnce() -> String) -> Result<u64, Error> {
        self.array::<8>(what).map(u64::from_le_bytes)
    }

    fn slice(&self, r: &Range<usize>) -> &'a [u8] {
        self.bytes.get(r.clone()).unwrap_or_default()
    }
}

struct Parser<'a> {
    c: Cursor<'a>,
    usize_max: u64,
}

fn what(s: &str) -> impl FnOnce() -> String + '_ {
    move || s.to_owned()
}

fn alloc_failed<T>(n: usize) -> Error {
    ErrorKind::AllocationFailed {
        bytes: n.saturating_mul(size_of::<T>()),
    }
    .into()
}

fn try_vec<T>(n: usize) -> Result<Vec<T>, Error> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| alloc_failed::<T>(n))?;
    Ok(v)
}

fn try_set<T: std::hash::Hash + Eq>(n: usize) -> Result<HashSet<T>, Error> {
    let mut s = HashSet::new();
    s.try_reserve(n).map_err(|_| alloc_failed::<T>(n))?;
    Ok(s)
}

/// `x` rounded up to a multiple of the power of two `a`; `None` on overflow.
fn round_up(x: u64, a: u64) -> Option<u64> {
    let mask = a.checked_sub(1)?;
    Some(x.checked_add(mask)? & !mask)
}

impl<'a> Parser<'a> {
    fn run(mut self) -> Result<Header, Error> {
        let len = self.c.bytes.len();
        // Rule 1.
        if len < HEADER_LEN {
            return Err(ErrorKind::FileTooSmall { len: len as u64 }.into());
        }
        // Rule 2.
        let magic = self.c.array::<4>(what("magic"))?;
        if &magic != b"GGUF" {
            return Err(ErrorKind::InvalidMagic { found: magic }.into());
        }
        // Rule 3, in llama.cpp's order.
        let version = self.c.u32(what("version"))?;
        if version == 0 {
            return Err(ErrorKind::UnsupportedVersion { version }.into());
        }
        if version & 0xffff == 0 {
            return Err(ErrorKind::BigEndian { version }.into());
        }
        if version != 2 && version != 3 {
            return Err(ErrorKind::UnsupportedVersion { version }.into());
        }
        // Rule 4: both limits, then both bytes-left checks.
        let tensor_count = self.c.u64(what("tensor count"))?;
        let kv_count = self.c.u64(what("metadata count"))?;
        if tensor_count > MAX_TENSORS {
            return Err(ErrorKind::TooManyTensors {
                count: tensor_count,
                max: MAX_TENSORS,
            }
            .into());
        }
        if kv_count > MAX_METADATA {
            return Err(ErrorKind::TooManyMetadata {
                count: kv_count,
                max: MAX_METADATA,
            }
            .into());
        }
        // The counts are bounded (≤ 2^20), so the products don't overflow.
        self.c.need(tensor_count * MIN_TENSOR_INFO_LEN, || {
            format!("{tensor_count} tensor infos")
        })?;
        self.c.need(kv_count * MIN_KV_LEN, || {
            format!("{kv_count} metadata pairs")
        })?;
        // Both counts fit in `usize` (≤ 2^20 < 2^32) after the limits.
        let tensor_count = usize::try_from(tensor_count).map_err(|_| ErrorKind::SizeOverflow)?;
        let kv_count = usize::try_from(kv_count).map_err(|_| ErrorKind::SizeOverflow)?;

        let mut alignment = DEFAULT_ALIGNMENT;
        let mut kvs = try_vec::<Kv>(kv_count)?;
        let mut keys = try_set::<&[u8]>(kv_count)?;
        for index in 0..kv_count {
            let (kv, key) = self.key(index)?;
            if !keys.insert(self.c.slice(&kv)) {
                return Err(Error::from(ErrorKind::DuplicateKey).with_key(key));
            }
            let value = self.value().map_err(|e| e.with_key(key))?;
            let decoded = value.decode(self.c.bytes);
            match key {
                // Rule 12.
                "general.alignment" => match decoded {
                    Some(MetadataValue::U32(a))
                        if a.is_power_of_two() && u64::from(a) <= MAX_ALIGNMENT =>
                    {
                        alignment = u64::from(a);
                    }
                    _ => {
                        return Err(Error::from(ErrorKind::InvalidAlignment {
                            found: describe_value(decoded),
                            max: MAX_ALIGNMENT,
                        })
                        .with_key(key));
                    }
                },
                // Rule 13.
                "split.count" if !decoded.and_then(|v| v.as_int()).is_some_and(|n| n <= 1) => {
                    let count = match decoded.and_then(|v| v.as_int()) {
                        Some(n) => n.to_string(),
                        None => describe_value(decoded),
                    };
                    return Err(Error::from(ErrorKind::SplitFile { count }).with_key(key));
                }
                _ => {}
            }
            kvs.push(Kv { key: kv, value });
        }
        drop(keys);

        let mut tensors = try_vec::<GgufTensorInfo>(tensor_count)?;
        let mut names = try_set::<&str>(tensor_count)?;
        let mut expected_offset = 0u64;
        for index in 0..tensor_count {
            let name_range = self.tensor_name(index)?;
            let name = std::str::from_utf8(self.c.slice(&name_range)).unwrap_or_default();
            if !names.insert(name) {
                return Err(Error::from(ErrorKind::DuplicateTensor).with_tensor(name));
            }
            let info = self
                .tensor_info(index, name, alignment, &mut expected_offset)
                .map_err(|e| e.with_tensor(name))?;
            tensors.push(info);
        }
        drop(names);

        // §2.1: the data section starts at `header_end` rounded up, if there are tensors.
        let header_end = self.c.pos as u64;
        let data_offset = if tensors.is_empty() {
            header_end
        } else {
            match round_up(header_end, alignment).filter(|&d| d <= self.usize_max) {
                Some(d) => d,
                None => {
                    let first = tensors.first().map(|t| &*t.name).unwrap_or_default();
                    return Err(Error::from(ErrorKind::SizeOverflow).with_tensor(first));
                }
            }
        };
        // Rules 19 (the absolute range) and 22.
        let file_len = len as u64;
        for t in &mut tensors {
            let end = data_offset
                .checked_add(t.offset)
                .and_then(|s| s.checked_add(t.nbytes as u64))
                .filter(|&e| e <= self.usize_max)
                .ok_or_else(|| Error::from(ErrorKind::SizeOverflow).with_tensor(&t.name))?;
            if end > file_len {
                return Err(
                    Error::from(ErrorKind::DataOutOfBounds { end, file_len }).with_tensor(&t.name)
                );
            }
            // `data_offset + offset <= end`, checked above.
            t.start = data_offset + t.offset;
        }

        Ok(Header {
            version,
            alignment,
            data_offset,
            kvs,
            tensors,
        })
    }

    /// Reads and checks the key of pair `index` (rules 5 and 6, without duplicates).
    fn key(&mut self, index: usize) -> Result<(Range<usize>, &'a str), Error> {
        let n = self
            .c
            .u64(|| format!("key length of metadata pair {index}"))?;
        let invalid = |reason| Error::from(ErrorKind::InvalidKey { index, reason });
        if n == 0 {
            return Err(invalid("empty"));
        }
        if n > MAX_KEY_LEN {
            return Err(invalid("longer than 65,535 bytes"));
        }
        let r = self.c.take(n, || format!("key of metadata pair {index}"))?;
        let key = std::str::from_utf8(self.c.slice(&r)).map_err(|_| invalid("not valid UTF-8"))?;
        if key.contains('\0') {
            return Err(invalid("contains a NUL byte"));
        }
        Ok((r, key))
    }

    /// Reads and checks a value: its type and the value (rules 5, 7–11). The caller adds the key.
    fn value(&mut self) -> Result<RawValue, Error> {
        let id = self.c.u32(what("value type"))?;
        let t = ValueType::from_id(id).ok_or(ErrorKind::InvalidValueType { id })?;
        match t {
            ValueType::String => self.string(None).map(RawValue::String),
            ValueType::Array => self.array(),
            _ => {
                let size = t.fixed_size().unwrap_or(1);
                let r = self.c.take(size as u64, what("value"))?;
                if t == ValueType::Bool {
                    check_bool(self.c.slice(&r), None)?;
                }
                Ok(RawValue::Scalar(t, r))
            }
        }
    }

    /// Reads a string (rules 5, 8, 11); `element` is the array index for a string array.
    fn string(&mut self, element: Option<usize>) -> Result<Range<usize>, Error> {
        let label = || match element {
            Some(i) => format!("array element {i}"),
            None => String::from("string value"),
        };
        let n = self.c.u64(|| format!("length of {}", label()))?;
        if n > MAX_STRING_LEN {
            return Err(ErrorKind::StringTooLong {
                len: n,
                max: MAX_STRING_LEN,
                element,
            }
            .into());
        }
        let r = self.c.take(n, label)?;
        if std::str::from_utf8(self.c.slice(&r)).is_err() {
            return Err(ErrorKind::InvalidUtf8 { element }.into());
        }
        Ok(r)
    }

    /// Reads an array (rules 5, 7–11): header, then every element once.
    fn array(&mut self) -> Result<RawValue, Error> {
        let id = self.c.u32(what("array element type"))?;
        if id == ValueType::Array.id() {
            return Err(ErrorKind::NestedArray.into());
        }
        let element_type = ValueType::from_id(id).ok_or(ErrorKind::InvalidValueType { id })?;
        let count = self.c.u64(what("array length"))?;
        if count > MAX_ARRAY_LEN {
            return Err(ErrorKind::ArrayTooLong {
                len: count,
                max: MAX_ARRAY_LEN,
            }
            .into());
        }
        // Strings count their 8-byte length prefix. `count ≤ 2^24`, so no overflow.
        let size = element_type.fixed_size().unwrap_or(8);
        let min = count * size as u64;
        self.c.need(min, || format!("{count} array elements"))?;
        // `count ≤ 2^24` fits in `usize`.
        let len = usize::try_from(count).map_err(|_| ErrorKind::SizeOverflow)?;
        let start = self.c.pos;
        match element_type {
            ValueType::String => {
                for i in 0..len {
                    self.string(Some(i))?;
                }
            }
            _ => {
                let r = self.c.take(min, what("array elements"))?;
                if element_type == ValueType::Bool {
                    check_bool(self.c.slice(&r), Some(0))?;
                }
            }
        }
        Ok(RawValue::Array {
            element_type,
            len,
            elements: start..self.c.pos,
        })
    }

    /// Reads and checks the name of tensor `index` (rules 5 and 14, without duplicates).
    fn tensor_name(&mut self, index: usize) -> Result<Range<usize>, Error> {
        let n = self.c.u64(|| format!("name length of tensor {index}"))?;
        let invalid = |reason| Error::from(ErrorKind::InvalidTensorName { index, reason });
        if n > MAX_TENSOR_NAME_LEN {
            return Err(invalid("longer than 63 bytes"));
        }
        let r = self.c.take(n, || format!("name of tensor {index}"))?;
        let name = std::str::from_utf8(self.c.slice(&r)).map_err(|_| invalid("not valid UTF-8"))?;
        if name.contains('\0') {
            return Err(invalid("contains a NUL byte"));
        }
        Ok(r)
    }

    /// Reads and checks the rest of a tensor info (rules 5, 15–21). The caller adds the name.
    fn tensor_info(
        &mut self,
        index: usize,
        name: &str,
        alignment: u64,
        expected_offset: &mut u64,
    ) -> Result<GgufTensorInfo, Error> {
        let field = |f: &str| format!("{f} of tensor {index}");
        // Rule 15.
        let n_dims_raw = self.c.u32(|| field("n_dims"))?;
        let n_dims = usize::try_from(n_dims_raw)
            .ok()
            .filter(|&n| n <= MAX_DIMS)
            .ok_or(ErrorKind::RankTooLarge {
                n_dims: n_dims_raw,
                max: MAX_DIMS as u32,
            })?;
        // Rule 16, dim by dim as they are read.
        let mut ne = [0u64; MAX_DIMS];
        let mut numel = 1u64;
        for (d, slot) in ne.iter_mut().take(n_dims).enumerate() {
            let dim = self.c.u64(|| field(&format!("ne[{d}]")))?;
            numel = numel
                .checked_mul(dim)
                .filter(|&n| {
                    n <= MAX_ELEMENTS
                        && n <= self.usize_max
                        && dim <= MAX_ELEMENTS
                        && dim <= self.usize_max
                })
                .ok_or(ErrorKind::SizeOverflow)?;
            *slot = dim;
        }
        // Rule 17.
        let type_id = self.c.u32(|| field("type"))?;
        let ggml_type =
            GgmlType::from_id(type_id).ok_or(ErrorKind::UnknownGgmlType { id: type_id })?;
        // Rule 18.
        let block_size = ggml_type.block_size();
        let row_len = if n_dims == 0 { 1 } else { ne[0] };
        if !row_len.is_multiple_of(block_size as u64) {
            return Err(ErrorKind::PartialBlock {
                ggml_type,
                row_len,
                block_size,
            }
            .into());
        }
        let offset = self.c.u64(|| field("offset"))?;
        // Rule 19 (the relative part; the absolute range follows once `data_offset` is known).
        let nbytes = (numel / block_size as u64)
            .checked_mul(ggml_type.block_bytes() as u64)
            .filter(|&n| n <= self.usize_max);
        let end = nbytes
            .and_then(|n| offset.checked_add(n))
            .filter(|&e| e <= self.usize_max);
        let next = end
            .and_then(|e| round_up(e, alignment))
            .filter(|&e| e <= self.usize_max);
        let (Some(nbytes), Some(next)) = (nbytes, next) else {
            return Err(ErrorKind::SizeOverflow.into());
        };
        // Rule 20.
        if !offset.is_multiple_of(alignment) {
            return Err(ErrorKind::MisalignedTensor { offset, alignment }.into());
        }
        // Rule 21.
        if offset != *expected_offset {
            return Err(ErrorKind::NonContiguous {
                offset,
                expected: *expected_offset,
            }
            .into());
        }
        *expected_offset = next;

        // Every dim, `numel` and `nbytes` is ≤ usize_max ≤ usize::MAX (rules 16, 19).
        let to_usize =
            |v: u64| usize::try_from(v).map_err(|_| Error::from(ErrorKind::SizeOverflow));
        let mut shape = [0usize; MAX_DIMS];
        for (k, s) in shape.iter_mut().take(n_dims).enumerate() {
            *s = to_usize(ne[n_dims - 1 - k])?;
        }
        Ok(GgufTensorInfo {
            name: name.into(),
            ggml_type,
            n_dims,
            ne,
            shape,
            numel: to_usize(numel)?,
            nbytes: to_usize(nbytes)?,
            offset,
            start: 0,
        })
    }
}

/// Rule 10 over `bytes`; `first` is the array index of `bytes[0]` for arrays.
fn check_bool(bytes: &[u8], first: Option<usize>) -> Result<(), Error> {
    match bytes.iter().position(|&b| b > 1) {
        None => Ok(()),
        Some(i) => Err(ErrorKind::InvalidBool {
            value: bytes.get(i).copied().unwrap_or_default(),
            element: first.map(|f| f + i),
        }
        .into()),
    }
}

/// A short description of a value for messages (`"UINT64 64"`, `"STRING"`).
fn describe_value(v: Option<MetadataValue<'_>>) -> String {
    use MetadataValue as V;
    let Some(v) = v else {
        return String::from("?");
    };
    let t = v.value_type();
    match v {
        V::F32(x) => describe(t, x),
        V::F64(x) => describe(t, x),
        V::Bool(x) => describe(t, x),
        V::String(_) => t.name().to_owned(),
        V::Array(a) => format!("ARRAY of {} {}", a.len(), a.element_type()),
        _ => match v.as_int() {
            Some(n) => describe(t, n),
            None => t.name().to_owned(),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A version-3 file with one F32 tensor of dims `ne` at offset 0 and `data` after the header,
    /// padded to 32.
    fn one_tensor(ne: &[u64], data_len: usize) -> Vec<u8> {
        let mut b = b"GGUF".to_vec();
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&1u64.to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes());
        b.extend_from_slice(&1u64.to_le_bytes());
        b.push(b't');
        b.extend_from_slice(&(ne.len() as u32).to_le_bytes());
        for d in ne {
            b.extend_from_slice(&d.to_le_bytes());
        }
        b.extend_from_slice(&0u32.to_le_bytes()); // F32
        b.extend_from_slice(&0u64.to_le_bytes()); // offset
        b.resize(b.len().next_multiple_of(32) + data_len, 0);
        b
    }

    const U32_MAX: u64 = u32::MAX as u64;

    fn kind_32(bytes: &[u8]) -> ErrorKind {
        parse_with_usize_max(bytes, U32_MAX)
            .unwrap_err()
            .into_kind()
    }

    fn kind_64(bytes: &[u8]) -> ErrorKind {
        parse(bytes).unwrap_err().into_kind()
    }

    #[test]
    fn dims_and_numel_must_fit_in_a_32_bit_usize() {
        // A dim of 2^32: fine on 64-bit (fails only at rule 22), SizeOverflow on 32-bit.
        let b = one_tensor(&[1, 1 << 32], 0);
        assert!(matches!(kind_64(&b), ErrorKind::DataOutOfBounds { .. }));
        assert!(matches!(kind_32(&b), ErrorKind::SizeOverflow));
        // Two dims whose product is 2^32.
        let b = one_tensor(&[1 << 16, 1 << 16], 0);
        assert!(matches!(kind_64(&b), ErrorKind::DataOutOfBounds { .. }));
        assert!(matches!(kind_32(&b), ErrorKind::SizeOverflow));
        // numel 2^32 - 1 fits, but nbytes (4 per element) doesn't: rule 19.
        let b = one_tensor(&[U32_MAX], 0);
        assert!(matches!(kind_32(&b), ErrorKind::SizeOverflow));
        // numel 2^30 - 1: nbytes 2^32 - 4 fits, rounded up to 32 it doesn't: rule 19.
        let b = one_tensor(&[(1 << 30) - 1], 0);
        assert!(matches!(kind_32(&b), ErrorKind::SizeOverflow));
        // numel 2^30 - 8: nbytes rounded up fits; data_offset + nbytes overflows: rule 19's
        // absolute part.
        let b = one_tensor(&[(1 << 30) - 8], 0);
        assert!(matches!(kind_32(&b), ErrorKind::SizeOverflow));
        // Small enough everywhere: out of bounds on both.
        let b = one_tensor(&[(1 << 29)], 0);
        assert!(matches!(kind_32(&b), ErrorKind::DataOutOfBounds { .. }));
    }

    #[test]
    fn a_valid_file_parses_the_same_with_a_32_bit_limit() {
        let b = one_tensor(&[3, 2], 24);
        let h64 = parse(&b).unwrap();
        let h32 = parse_with_usize_max(&b, U32_MAX).unwrap();
        assert_eq!(h64.tensors, h32.tensors);
        assert_eq!(h64.data_offset, 96); // 24 + 8 + 1 + 4 + 16 + 4 + 8 = 65, rounded up
        let t = &h64.tensors[0];
        assert_eq!(
            (t.shape(), t.ne(), t.numel, t.nbytes),
            (&[2usize, 3][..], &[3u64, 2][..], 6, 24)
        );
        assert_eq!(t.byte_range(), 96..120);
    }

    #[test]
    fn round_up_is_checked() {
        assert_eq!(round_up(0, 32), Some(0));
        assert_eq!(round_up(1, 32), Some(32));
        assert_eq!(round_up(64, 32), Some(64));
        assert_eq!(round_up(5, 1), Some(5));
        assert_eq!(round_up(u64::MAX - 30, 32), None);
        assert_eq!(round_up(u64::MAX, 1), Some(u64::MAX));
        assert_eq!(round_up(1, 0), None);
    }
}
