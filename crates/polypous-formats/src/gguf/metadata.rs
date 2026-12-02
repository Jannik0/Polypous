//! Metadata values and arrays, borrowed from the file's bytes (`docs/specs/formats.md` §2.3, §2.5).
//!
//! The reader validates every value at open (rules 7–11) and keeps only byte ranges. Values are
//! decoded from the file bytes when accessed; arrays are never copied.

use super::ValueType;

/// A metadata value (`docs/specs/formats.md` §2.3). Strings and arrays borrow from the file.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MetadataValue<'a> {
    /// `UINT8`.
    U8(u8),
    /// `INT8`.
    I8(i8),
    /// `UINT16`.
    U16(u16),
    /// `INT16`.
    I16(i16),
    /// `UINT32`.
    U32(u32),
    /// `INT32`.
    I32(i32),
    /// `UINT64`.
    U64(u64),
    /// `INT64`.
    I64(i64),
    /// `FLOAT32`, as stored (NaN and infinities included).
    F32(f32),
    /// `FLOAT64`, as stored (NaN and infinities included).
    F64(f64),
    /// `BOOL`.
    Bool(bool),
    /// `STRING`, valid UTF-8.
    String(&'a str),
    /// `ARRAY` of any type but `ARRAY`.
    Array(MetadataArray<'a>),
}

impl<'a> MetadataValue<'a> {
    /// The GGUF type of the value.
    pub fn value_type(&self) -> ValueType {
        match self {
            MetadataValue::U8(_) => ValueType::Uint8,
            MetadataValue::I8(_) => ValueType::Int8,
            MetadataValue::U16(_) => ValueType::Uint16,
            MetadataValue::I16(_) => ValueType::Int16,
            MetadataValue::U32(_) => ValueType::Uint32,
            MetadataValue::I32(_) => ValueType::Int32,
            MetadataValue::U64(_) => ValueType::Uint64,
            MetadataValue::I64(_) => ValueType::Int64,
            MetadataValue::F32(_) => ValueType::Float32,
            MetadataValue::F64(_) => ValueType::Float64,
            MetadataValue::Bool(_) => ValueType::Bool,
            MetadataValue::String(_) => ValueType::String,
            MetadataValue::Array(_) => ValueType::Array,
        }
    }

    /// The value of any of the eight integer types, exactly; `None` for other types (`BOOL`
    /// included).
    pub fn as_int(&self) -> Option<i128> {
        match *self {
            MetadataValue::U8(v) => Some(v.into()),
            MetadataValue::I8(v) => Some(v.into()),
            MetadataValue::U16(v) => Some(v.into()),
            MetadataValue::I16(v) => Some(v.into()),
            MetadataValue::U32(v) => Some(v.into()),
            MetadataValue::I32(v) => Some(v.into()),
            MetadataValue::U64(v) => Some(v.into()),
            MetadataValue::I64(v) => Some(v.into()),
            _ => None,
        }
    }

    /// A `FLOAT32` (widened exactly) or `FLOAT64` value; `None` for other types (integers
    /// included).
    pub fn as_float(&self) -> Option<f64> {
        match *self {
            MetadataValue::F32(v) => Some(v.into()),
            MetadataValue::F64(v) => Some(v),
            _ => None,
        }
    }

    /// A `BOOL` value.
    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            MetadataValue::Bool(v) => Some(v),
            _ => None,
        }
    }

    /// A `STRING` value.
    pub fn as_str(&self) -> Option<&'a str> {
        match *self {
            MetadataValue::String(v) => Some(v),
            _ => None,
        }
    }

    /// An `ARRAY` value.
    pub fn as_array(&self) -> Option<MetadataArray<'a>> {
        match *self {
            MetadataValue::Array(v) => Some(v),
            _ => None,
        }
    }
}

/// A metadata array, borrowed from the file (`docs/specs/formats.md` §2.5).
///
/// Its length comes from the array header, so a consumer can check it before reading any element.
/// Elements are decoded on access: [`get`](Self::get) is O(1) for fixed-size element types and
/// O(i) for strings (it walks the length prefixes from the start).
#[derive(Clone, Copy)]
pub struct MetadataArray<'a> {
    element_type: ValueType,
    len: usize,
    /// The encoded elements, exactly (validated at open).
    bytes: &'a [u8],
}

impl std::fmt::Debug for MetadataArray<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MetadataArray")
            .field("element_type", &self.element_type)
            .field("len", &self.len)
            .finish_non_exhaustive()
    }
}

impl PartialEq for MetadataArray<'_> {
    /// Arrays are equal if their element types and encoded elements are (so a NaN element compares
    /// equal to the same NaN, unlike `MetadataValue::F32`).
    fn eq(&self, other: &Self) -> bool {
        self.element_type == other.element_type
            && self.len == other.len
            && self.bytes == other.bytes
    }
}

impl<'a> MetadataArray<'a> {
    /// `bytes` must be exactly the `len` validated elements of `element_type` (not `ARRAY`).
    pub(crate) fn new(element_type: ValueType, len: usize, bytes: &'a [u8]) -> Self {
        MetadataArray {
            element_type,
            len,
            bytes,
        }
    }

    /// The type of the elements; never [`ValueType::Array`].
    pub fn element_type(&self) -> ValueType {
        self.element_type
    }

    /// Number of elements, from the array header.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the array has no elements.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The elements in order, decoded one at a time (no allocation).
    pub fn iter(&self) -> impl Iterator<Item = MetadataValue<'a>> + 'a {
        ArrayIter {
            element_type: self.element_type,
            remaining: self.len,
            bytes: self.bytes,
        }
    }

    /// Element `i`, or `None` if `i ≥ len()`. O(1) for fixed-size types, O(i) for strings.
    pub fn get(&self, i: usize) -> Option<MetadataValue<'a>> {
        if i >= self.len {
            return None;
        }
        match self.element_type.fixed_size() {
            Some(size) => {
                let start = i.checked_mul(size)?;
                let bytes = self.bytes.get(start..start.checked_add(size)?)?;
                scalar(self.element_type, bytes)
            }
            None => self.iter().nth(i),
        }
    }
}

struct ArrayIter<'a> {
    element_type: ValueType,
    remaining: usize,
    bytes: &'a [u8],
}

impl<'a> Iterator for ArrayIter<'a> {
    type Item = MetadataValue<'a>;

    fn next(&mut self) -> Option<MetadataValue<'a>> {
        if self.remaining == 0 {
            return None;
        }
        // The bytes were validated at open, so the splits below succeed; on a (impossible) short
        // buffer the iteration ends instead of panicking.
        let (value, rest) = match self.element_type.fixed_size() {
            Some(size) => {
                let (head, rest) = self.bytes.split_at_checked(size)?;
                (scalar(self.element_type, head)?, rest)
            }
            None => {
                let (len, rest) = self.bytes.split_first_chunk::<8>()?;
                let len = usize::try_from(u64::from_le_bytes(*len)).ok()?;
                let (text, rest) = rest.split_at_checked(len)?;
                (MetadataValue::String(std::str::from_utf8(text).ok()?), rest)
            }
        };
        self.bytes = rest;
        self.remaining -= 1;
        Some(value)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (0, Some(self.remaining))
    }
}

/// Decodes a fixed-size scalar (validated at open; `BOOL` bytes other than 0/1 read as `None`).
/// `None` also for `STRING`/`ARRAY` or a short buffer.
pub(crate) fn scalar(value_type: ValueType, b: &[u8]) -> Option<MetadataValue<'_>> {
    Some(match value_type {
        ValueType::Uint8 => MetadataValue::U8(u8::from_le_bytes(*b.first_chunk()?)),
        ValueType::Int8 => MetadataValue::I8(i8::from_le_bytes(*b.first_chunk()?)),
        ValueType::Uint16 => MetadataValue::U16(u16::from_le_bytes(*b.first_chunk()?)),
        ValueType::Int16 => MetadataValue::I16(i16::from_le_bytes(*b.first_chunk()?)),
        ValueType::Uint32 => MetadataValue::U32(u32::from_le_bytes(*b.first_chunk()?)),
        ValueType::Int32 => MetadataValue::I32(i32::from_le_bytes(*b.first_chunk()?)),
        ValueType::Uint64 => MetadataValue::U64(u64::from_le_bytes(*b.first_chunk()?)),
        ValueType::Int64 => MetadataValue::I64(i64::from_le_bytes(*b.first_chunk()?)),
        ValueType::Float32 => MetadataValue::F32(f32::from_le_bytes(*b.first_chunk()?)),
        ValueType::Float64 => MetadataValue::F64(f64::from_le_bytes(*b.first_chunk()?)),
        ValueType::Bool => match b.first()? {
            0 => MetadataValue::Bool(false),
            1 => MetadataValue::Bool(true),
            _ => return None,
        },
        ValueType::String | ValueType::Array => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn strings(items: &[&str]) -> Vec<u8> {
        let mut out = Vec::new();
        for s in items {
            out.extend_from_slice(&(s.len() as u64).to_le_bytes());
            out.extend_from_slice(s.as_bytes());
        }
        out
    }

    #[test]
    fn string_array_get_and_iter() {
        let items = ["", "a", "Grüße", "世界", "last"];
        let bytes = strings(&items);
        let a = MetadataArray::new(ValueType::String, items.len(), &bytes);
        assert_eq!(a.len(), 5);
        assert!(!a.is_empty());
        assert_eq!(a.element_type(), ValueType::String);
        let got: Vec<&str> = a.iter().map(|v| v.as_str().unwrap()).collect();
        assert_eq!(got, items);
        for (i, s) in items.iter().enumerate() {
            assert_eq!(a.get(i), Some(MetadataValue::String(s)));
        }
        assert_eq!(a.get(5), None);
        assert_eq!(a.get(usize::MAX), None);
    }

    #[test]
    fn fixed_size_array_get() {
        let vals = [-1i32, 0, 7, i32::MAX];
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let a = MetadataArray::new(ValueType::Int32, 4, &bytes);
        for (i, v) in vals.iter().enumerate() {
            assert_eq!(a.get(i), Some(MetadataValue::I32(*v)));
        }
        assert_eq!(a.get(4), None);
        assert_eq!(a.iter().count(), 4);
        let empty = MetadataArray::new(ValueType::Float64, 0, &[]);
        assert!(empty.is_empty());
        assert_eq!(empty.iter().next(), None);
        assert_eq!(empty.get(0), None);
    }

    #[test]
    fn bool_array_and_short_buffers_do_not_panic() {
        let a = MetadataArray::new(ValueType::Bool, 3, &[1, 0, 1]);
        assert_eq!(
            a.iter().collect::<Vec<_>>(),
            [true, false, true].map(MetadataValue::Bool)
        );
        // Inconsistent (never produced by the reader): iteration just stops.
        let short = MetadataArray::new(ValueType::Uint64, 3, &[0; 9]);
        assert_eq!(short.iter().count(), 1);
        assert_eq!(short.get(2), None);
        let bad_str = MetadataArray::new(ValueType::String, 2, &[1, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(bad_str.iter().count(), 0);
    }

    #[test]
    fn conversions() {
        use MetadataValue as V;
        assert_eq!(V::U64(u64::MAX).as_int(), Some(i128::from(u64::MAX)));
        assert_eq!(V::I64(i64::MIN).as_int(), Some(i128::from(i64::MIN)));
        assert_eq!(V::I8(-5).as_int(), Some(-5));
        assert_eq!(V::U8(200).as_int(), Some(200));
        assert_eq!(V::U16(1).as_int(), Some(1));
        assert_eq!(V::I16(-1).as_int(), Some(-1));
        assert_eq!(V::U32(u32::MAX).as_int(), Some(4_294_967_295));
        assert_eq!(V::I32(-7).as_int(), Some(-7));
        assert_eq!(V::Bool(true).as_int(), None);
        assert_eq!(V::F32(1.0).as_int(), None);
        // f32 widens exactly: 0.1f32 is not 0.1f64.
        assert_eq!(V::F32(0.1).as_float(), Some(f64::from(0.1f32)));
        assert_eq!(V::F64(0.1).as_float(), Some(0.1));
        assert!(V::F32(f32::NAN).as_float().unwrap().is_nan());
        assert_eq!(V::U32(1).as_float(), None);
        assert_eq!(V::Bool(false).as_bool(), Some(false));
        assert_eq!(V::U8(0).as_bool(), None);
        assert_eq!(V::String("x").as_str(), Some("x"));
        assert_eq!(V::U8(0).as_str(), None);
        let a = MetadataArray::new(ValueType::Uint8, 1, &[9]);
        assert_eq!(V::Array(a).as_array(), Some(a));
        assert_eq!(V::Array(a).value_type(), ValueType::Array);
        assert_eq!(V::String("").as_array(), None);
        assert_eq!(V::F64(0.0).value_type(), ValueType::Float64);
    }
}
