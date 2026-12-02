//! ggml tensor types and GGUF metadata value types (`docs/specs/formats.md` §2.2, §2.3).

use std::fmt;

macro_rules! ggml_types {
    ($($(#[$doc:meta])* $variant:ident = $id:literal, $block:literal, $bytes:literal;)*) => {
        /// A ggml tensor type: every type id ggml defines at the pinned commit
        /// (`docs/specs/formats.md` §2.2).
        ///
        /// The reader knows the block geometry of each (block size `B` in elements, `S` bytes per
        /// block); it never interprets block contents. Names are ggml's `GGMLQuantizationType`
        /// names. New types may be added, so the enum is `#[non_exhaustive]`.
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        #[non_exhaustive]
        #[allow(non_camel_case_types)] // ggml's names, as the spec writes them.
        pub enum GgmlType {
            $($(#[$doc])* $variant,)*
        }

        impl GgmlType {
            /// Every known type, in id order (for tests).
            #[cfg(test)]
            const ALL: &'static [GgmlType] = &[$(GgmlType::$variant,)*];

            /// The type with this ggml id; `None` for ids ggml doesn't define (removed ids and
            /// ids ≥ 44, §2.2).
            pub fn from_id(id: u32) -> Option<GgmlType> {
                match id {
                    $($id => Some(GgmlType::$variant),)*
                    _ => None,
                }
            }

            /// The ggml type id.
            pub fn id(self) -> u32 {
                match self {
                    $(GgmlType::$variant => $id,)*
                }
            }

            /// ggml's name for the type, upper case (`"Q4_K"`).
            pub fn name(self) -> &'static str {
                match self {
                    $(GgmlType::$variant => stringify!($variant),)*
                }
            }

            /// Elements per block `B` (1 for element types).
            pub fn block_size(self) -> usize {
                match self {
                    $(GgmlType::$variant => $block,)*
                }
            }

            /// Bytes per block `S` (the element size for element types).
            pub fn block_bytes(self) -> usize {
                match self {
                    $(GgmlType::$variant => $bytes,)*
                }
            }
        }
    };
}

ggml_types! {
    /// 32-bit float.
    F32 = 0, 1, 4;
    /// IEEE binary16.
    F16 = 1, 1, 2;
    /// `block_q4_0`.
    Q4_0 = 2, 32, 18;
    /// `block_q4_1`.
    Q4_1 = 3, 32, 20;
    /// `block_q5_0`.
    Q5_0 = 6, 32, 22;
    /// `block_q5_1`.
    Q5_1 = 7, 32, 24;
    /// `block_q8_0`.
    Q8_0 = 8, 32, 34;
    /// `block_q8_1` (ggml's size; gguf-py 0.19.0 says 40, §2.2).
    Q8_1 = 9, 32, 36;
    /// `block_q2_K`.
    Q2_K = 10, 256, 84;
    /// `block_q3_K`.
    Q3_K = 11, 256, 110;
    /// `block_q4_K`.
    Q4_K = 12, 256, 144;
    /// `block_q5_K`.
    Q5_K = 13, 256, 176;
    /// `block_q6_K`.
    Q6_K = 14, 256, 210;
    /// `block_q8_K`.
    Q8_K = 15, 256, 292;
    /// `block_iq2_xxs`.
    IQ2_XXS = 16, 256, 66;
    /// `block_iq2_xs`.
    IQ2_XS = 17, 256, 74;
    /// `block_iq3_xxs`.
    IQ3_XXS = 18, 256, 98;
    /// `block_iq1_s`.
    IQ1_S = 19, 256, 50;
    /// `block_iq4_nl`.
    IQ4_NL = 20, 32, 18;
    /// `block_iq3_s`.
    IQ3_S = 21, 256, 110;
    /// `block_iq2_s`.
    IQ2_S = 22, 256, 82;
    /// `block_iq4_xs`.
    IQ4_XS = 23, 256, 136;
    /// 8-bit signed integer.
    I8 = 24, 1, 1;
    /// 16-bit signed integer.
    I16 = 25, 1, 2;
    /// 32-bit signed integer.
    I32 = 26, 1, 4;
    /// 64-bit signed integer.
    I64 = 27, 1, 8;
    /// 64-bit float.
    F64 = 28, 1, 8;
    /// `block_iq1_m`.
    IQ1_M = 29, 256, 56;
    /// bfloat16.
    BF16 = 30, 1, 2;
    /// `block_tq1_0`.
    TQ1_0 = 34, 256, 54;
    /// `block_tq2_0`.
    TQ2_0 = 35, 256, 66;
    /// `block_mxfp4`.
    MXFP4 = 39, 32, 17;
    /// `block_nvfp4`.
    NVFP4 = 40, 64, 36;
    /// `block_q1_0`.
    Q1_0 = 41, 128, 18;
    /// `block_q2_0`.
    Q2_0 = 42, 64, 18;
    /// FP8 E4M3, one byte per element.
    F8_E4M3 = 43, 1, 1;
}

impl GgmlType {
    /// Bytes of a row of `row_len` elements: `row_len / B · S`. `None` unless `row_len` is a
    /// multiple of the block size, or if the size overflows `usize`.
    pub fn row_bytes(self, row_len: usize) -> Option<usize> {
        let b = self.block_size();
        if !row_len.is_multiple_of(b) {
            return None;
        }
        (row_len / b).checked_mul(self.block_bytes())
    }

    /// Every known type, in id order (for tests).
    #[cfg(test)]
    pub(crate) fn all() -> &'static [GgmlType] {
        Self::ALL
    }
}

impl fmt::Display for GgmlType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// The type of a GGUF metadata value (`GGUFValueType`, `docs/specs/formats.md` §2.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ValueType {
    /// `UINT8` (id 0).
    Uint8,
    /// `INT8` (id 1).
    Int8,
    /// `UINT16` (id 2).
    Uint16,
    /// `INT16` (id 3).
    Int16,
    /// `UINT32` (id 4).
    Uint32,
    /// `INT32` (id 5).
    Int32,
    /// `FLOAT32` (id 6).
    Float32,
    /// `BOOL` (id 7), one byte `0` or `1`.
    Bool,
    /// `STRING` (id 8): `u64` length and UTF-8 bytes.
    String,
    /// `ARRAY` (id 9): element type, `u64` count, elements.
    Array,
    /// `UINT64` (id 10).
    Uint64,
    /// `INT64` (id 11).
    Int64,
    /// `FLOAT64` (id 12).
    Float64,
}

impl ValueType {
    const ALL: [ValueType; 13] = [
        ValueType::Uint8,
        ValueType::Int8,
        ValueType::Uint16,
        ValueType::Int16,
        ValueType::Uint32,
        ValueType::Int32,
        ValueType::Float32,
        ValueType::Bool,
        ValueType::String,
        ValueType::Array,
        ValueType::Uint64,
        ValueType::Int64,
        ValueType::Float64,
    ];

    /// The type with this id; `None` for ids ≥ 13 (rule 7).
    pub(crate) fn from_id(id: u32) -> Option<ValueType> {
        usize::try_from(id)
            .ok()
            .and_then(|i| Self::ALL.get(i))
            .copied()
    }

    /// The GGUF id (0 to 12).
    pub fn id(self) -> u32 {
        self as u32
    }

    /// The GGUF name, upper case (`"UINT32"`).
    pub fn name(self) -> &'static str {
        match self {
            ValueType::Uint8 => "UINT8",
            ValueType::Int8 => "INT8",
            ValueType::Uint16 => "UINT16",
            ValueType::Int16 => "INT16",
            ValueType::Uint32 => "UINT32",
            ValueType::Int32 => "INT32",
            ValueType::Float32 => "FLOAT32",
            ValueType::Bool => "BOOL",
            ValueType::String => "STRING",
            ValueType::Array => "ARRAY",
            ValueType::Uint64 => "UINT64",
            ValueType::Int64 => "INT64",
            ValueType::Float64 => "FLOAT64",
        }
    }

    /// Encoded size of a value of a fixed-size type; `None` for `STRING` and `ARRAY`.
    pub(crate) fn fixed_size(self) -> Option<usize> {
        match self {
            ValueType::Uint8 | ValueType::Int8 | ValueType::Bool => Some(1),
            ValueType::Uint16 | ValueType::Int16 => Some(2),
            ValueType::Uint32 | ValueType::Int32 | ValueType::Float32 => Some(4),
            ValueType::Uint64 | ValueType::Int64 | ValueType::Float64 => Some(8),
            ValueType::String | ValueType::Array => None,
        }
    }
}

impl fmt::Display for ValueType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// formats.md §2.2's table, independently written: (id, name, B, S).
    const TABLE: &[(u32, &str, usize, usize)] = &[
        (0, "F32", 1, 4),
        (1, "F16", 1, 2),
        (2, "Q4_0", 32, 18),
        (3, "Q4_1", 32, 20),
        (6, "Q5_0", 32, 22),
        (7, "Q5_1", 32, 24),
        (8, "Q8_0", 32, 34),
        (9, "Q8_1", 32, 36),
        (10, "Q2_K", 256, 84),
        (11, "Q3_K", 256, 110),
        (12, "Q4_K", 256, 144),
        (13, "Q5_K", 256, 176),
        (14, "Q6_K", 256, 210),
        (15, "Q8_K", 256, 292),
        (16, "IQ2_XXS", 256, 66),
        (17, "IQ2_XS", 256, 74),
        (18, "IQ3_XXS", 256, 98),
        (19, "IQ1_S", 256, 50),
        (20, "IQ4_NL", 32, 18),
        (21, "IQ3_S", 256, 110),
        (22, "IQ2_S", 256, 82),
        (23, "IQ4_XS", 256, 136),
        (24, "I8", 1, 1),
        (25, "I16", 1, 2),
        (26, "I32", 1, 4),
        (27, "I64", 1, 8),
        (28, "F64", 1, 8),
        (29, "IQ1_M", 256, 56),
        (30, "BF16", 1, 2),
        (34, "TQ1_0", 256, 54),
        (35, "TQ2_0", 256, 66),
        (39, "MXFP4", 32, 17),
        (40, "NVFP4", 64, 36),
        (41, "Q1_0", 128, 18),
        (42, "Q2_0", 64, 18),
        (43, "F8_E4M3", 1, 1),
    ];

    #[test]
    fn ggml_types_match_the_spec_table() {
        assert_eq!(GgmlType::all().len(), TABLE.len());
        for &(id, name, b, s) in TABLE {
            let t = GgmlType::from_id(id).unwrap();
            assert_eq!(
                (t.id(), t.name(), t.block_size(), t.block_bytes()),
                (id, name, b, s)
            );
            assert_eq!(t.to_string(), name);
        }
        for id in [4, 5, 31, 32, 33, 36, 37, 38, 44, 45, 1000, u32::MAX] {
            assert_eq!(GgmlType::from_id(id), None, "id {id}");
        }
    }

    #[test]
    fn row_bytes() {
        assert_eq!(GgmlType::F32.row_bytes(3), Some(12));
        assert_eq!(GgmlType::F32.row_bytes(0), Some(0));
        assert_eq!(GgmlType::Q4_K.row_bytes(512), Some(288));
        assert_eq!(GgmlType::Q4_K.row_bytes(255), None);
        assert_eq!(GgmlType::Q8_0.row_bytes(33), None);
        assert_eq!(GgmlType::MXFP4.row_bytes(64), Some(34));
        // Overflow of the byte count: usize::MAX elements of F32.
        assert_eq!(GgmlType::F32.row_bytes(usize::MAX), None);
        // The largest multiple of 256 below usize::MAX, in Q8_K: (MAX/256)·292 overflows.
        assert_eq!(GgmlType::Q8_K.row_bytes(usize::MAX / 256 * 256), None);
        assert_eq!(GgmlType::I8.row_bytes(usize::MAX), Some(usize::MAX));
    }

    #[test]
    fn value_types() {
        let names = [
            "UINT8", "INT8", "UINT16", "INT16", "UINT32", "INT32", "FLOAT32", "BOOL", "STRING",
            "ARRAY", "UINT64", "INT64", "FLOAT64",
        ];
        for (id, name) in names.iter().enumerate() {
            let t = ValueType::from_id(id as u32).unwrap();
            assert_eq!(t.id(), id as u32);
            assert_eq!(t.name(), *name);
        }
        assert_eq!(ValueType::from_id(13), None);
        assert_eq!(ValueType::from_id(u32::MAX), None);
    }
}
