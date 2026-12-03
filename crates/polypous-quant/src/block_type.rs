//! The block types `polypous-quant` dequantizes ([`BlockType`]) and the native formats it keeps
//! quantized ([`QuantFormat`]) (`docs/specs/quantization.md` §1, §3; geometry from formats.md
//! §2.2).

use std::fmt;

macro_rules! block_types {
    ($($(#[$doc:meta])* $variant:ident = $id:literal, $block:literal, $bytes:literal;)*) => {
        /// A GGUF block type with a dequantizer in `polypous-quant`: the native formats and the
        /// fallback types of quantization.md §1 (exactly the types gguf-py 0.19.0 dequantizes,
        /// owner decision D5).
        ///
        /// Mapped from the GGUF reader's type by ggml id ([`BlockType::from_ggml_id`]), so
        /// `polypous-quant` doesn't depend on `polypous-formats`. Every other ggml type (floats,
        /// integers, and the unsupported `Q8_1`, `Q8_K`, `Q1_0`, `Q2_0`, `F8_E4M3`, `F64`) has
        /// no `BlockType`; the runtime reports those (`UnsupportedWeightDtype`, `WeightDtype`).
        /// Names are ggml's. More types may be added, so the enum is `#[non_exhaustive]`.
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        #[non_exhaustive]
        #[allow(non_camel_case_types)] // ggml's names, as the spec writes them.
        pub enum BlockType {
            $($(#[$doc])* $variant,)*
        }

        impl BlockType {
            /// Every block type, in ggml id order.
            pub const ALL: &'static [BlockType] = &[$(BlockType::$variant,)*];

            /// The block type with this ggml id; `None` for every id without a dequantizer here.
            pub fn from_ggml_id(id: u32) -> Option<BlockType> {
                match id {
                    $($id => Some(BlockType::$variant),)*
                    _ => None,
                }
            }

            /// The ggml type id (formats.md §2.2).
            pub fn ggml_id(self) -> u32 {
                match self {
                    $(BlockType::$variant => $id,)*
                }
            }

            /// ggml's name for the type (`"Q4_K"`).
            pub fn name(self) -> &'static str {
                match self {
                    $(BlockType::$variant => stringify!($variant),)*
                }
            }

            /// Elements per block `B`.
            pub fn block_size(self) -> usize {
                match self {
                    $(BlockType::$variant => $block,)*
                }
            }

            /// Bytes per block `S`.
            pub fn block_bytes(self) -> usize {
                match self {
                    $(BlockType::$variant => $bytes,)*
                }
            }
        }
    };
}

block_types! {
    /// `block_q4_0` (fallback).
    Q4_0 = 2, 32, 18;
    /// `block_q4_1` (fallback).
    Q4_1 = 3, 32, 20;
    /// `block_q5_0` (fallback).
    Q5_0 = 6, 32, 22;
    /// `block_q5_1` (fallback).
    Q5_1 = 7, 32, 24;
    /// `block_q8_0` (native).
    Q8_0 = 8, 32, 34;
    /// `block_q2_K` (fallback).
    Q2_K = 10, 256, 84;
    /// `block_q3_K` (fallback).
    Q3_K = 11, 256, 110;
    /// `block_q4_K` (native).
    Q4_K = 12, 256, 144;
    /// `block_q5_K` (native).
    Q5_K = 13, 256, 176;
    /// `block_q6_K` (native).
    Q6_K = 14, 256, 210;
    /// `block_iq2_xxs` (fallback).
    IQ2_XXS = 16, 256, 66;
    /// `block_iq2_xs` (fallback).
    IQ2_XS = 17, 256, 74;
    /// `block_iq3_xxs` (fallback).
    IQ3_XXS = 18, 256, 98;
    /// `block_iq1_s` (fallback).
    IQ1_S = 19, 256, 50;
    /// `block_iq4_nl` (fallback).
    IQ4_NL = 20, 32, 18;
    /// `block_iq3_s` (fallback).
    IQ3_S = 21, 256, 110;
    /// `block_iq2_s` (fallback).
    IQ2_S = 22, 256, 82;
    /// `block_iq4_xs` (fallback).
    IQ4_XS = 23, 256, 136;
    /// `block_iq1_m` (fallback).
    IQ1_M = 29, 256, 56;
    /// `block_tq1_0` (fallback).
    TQ1_0 = 34, 256, 54;
    /// `block_tq2_0` (fallback).
    TQ2_0 = 35, 256, 66;
    /// `block_mxfp4` (fallback).
    MXFP4 = 39, 32, 17;
    /// `block_nvfp4` (fallback).
    NVFP4 = 40, 64, 36;
}

impl BlockType {
    /// The native format of this type (`Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`), or `None` for a fallback
    /// type (quantization.md §1).
    pub fn native(self) -> Option<QuantFormat> {
        match self {
            BlockType::Q8_0 => Some(QuantFormat::Q8_0),
            BlockType::Q4_K => Some(QuantFormat::Q4_K),
            BlockType::Q5_K => Some(QuantFormat::Q5_K),
            BlockType::Q6_K => Some(QuantFormat::Q6_K),
            _ => None,
        }
    }
}

impl fmt::Display for BlockType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// A native quantized format: kept quantized in memory, with dedicated kernels
/// (`docs/specs/quantization.md` §1, §2.1). The native subset of [`BlockType`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
#[allow(non_camel_case_types)] // ggml's names, as the spec writes them.
pub enum QuantFormat {
    /// 32 elements per block, an f16 scale and 32 `i8` quants (34 bytes).
    Q8_0,
    /// 256 elements per block, two f16 super-block scales, packed 6-bit sub-block scales and
    /// mins, 4-bit quants (144 bytes).
    Q4_K,
    /// As `Q4_K` with 5-bit quants (176 bytes).
    Q5_K,
    /// 256 elements per block, 6-bit quants, `i8` sub-block scales, an f16 scale (210 bytes).
    Q6_K,
}

impl QuantFormat {
    /// Every native format.
    pub const ALL: [QuantFormat; 4] = [
        QuantFormat::Q8_0,
        QuantFormat::Q4_K,
        QuantFormat::Q5_K,
        QuantFormat::Q6_K,
    ];

    /// The format as a [`BlockType`].
    pub fn block_type(self) -> BlockType {
        match self {
            QuantFormat::Q8_0 => BlockType::Q8_0,
            QuantFormat::Q4_K => BlockType::Q4_K,
            QuantFormat::Q5_K => BlockType::Q5_K,
            QuantFormat::Q6_K => BlockType::Q6_K,
        }
    }

    /// Elements per block: 32, 256, 256, 256.
    pub fn block_size(self) -> usize {
        self.block_type().block_size()
    }

    /// Bytes per block: 34, 144, 176, 210.
    pub fn block_bytes(self) -> usize {
        self.block_type().block_bytes()
    }

    /// The GGUF name: `"Q8_0"`, `"Q4_K"`, `"Q5_K"`, `"Q6_K"`.
    pub fn name(self) -> &'static str {
        self.block_type().name()
    }
}

impl From<QuantFormat> for BlockType {
    fn from(format: QuantFormat) -> BlockType {
        format.block_type()
    }
}

impl fmt::Display for QuantFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// formats.md §2.2's table: the geometry of every type, and the ids that have no
    /// `BlockType` (floats, integers, the unsupported types of quantization.md §1, removed ids).
    #[test]
    fn geometry_and_ids_follow_formats_md() {
        let expected: [(u32, &str, usize, usize); 23] = [
            (2, "Q4_0", 32, 18),
            (3, "Q4_1", 32, 20),
            (6, "Q5_0", 32, 22),
            (7, "Q5_1", 32, 24),
            (8, "Q8_0", 32, 34),
            (10, "Q2_K", 256, 84),
            (11, "Q3_K", 256, 110),
            (12, "Q4_K", 256, 144),
            (13, "Q5_K", 256, 176),
            (14, "Q6_K", 256, 210),
            (16, "IQ2_XXS", 256, 66),
            (17, "IQ2_XS", 256, 74),
            (18, "IQ3_XXS", 256, 98),
            (19, "IQ1_S", 256, 50),
            (20, "IQ4_NL", 32, 18),
            (21, "IQ3_S", 256, 110),
            (22, "IQ2_S", 256, 82),
            (23, "IQ4_XS", 256, 136),
            (29, "IQ1_M", 256, 56),
            (34, "TQ1_0", 256, 54),
            (35, "TQ2_0", 256, 66),
            (39, "MXFP4", 32, 17),
            (40, "NVFP4", 64, 36),
        ];
        assert_eq!(BlockType::ALL.len(), expected.len());
        for (&ty, &(id, name, block, bytes)) in BlockType::ALL.iter().zip(&expected) {
            assert_eq!((ty.ggml_id(), ty.name()), (id, name));
            assert_eq!(
                (ty.block_size(), ty.block_bytes()),
                (block, bytes),
                "{name}"
            );
            assert_eq!(BlockType::from_ggml_id(id), Some(ty));
        }
        // F32, F16, Q8_1, Q8_K, I8–I64, F64, BF16, Q1_0, Q2_0, F8_E4M3, removed ids, beyond.
        for id in [
            0, 1, 4, 5, 9, 15, 24, 25, 26, 27, 28, 30, 31, 32, 33, 36, 37, 38, 41, 42, 43,
        ] {
            assert_eq!(BlockType::from_ggml_id(id), None, "id {id}");
        }
        assert_eq!(BlockType::from_ggml_id(44), None);
        assert_eq!(BlockType::from_ggml_id(u32::MAX), None);
    }

    #[test]
    fn native_formats() {
        let natives: Vec<QuantFormat> = BlockType::ALL.iter().filter_map(|t| t.native()).collect();
        assert_eq!(natives, QuantFormat::ALL);
        for format in QuantFormat::ALL {
            assert_eq!(format.block_type().native(), Some(format));
            assert_eq!(BlockType::from(format).name(), format.name());
        }
        assert_eq!(
            QuantFormat::ALL.map(|f| (f.block_size(), f.block_bytes(), f.name())),
            [
                (32, 34, "Q8_0"),
                (256, 144, "Q4_K"),
                (256, 176, "Q5_K"),
                (256, 210, "Q6_K")
            ]
        );
    }
}
