//! The byte-level BPE byte-to-character table (`docs/specs/pipelines.md` §2.3.5): byte-level BPE
//! vocabularies write each byte as one printable character.

/// The character the byte-level BPE table maps `byte` to.
pub(crate) fn byte_to_char(byte: u8) -> char {
    let b = u32::from(byte);
    let printable = |b: u32| {
        (0x21..=0x7E).contains(&b) || (0xA1..=0xAC).contains(&b) || (0xAE..=0xFF).contains(&b)
    };
    if printable(b) {
        return char::from(byte);
    }
    // The other bytes take 256, 257, … in byte order.
    let n = (0..b).filter(|&x| !printable(x)).count() as u32;
    // 256 + n < 256 + 68, always a valid scalar value.
    char::from_u32(256 + n).unwrap_or(char::REPLACEMENT_CHARACTER)
}

/// The inverse table: the byte of each character of the table, `None` for any other character.
pub(crate) struct CharToByte {
    /// Indexed by code point; the table's characters are all below U+0144.
    table: [Option<u8>; 0x144],
}

impl CharToByte {
    pub(crate) fn new() -> CharToByte {
        let mut table = [None; 0x144];
        for byte in 0..=255u8 {
            let c = byte_to_char(byte) as usize;
            if let Some(slot) = table.get_mut(c) {
                *slot = Some(byte);
            }
        }
        CharToByte { table }
    }

    pub(crate) fn get(&self, c: char) -> Option<u8> {
        self.table.get(c as usize).copied().flatten()
    }

    /// The bytes of a byte-level token text: each table character gives its byte, any other
    /// character its own UTF-8 bytes.
    pub(crate) fn decode_into(&self, text: &str, out: &mut Vec<u8>) {
        for c in text.chars() {
            match self.get(c) {
                Some(b) => out.push(b),
                None => {
                    let mut buf = [0u8; 4];
                    out.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_is_a_bijection_with_known_points() {
        assert_eq!(byte_to_char(b'A'), 'A');
        assert_eq!(byte_to_char(b' '), 'Ġ');
        assert_eq!(byte_to_char(b'\n'), 'Ċ');
        assert_eq!(byte_to_char(0x00), '\u{100}');
        assert_eq!(byte_to_char(0xAD), '\u{143}');
        let inv = CharToByte::new();
        let mut seen = std::collections::HashSet::new();
        for b in 0..=255u8 {
            let c = byte_to_char(b);
            assert!(seen.insert(c));
            assert_eq!(inv.get(c), Some(b));
        }
        let mut out = Vec::new();
        inv.decode_into("ĠhiĊ€", &mut out);
        assert_eq!(out, b" hi\n\xE2\x82\xAC");
    }
}
