//! Fuzz-style robustness test of the GGUF reader (`docs/specs/formats.md` §2.4): the parser runs
//! on truncated and bit-flipped versions of the valid GGUF test files and must return `Ok` or an
//! error of one of §2.4's kinds: never a panic, a hang or an allocation beyond the limits.
//!
//! Deterministic (fixed seed, own PRNG) and bounded: every prefix of each valid test file (for the
//! 128 KB `tokenizer_like`, the first and last 4 KiB of prefixes and a seeded sample of the rest)
//! plus `MUTATIONS` mutated files. Accepted files are read completely (every value, array element,
//! tensor view, `values`, `to_f32_vec`).
//!
//! Allocation: the reader reserves only after rules 4, 8 and 9 have bounded a count by the bytes
//! left in the file, and fallibly (`AllocationFailed`). The test checks that no file produces
//! `AllocationFailed` (an over-reservation would), and, on Linux, that the process's peak resident
//! memory stays under `PEAK_RSS_LIMIT` (an infallible over-allocation would abort or show there).

#![allow(clippy::unwrap_used, clippy::expect_used)] // Test code: a panic is a test failure.

use std::path::Path;
use std::time::Instant;

use polypous_formats::gguf::{ErrorKind, GgufFile, MetadataValue};

const SEED: u64 = 0x6767_7566_0141_0003;
const MUTATIONS: usize = 20_000;
/// Peak resident memory allowed for the whole test binary, in KiB (Linux only).
const PEAK_RSS_LIMIT_KIB: u64 = 1024 * 1024;

/// SplitMix64: small, deterministic, good enough for test-case generation.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform in `0..n` (`n > 0`).
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// The valid test files (`expect: "ok"`), with their names.
fn seed_files() -> Vec<(String, Vec<u8>)> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/small/gguf");
    let mut seeds = Vec::new();
    for entry in std::fs::read_dir(&dir).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_none_or(|e| e != "gguf") {
            continue;
        }
        let exp: serde_json::Value =
            serde_json::from_slice(&std::fs::read(path.with_extension("json")).unwrap()).unwrap();
        if exp["expect"] == "ok" {
            let name = path.file_stem().unwrap().to_str().unwrap().to_owned();
            seeds.push((name, std::fs::read(&path).unwrap()));
        }
    }
    seeds.sort();
    assert!(seeds.len() >= 10, "valid GGUF test files missing");
    seeds
}

/// Every error kind a malformed file may produce: one per rule of §2.4.
fn is_rule_kind(k: &ErrorKind) -> bool {
    use ErrorKind as K;
    matches!(
        k,
        K::FileTooSmall { .. }
            | K::InvalidMagic { .. }
            | K::UnsupportedVersion { .. }
            | K::BigEndian { .. }
            | K::TooManyTensors { .. }
            | K::TooManyMetadata { .. }
            | K::UnexpectedEof { .. }
            | K::InvalidKey { .. }
            | K::DuplicateKey
            | K::InvalidValueType { .. }
            | K::NestedArray
            | K::StringTooLong { .. }
            | K::ArrayTooLong { .. }
            | K::InvalidBool { .. }
            | K::InvalidUtf8 { .. }
            | K::InvalidAlignment { .. }
            | K::SplitFile { .. }
            | K::InvalidTensorName { .. }
            | K::DuplicateTensor
            | K::RankTooLarge { .. }
            | K::SizeOverflow
            | K::UnknownGgmlType { .. }
            | K::PartialBlock { .. }
            | K::MisalignedTensor { .. }
            | K::NonContiguous { .. }
            | K::DataOutOfBounds { .. }
    )
}

/// Reads a value completely (every array element, and the last one by index).
fn touch(v: MetadataValue<'_>) -> usize {
    match v {
        MetadataValue::Array(a) => {
            let n = a.iter().count();
            assert_eq!(n, a.len());
            if let Some(last) = a.len().checked_sub(1) {
                assert!(a.get(last).is_some());
            }
            assert!(a.get(a.len()).is_none());
            n
        }
        MetadataValue::String(s) => s.len(),
        _ => 1,
    }
}

/// Equality with floats compared by bit pattern (NaN values are data).
fn same(a: MetadataValue<'_>, b: MetadataValue<'_>) -> bool {
    match (a, b) {
        (MetadataValue::F32(x), MetadataValue::F32(y)) => x.to_bits() == y.to_bits(),
        (MetadataValue::F64(x), MetadataValue::F64(y)) => x.to_bits() == y.to_bits(),
        _ => a == b,
    }
}

/// Parses `bytes` and, if accepted, reads everything. Returns whether it was accepted.
fn exercise(bytes: Vec<u8>) -> bool {
    let len = bytes.len() as u64;
    let file = match GgufFile::from_bytes(bytes) {
        Ok(f) => f,
        Err(e) => {
            assert!(is_rule_kind(e.kind()), "unexpected error kind: {e}");
            return false;
        }
    };
    let mut n = 0;
    for (key, value) in file.metadata() {
        n += touch(value);
        assert!(same(file.get(key).unwrap(), value), "get({key:?})");
    }
    assert_eq!(file.metadata().count(), file.metadata_len());
    for info in file.tensors() {
        let view = file
            .tensor(info.name())
            .expect("listed tensor must resolve");
        assert_eq!(view.data().len(), info.nbytes());
        let r = info.byte_range();
        assert!(r.start >= file.data_offset() && r.end <= len);
        assert_eq!(info.offset() % file.alignment(), 0);
        let _ = view.values();
        let _ = view.to_f32_vec();
    }
    assert_eq!(file.tensors().count(), file.tensor_count());
    std::hint::black_box(n);
    true
}

/// Flips bits and overwrites fields, mostly inside the header (before the data section), where
/// the structure is.
fn mutate(rng: &mut Rng, base: &[u8], header_end: usize) -> Vec<u8> {
    let mut b = base.to_vec();
    for _ in 0..1 + rng.below(4) {
        let p = if rng.below(4) != 0 && header_end > 0 {
            rng.below(header_end)
        } else {
            rng.below(b.len().max(1))
        }
        .min(b.len().saturating_sub(1));
        match rng.below(8) {
            // Overwrite 4 or 8 bytes with an extreme or boundary value (counts, lengths, dims,
            // type ids, offsets).
            0 | 1 => {
                let v: u64 = match rng.below(9) {
                    0 => u64::MAX,
                    1 => 1 << 63,
                    2 => (1 << 63) - 1,
                    3 => 1 << 32,
                    4 => 1 << 24,
                    5 => 1 << 20,
                    6 => 0,
                    7 => rng.below(64) as u64,
                    _ => rng.next(),
                };
                let width = if rng.below(2) == 0 { 4 } else { 8 };
                let bytes = v.to_le_bytes();
                for (i, x) in bytes.iter().take(width).enumerate() {
                    if let Some(slot) = b.get_mut(p + i) {
                        *slot = *x;
                    }
                }
            }
            // Truncate.
            2 => {
                let len = rng.below(b.len() + 1);
                b.truncate(len);
            }
            // Flip bits.
            _ => {
                if let Some(x) = b.get_mut(p) {
                    *x ^= 1 << rng.below(8);
                }
            }
        }
    }
    b
}

/// Peak resident memory of this process in KiB (`VmHWM`), on Linux.
fn peak_rss_kib() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = status.lines().find(|l| l.starts_with("VmHWM:"))?;
    line.split_whitespace().nth(1)?.parse().ok()
}

#[test]
fn reader_survives_truncated_and_mutated_files() {
    let start = Instant::now();
    let seeds = seed_files();
    let mut header_ends = Vec::new();
    for (name, s) in &seeds {
        let f = GgufFile::from_bytes(s.clone()).unwrap_or_else(|e| panic!("{name}: {e}"));
        header_ends.push(f.data_offset() as usize);
        assert!(exercise(s.clone()), "{name}");
    }

    let mut rng = Rng(SEED);
    let mut truncated = 0;
    for (name, s) in &seeds {
        let lens: Vec<usize> = if s.len() <= 32 * 1024 {
            (0..s.len()).collect()
        } else {
            let mut l: Vec<usize> = (0..4096).chain(s.len() - 4096..s.len()).collect();
            l.extend((0..2000).map(|_| rng.below(s.len())));
            l
        };
        // A prefix that cuts into the last tensor's data, or into the header, is never accepted.
        let f = GgufFile::from_bytes(s.clone()).unwrap();
        let needed = f
            .tensors()
            .map(|t| t.byte_range().end)
            .max()
            .unwrap_or(f.data_offset());
        for len in lens {
            let accepted = exercise(s[..len].to_vec());
            assert!(
                !(accepted && (len as u64) < needed),
                "{name}: prefix {len} accepted"
            );
            truncated += 1;
        }
    }

    let mut accepted = 0;
    for _ in 0..MUTATIONS {
        let i = rng.below(seeds.len());
        if exercise(mutate(&mut rng, &seeds[i].1, header_ends[i])) {
            accepted += 1;
        }
    }
    assert!(accepted > 0, "mutations should not all be rejected");
    let peak = peak_rss_kib();
    if let Some(kib) = peak {
        assert!(kib < PEAK_RSS_LIMIT_KIB, "peak resident memory {kib} KiB");
    }
    eprintln!(
        "gguf fuzz: {truncated} truncations + {MUTATIONS} mutations ({accepted} accepted) in {:?}, peak RSS {}",
        start.elapsed(),
        peak.map_or("n/a".to_owned(), |k| format!("{} MiB", k / 1024)),
    );
}
