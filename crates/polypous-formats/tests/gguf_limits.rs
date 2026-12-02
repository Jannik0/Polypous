//! GGUF limits at full size (`docs/testing-strategy.md` §3.12, "Limits at full size"): each limit
//! of `docs/specs/formats.md` §2.4 exactly is accepted and one more is rejected, and a vocabulary
//! of 1,048,576 tokens with 4,194,304 merges (pipelines.md §2.3.1) opens. The files are built in
//! memory; the largest is the 64 MiB string.

#![allow(clippy::unwrap_used, clippy::expect_used)] // Test code: a panic is a test failure.

mod common;

use std::time::Instant;

use common::gguf::{array, file, header, kv, string, tensor, vt};
use polypous_formats::gguf::{
    ErrorKind, GgufFile, MAX_ARRAY_LEN, MAX_KEY_LEN, MAX_METADATA, MAX_STRING_LEN, MAX_TENSORS,
    MetadataValue,
};

/// A string array of `n` elements produced by `f`, encoded (element type, count, elements).
fn string_array(n: usize, f: impl Fn(usize) -> String) -> Vec<u8> {
    let mut out = array(vt::STRING, n as u64, &[]);
    for i in 0..n {
        let s = f(i);
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }
    out
}

#[test]
fn full_size_vocabulary_opens_without_copying_arrays() {
    let start = Instant::now();
    const TOKENS: usize = 1_048_576;
    const MERGES: usize = 4_194_304;
    let tokens = string_array(TOKENS, |i| format!("tok{i}"));
    let merges = string_array(MERGES, |i| format!("m{} n{}", i % 1000, i));
    let types: Vec<u8> = (0..TOKENS as i32)
        .flat_map(|i| (i % 6).to_le_bytes())
        .collect();
    let bytes = file(
        &[
            kv("tokenizer.ggml.tokens", vt::ARRAY, &tokens),
            kv(
                "tokenizer.ggml.token_type",
                vt::ARRAY,
                &array(vt::INT32, TOKENS as u64, &types),
            ),
            kv("tokenizer.ggml.merges", vt::ARRAY, &merges),
        ],
        &[],
        32,
        &[],
    );
    let built = start.elapsed();
    let len = bytes.len();
    let f = GgufFile::from_bytes(bytes).unwrap();
    let opened = start.elapsed() - built;

    let t = f.get("tokenizer.ggml.tokens").unwrap().as_array().unwrap();
    assert_eq!(t.len(), TOKENS);
    assert_eq!(t.get(0), Some(MetadataValue::String("tok0")));
    assert_eq!(t.get(TOKENS - 1), Some(MetadataValue::String("tok1048575")));
    let m = f.get("tokenizer.ggml.merges").unwrap().as_array().unwrap();
    assert_eq!(m.len(), MERGES);
    assert_eq!(
        m.get(MERGES - 1),
        Some(MetadataValue::String("m303 n4194303"))
    );
    assert_eq!(m.iter().count(), MERGES);
    let ty = f
        .get("tokenizer.ggml.token_type")
        .unwrap()
        .as_array()
        .unwrap();
    assert_eq!(
        ty.get(TOKENS - 1),
        Some(MetadataValue::I32(((TOKENS - 1) % 6) as i32))
    );
    eprintln!(
        "vocabulary: {len} bytes built in {built:?}, opened in {opened:?}, total {:?}",
        start.elapsed()
    );
}

#[test]
fn max_array_len_exactly_and_one_more() {
    let n = MAX_ARRAY_LEN as usize;
    let elems = vec![7u8; n + 1];
    let ok = file(
        &[kv("a", vt::ARRAY, &array(vt::UINT8, n as u64, &elems[..n]))],
        &[],
        32,
        &[],
    );
    let f = GgufFile::from_bytes(ok).unwrap();
    let a = f.get("a").unwrap().as_array().unwrap();
    assert_eq!(a.len(), n);
    assert_eq!(a.get(n - 1), Some(MetadataValue::U8(7)));
    // One more, with every element present: rejected by the limit, not the file length.
    let bad = file(
        &[kv("a", vt::ARRAY, &array(vt::UINT8, n as u64 + 1, &elems))],
        &[],
        32,
        &[],
    );
    let e = GgufFile::from_bytes(bad).unwrap_err();
    assert!(matches!(e.kind(), ErrorKind::ArrayTooLong { len, .. } if *len == MAX_ARRAY_LEN + 1));
    assert_eq!(e.key(), Some("a"));
}

#[test]
fn max_string_len_exactly_and_one_more() {
    let n = MAX_STRING_LEN as usize;
    let mut text = vec![b'x'; n + 1];
    // A multi-byte character ending exactly at the limit.
    text[n - 3..n].copy_from_slice("€".as_bytes());
    let ok = file(&[kv("s", vt::STRING, &string(&text[..n]))], &[], 32, &[]);
    let f = GgufFile::from_bytes(ok).unwrap();
    let s = f.get("s").unwrap().as_str().unwrap();
    assert_eq!(s.len(), n);
    assert!(s.ends_with('€'));
    drop(f);
    let bad = file(&[kv("s", vt::STRING, &string(&text))], &[], 32, &[]);
    let e = GgufFile::from_bytes(bad).unwrap_err();
    assert!(
        matches!(e.kind(), ErrorKind::StringTooLong { len, element: None, .. } if *len == MAX_STRING_LEN + 1)
    );
    // The same in a string array element.
    let mut elems = string(b"a");
    elems.extend_from_slice(&string(&text));
    let bad = file(
        &[kv("arr", vt::ARRAY, &array(vt::STRING, 2, &elems))],
        &[],
        32,
        &[],
    );
    let e = GgufFile::from_bytes(bad).unwrap_err();
    assert!(matches!(
        e.kind(),
        ErrorKind::StringTooLong {
            element: Some(1),
            ..
        }
    ));
}

#[test]
fn max_key_len_exactly_and_one_more() {
    let key = "k".repeat(MAX_KEY_LEN as usize + 1);
    let ok = file(&[kv(&key[1..], vt::UINT8, &[1])], &[], 32, &[]);
    let f = GgufFile::from_bytes(ok).unwrap();
    assert_eq!(f.get(&key[1..]), Some(MetadataValue::U8(1)));
    let bad = file(&[kv(&key, vt::UINT8, &[1])], &[], 32, &[]);
    let e = GgufFile::from_bytes(bad).unwrap_err();
    assert!(matches!(e.kind(), ErrorKind::InvalidKey { index: 0, .. }));
}

#[test]
fn max_metadata_exactly_and_one_more() {
    let start = Instant::now();
    let build = |n: u64| {
        let mut out = header(3, 0, n);
        for i in 0..n {
            out.extend_from_slice(&kv(&format!("k{i}"), vt::UINT8, &[1]));
        }
        out
    };
    let f = GgufFile::from_bytes(build(MAX_METADATA)).unwrap();
    assert_eq!(f.metadata_len(), MAX_METADATA as usize);
    assert_eq!(f.get("k65535"), Some(MetadataValue::U8(1)));
    let e = GgufFile::from_bytes(build(MAX_METADATA + 1)).unwrap_err();
    assert!(
        matches!(e.kind(), ErrorKind::TooManyMetadata { count, .. } if *count == MAX_METADATA + 1)
    );
    eprintln!("MAX_METADATA: {:?}", start.elapsed());
}

#[test]
fn max_tensors_exactly_and_one_more() {
    let start = Instant::now();
    // Zero-element F32 tensors: every offset is 0 and the data section is empty.
    let build = |n: u64| {
        let mut out = header(3, n, 0);
        for i in 0..n {
            out.extend_from_slice(&tensor(&format!("t{i}"), &[0], 0, 0));
        }
        out.resize(out.len().next_multiple_of(32), 0);
        out
    };
    let f = GgufFile::from_bytes(build(MAX_TENSORS)).unwrap();
    assert_eq!(f.tensor_count(), MAX_TENSORS as usize);
    assert!(f.contains("t1048575"));
    assert_eq!(f.tensor("t0").unwrap().data(), &[] as &[u8]);
    drop(f);
    let e = GgufFile::from_bytes(build(MAX_TENSORS + 1)).unwrap_err();
    assert!(
        matches!(e.kind(), ErrorKind::TooManyTensors { count, .. } if *count == MAX_TENSORS + 1)
    );
    eprintln!("MAX_TENSORS: {:?}", start.elapsed());
}
