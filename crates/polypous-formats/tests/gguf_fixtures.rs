//! GGUF reader against the GGUF test files (`docs/testing-strategy.md` §3.12, expectation schema
//! version 1): every `fixtures/small/gguf/<case>.gguf` against its `<case>.json`, and the real
//! files (`real_*.json`, fetched with `fetch_fixtures.py`) when they are in the fixture cache.
//!
//! No case is skipped silently: a `.gguf` without an expectation, an expectation without its
//! `.gguf` (other than `real_*`), an unknown schema key or an unknown `expect` form fails the test.
//! A real file that hasn't been fetched is reported on stderr and skipped.

#![allow(clippy::unwrap_used, clippy::expect_used)] // Test code: a panic is a test failure.

mod common;

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use common::sha256::sha256_hex;
use polypous_formats::gguf::{Error, GgufFile, MetadataValue};
use serde_json::{Value, json};

const OK_KEYS: &[&str] = &[
    "schema_version",
    "case",
    "description",
    "expect",
    "version",
    "alignment",
    "data_offset",
    "metadata",
    "tensors",
    "generator",
    "versions",
];
const ERROR_KEYS: &[&str] = &[
    "schema_version",
    "case",
    "description",
    "expect",
    "generator",
    "versions",
];

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn gguf_dir() -> PathBuf {
    repo_root().join("fixtures/small/gguf")
}

/// The `ErrorKind` variant's name (`"UnexpectedEof"`), from its `Debug` form.
fn kind_name(e: &Error) -> String {
    let dbg = format!("{:?}", e.kind());
    dbg.split(|c: char| !c.is_ascii_alphanumeric())
        .next()
        .unwrap()
        .to_owned()
}

/// A metadata value in the expectation's encoding: 64-bit integers as decimal strings, floats as
/// hex bit patterns, arrays as `{"element_type", "len", "values"}` (with `ends_only`, only the
/// first and the last element, as the real-file expectations list them).
fn to_json(v: MetadataValue<'_>, ends_only: bool) -> Value {
    use MetadataValue as V;
    match v {
        V::U8(x) => json!(x),
        V::I8(x) => json!(x),
        V::U16(x) => json!(x),
        V::I16(x) => json!(x),
        V::U32(x) => json!(x),
        V::I32(x) => json!(x),
        V::U64(x) => json!(x.to_string()),
        V::I64(x) => json!(x.to_string()),
        V::F32(x) => json!(format!("0x{:08x}", x.to_bits())),
        V::F64(x) => json!(format!("0x{:016x}", x.to_bits())),
        V::Bool(x) => json!(x),
        V::String(x) => json!(x),
        V::Array(a) => {
            let values: Vec<Value> = if ends_only {
                let mut ends: Vec<_> = a.iter().take(1).collect();
                if a.len() > 1 {
                    // `get` on the last element: O(len) for strings, the path a consumer takes.
                    ends.push(a.get(a.len() - 1).unwrap());
                }
                ends.into_iter().map(|e| to_json(e, false)).collect()
            } else {
                a.iter().map(|e| to_json(e, false)).collect()
            };
            assert_eq!(a.iter().count(), a.len(), "iter yields len() elements");
            json!({
                "element_type": a.element_type().name(),
                "len": a.len(),
                "values": values,
            })
        }
    }
}

/// Checks an accepted file against an ok expectation.
fn check_ok(case: &str, file: &GgufFile, exp: &Value, ends_only: bool) {
    assert_eq!(u64::from(file.version()), exp["version"], "{case}: version");
    assert_eq!(file.alignment(), exp["alignment"], "{case}: alignment");
    assert_eq!(
        file.data_offset(),
        exp["data_offset"],
        "{case}: data_offset"
    );

    let md = exp["metadata"].as_array().unwrap();
    assert_eq!(file.metadata_len(), md.len(), "{case}: metadata count");
    let got: Vec<_> = file.metadata().collect();
    assert_eq!(got.len(), md.len(), "{case}: metadata() yields every pair");
    for ((key, value), want) in got.iter().zip(md) {
        assert_eq!(*key, want["key"], "{case}: key order");
        assert_eq!(
            value.value_type().name(),
            want["type"],
            "{case}: type of {key}"
        );
        assert_eq!(
            to_json(*value, ends_only),
            want["value"],
            "{case}: value of {key}"
        );
        // Lookup by key gives the same value.
        let again = file.get(key).unwrap();
        assert_eq!(
            to_json(again, ends_only),
            want["value"],
            "{case}: get({key})"
        );
    }
    assert!(file.get("no.such.key").is_none());

    let ts = exp["tensors"].as_array().unwrap();
    assert_eq!(file.tensor_count(), ts.len(), "{case}: tensor count");
    for (info, want) in file.tensors().zip(ts) {
        let name = info.name();
        assert_eq!(name, want["name"], "{case}: tensor order");
        assert_eq!(
            info.ggml_type().name(),
            want["ggml_type"],
            "{case}: type of {name}"
        );
        assert_eq!(json!(info.ne()), want["ne"], "{case}: ne of {name}");
        assert_eq!(
            json!(info.shape()),
            want["shape"],
            "{case}: shape of {name}"
        );
        assert_eq!(info.offset(), want["offset"], "{case}: offset of {name}");
        let r = info.byte_range();
        assert_eq!(
            json!([r.start, r.end]),
            want["byte_range"],
            "{case}: byte_range of {name}"
        );
        assert_eq!(info.numel(), info.shape().iter().product::<usize>());
        assert_eq!((r.end - r.start) as usize, info.nbytes());

        assert!(file.contains(name));
        assert_eq!(file.info(name), Some(info));
        let view = file.tensor(name).unwrap();
        assert_eq!(view.info(), info);
        assert_eq!(view.data().len(), info.nbytes());
        assert_eq!(
            sha256_hex(view.data()),
            want["sha256"],
            "{case}: data of {name}"
        );
    }
}

/// Checks a rejected file against an error expectation (kind, and the key and tensor it names).
fn check_error(case: &str, err: &Error, expect: &serde_json::Map<String, Value>) {
    let extra: Vec<_> = expect
        .keys()
        .filter(|k| !["error", "key", "tensor"].contains(&k.as_str()))
        .collect();
    assert!(
        extra.is_empty(),
        "{case}: unhandled expect fields {extra:?}"
    );
    assert_eq!(kind_name(err), expect["error"], "{case}: kind ({err})");
    if let Some(key) = expect.get("key") {
        assert_eq!(
            err.key(),
            Some(key.as_str().unwrap()),
            "{case}: key ({err})"
        );
    }
    if let Some(tensor) = expect.get("tensor") {
        assert_eq!(
            err.tensor(),
            Some(tensor.as_str().unwrap()),
            "{case}: tensor ({err})"
        );
    }
}

/// Checks the expectation's schema and dispatches on `expect`. Returns `true` if handled.
fn check_case(case: &str, exp: &Value, bytes: &[u8], path: &Path, ends_only: bool) {
    let keys: Vec<&str> = exp
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    assert_eq!(exp["schema_version"], 1, "{case}: schema_version");
    assert_eq!(exp["case"], case, "{case}: case name");

    // Both ways of opening: from bytes, and from disk (memory-mapped).
    let from_bytes = GgufFile::from_bytes(bytes.to_vec());
    let opened = GgufFile::open(path);
    match &exp["expect"] {
        Value::String(s) if s == "ok" => {
            assert_eq!(
                BTreeSet::from_iter(keys),
                BTreeSet::from_iter(OK_KEYS.iter().copied()),
                "{case}: keys of an ok expectation"
            );
            let file = from_bytes.unwrap_or_else(|e| panic!("{case}: expected ok, got {e}"));
            assert!(!file.is_memory_mapped());
            assert_eq!(file.path(), None);
            check_ok(case, &file, exp, ends_only);
            let file = opened.unwrap_or_else(|e| panic!("{case}: expected ok from disk, got {e}"));
            assert!(file.is_memory_mapped(), "{case}: mapped");
            assert_eq!(file.path(), Some(path));
            check_ok(case, &file, exp, ends_only);
        }
        Value::Object(expect) if expect.contains_key("error") => {
            assert_eq!(
                BTreeSet::from_iter(keys),
                BTreeSet::from_iter(ERROR_KEYS.iter().copied()),
                "{case}: keys of an error expectation"
            );
            let err = from_bytes.expect_err(case);
            assert_eq!(err.path(), None);
            check_error(case, &err, expect);
            let err = opened.expect_err(case);
            assert_eq!(err.path(), Some(path), "{case}: path in the error");
            check_error(case, &err, expect);
        }
        other => panic!("{case}: unhandled expect {other}"),
    }
}

#[test]
fn every_gguf_test_file_matches_its_expectation() {
    let dir = gguf_dir();
    let mut ggufs = BTreeSet::new();
    let mut jsons = BTreeSet::new();
    for entry in std::fs::read_dir(&dir).unwrap() {
        let path = entry.unwrap().path();
        let stem = path.file_stem().unwrap().to_str().unwrap().to_owned();
        match path.extension().and_then(|e| e.to_str()) {
            Some("gguf") => ggufs.insert(stem),
            Some("json") => jsons.insert(stem),
            other => panic!("unexpected file {path:?} ({other:?})"),
        };
    }
    for g in &ggufs {
        assert!(jsons.contains(g), "{g}.gguf has no expectation");
    }
    let mut checked = 0;
    for case in jsons.iter().filter(|c| !c.starts_with("real_")) {
        assert!(ggufs.contains(case), "{case}.json has no .gguf");
        let exp: Value =
            serde_json::from_slice(&std::fs::read(dir.join(format!("{case}.json"))).unwrap())
                .unwrap();
        let path = dir.join(format!("{case}.gguf"));
        let bytes = std::fs::read(&path).unwrap();
        check_case(case, &exp, &bytes, &path, false);
        checked += 1;
    }
    assert_eq!(checked, ggufs.len());
    // The committed set of testing-strategy.md §3.12 (at least one file per rule): guards against
    // an accidentally empty directory.
    assert!(checked >= 70, "only {checked} test files");
    eprintln!("gguf fixtures: {checked} files checked");
}

/// The manifest entry for a real-file case: `real_ggml_vocab_llama_bpe` →
/// `ggml-vocab-llama-bpe`, its cache path and size.
fn manifest_entry(case: &str) -> (String, PathBuf, u64) {
    let manifest: Value =
        serde_json::from_slice(&std::fs::read(repo_root().join("fixtures/manifest.json")).unwrap())
            .unwrap();
    let name = case.strip_prefix("real_").unwrap().replace('_', "-");
    let entry = manifest["entries"]
        .as_array()
        .unwrap()
        .iter()
        .find(|e| e["name"] == name.as_str())
        .unwrap_or_else(|| panic!("{case}: no manifest entry {name:?}"));
    let path = repo_root()
        .join("fixtures/cache")
        .join(entry["path"].as_str().unwrap());
    (name, path, entry["size"].as_u64().unwrap())
}

#[test]
fn real_vocab_files_match_their_expectations() {
    let dir = gguf_dir();
    let mut cases: Vec<String> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "json"))
        .map(|p| p.file_stem().unwrap().to_str().unwrap().to_owned())
        .filter(|s| s.starts_with("real_"))
        .collect();
    cases.sort();
    assert!(!cases.is_empty(), "no real_*.json expectations");
    let (mut ran, mut skipped) = (0, Vec::new());
    for case in &cases {
        let (name, path, size) = manifest_entry(case);
        if !path.exists() {
            eprintln!(
                "SKIPPED {case}: {} not fetched (python tools/reference/fetch_fixtures.py {name})",
                path.display()
            );
            skipped.push(name);
            continue;
        }
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(
            bytes.len() as u64,
            size,
            "{case}: size differs from the manifest (refetch)"
        );
        let exp: Value =
            serde_json::from_slice(&std::fs::read(dir.join(format!("{case}.json"))).unwrap())
                .unwrap();
        let start = std::time::Instant::now();
        check_case(case, &exp, &bytes, &path, true);
        eprintln!("{case}: ok in {:?}", start.elapsed());
        ran += 1;
    }
    eprintln!(
        "real GGUF files: {ran} checked, {} skipped {skipped:?}",
        skipped.len()
    );
}

#[test]
fn sha256_test_vectors() {
    assert_eq!(
        sha256_hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(
        sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
    );
    // Several blocks, and a length whose padding needs an extra block.
    assert_eq!(
        sha256_hex(&[b'a'; 1000]),
        "41edece42d63e8d9bf515a9ba6932e1c20cbc9f5a5d134645adb5db1b9737ea3"
    );
}
