//! GGUF reader: the API of `docs/specs/formats.md` §2.5 and the parts of §2.4 the test files don't
//! reach (orders between rules, boundaries, error context), on files built in memory.

#![allow(clippy::unwrap_used, clippy::expect_used)] // Test code: a panic is a test failure.

mod common;

use common::TestDir;
use common::gguf::{array, file, header, kv, string, tensor, vt};
use polypous_formats::TensorValues;
use polypous_formats::gguf::{
    Error, ErrorKind, GgmlType, GgufFile, MAX_ALIGNMENT, MetadataValue, ValueType,
};

fn open(bytes: Vec<u8>) -> Result<GgufFile, Error> {
    GgufFile::from_bytes(bytes)
}

fn err(bytes: Vec<u8>) -> Error {
    open(bytes).unwrap_err()
}

fn le<const N: usize>(items: &[[u8; N]]) -> Vec<u8> {
    items.concat()
}

#[test]
fn values_of_every_readable_type_from_disk() {
    let f32s = le(&[1.5f32.to_le_bytes(), (-2.0f32).to_le_bytes()]);
    let f16s = le(&[0x3c00u16.to_le_bytes(), 0xc000u16.to_le_bytes()]); // 1, -2
    let bf16s = le(&[0x3f80u16.to_le_bytes(), 0xc040u16.to_le_bytes()]); // 1, -3
    let i32s = le(&[7i32.to_le_bytes(), (-1i32).to_le_bytes()]);
    let i64s = le(&[i64::MIN.to_le_bytes()]);
    let q8 = vec![0u8; 34];
    let i8s = vec![1u8, 2];
    // Offsets packed at the default alignment 32.
    let tensors = vec![
        tensor("f32", &[2], 0, 0),
        tensor("f16", &[2], 1, 32),
        tensor("bf16", &[2], 30, 64),
        tensor("i32", &[2], 26, 96),
        tensor("i64", &[], 27, 128),
        tensor("q8", &[32], 8, 160),
        tensor("i8", &[2], 24, 224),
    ];
    let mut data = vec![0u8; 226];
    for (off, d) in [
        (0, &f32s),
        (32, &f16s),
        (64, &bf16s),
        (96, &i32s),
        (128, &i64s),
        (160, &q8),
        (224, &i8s),
    ] {
        data[off..off + d.len()].copy_from_slice(d);
    }
    let bytes = file(
        &[kv("general.architecture", vt::STRING, &string(b"x"))],
        &tensors,
        32,
        &data,
    );
    let dir = TestDir::new("gguf-values");
    let path = dir.write("m.gguf", &bytes);
    let f = GgufFile::open(&path).unwrap();
    assert!(f.is_memory_mapped());
    assert_eq!(f.path(), Some(path.as_path()));
    assert_eq!(f.version(), 3);
    assert_eq!(f.alignment(), 32);
    assert_eq!(f.tensor_count(), 7);

    let v = f.tensor("f32").unwrap();
    assert_eq!(v.values().unwrap(), TensorValues::F32(vec![1.5, -2.0]));
    assert_eq!(v.to_f32_vec().unwrap(), vec![1.5, -2.0]);
    assert_eq!(v.shape(), &[2]);
    assert_eq!(v.numel(), 2);
    assert_eq!(v.name(), "f32");
    assert_eq!(v.ggml_type(), GgmlType::F32);
    let v = f.tensor("f16").unwrap();
    assert_eq!(v.values().unwrap(), TensorValues::F16(vec![0x3c00, 0xc000]));
    assert_eq!(v.to_f32_vec().unwrap(), vec![1.0, -2.0]);
    let v = f.tensor("bf16").unwrap();
    assert_eq!(
        v.values().unwrap(),
        TensorValues::BF16(vec![0x3f80, 0xc040])
    );
    assert_eq!(v.to_f32_vec().unwrap(), vec![1.0, -3.0]);
    let v = f.tensor("i32").unwrap();
    assert_eq!(v.values().unwrap(), TensorValues::I32(vec![7, -1]));
    let v = f.tensor("i64").unwrap();
    assert_eq!(v.shape(), &[] as &[usize]);
    assert_eq!(v.numel(), 1);
    assert_eq!(v.values().unwrap(), TensorValues::I64(vec![i64::MIN]));

    for (name, t) in [
        ("i32", GgmlType::I32),
        ("i64", GgmlType::I64),
        ("q8", GgmlType::Q8_0),
        ("i8", GgmlType::I8),
    ] {
        let e = f.tensor(name).unwrap().to_f32_vec().unwrap_err();
        assert!(matches!(e.kind(), ErrorKind::UnsupportedDtype { ggml_type } if *ggml_type == t));
        assert_eq!(e.tensor(), Some(name));
        assert_eq!(e.path(), Some(path.as_path()));
    }
    for name in ["q8", "i8"] {
        let e = f.tensor(name).unwrap().values().unwrap_err();
        assert!(
            matches!(e.kind(), ErrorKind::UnsupportedDtype { .. }),
            "{name}"
        );
    }
    let q8 = f.tensor("q8").unwrap();
    assert_eq!(q8.data().len(), 34);
    assert_eq!(
        f.info("q8").unwrap().byte_range(),
        f.data_offset() + 160..f.data_offset() + 194
    );

    let e = f.tensor("missing").unwrap_err();
    assert!(matches!(e.kind(), ErrorKind::TensorNotFound));
    assert_eq!(e.tensor(), Some("missing"));
    assert_eq!(e.path(), Some(path.as_path()));
    assert!(!f.contains("missing"));
    assert!(f.info("missing").is_none());
    assert_eq!(
        f.get("general.architecture"),
        Some(MetadataValue::String("x"))
    );
}

#[test]
fn lookups_compare_bytes_exactly() {
    let names = ["b", "a.b", "a", "ab", "A", "a\u{e9}"];
    let kvs: Vec<_> = names
        .iter()
        .enumerate()
        .map(|(i, k)| kv(k, vt::UINT32, &(i as u32).to_le_bytes()))
        .collect();
    let tensors: Vec<_> = names.iter().map(|n| tensor(n, &[0], 0, 0)).collect();
    let f = open(file(&kvs, &tensors, 32, &[])).unwrap();
    for (i, k) in names.iter().enumerate() {
        assert_eq!(f.get(k), Some(MetadataValue::U32(i as u32)), "{k}");
        assert_eq!(f.info(k).unwrap().name(), *k);
    }
    for missing in ["", "a.", "B", "a\u{e8}"] {
        assert_eq!(f.get(missing), None);
        assert!(!f.contains(missing));
    }
    // File order is kept.
    let keys: Vec<&str> = f.metadata().map(|(k, _)| k).collect();
    assert_eq!(keys, names);
    let tnames: Vec<&str> = f.tensors().map(|t| t.name()).collect();
    assert_eq!(tnames, names);
    // Zero-element tensors share offset 0 and have no bytes.
    for t in f.tensors() {
        assert_eq!((t.numel(), t.nbytes(), t.offset()), (0, 0, 0));
        assert_eq!(f.tensor(t.name()).unwrap().data(), &[] as &[u8]);
    }
}

#[test]
fn no_tensors_and_trailing_bytes() {
    let mut bytes = file(&[kv("k", vt::UINT8, &[1])], &[], 32, &[]);
    let header_end = bytes.len() as u64;
    let f = open(bytes.clone()).unwrap();
    assert_eq!(f.data_offset(), header_end);
    assert_eq!(f.metadata_len(), 1);
    bytes.extend_from_slice(b"anything");
    assert_eq!(open(bytes).unwrap().data_offset(), header_end);
}

#[test]
fn rule_3_versions() {
    let with_version = |v: u32| {
        let mut b = header(v, 0, 0);
        b[4..8].copy_from_slice(&v.to_le_bytes());
        b
    };
    assert_eq!(open(with_version(2)).unwrap().version(), 2);
    assert_eq!(open(with_version(3)).unwrap().version(), 3);
    for v in [0, 1, 4, 0x0001_0001, u32::MAX] {
        assert!(
            matches!(err(with_version(v)).kind(), ErrorKind::UnsupportedVersion { version } if *version == v),
            "{v:#x}"
        );
    }
    for v in [0x0300_0000, 0x0002_0000, 0xffff_0000] {
        assert!(
            matches!(err(with_version(v)).kind(), ErrorKind::BigEndian { .. }),
            "{v:#x}"
        );
    }
}

#[test]
fn rule_4_order_limits_then_bytes_left() {
    // Both above their limits: the tensor count first.
    assert!(matches!(
        err(header(3, 1_048_577, 65_537)).kind(),
        ErrorKind::TooManyTensors { .. }
    ));
    // Tensor count within its limit but beyond the file, metadata above its limit: both limits
    // come before either bytes-left check.
    assert!(matches!(
        err(header(3, 1_048_576, 65_537)).kind(),
        ErrorKind::TooManyMetadata { .. }
    ));
    // Both within limits, both beyond the file: the tensor count's check first.
    match err(header(3, 1, 1)).kind() {
        ErrorKind::UnexpectedEof {
            what,
            needed,
            available,
            ..
        } => {
            assert!(what.contains("tensor"), "{what}");
            assert_eq!((*needed, *available), (24, 0));
        }
        k => panic!("{k:?}"),
    }
    // 14 bytes per pair: 14 bytes left are enough for the count check of one pair.
    let mut b = header(3, 0, 1);
    b.extend_from_slice(&[0u8; 13]);
    match err(b.clone()).kind() {
        ErrorKind::UnexpectedEof { what, needed, .. } => {
            assert!(what.contains("metadata"), "{what}");
            assert_eq!(*needed, 14);
        }
        k => panic!("{k:?}"),
    }
    b.push(0);
    // Passes rule 4; the key length is 0.
    assert!(matches!(
        err(b).kind(),
        ErrorKind::InvalidKey { index: 0, .. }
    ));
}

#[test]
fn limits_before_bytes_left_for_keys_and_names() {
    let mut b = header(3, 0, 1);
    b.extend_from_slice(&65_536u64.to_le_bytes());
    b.extend_from_slice(&[b'k'; 6]);
    assert!(matches!(err(b).kind(), ErrorKind::InvalidKey { .. }));
    let mut b = header(3, 0, 1);
    b.extend_from_slice(&65_535u64.to_le_bytes());
    b.extend_from_slice(&[b'k'; 6]);
    assert!(matches!(err(b).kind(), ErrorKind::UnexpectedEof { .. }));

    let mut b = header(3, 1, 0);
    b.extend_from_slice(&64u64.to_le_bytes());
    b.extend_from_slice(&[b't'; 16]);
    assert!(matches!(
        err(b).kind(),
        ErrorKind::InvalidTensorName { index: 0, .. }
    ));
    // 63 bytes is the longest name.
    let name = "n".repeat(63);
    let f = open(file(&[], &[tensor(&name, &[1], 0, 0)], 32, &[0; 4])).unwrap();
    assert!(f.contains(&name));
    // The empty name is a name.
    let f = open(file(&[], &[tensor("", &[1], 0, 0)], 32, &[0; 4])).unwrap();
    assert_eq!(f.tensor("").unwrap().data().len(), 4);
}

#[test]
fn eof_errors_name_the_key_or_tensor_and_field() {
    // EOF in tensor 1's offset: the tensor and the field are named.
    let mut b = file(
        &[],
        &[tensor("t0", &[1], 0, 0), tensor("t1", &[1], 0, 32)],
        32,
        &[0; 36],
    );
    let info_end = 24 + tensor("t0", &[1], 0, 0).len() + tensor("t1", &[1], 0, 32).len();
    b.truncate(info_end - 3);
    let e = err(b);
    assert_eq!(e.tensor(), Some("t1"));
    match e.kind() {
        ErrorKind::UnexpectedEof { what, .. } => assert_eq!(what, "offset of tensor 1"),
        k => panic!("{k:?}"),
    }
    // EOF in a value: the key.
    let mut b = file(&[kv("k.v", vt::UINT64, &7u64.to_le_bytes())], &[], 32, &[]);
    b.extend_from_slice(&[0; 13]); // still enough for rule 4's estimate
    b.truncate(b.len() - 13 - 4);
    let e = err(b);
    assert_eq!(e.key(), Some("k.v"));
    assert!(e.to_string().contains("key \"k.v\""), "{e}");
}

#[test]
fn bool_and_utf8_errors_name_the_element() {
    let e = err(file(
        &[kv("flags", vt::ARRAY, &array(vt::BOOL, 4, &[0, 1, 2, 1]))],
        &[],
        32,
        &[],
    ));
    assert!(matches!(
        e.kind(),
        ErrorKind::InvalidBool {
            value: 2,
            element: Some(2)
        }
    ));
    assert_eq!(e.key(), Some("flags"));
    let e = err(file(&[kv("flag", vt::BOOL, &[255])], &[], 32, &[]));
    assert!(matches!(
        e.kind(),
        ErrorKind::InvalidBool {
            value: 255,
            element: None
        }
    ));

    let mut elems = string(b"ok");
    elems.extend_from_slice(&string(b"\xff"));
    let e = err(file(
        &[kv("texts", vt::ARRAY, &array(vt::STRING, 2, &elems))],
        &[],
        32,
        &[],
    ));
    assert!(matches!(
        e.kind(),
        ErrorKind::InvalidUtf8 { element: Some(1) }
    ));
    assert_eq!(e.key(), Some("texts"));
}

#[test]
fn rule_7_value_types() {
    for id in [13u32, 100, u32::MAX] {
        let e = err(file(&[kv("k", id, &[0; 8])], &[], 32, &[]));
        assert!(matches!(e.kind(), ErrorKind::InvalidValueType { id: i } if *i == id));
        let e = err(file(
            &[kv("k", vt::ARRAY, &array(id, 0, &[]))],
            &[],
            32,
            &[],
        ));
        assert!(matches!(e.kind(), ErrorKind::InvalidValueType { id: i } if *i == id));
    }
    let e = err(file(
        &[kv("k", vt::ARRAY, &array(vt::ARRAY, 0, &[]))],
        &[],
        32,
        &[],
    ));
    assert!(matches!(e.kind(), ErrorKind::NestedArray));
}

#[test]
fn rule_12_alignment_bounds() {
    for a in [1u32, 2, 1 << 20] {
        let k = kv("general.alignment", vt::UINT32, &a.to_le_bytes());
        let f = open(file(&[k], &[tensor("t", &[1], 0, 0)], a as usize, &[0; 4])).unwrap();
        assert_eq!(f.alignment(), u64::from(a));
        assert_eq!(f.data_offset() % u64::from(a), 0);
    }
    assert_eq!(MAX_ALIGNMENT, 1 << 20);
    for (t, v) in [
        (vt::UINT32, (1u64 << 21).to_le_bytes()[..4].to_vec()),
        (vt::UINT32, 0u32.to_le_bytes().to_vec()),
        (vt::UINT32, 96u32.to_le_bytes().to_vec()),
        (vt::INT32, 32i32.to_le_bytes().to_vec()),
        (vt::UINT16, 32u16.to_le_bytes().to_vec()),
        (vt::STRING, string(b"32")),
    ] {
        let e = err(file(&[kv("general.alignment", t, &v)], &[], 32, &[]));
        assert!(
            matches!(e.kind(), ErrorKind::InvalidAlignment { .. }),
            "{e}"
        );
        assert_eq!(e.key(), Some("general.alignment"));
    }
}

#[test]
fn rule_13_split_count() {
    for (t, v) in [
        (vt::UINT16, 1u16.to_le_bytes().to_vec()),
        (vt::UINT64, 0u64.to_le_bytes().to_vec()),
        (vt::INT32, (-1i32).to_le_bytes().to_vec()),
        (vt::INT8, vec![1]),
    ] {
        assert!(
            open(file(&[kv("split.count", t, &v)], &[], 32, &[])).is_ok(),
            "type {t}"
        );
    }
    for (t, v, shown) in [
        (vt::UINT16, 2u16.to_le_bytes().to_vec(), "2"),
        (
            vt::UINT64,
            u64::MAX.to_le_bytes().to_vec(),
            "18446744073709551615",
        ),
        (vt::STRING, string(b"1"), "STRING"),
        (vt::FLOAT32, 1f32.to_le_bytes().to_vec(), "FLOAT32 1"),
        (vt::BOOL, vec![1], "BOOL true"),
    ] {
        let e = err(file(&[kv("split.count", t, &v)], &[], 32, &[]));
        match e.kind() {
            ErrorKind::SplitFile { count } => assert_eq!(count, shown),
            k => panic!("{k:?}"),
        }
        assert_eq!(e.key(), Some("split.count"));
    }
}

#[test]
fn rules_16_to_21_on_tensors() {
    let one = |ne: &[u64], ty: u32, off: u64, data: usize| {
        err(file(&[], &[tensor("t", ne, ty, off)], 32, &vec![0; data]))
    };
    // Rule 16: the product overflowing 2^63 - 1 (dims each fine).
    let e = one(&[1 << 32, 1 << 31], 0, 0, 0);
    assert!(matches!(e.kind(), ErrorKind::SizeOverflow));
    assert_eq!(e.tensor(), Some("t"));
    // ... but a later 0 dim doesn't rescue an overflowed prefix (checked dim by dim).
    assert!(matches!(
        one(&[1 << 62, 4, 0], 0, 0, 0).kind(),
        ErrorKind::SizeOverflow
    ));
    // And a 0 dim first makes everything after it fine (numel 0).
    let f = open(file(&[], &[tensor("t", &[0, 1 << 62, 4], 0, 0)], 32, &[])).unwrap();
    assert_eq!(f.info("t").unwrap().shape(), &[4, 1 << 62, 0]);
    // Rule 18: rank 0 has row length 1.
    assert!(matches!(
        one(&[], 12, 0, 144).kind(),
        ErrorKind::PartialBlock {
            block_size: 256,
            row_len: 1,
            ..
        }
    ));
    assert!(matches!(
        one(&[255, 2], 12, 0, 1000).kind(),
        ErrorKind::PartialBlock { row_len: 255, .. }
    ));
    // A zero-length row of a block type is whole blocks.
    assert!(open(file(&[], &[tensor("t", &[0, 3], 12, 0)], 32, &[])).is_ok());
    // Rule 19: nbytes overflows u64 (2^62 F32 elements are 2^64 bytes).
    assert!(matches!(
        one(&[1 << 62], 0, 0, 0).kind(),
        ErrorKind::SizeOverflow
    ));
    // Rule 19: offset + nbytes overflows.
    assert!(matches!(
        one(&[4], 0, u64::MAX - 31, 0).kind(),
        ErrorKind::SizeOverflow
    ));
    // Rule 19 comes before rule 20 (a misaligned offset whose sum overflows).
    assert!(matches!(
        one(&[4], 0, u64::MAX - 3, 0).kind(),
        ErrorKind::SizeOverflow
    ));
    // Rule 20, then 21.
    assert!(matches!(
        one(&[1], 0, 16, 64).kind(),
        ErrorKind::MisalignedTensor {
            offset: 16,
            alignment: 32
        }
    ));
    assert!(matches!(
        one(&[1], 0, 32, 64).kind(),
        ErrorKind::NonContiguous {
            offset: 32,
            expected: 0
        }
    ));
    // Rule 22: one byte short, and exactly enough.
    assert!(matches!(
        one(&[2], 0, 0, 7).kind(),
        ErrorKind::DataOutOfBounds { .. }
    ));
    assert!(open(file(&[], &[tensor("t", &[2], 0, 0)], 32, &[0; 8])).is_ok());
}

#[test]
fn absolute_range_overflow_is_size_overflow() {
    // nbytes = 2^64 - 64 fits in u64, also rounded up to 32 (rule 19's relative part), but
    // data_offset (64: 24 + a 34-byte info, rounded up) + nbytes overflows.
    let t = tensor("t0", &[(1 << 62) - 16], 0, 0);
    let e = err(file(&[], &[t], 32, &[]));
    assert!(matches!(e.kind(), ErrorKind::SizeOverflow), "{e}");
    assert_eq!(e.tensor(), Some("t0"));
    // One element fewer: no overflow, out of bounds.
    let t = tensor("t0", &[(1 << 62) - 24], 0, 0);
    assert!(matches!(
        err(file(&[], &[t], 32, &[])).kind(),
        ErrorKind::DataOutOfBounds { .. }
    ));
}

#[test]
fn every_value_type_round_trips() {
    let kvs = vec![
        kv("u8", vt::UINT8, &[200]),
        kv("i8", vt::INT8, &[0x80]),
        kv("u16", vt::UINT16, &65_535u16.to_le_bytes()),
        kv("i16", vt::INT16, &(-2i16).to_le_bytes()),
        kv("u32", vt::UINT32, &7u32.to_le_bytes()),
        kv("i32", vt::INT32, &(-7i32).to_le_bytes()),
        kv("f32", vt::FLOAT32, &(-0.0f32).to_le_bytes()),
        kv("bool", vt::BOOL, &[1]),
        kv("str", vt::STRING, &string("é".as_bytes())),
        kv("u64", vt::UINT64, &u64::MAX.to_le_bytes()),
        kv("i64", vt::INT64, &i64::MIN.to_le_bytes()),
        kv("f64", vt::FLOAT64, &f64::NAN.to_le_bytes()),
        kv("arr", vt::ARRAY, &array(vt::UINT16, 2, &[1, 0, 2, 0])),
    ];
    let f = open(file(&kvs, &[], 32, &[])).unwrap();
    let types: Vec<ValueType> = f.metadata().map(|(_, v)| v.value_type()).collect();
    let ids: Vec<u32> = types.iter().map(|t| t.id()).collect();
    assert_eq!(ids, [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 9]);
    assert_eq!(f.get("u8").unwrap().as_int(), Some(200));
    assert_eq!(f.get("i8").unwrap().as_int(), Some(-128));
    assert_eq!(f.get("u64").unwrap().as_int(), Some(i128::from(u64::MAX)));
    assert_eq!(f.get("i64").unwrap().as_int(), Some(i128::from(i64::MIN)));
    assert!(f.get("f32").unwrap().as_float().unwrap().is_sign_negative());
    assert!(f.get("f64").unwrap().as_float().unwrap().is_nan());
    assert_eq!(f.get("bool").unwrap().as_bool(), Some(true));
    assert_eq!(f.get("str").unwrap().as_str(), Some("é"));
    let a = f.get("arr").unwrap().as_array().unwrap();
    assert_eq!(a.element_type(), ValueType::Uint16);
    assert_eq!(
        a.iter().collect::<Vec<_>>(),
        [MetadataValue::U16(1), MetadataValue::U16(2)]
    );
    assert_eq!(a.get(1), Some(MetadataValue::U16(2)));
}

#[test]
fn file_too_small_from_disk_is_not_mapped() {
    let dir = TestDir::new("gguf-small");
    for (name, bytes) in [
        ("empty.gguf", vec![]),
        ("short.gguf", b"GGUF\x03\0\0\0".to_vec()),
    ] {
        let path = dir.write(name, &bytes);
        let e = GgufFile::open(&path).unwrap_err();
        assert!(matches!(e.kind(), ErrorKind::FileTooSmall { len } if *len == bytes.len() as u64));
        assert_eq!(e.path(), Some(path.as_path()));
    }
    let e = GgufFile::open(dir.join("missing.gguf")).unwrap_err();
    assert!(matches!(e.kind(), ErrorKind::Io(_)));
}
