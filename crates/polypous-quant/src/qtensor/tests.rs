//! Tests of `QTensor`'s invariants, the chunk rule and the storages (quantization.md §3;
//! testing-strategy.md §3.12, "Chunking" and "Error kinds").

use std::path::Path;

use polypous_formats::gguf::GgufFile;

use super::*;
use crate::cpu::Variant;
use crate::ops::{self, Linear};
use crate::test_support::{SplitMix64, finite_blocks};
use polypous_backend::{DType, TensorData};

fn kind<T: std::fmt::Debug>(result: Result<T>) -> QuantErrorKind {
    result.expect_err("expected an error").kind()
}

fn owned(len: usize) -> HostBlocks {
    HostBlocks::Owned(vec![0; len])
}

#[test]
fn shape_invariants() {
    let q8 = QuantFormat::Q8_0;
    assert_eq!(
        kind(QTensor::from_host(q8, vec![], owned(0))),
        QuantErrorKind::InvalidShape
    );
    assert_eq!(
        kind(QTensor::from_host(q8, vec![0, 32], owned(0))),
        QuantErrorKind::InvalidShape
    );
    assert_eq!(
        kind(QTensor::from_host(q8, vec![2, 0], owned(0))),
        QuantErrorKind::InvalidShape
    );
    let err = QTensor::from_host(QuantFormat::Q4_K, vec![2, 300], owned(0)).unwrap_err();
    assert_eq!(err.kind(), QuantErrorKind::InvalidShape);
    assert!(
        err.message().contains("300") && err.message().contains("Q4_K"),
        "{err}"
    );
    // rows · row_bytes overflows; row_bytes itself overflows.
    assert_eq!(
        kind(QTensor::from_host(q8, vec![usize::MAX, 32], owned(0))),
        QuantErrorKind::SizeOverflow
    );
    let huge_row = usize::MAX / 32 * 32;
    assert_eq!(
        kind(QTensor::from_host(q8, vec![huge_row], owned(0))),
        QuantErrorKind::SizeOverflow
    );
    assert_eq!(
        kind(QTensor::from_host(q8, vec![usize::MAX, 2, 32], owned(0))),
        QuantErrorKind::SizeOverflow
    );
    // The byte count must be exact.
    let err = QTensor::from_host(q8, vec![3, 64], owned(203)).unwrap_err();
    assert_eq!(err.kind(), QuantErrorKind::LayoutMismatch);
    assert!(
        err.message().contains("204") && err.message().contains("203"),
        "{err}"
    );
    assert_eq!(
        kind(QTensor::from_host(q8, vec![3, 64], owned(205))),
        QuantErrorKind::LayoutMismatch
    );
    // Rank 1 and rank 3 are fine: rows are the product of all dims but the last.
    let t = QTensor::from_host(q8, vec![64], owned(68)).unwrap();
    assert_eq!(
        (t.rows(), t.row_len(), t.row_bytes(), t.storage_bytes()),
        (1, 64, 68, 68)
    );
    let t = QTensor::from_host(QuantFormat::Q6_K, vec![2, 3, 512], owned(6 * 420)).unwrap();
    assert_eq!((t.rows(), t.row_len(), t.row_bytes()), (6, 512, 420));
    assert_eq!(t.device(), None);
}

#[test]
fn shared_ranges_are_checked() {
    let buffer: Arc<dyn AsRef<[u8]> + Send + Sync> = Arc::new(vec![7u8; 100]);
    let shared = |range: Range<usize>| HostBlocks::Shared {
        buffer: buffer.clone(),
        range,
    };
    let q8 = QuantFormat::Q8_0;
    let t = QTensor::from_host(q8, vec![2, 32], shared(10..78)).unwrap();
    assert_eq!(t.storage_bytes(), 68);
    assert_eq!(
        kind(QTensor::from_host(q8, vec![2, 32], shared(40..108))),
        QuantErrorKind::LayoutMismatch
    );
    #[allow(clippy::reversed_empty_ranges)]
    let reversed = shared(78..10);
    assert_eq!(
        kind(QTensor::from_host(q8, vec![2, 32], reversed)),
        QuantErrorKind::LayoutMismatch
    );
    assert_eq!(
        kind(QTensor::from_host(q8, vec![2, 32], shared(10..77))),
        QuantErrorKind::LayoutMismatch
    );
}

/// The chunk rule against its definition: `R` is the largest row count whose word buffer
/// `4 · ceil(R · row_bytes / 4)` is strictly below `L`.
#[test]
fn chunk_rule_matches_its_definition() {
    for row_bytes in 1usize..=80 {
        for limit in 1..=400 {
            let mut best = 0usize;
            while 4 * ((best + 1) * row_bytes).div_ceil(4) < limit {
                best += 1;
            }
            assert_eq!(
                rows_per_chunk(row_bytes, limit),
                best,
                "row {row_bytes}, L {limit}"
            );
        }
    }
    assert_eq!(
        rows_per_chunk(144, usize::MAX),
        (usize::MAX - 1) / 4 * 4 / 144
    );
    assert_eq!(rows_per_chunk(0, 100), 0);
    assert_eq!(rows_per_chunk(10, 0), 0);
}

/// The chunk rule with the limit the backend now reports (M3-7): on the Iris Xe,
/// `max_page_size` 1,073,741,820 with an alignment of 64 gives `L` = 1,073,741,760. Every planned
/// chunk of every native format stays strictly below that `L` (so below `max_page_size` too),
/// CubeCL's default pool accepts its word buffer once rounded up to the alignment (the request it
/// refused before this fix was exactly that rounding past the rounded-down page limit), and one
/// row more would not be strictly below `L` (the rule's `R` is still the largest).
#[test]
fn chunk_rule_holds_with_the_aligned_limit() {
    const PAGE: u64 = 1_073_741_820;
    const ALIGN: u64 = 64;
    let limit = polypous_backend::kernel_access::largest_buffer(PAGE, ALIGN).unwrap();
    assert_eq!(limit, 1_073_741_760);
    for format in QuantFormat::ALL {
        for blocks in [1usize, 3, 16, 56, 501] {
            let row_len = blocks * format.block_size();
            let row_bytes = blocks * format.block_bytes();
            let per_chunk = rows_per_chunk(row_bytes, limit);
            // Enough rows for a few chunks, without allocating anything.
            let rows = per_chunk * 3 + 7;
            let l = layout(format, rows, row_len);
            let plan = plan_chunks(&l, limit).unwrap();
            assert_eq!(plan.len(), 4, "{format} {row_bytes}");
            for chunk in &plan {
                assert!(chunk.word_bytes < limit, "{format} {row_bytes}");
                assert!((chunk.word_bytes as u64) < PAGE);
                assert!(
                    (chunk.word_bytes as u64).next_multiple_of(ALIGN) <= limit as u64,
                    "{format} {row_bytes}: CubeCL would refuse {} bytes",
                    chunk.word_bytes
                );
            }
            let one_more = 4 * ((per_chunk + 1) * row_bytes).div_ceil(4);
            assert!(
                one_more >= limit,
                "{format} {row_bytes}: R is not the largest"
            );
        }
    }
}

fn layout(format: QuantFormat, rows: usize, row_len: usize) -> Layout {
    Layout::new(format.block_type(), &[rows, row_len]).unwrap()
}

#[test]
fn chunk_plans() {
    // Q8_0 rows of 34 bytes (one block): chunk boundaries fall inside words.
    let l = layout(QuantFormat::Q8_0, 10, 32);
    let rows = |plan: &[ChunkPlan]| {
        plan.iter()
            .map(|c| (c.first_row, c.rows))
            .collect::<Vec<_>>()
    };
    // One chunk: everything fits (cpu).
    assert_eq!(rows(&plan_chunks(&l, usize::MAX).unwrap()), [(0, 10)]);
    // Exactly at the limit: 10 rows are 340 bytes = 85 words; L = 341 keeps them in one chunk,
    // L = 340 doesn't (strictly below).
    assert_eq!(rows(&plan_chunks(&l, 341).unwrap()), [(0, 10)]);
    assert_eq!(rows(&plan_chunks(&l, 340).unwrap()), [(0, 9), (9, 1)]);
    // Two chunks, then many with a partial last one: L = 140: floor(139/4)·4 = 136 = 4 rows of
    // 34 exactly (R rows fill the largest multiple of 4 below L), and 5 rows would not fit.
    let plan = plan_chunks(&l, 140).unwrap();
    assert_eq!(rows(&plan), [(0, 4), (4, 4), (8, 2)]);
    assert!(
        plan.iter()
            .all(|c| c.word_bytes < 140 && c.word_bytes % 4 == 0)
    );
    assert_eq!(plan[2].word_bytes, 68);
    // 3 rows = 102 bytes, padded to 104: a chunk boundary inside a word.
    let plan = plan_chunks(&l, 105).unwrap();
    assert_eq!(rows(&plan), [(0, 3), (3, 3), (6, 3), (9, 1)]);
    assert_eq!(plan[0].word_bytes, 104);
    // One row per chunk, and R = 0.
    assert_eq!(plan_chunks(&l, 37).unwrap().len(), 10);
    let err = plan_chunks(&l, 36).unwrap_err();
    assert_eq!(err.kind(), QuantErrorKind::RowTooLarge);
    assert!(
        err.message().contains("34") && err.message().contains("36"),
        "{err}"
    );
}

/// Random finite blocks of `format` as a `[rows, row_len]` host tensor.
fn random_tensor(format: QuantFormat, rows: usize, row_len: usize, seed: u64) -> QTensor {
    let mut rng = SplitMix64::new(seed);
    let blocks = rows * row_len / format.block_size();
    let bytes = finite_blocks(format, blocks, &mut rng);
    QTensor::from_host(format, vec![rows, row_len], HostBlocks::Owned(bytes)).unwrap()
}

fn host_bytes(t: &QTensor) -> Vec<u8> {
    match t.to_host().unwrap().storage() {
        QStorage::Host(blocks) => blocks.as_slice().unwrap().to_vec(),
        QStorage::Device(_) => panic!("to_host gave device storage"),
    }
}

fn bits(t: &DynTensor) -> Vec<u8> {
    t.to_data().unwrap().bytes
}

fn floats_tensor(values: &[f32], shape: &[u64]) -> DynTensor {
    let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    DynTensor::from_data(
        &TensorData::new(DType::F32, shape.to_vec(), bytes).unwrap(),
        DeviceId::Cpu,
    )
    .unwrap()
}

/// Chunked uploads on the CPU: the chunks hold the rows in order (padded words), read back to the
/// same bytes, and give bit-identical `dequantize`, `qget_rows`, `qmatvec` and `qmatmul` results
/// to one chunk and to host storage.
#[test]
fn chunked_storage_gives_identical_results() {
    for format in QuantFormat::ALL {
        let row_len = 2 * format.block_size();
        let t = random_tensor(format, 7, row_len, 0x0c4u64 + format.block_bytes() as u64);
        let row_bytes = t.row_bytes();
        let one = t.upload(DeviceId::Cpu).unwrap();
        let QStorage::Device(chunks) = one.storage() else {
            panic!("upload gave host storage");
        };
        assert_eq!(chunks.len(), 1, "{format}: one chunk on cpu");
        assert_eq!(one.device(), Some(DeviceId::Cpu));

        let mut rng = SplitMix64::new(9);
        let x: Vec<f32> = (0..3 * row_len).map(|_| rng.unit()).collect();
        let x = floats_tensor(&x, &[3, row_len as u64]);
        let ids = DynTensor::from_data(
            &TensorData::new(
                DType::I64,
                vec![5],
                [6i64, 0, 3, 3, 1]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect(),
            )
            .unwrap(),
            DeviceId::Cpu,
        )
        .unwrap();
        let results = |w: &QTensor| {
            (
                bits(&ops::dequantize(w).unwrap()),
                bits(&ops::qget_rows(w, &ids, DType::F32).unwrap()),
                bits(&ops::qmatvec(&x, w, None).unwrap()),
                bits(&ops::qmatmul(&x, w, None).unwrap()),
            )
        };
        let reference = results(&t);
        assert_eq!(results(&one), reference, "{format}: one chunk");
        // qmatvec and qmatmul give the same bits (same accumulation order, §5.2).
        assert_eq!(reference.2, reference.3, "{format}");

        // Limits giving 1 row per chunk, 2 rows (a partial last chunk), and 3 rows.
        for rows in [1, 2, 3] {
            let limit = (rows * row_bytes).div_ceil(4) * 4 + 1;
            let chunked = t.upload_with_limit(DeviceId::Cpu, limit).unwrap();
            let QStorage::Device(chunks) = chunked.storage() else {
                panic!("upload gave host storage");
            };
            assert_eq!(
                chunks.len(),
                7usize.div_ceil(rows),
                "{format}, {rows} rows per chunk"
            );
            let mut next = 0;
            for chunk in chunks {
                assert_eq!(chunk.first_row(), next);
                let words = chunk.words();
                assert_eq!(words.dtype(), DType::I32);
                assert_eq!(words.shape(), vec![(chunk.rows() * row_bytes).div_ceil(4)]);
                assert!(words.shape()[0] * 4 < limit, "strictly below the limit");
                next += chunk.rows();
            }
            assert_eq!(next, 7);
            assert_eq!(host_bytes(&chunked), host_bytes(&t), "{format}");
            assert_eq!(
                results(&chunked),
                reference,
                "{format}, {rows} rows per chunk"
            );
            // Re-uploading device storage goes through the host.
            assert_eq!(
                host_bytes(&chunked.upload(DeviceId::Cpu).unwrap()),
                host_bytes(&t)
            );
        }
        assert_eq!(
            kind(t.upload_with_limit(DeviceId::Cpu, row_bytes)),
            QuantErrorKind::RowTooLarge
        );
    }
}

/// The padding words of a chunk are zero, and the in-place view is the uploaded bytes.
#[test]
fn chunk_words_are_the_padded_rows() {
    let t = random_tensor(QuantFormat::Q8_0, 3, 32, 5);
    let up = t.upload(DeviceId::Cpu).unwrap();
    let QStorage::Device(chunks) = up.storage() else {
        panic!("upload gave host storage");
    };
    let mut expected = host_bytes(&t);
    expected.resize(104, 0); // 102 bytes, padded to 26 words
    let view = polypous_backend::kernel_access::with_flex_bytes(chunks[0].words(), <[u8]>::to_vec)
        .unwrap();
    assert_eq!(view, expected);
}

/// The memory-mapped GGUF path: a tensor's bytes in a mapped file become host storage without a
/// copy (the buffer is the reader's own `GgufFile`, with its single `unsafe` mmap), and every
/// type with a `BlockType`, mapped by ggml id, dequantizes from it.
#[test]
fn memory_mapped_gguf_tensors_without_copy() {
    struct TensorBytes {
        file: Arc<GgufFile>,
        name: String,
    }
    impl AsRef<[u8]> for TensorBytes {
        fn as_ref(&self) -> &[u8] {
            self.file
                .tensor(&self.name)
                .map(|view| view.data())
                .unwrap_or(&[])
        }
    }

    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/small/gguf/all_ggml_types.gguf");
    let file = Arc::new(GgufFile::open(&path).unwrap());
    if !file.is_memory_mapped() {
        eprintln!(
            "note: {} was read into memory (mapping failed); still zero-copy",
            path.display()
        );
    }
    let mut natives = 0;
    let mut fallbacks = 0;
    for info in file.tensors() {
        let Some(ty) = BlockType::from_ggml_id(info.ggml_type().id()) else {
            continue;
        };
        assert_eq!(ty.name(), info.ggml_type().name());
        let view = file.tensor(info.name()).unwrap();
        let data = view.data();
        let expected = crate::dequantize_host(ty, data, info.shape()).unwrap();
        let Some(format) = ty.native() else {
            fallbacks += 1;
            continue;
        };
        natives += 1;
        let buffer = Arc::new(TensorBytes {
            file: file.clone(),
            name: info.name().to_string(),
        });
        let blocks = HostBlocks::Shared {
            buffer,
            range: 0..data.len(),
        };
        let t = QTensor::from_host(format, info.shape().to_vec(), blocks).unwrap();
        let QStorage::Host(blocks) = t.storage() else {
            panic!("host storage");
        };
        assert_eq!(
            blocks.as_slice().unwrap().as_ptr(),
            data.as_ptr(),
            "{ty}: zero-copy"
        );
        let got = ops::dequantize(&t).unwrap().to_data().unwrap();
        let want: Vec<u8> = expected.iter().flat_map(|v| v.to_le_bytes()).collect();
        // Random bytes: NaN scales give NaN, compare as bits with NaNs equal.
        let same = got
            .bytes
            .as_chunks::<4>()
            .0
            .iter()
            .zip(want.as_chunks::<4>().0.iter())
            .all(|(a, b)| {
                let (a, b) = (f32::from_le_bytes(*a), f32::from_le_bytes(*b));
                a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
            });
        assert!(same, "{ty}");
    }
    assert_eq!((natives, fallbacks), (4, 19));
}

/// Owned host bytes are kept, not copied.
#[test]
fn owned_bytes_are_not_copied() {
    let bytes = vec![0u8; 68];
    let ptr = bytes.as_ptr();
    let t = QTensor::from_host(QuantFormat::Q8_0, vec![2, 32], HostBlocks::Owned(bytes)).unwrap();
    let QStorage::Host(blocks) = t.storage() else {
        panic!("host storage");
    };
    assert_eq!(blocks.as_slice().unwrap().as_ptr(), ptr);
}

/// A variant run through the internal entry points gives the public ops' results.
#[test]
fn best_variant_is_what_the_ops_use() {
    let t = random_tensor(QuantFormat::Q4_K, 3, 256, 77);
    let x = floats_tensor(&[0.5; 256], &[1, 256]);
    assert_eq!(
        bits(&ops::linear(Variant::best(), Linear::MatVec, &x, &t, None).unwrap()),
        bits(&ops::qmatvec(&x, &t, None).unwrap())
    );
}
