//! The tokenizer limits (`docs/specs/pipelines.md` §2.3.1–§2.3.3, `polyp-format.md` §6.2), each at
//! the limit and one past it. Limits are checked before the large values are read or built.
//!
//! The derived-merge count of a SentencePiece-style (`llama`) vocabulary at 4,194,304 builds a large tokenizer and is
//! `#[ignore]` (named `long_limit_*`, which the lavapipe job skips):
//! `cargo test --release -p polypous-pipelines --test limits -- --ignored`.

#![allow(clippy::unwrap_used, clippy::expect_used)] // Test code: a panic is a test failure.

mod common;

use common::{V, bpe, hf_dir, hf_json, spm, strs};
use polypous_pipelines::tokenizer::{
    MAX_ADDED_TOKENS, MAX_DERIVED_MERGE_BYTES, MAX_MERGE_DERIVATION_WORK, MAX_MERGES,
    MAX_TOKEN_BYTES, MAX_VOCAB, Tokenizer, TokenizerError,
};

fn unsupported(r: Result<Tokenizer, TokenizerError>) -> String {
    match r {
        Err(TokenizerError::Unsupported(m)) => m,
        Err(e) => panic!("expected Unsupported, got {e:?}"),
        Ok(t) => panic!("expected Unsupported, got {t:?}"),
    }
}

/// A byte-level BPE (`gpt2`) vocabulary of `n` tokens: the 256 byte characters, then `t<i>` texts.
fn byte_level_bpe_tokens(n: usize) -> common::Meta {
    let mut toks: Vec<String> = (0..=255u8)
        .map(|b| common::byte_char(b).to_string())
        .collect();
    toks.extend((256..n).map(|i| format!("t{i}")));
    bpe()
        .remove("tokenizer.ggml.token_type")
        .set("tokenizer.ggml.tokens", V::Strs(toks))
        .set("tokenizer.ggml.merges", strs::<&str>(&[]))
        .set("tokenizer.ggml.bos_token_id", V::U32(0))
        .set("tokenizer.ggml.eos_token_id", V::U32(1))
}

#[test]
fn gguf_vocabulary_size() {
    assert_eq!(MAX_VOCAB, 1_048_576);
    let t = byte_level_bpe_tokens(MAX_VOCAB).build().unwrap();
    assert_eq!(t.n_vocab() as usize, MAX_VOCAB);
    assert_eq!(t.piece(1_048_575), Some(&b"t1048575"[..]));
    assert_eq!(t.encode("t", false).unwrap(), [116]);
    let m = unsupported(byte_level_bpe_tokens(MAX_VOCAB + 1).build());
    assert!(m.contains("1048577 entries"), "{m}");
}

#[test]
fn gguf_token_length() {
    assert_eq!(MAX_TOKEN_BYTES, 4096);
    let mut toks: Vec<String> = (0..=255u8)
        .map(|b| common::byte_char(b).to_string())
        .collect();
    toks.push("a".repeat(MAX_TOKEN_BYTES));
    let m = byte_level_bpe_tokens(256).set("tokenizer.ggml.tokens", V::Strs(toks.clone()));
    let t = m.build().unwrap();
    assert_eq!(t.piece(256).unwrap().len(), MAX_TOKEN_BYTES);
    toks[256].push('a');
    let m = unsupported(
        byte_level_bpe_tokens(256)
            .set("tokenizer.ggml.tokens", V::Strs(toks))
            .build(),
    );
    assert!(m.contains("4097 bytes"), "{m}");
}

#[test]
fn gguf_merges_count() {
    assert_eq!(MAX_MERGES, 4_194_304);
    // Repeats of one valid merge (the first occurrence keeps its rank).
    let merges = |n: usize| V::Strs(vec!["a b".to_string(); n]);
    let mut toks: Vec<String> = (0..=255u8)
        .map(|b| common::byte_char(b).to_string())
        .collect();
    toks.push("ab".into());
    let base = byte_level_bpe_tokens(256).set("tokenizer.ggml.tokens", V::Strs(toks));
    let t = base
        .clone()
        .set("tokenizer.ggml.merges", merges(MAX_MERGES))
        .build()
        .unwrap();
    assert_eq!(t.encode("ab", false).unwrap(), [256]);
    let m = unsupported(
        base.set("tokenizer.ggml.merges", merges(MAX_MERGES + 1))
            .build(),
    );
    assert!(m.contains("4194305 entries"), "{m}");
}

/// A SentencePiece-style (`llama`) vocabulary of normal tokens (and `<unk>`), all with score 0.
fn sentencepiece_tokens(toks: Vec<String>) -> common::Meta {
    let mut all = vec!["<unk>".to_string()];
    all.extend(toks);
    let n = all.len();
    let mut types = vec![1; n];
    types[0] = 2;
    spm()
        .set("tokenizer.ggml.tokens", V::Strs(all))
        .set("tokenizer.ggml.token_type", V::I32s(types))
        .set("tokenizer.ggml.scores", V::F32s(vec![0.0; n]))
        .set("tokenizer.ggml.bos_token_id", V::U32(0))
        .set("tokenizer.ggml.eos_token_id", V::U32(0))
}

#[test]
fn sentencepiece_merge_derivation_work() {
    assert_eq!(MAX_MERGE_DERIVATION_WORK, 1 << 28);
    // 16 normal tokens of 4096 bytes: exactly 2^28 bytes of hashing.
    let long = |i: usize| {
        format!(
            "{}{}",
            "x".repeat(MAX_TOKEN_BYTES - 1),
            char::from(b'A' + i as u8)
        )
    };
    let t = sentencepiece_tokens((0..16).map(long).collect())
        .build()
        .unwrap();
    assert_eq!(t.n_vocab(), 17);
    let m = unsupported(sentencepiece_tokens((0..17).map(long).collect()).build());
    assert!(m.contains("285212672 bytes"), "{m}");
}

#[test]
fn sentencepiece_derived_merge_bytes() {
    assert_eq!(MAX_DERIVED_MERGE_BYTES, 64 << 20);
    // `a`, `aa`, …, `a^n`: the token `a^k` gives k − 1 merges of k bytes each.
    let bytes = |n: u64| (1..=n).map(|k| (k - 1) * k).sum::<u64>();
    let n = (1..)
        .find(|&n| bytes(n + 1) > MAX_DERIVED_MERGE_BYTES)
        .unwrap();
    let toks = |n: u64| (1..=n).map(|k| "a".repeat(k as usize)).collect::<Vec<_>>();
    assert!(bytes(n) <= MAX_DERIVED_MERGE_BYTES);
    let t = sentencepiece_tokens(toks(n)).build().unwrap();
    assert_eq!(t.encode("aaa", false).unwrap().len(), 2); // `▁` (unknown here) and `aaa`
    let m = unsupported(sentencepiece_tokens(toks(n + 1)).build());
    assert!(m.contains("bytes of merge text"), "{m}");
}

/// `a`…`d` strings of lengths 1 to 9, then `extra` strings of length 10: every split of every
/// token is a merge.
fn merge_count_vocab(extra: usize) -> (Vec<String>, u64) {
    let mut toks = Vec::new();
    let mut merges = 0u64;
    let mut level: Vec<String> = vec![String::new()];
    for len in 1..=10 {
        let mut next = Vec::new();
        'fill: for p in &level {
            for c in ['a', 'b', 'c', 'd'] {
                if len == 10 && next.len() == extra {
                    break 'fill;
                }
                next.push(format!("{p}{c}"));
            }
        }
        merges += next.len() as u64 * (len as u64 - 1);
        toks.extend(next.iter().cloned());
        level = next;
    }
    (toks, merges)
}

#[test]
#[ignore = "long: builds a tokenizer with 4,194,304 derived merges"]
fn long_limit_sentencepiece_derived_merge_count() {
    let (_, base) = merge_count_vocab(0);
    let extra = ((MAX_MERGES as u64 - base) / 9) as usize;
    let (toks, merges) = merge_count_vocab(extra);
    assert!(merges <= MAX_MERGES as u64 && merges + 9 > MAX_MERGES as u64);
    let t = sentencepiece_tokens(toks).build().unwrap();
    assert!(t.n_vocab() > 500_000);
    let (toks, merges) = merge_count_vocab(extra + 1);
    assert!(merges > MAX_MERGES as u64);
    let m = unsupported(sentencepiece_tokens(toks).build());
    assert!(m.contains("more than 4194304 merges"), "{m}");
}

// ---------------------------------------------------------------------------------------------
// hf_json

fn hf(name: &str, j: &serde_json::Value) -> Result<Tokenizer, TokenizerError> {
    Tokenizer::from_hf_dir(&hf_dir(name, &[("tokenizer.json", j.to_string())]))
}

#[test]
fn hf_largest_id() {
    let mut j = hf_json();
    j["model"]["vocab"]["far"] = serde_json::json!(MAX_VOCAB - 1);
    let t = hf("hf-id-at", &j).unwrap();
    assert_eq!(t.n_vocab() as usize, MAX_VOCAB);
    j["model"]["vocab"]["far"] = serde_json::json!(MAX_VOCAB);
    assert!(unsupported(hf("hf-id-past", &j)).contains("token id 1048576"));
    let mut j = hf_json();
    j["added_tokens"][2]["id"] = serde_json::json!(MAX_VOCAB);
    assert!(unsupported(hf("hf-added-id-past", &j)).contains("token id 1048576"));
}

#[test]
fn hf_merges_count() {
    let mut j = hf_json();
    j["model"]["merges"] =
        serde_json::Value::Array(vec![serde_json::json!(["a", "b"]); MAX_MERGES]);
    let t = hf("hf-merges-at", &j).unwrap();
    assert_eq!(t.encode("ab", false).unwrap(), [257]);
    j["model"]["merges"]
        .as_array_mut()
        .unwrap()
        .push(serde_json::json!(["a", "b"]));
    assert!(unsupported(hf("hf-merges-past", &j)).contains("4194305 merges"));
}

#[test]
fn hf_added_tokens_count() {
    assert_eq!(MAX_ADDED_TOKENS, 65_536);
    let added = |n: usize| {
        serde_json::Value::Array(
            (0..n)
                .map(|i| {
                    serde_json::json!({"id": 259 + i, "content": format!("<x{i}>"), "single_word": false,
                        "lstrip": false, "rstrip": false, "normalized": false, "special": true})
                })
                .collect(),
        )
    };
    let mut j = hf_json();
    j["added_tokens"] = added(MAX_ADDED_TOKENS);
    j["post_processor"] = serde_json::Value::Null;
    let t = hf("hf-added-at", &j).unwrap();
    assert_eq!(t.n_vocab() as usize, 259 + MAX_ADDED_TOKENS);
    assert_eq!(t.encode("<x65535>", false).unwrap(), [259 + 65_535]);
    j["added_tokens"] = added(MAX_ADDED_TOKENS + 1);
    assert!(unsupported(hf("hf-added-past", &j)).contains("65537 added tokens"));
}

/// `text` padded with spaces to exactly `len` bytes.
fn padded(text: &str, len: u64) -> String {
    let mut s = text.to_string();
    s.push_str(&" ".repeat(len as usize - text.len()));
    s
}

#[test]
fn hf_file_sizes() {
    // tokenizer.json: 64 MiB.
    let max = 64 << 20;
    let j = hf_json().to_string();
    let dir = hf_dir("hf-size-at", &[("tokenizer.json", padded(&j, max))]);
    assert!(Tokenizer::from_hf_dir(&dir).is_ok());
    let dir = hf_dir("hf-size-past", &[("tokenizer.json", padded(&j, max + 1))]);
    assert!(unsupported(Tokenizer::from_hf_dir(&dir)).contains("more than 67108864"));
    // tokenizer_config.json: 16 MiB; config.json and generation_config.json: 1 MiB.
    for (file, max, text) in [
        (
            "tokenizer_config.json",
            16u64 << 20,
            r#"{"eos_token": "</s>"}"#,
        ),
        ("config.json", 1 << 20, r#"{"eos_token_id": 3}"#),
        ("generation_config.json", 1 << 20, r#"{"eos_token_id": 3}"#),
    ] {
        let at = hf_dir(
            "hf-cfg-at",
            &[("tokenizer.json", j.clone()), (file, padded(text, max))],
        );
        assert!(
            !Tokenizer::from_hf_dir(&at).unwrap().eog().is_empty(),
            "{file}"
        );
        let past = hf_dir(
            "hf-cfg-past",
            &[("tokenizer.json", j.clone()), (file, padded(text, max + 1))],
        );
        let m = unsupported(Tokenizer::from_hf_dir(&past));
        assert!(
            m.contains(file) && m.contains(&format!("more than {max}")),
            "{m}"
        );
    }
}

#[test]
fn hf_json_nesting() {
    let j = hf_json().to_string();
    let nested = |depth: usize| {
        // The top-level object is level 1; `depth − 1` arrays inside it.
        format!(
            r#"{{"eos_token": "</s>", "x": {}1{}}}"#,
            "[".repeat(depth - 1),
            "]".repeat(depth - 1)
        )
    };
    let at = hf_dir(
        "hf-nest-at",
        &[
            ("tokenizer.json", j.clone()),
            ("tokenizer_config.json", nested(128)),
        ],
    );
    assert!(Tokenizer::from_hf_dir(&at).is_ok());
    let past = hf_dir(
        "hf-nest-past",
        &[
            ("tokenizer.json", j),
            ("tokenizer_config.json", nested(129)),
        ],
    );
    assert!(unsupported(Tokenizer::from_hf_dir(&past)).contains("nesting deeper than 128"));
}
