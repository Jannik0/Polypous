//! Fuzz-style robustness tests (`docs/testing-strategy.md` §1, "Fuzz / robustness"): malformed or
//! hostile GGUF tokenizer metadata and `tokenizer.json` files give a [`TokenizerError`] or a
//! working tokenizer, never a panic; a built tokenizer encodes and decodes random input without
//! panicking (`docs/specs/pipelines.md` §2.3, AGENTS.md "No panics on untrusted input").
//!
//! Deterministic (fixed seeds, own PRNG). The short loops run in CI; the long ones are `#[ignore]`
//! (named `long_fuzz_*`, which the lavapipe job skips):
//! `cargo test --release -p polypous-pipelines --test fuzz -- --ignored`.
//!
//! Panics are caught and become errors (`panic in the tokenizer: …`, pipelines.md §2.3), so a panic
//! anywhere doesn't crash the loop. A panic hook records where each one happened: a panic inside
//! the `tokenizers` crate is the specified handling of input the crate doesn't survive (it is
//! counted and reported); a panic anywhere else (Polypous's code) fails the test.

#![allow(clippy::unwrap_used, clippy::expect_used)] // Test code: a panic is a test failure.

mod common;

use std::path::Path;

use common::{V, bpe, byte_char, hf_json, spm, temp_dir};
use polypous_formats::gguf::GgufFile;
use polypous_pipelines::tokenizer::{Fragment, Tokenizer, TokenizerError};
use polypous_polyp::model::{FimTokens, PreTokenizerEntry, StripAfterSpecial, TokenLists};
use serde_json::{Value, json};

/// SplitMix64.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }

    fn chance(&mut self, percent: u64) -> bool {
        self.next() % 100 < percent
    }

    fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.below(items.len())]
    }

    /// A short random text: ASCII, whitespace, special-token texts, multi-byte characters.
    fn text(&mut self) -> String {
        const PARTS: &[&str] = &[
            "a",
            "b",
            "ab",
            " ",
            "  ",
            "\n",
            "\t",
            "\r\n",
            "<s>",
            "</s>",
            "<|user|>",
            "<tag>",
            "<|eot_id|>",
            "<|end|>",
            "▁",
            "€",
            "日本",
            "😀",
            "\u{0}",
            "\u{FEFF}",
            "'s",
            "123",
            "<0x0A>",
            "x",
            "\u{FFFD}",
            "<",
            "|",
            ">",
        ];
        let n = self.below(12);
        (0..n).map(|_| *self.pick(PARTS)).collect()
    }

    fn string(&mut self) -> String {
        match self.below(6) {
            0 => String::new(),
            1 => "a".repeat(self.below(5000)),
            2 => byte_char(self.next() as u8).to_string(),
            _ => self.text(),
        }
    }
}

/// Exercises a built tokenizer: encodes, splits, encodes fragments, decodes random ids.
fn exercise(t: &Tokenizer, rng: &mut Rng) -> Result<(), String> {
    for _ in 0..4 {
        let text = rng.text();
        let add = rng.chance(50);
        let ids = t.encode(&text, add).map_err(|e| e.to_string())?;
        if let Some(&bad) = ids.iter().find(|&&id| id >= t.n_vocab()) {
            return Err(format!("id {bad} ≥ n_vocab {} for {text:?}", t.n_vocab()));
        }
        let frags = t.split_special(&text).map_err(|e| e.to_string())?;
        let via = t.encode_fragments(&frags, add).map_err(|e| e.to_string())?;
        if via != ids {
            return Err(format!("fragments {via:?} ≠ encode {ids:?} for {text:?}"));
        }
        let plain = [
            Fragment::plain(text.as_str()),
            Fragment::text(text.as_str()),
        ];
        t.encode_fragments(&plain, add).map_err(|e| e.to_string())?;
        let mut d = t.detokenizer();
        let mut s = String::new();
        let random: Vec<u32> = (0..8)
            .map(|_| (rng.next() % (u64::from(t.n_vocab()) + 3)) as u32)
            .collect();
        for &id in ids.iter().chain(&random) {
            s.push_str(d.push(id));
        }
        s.push_str(&d.finish());
        let all: Vec<u32> = ids.iter().chain(&random).copied().collect();
        if s != t.decode(&all) {
            return Err("incremental decoding differs from decode".into());
        }
    }
    Ok(())
}

thread_local! {
    /// Where the panics of this thread happened (file:line) and their messages.
    static PANICS: std::cell::RefCell<Vec<(String, String)>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Whether a panic location is a file of the `tokenizers` crate (either path separator).
fn in_tokenizers_crate(loc: &str) -> bool {
    loc.replace('\\', "/").contains("/tokenizers-")
}

fn install_panic_hook() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let default = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            let loc = info
                .location()
                .map_or_else(String::new, |l| format!("{}:{}", l.file(), l.line()));
            let msg = info
                .payload()
                .downcast_ref::<&str>()
                .map(|s| (*s).to_string())
                .or_else(|| info.payload().downcast_ref::<String>().cloned())
                .unwrap_or_default();
            if in_tokenizers_crate(&loc) {
                PANICS.with(|p| p.borrow_mut().push((loc, msg)));
            } else {
                // Not the crate's: let the default hook print it (and the loop fail).
                PANICS.with(|p| p.borrow_mut().push((loc, msg)));
                default(info);
            }
        }));
    });
}

#[derive(Default)]
struct Tally {
    built: usize,
    refused: usize,
    /// Caught panics inside the `tokenizers` crate (location, message, iteration).
    crate_panics: Vec<String>,
    /// Failures: a panic elsewhere, or a built tokenizer misbehaving.
    panics: Vec<String>,
}

impl Tally {
    fn record(&mut self, what: &str, r: Result<Tokenizer, TokenizerError>, rng: &mut Rng) {
        match r {
            Ok(t) => {
                self.built += 1;
                if let Err(e) = exercise(&t, rng)
                    && !e.contains("panic in the tokenizer")
                {
                    self.panics.push(format!("{what}: {e}"));
                }
            }
            Err(_) => self.refused += 1,
        }
        for (loc, msg) in PANICS.with(|p| std::mem::take(&mut *p.borrow_mut())) {
            if in_tokenizers_crate(&loc) {
                self.crate_panics.push(format!("{what}: {msg} at {loc}"));
            } else {
                self.panics.push(format!("{what}: panic at {loc}: {msg}"));
            }
        }
    }

    fn check(self, name: &str, iterations: usize, seed: u64) {
        eprintln!(
            "{name}: {iterations} iterations, seed {seed:#x}: {} built, {} refused, {} caught panics inside the tokenizers crate, {} failures",
            self.built,
            self.refused,
            self.crate_panics.len(),
            self.panics.len()
        );
        let mut kinds: Vec<String> = self
            .crate_panics
            .iter()
            .map(|p| p.split_once(": ").map_or(p.as_str(), |x| x.1).to_string())
            .collect();
        kinds.sort();
        kinds.dedup();
        for k in kinds.iter().take(10) {
            eprintln!("  caught: {k}");
        }
        for p in self.panics.iter().take(10) {
            eprintln!("  {p}");
        }
        assert!(self.panics.is_empty(), "{} failures", self.panics.len());
    }
}

// ---------------------------------------------------------------------------------------------
// GGUF metadata

const GGUF_KEYS: &[&str] = &[
    "tokenizer.ggml.fim_pre_token_id",
    "tokenizer.ggml.prefix_token_id",
    "tokenizer.ggml.fim_pad_token_id",
    "tokenizer.ggml.fim_sep_token_id",
    "tokenizer.ggml.model",
    "tokenizer.ggml.pre",
    "tokenizer.ggml.tokens",
    "tokenizer.ggml.token_type",
    "tokenizer.ggml.scores",
    "tokenizer.ggml.merges",
    "tokenizer.ggml.bos_token_id",
    "tokenizer.ggml.eos_token_id",
    "tokenizer.ggml.eot_token_id",
    "tokenizer.ggml.eom_token_id",
    "tokenizer.ggml.unknown_token_id",
    "tokenizer.ggml.add_bos_token",
    "tokenizer.ggml.add_eos_token",
    "tokenizer.ggml.add_space_prefix",
    "tokenizer.ggml.metaspace.prepend_scheme",
    "general.name",
];

fn tokens_of(m: &common::Meta) -> Vec<String> {
    match m.0.iter().find(|(k, _)| k == "tokenizer.ggml.tokens") {
        Some((_, V::Strs(t))) => t.clone(),
        _ => Vec::new(),
    }
}

fn random_value(rng: &mut Rng, n: usize) -> V {
    match rng.below(14) {
        0 => V::U32(rng.next() as u32),
        1 => V::I32(*rng.pick(&[-1, 0, 1, 2, n as i32, n as i32 - 1, i32::MAX])),
        2 => V::I64(*rng.pick(&[i64::MIN, -5, 0, 3, n as i64, 1 << 40])),
        3 => V::U8(rng.next() as u8),
        4 => V::F32(*rng.pick(&[f32::NAN, f32::INFINITY, -0.0, 1.5])),
        5 => V::Bool(rng.chance(50)),
        6 => V::Str(
            rng.pick(&[
                "gpt2",
                "llama",
                "bert",
                "",
                "first",
                "always",
                "llama-bpe",
                "qwen2",
                "Phi-3",
                "phi3",
            ])
            .to_string(),
        ),
        7 => V::Strs((0..rng.below(n + 3)).map(|_| rng.string()).collect()),
        8 => V::I32s(
            (0..rng.below(n + 3))
                .map(|_| *rng.pick(&[-7, 0, 1, 2, 3, 4, 5, 6, 7, i32::MIN]))
                .collect(),
        ),
        9 => V::F32s(
            (0..rng.below(n + 3))
                .map(|_| *rng.pick(&[f32::NAN, f32::NEG_INFINITY, 0.0, -1.0, 1e30]))
                .collect(),
        ),
        10 => V::Raw(9, {
            // An array of arrays is malformed for the reader; an empty array of u64 is fine.
            let mut b = 10u32.to_le_bytes().to_vec();
            b.extend_from_slice(&0u64.to_le_bytes());
            b
        }),
        11 => V::Strs(vec![
            rng.pick(&[
                "a b", "Ġ a", "ab", " a", "a  b", "Ġa b", "x y", "▁ a"
            ])
            .to_string();
            rng.below(4)
        ]),
        _ => V::Str(rng.string()),
    }
}

fn mutate_meta(mut m: common::Meta, rng: &mut Rng) -> common::Meta {
    let n = tokens_of(&m).len();
    for _ in 0..1 + rng.below(3) {
        let key = *rng.pick(GGUF_KEYS);
        m = match rng.below(5) {
            0 => m.remove(key),
            1 if key == "tokenizer.ggml.tokens" => {
                let mut t = tokens_of(&m);
                if !t.is_empty() {
                    let i = rng.below(t.len());
                    t[i] = rng.string();
                    if rng.chance(30) {
                        let j = rng.below(t.len());
                        t[j] = t[i].clone();
                    }
                }
                m.set(key, V::Strs(t))
            }
            _ => m.set(key, random_value(rng, n)),
        };
    }
    m
}

/// Token lists of a definition (pipelines.md §2.3.6): texts of the synthetic vocabularies'
/// specials and normal tokens, texts that aren't tokens, duplicates, empty lists.
fn random_lists(rng: &mut Rng) -> TokenLists {
    const TEXTS: &[&str] = &[
        "<s>",
        "</s>",
        "<unk>",
        "<|user|>",
        "<tag>",
        "<|end|>",
        "<|eot_id|>",
        "<|end_of_text|>",
        "<|begin_of_text|>",
        "a",
        "ab",
        "▁ab",
        "Ġa",
        "<nope>",
        "€",
        "<0x0A>",
        " ",
    ];
    let list = |rng: &mut Rng| -> Vec<String> {
        (0..rng.below(5))
            .map(|_| rng.pick(TEXTS).to_string())
            .collect()
    };
    if rng.chance(15) {
        return TokenLists::default();
    }
    // BOS/EOS defaults (§2.3.7) and `pre_tokenizers` (§2.3.8): absent, either bool, entries for
    // the synthetic file's `llama-bpe` and other names, with M3's and adversarial patterns (the
    // splitter bounds every one, §2.3.9).
    const PATTERNS: &[&str] = &[
        common::LLAMA3,
        common::QWEN2,
        common::GPT2,
        r".*[^A-Z]|[A-Z]",
        r"\s+(?!\S)",
        r"(?m)^a|b$|\s+(?!\S)|\S",
        r"[\s\S]",
        r"\p{L}{2,}|\s+(?!\S)|.",
    ];
    let maybe_bool = |rng: &mut Rng| match rng.below(3) {
        0 => None,
        1 => Some(true),
        _ => Some(false),
    };
    let mut pre_tokenizers = std::collections::BTreeMap::new();
    for _ in 0..rng.below(3) {
        let key = rng.pick(&["llama-bpe", "qwen2", "x", ""]).to_string();
        let entry = PreTokenizerEntry {
            pattern: rng.pick(PATTERNS).to_string(),
            ignore_merges: rng.chance(50),
            add_bos: maybe_bool(rng),
        };
        pre_tokenizers.insert(key, entry);
    }
    TokenLists {
        eog_tokens: list(rng),
        fim_tokens: FimTokens {
            pre: list(rng),
            suf: list(rng),
            mid: list(rng),
            pad: list(rng),
            rep: list(rng),
            sep: list(rng),
        },
        strip_after_special: if rng.chance(40) {
            Some(StripAfterSpecial { except: list(rng) })
        } else {
            None
        },
        add_bos: maybe_bool(rng),
        add_eos: maybe_bool(rng),
        pre_tokenizers,
    }
}

fn fuzz_gguf(iterations: usize, seed: u64) {
    install_panic_hook();
    let mut rng = Rng(seed);
    let mut tally = Tally::default();
    let tiny = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/cache/llm-tiny/llama_mha/llama_mha-q4_k_m.gguf");
    // A real tokenizer's metadata: the tiny model's header, metadata and tensor infos with the
    // tensor count set to 0 (a vocabulary-only GGUF; the tensor infos become ignored padding), so
    // that byte mutations land in the metadata.
    let tiny = std::fs::read(&tiny).ok().map(|b| {
        let f = GgufFile::from_bytes(b.clone()).expect("the tiny GGUF opens");
        let mut v = b[..f.data_offset() as usize].to_vec();
        v[8..16].copy_from_slice(&0u64.to_le_bytes());
        GgufFile::from_bytes(v.clone()).expect("the vocabulary-only copy opens");
        v
    });
    if tiny.is_none() {
        eprintln!(
            "the tiny GGUF is not fetched; byte mutations of a real file skipped (python tools/reference/fetch_fixtures.py 'llm-tiny-llama_mha-*')"
        );
    }
    for i in 0..iterations {
        let base = if rng.chance(50) { spm() } else { bpe() };
        let m = mutate_meta(base, &mut rng);
        let mut bytes = m.bytes();
        let what = if rng.chance(25) {
            // Byte-level damage: the GGUF reader must reject it or the tokenizer handle it.
            let source = match (&tiny, rng.chance(50)) {
                (Some(t), true) => t.clone(),
                _ => bytes.clone(),
            };
            bytes = source;
            for _ in 0..1 + rng.below(8) {
                let p = rng.below(bytes.len());
                bytes[p] = rng.next() as u8;
            }
            if rng.chance(20) {
                bytes.truncate(rng.below(bytes.len()));
            }
            format!("gguf iteration {i} (bytes)")
        } else {
            format!("gguf iteration {i}")
        };
        let Ok(file) = GgufFile::from_bytes(bytes) else {
            tally.refused += 1;
            continue;
        };
        let lists = random_lists(&mut rng);
        tally.record(
            &what,
            Tokenizer::from_gguf_with_lists(&file, &lists),
            &mut rng,
        );
    }
    tally.check("gguf metadata", iterations, seed);
}

// ---------------------------------------------------------------------------------------------
// tokenizer.json

fn random_json(rng: &mut Rng) -> Value {
    match rng.below(10) {
        0 => Value::Null,
        1 => json!(rng.chance(50)),
        2 => json!(rng.next() as i64),
        3 => json!(-1),
        4 => json!(1.5),
        5 => json!(rng.string()),
        6 => json!([]),
        7 => json!({}),
        8 => json!([["a", "b"], "a b", 7]),
        _ => {
            json!({"type": rng.pick(&["BPE", "ByteLevel", "Sequence", "Metaspace", "WordPiece", "Unigram", "Replace", "Strip", "NFC", "Prepend", "TemplateProcessing", "Split"])})
        }
    }
}

const DECODERS: &[&str] = &[
    r#"{"type": "ByteLevel"}"#,
    r#"{"type": "Sequence", "decoders": [{"type": "Replace", "pattern": {"String": "▁"}, "content": " "}, {"type": "ByteFallback"}, {"type": "Fuse"}]}"#,
    r#"{"type": "Sequence", "decoders": [{"type": "Replace", "pattern": {"String": "▁"}, "content": " "}, {"type": "ByteFallback"}, {"type": "Fuse"}, {"type": "Strip", "content": " ", "start": 18446744073709551615, "stop": 0}]}"#,
    r#"{"type": "Sequence", "decoders": []}"#,
    r#"{"type": "Sequence"}"#,
];

const PRE_TOKENIZERS: &[&str] = &[
    r#"{"type": "Metaspace", "replacement": "▁", "prepend_scheme": "first", "split": false}"#,
    r#"{"type": "Sequence", "pretokenizers": [{"type": "Split", "pattern": {"Regex": "(?i:'s|'t)|\\p{L}+|\\s+"}, "behavior": "Isolated", "invert": false}, {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false}]}"#,
    r#"{"type": "Split", "pattern": {"Regex": "(((((a*)*)*)*)*)b"}, "behavior": "Isolated", "invert": false}"#,
    r#"{"type": "Split", "pattern": {"Regex": "("}, "behavior": "Isolated", "invert": false}"#,
    r#"{"type": "Split", "pattern": {"String": ""}, "behavior": "Removed", "invert": true}"#,
    r#"{"type": "Metaspace", "replacement": "", "prepend_scheme": "always", "split": true}"#,
    // §2.3.2 and §2.3.9: the construct, a pattern outside the language, a non-Isolated or
    // inverted regex split, `ByteLevel` with its regex, an unlisted pre-tokenizer, a quadratic
    // pattern (the scan budget stops it).
    r#"{"type": "Sequence", "pretokenizers": [{"type": "Split", "pattern": {"Regex": "'s|'t| ?\\p{L}+|\\s+(?!\\S)|\\s+"}, "behavior": "Isolated", "invert": false}, {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false}]}"#,
    r#"{"type": "Split", "pattern": {"Regex": "a(?=b)"}, "behavior": "Isolated", "invert": false}"#,
    r#"{"type": "Split", "pattern": {"Regex": "\\p{L}+"}, "behavior": "Removed", "invert": false}"#,
    r#"{"type": "Split", "pattern": {"Regex": "\\p{L}+"}, "behavior": "Isolated", "invert": true}"#,
    r#"{"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true}"#,
    r#"{"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true}"#,
    r#"{"type": "Whitespace"}"#,
    r#"{"type": "Split", "pattern": {"Regex": ".*[^A-Z]|[A-Z]"}, "behavior": "Isolated", "invert": false}"#,
];

const NORMALIZERS: &[&str] = &[
    "null",
    r#"{"type": "NFC"}"#,
    r#"{"type": "Prepend", "prepend": "▁"}"#,
    r#"{"type": "Sequence", "normalizers": [{"type": "Prepend", "prepend": "▁"}, {"type": "Replace", "pattern": {"String": " "}, "content": "▁"}]}"#,
    r#"{"type": "Replace", "pattern": {"Regex": "("}, "content": ""}"#,
];

/// Sets `path` (object keys, or array indices as numbers) to `v` if every parent exists and has
/// the right type; otherwise does nothing.
fn put(j: &mut Value, path: &[&str], v: Value) {
    let Some((last, parents)) = path.split_last() else {
        return;
    };
    let mut cur = j;
    for p in parents {
        let next = match p.parse::<usize>() {
            Ok(i) => cur.get_mut(i),
            Err(_) => cur.get_mut(*p),
        };
        let Some(next) = next else { return };
        cur = next;
    }
    match (cur, last.parse::<usize>()) {
        (Value::Array(a), Ok(i)) if i < a.len() => a[i] = v,
        (Value::Object(o), Err(_)) => {
            o.insert((*last).to_string(), v);
        }
        _ => {}
    }
}

fn mutate_hf(rng: &mut Rng) -> Value {
    let mut j = hf_json();
    // Half of the iterations change one thing, so that more files build and get exercised.
    let n = if rng.chance(50) { 1 } else { 1 + rng.below(4) };
    for _ in 0..n {
        match rng.below(12) {
            0 => put(
                &mut j,
                &["decoder"],
                serde_json::from_str(rng.pick(DECODERS)).unwrap(),
            ),
            1 => put(
                &mut j,
                &["pre_tokenizer"],
                serde_json::from_str(rng.pick(PRE_TOKENIZERS)).unwrap(),
            ),
            2 => put(
                &mut j,
                &["normalizer"],
                serde_json::from_str(rng.pick(NORMALIZERS)).unwrap(),
            ),
            3 => {
                let k = rng.string();
                let v = random_json(rng);
                put(&mut j, &["model", "vocab", &k], v);
            }
            4 => put(
                &mut j,
                &["model", "merges"],
                json!([[rng.string(), rng.string()], "a b", ["Ġ", "a"]]),
            ),
            5 => {
                let i = rng.below(3);
                let f = *rng.pick(&[
                    "id",
                    "content",
                    "special",
                    "lstrip",
                    "rstrip",
                    "single_word",
                    "normalized",
                ]);
                let v = random_json(rng);
                put(&mut j, &["added_tokens", &i.to_string(), f], v);
            }
            6 => {
                if let Some(a) = j["added_tokens"].as_array_mut() {
                    a.push(json!({"id": 262, "content": rng.string(), "single_word": rng.chance(50), "lstrip": rng.chance(50),
                    "rstrip": rng.chance(50), "normalized": rng.chance(50), "special": rng.chance(50)}));
                }
            }
            7 => {
                let f = *rng.pick(&[
                    "byte_fallback",
                    "fuse_unk",
                    "ignore_merges",
                    "unk_token",
                    "dropout",
                    "continuing_subword_prefix",
                    "end_of_word_suffix",
                ]);
                let v = random_json(rng);
                put(&mut j, &["model", f], v);
            }
            8 => put(&mut j, &["post_processor"], random_json(rng)),
            9 => {
                let k = *rng.pick(&[
                    "model",
                    "added_tokens",
                    "decoder",
                    "pre_tokenizer",
                    "normalizer",
                    "truncation",
                    "padding",
                ]);
                let v = random_json(rng);
                put(&mut j, &[k], v);
            }
            10 => put(&mut j, &["model", "unk_token"], json!(rng.string())),
            _ => {
                let id = rng.next() % 300;
                let k = rng.string();
                put(&mut j, &["model", "vocab", &k], json!(id));
            }
        }
    }
    j
}

fn fuzz_hf(iterations: usize, seed: u64) {
    install_panic_hook();
    let mut rng = Rng(seed);
    let mut tally = Tally::default();
    let dir = temp_dir("fuzz-hf");
    for i in 0..iterations {
        let j = mutate_hf(&mut rng);
        let mut text = j.to_string().into_bytes();
        if rng.chance(20) {
            for _ in 0..1 + rng.below(6) {
                let p = rng.below(text.len());
                text[p] = *rng.pick(b"{}[]\",:0a\\ \xff");
            }
        }
        if rng.chance(5) {
            text.truncate(rng.below(text.len()));
        }
        std::fs::write(dir.join("tokenizer.json"), &text).unwrap();
        let cfg = match rng.below(6) {
            0 => r#"{"bos_token": "<s>", "eos_token": "</s>"}"#.to_string(),
            1 => format!(
                r#"{{"bos_token": {}, "eos_token": {{"content": "{}"}}}}"#,
                random_json(&mut rng),
                rng.text().escape_default()
            ),
            2 => "{\"a\":".to_string(),
            _ => String::new(),
        };
        let _ = std::fs::remove_file(dir.join("tokenizer_config.json"));
        if !cfg.is_empty() {
            std::fs::write(dir.join("tokenizer_config.json"), cfg).unwrap();
        }
        let _ = std::fs::remove_file(dir.join("generation_config.json"));
        if rng.chance(30) {
            std::fs::write(
                dir.join("generation_config.json"),
                format!(r#"{{"eos_token_id": {}}}"#, random_json(&mut rng)),
            )
            .unwrap();
        }
        tally.record(
            &format!("hf iteration {i}"),
            Tokenizer::from_hf_dir(&dir),
            &mut rng,
        );
    }
    tally.check("tokenizer.json", iterations, seed);
}

#[test]
fn gguf_metadata_short() {
    fuzz_gguf(2_000, 0x7E57_0148);
}

#[test]
fn tokenizer_json_short() {
    fuzz_hf(1_000, 0x7E57_0149);
}

#[test]
#[ignore = "long fuzz run"]
fn long_fuzz_gguf_metadata() {
    fuzz_gguf(100_000, 0x10_0148);
}

#[test]
#[ignore = "long fuzz run"]
fn long_fuzz_tokenizer_json() {
    fuzz_hf(30_000, 0x10_0149);
}
