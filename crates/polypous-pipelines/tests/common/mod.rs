//! Test helpers: a metadata-only GGUF writer, small synthetic vocabularies, HF directories.

#![allow(dead_code)]

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use polypous_formats::gguf::GgufFile;
use polypous_pipelines::tokenizer::{Tokenizer, TokenizerError};
use polypous_polyp::model::{FimTokens, PreTokenizerEntry, StripAfterSpecial, TokenLists};

/// `LLAMA3` of pipelines.md §2.3.8 (Llama 3's and the tiny models' `tokenizer.json` pattern).
pub const LLAMA3: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
/// `QWEN2` of pipelines.md §2.3.8.
pub const QWEN2: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
/// `tokenizers`' GPT-2 `ByteLevel` pattern (its `use_regex: true` split).
pub const GPT2: &str =
    r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";

/// `llama.polyp`'s `pre_tokenizers` (pipelines.md §2.3.8): `llama-bpe`, `llama3`, `llama-v3`.
pub fn llama_pre() -> BTreeMap<String, PreTokenizerEntry> {
    ["llama-bpe", "llama3", "llama-v3"]
        .into_iter()
        .map(|k| {
            (
                k.to_string(),
                PreTokenizerEntry {
                    pattern: LLAMA3.to_string(),
                    ignore_merges: true,
                    add_bos: None,
                },
            )
        })
        .collect()
}

/// `qwen2.polyp`'s `pre_tokenizers`: `qwen2`.
pub fn qwen2_pre() -> BTreeMap<String, PreTokenizerEntry> {
    BTreeMap::from([(
        "qwen2".to_string(),
        PreTokenizerEntry {
            pattern: QWEN2.to_string(),
            ignore_merges: false,
            add_bos: None,
        },
    )])
}

/// Only the BOS/EOS defaults and `pre_tokenizers` of `llama.polyp` (no token lists).
pub fn llama_defaults() -> TokenLists {
    TokenLists {
        add_bos: Some(true),
        add_eos: Some(false),
        pre_tokenizers: llama_pre(),
        ..TokenLists::default()
    }
}

fn texts(t: &[&str]) -> Vec<String> {
    t.iter().map(|s| s.to_string()).collect()
}

/// `llama.polyp`'s nine EOG texts (pipelines.md §2.3.6), BOS/EOS defaults (§2.3.7) and
/// `pre_tokenizers` (§2.3.8), and llama.cpp's FIM lists at the reference commit.
pub fn llama_lists() -> TokenLists {
    TokenLists {
        eog_tokens: texts(&[
            "<|eot_id|>",
            "<|eom_id|>",
            "<|im_end|>",
            "<|end|>",
            "<end_of_turn>",
            "<|endoftext|>",
            "<|end_of_text|>",
            "</s>",
            "<eos>",
        ]),
        fim_tokens: FimTokens {
            pre: texts(&["<|fim_prefix|>", "<fim-prefix>", "<fim_prefix>", "<PRE>"]),
            suf: texts(&["<|fim_suffix|>", "<fim-suffix>", "<fim_suffix>", "<SUF>"]),
            mid: texts(&["<|fim_middle|>", "<fim-middle>", "<fim_middle>", "<MID>"]),
            pad: texts(&["<|fim_pad|>", "<fim-pad>", "<fim_pad>", "<PAD>", "[PAD]"]),
            rep: texts(&[
                "<|fim_repo|>",
                "<|repo_name|>",
                "<fim-repo>",
                "<REPO>",
                "<reponame>",
            ]),
            sep: texts(&["<|file_sep|>", "<|plamo:file_separator|>"]),
        },
        strip_after_special: None,
        add_bos: Some(true),
        add_eos: Some(false),
        pre_tokenizers: llama_pre(),
    }
}

/// `phi3.polyp`'s strip: every special token except `<unk>`, `<s>`, `<|endoftext|>`.
pub fn phi3_strip() -> Option<StripAfterSpecial> {
    Some(StripAfterSpecial {
        except: texts(&["<unk>", "<s>", "<|endoftext|>"]),
    })
}

/// A GGUF metadata value.
#[derive(Debug, Clone)]
pub enum V {
    U8(u8),
    U32(u32),
    I32(i32),
    I64(i64),
    F32(f32),
    Bool(bool),
    Str(String),
    Strs(Vec<String>),
    I32s(Vec<i32>),
    F32s(Vec<f32>),
    /// Any value: its type id and encoded bytes.
    Raw(u32, Vec<u8>),
}

pub fn s(x: &str) -> V {
    V::Str(x.to_string())
}

pub fn strs<S: AsRef<str>>(x: &[S]) -> V {
    V::Strs(x.iter().map(|s| s.as_ref().to_string()).collect())
}

fn string(out: &mut Vec<u8>, s: &[u8]) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s);
}

impl V {
    fn encode(&self, out: &mut Vec<u8>) {
        let ty = |out: &mut Vec<u8>, t: u32| out.extend_from_slice(&t.to_le_bytes());
        let arr = |out: &mut Vec<u8>, et: u32, n: usize| {
            ty(out, 9);
            out.extend_from_slice(&et.to_le_bytes());
            out.extend_from_slice(&(n as u64).to_le_bytes());
        };
        match self {
            V::U8(v) => {
                ty(out, 0);
                out.push(*v);
            }
            V::U32(v) => {
                ty(out, 4);
                out.extend_from_slice(&v.to_le_bytes());
            }
            V::I32(v) => {
                ty(out, 5);
                out.extend_from_slice(&v.to_le_bytes());
            }
            V::I64(v) => {
                ty(out, 11);
                out.extend_from_slice(&v.to_le_bytes());
            }
            V::F32(v) => {
                ty(out, 6);
                out.extend_from_slice(&v.to_le_bytes());
            }
            V::Bool(v) => {
                ty(out, 7);
                out.push(u8::from(*v));
            }
            V::Str(v) => {
                ty(out, 8);
                string(out, v.as_bytes());
            }
            V::Strs(v) => {
                arr(out, 8, v.len());
                for x in v {
                    string(out, x.as_bytes());
                }
            }
            V::I32s(v) => {
                arr(out, 5, v.len());
                for x in v {
                    out.extend_from_slice(&x.to_le_bytes());
                }
            }
            V::F32s(v) => {
                arr(out, 6, v.len());
                for x in v {
                    out.extend_from_slice(&x.to_le_bytes());
                }
            }
            V::Raw(t, bytes) => {
                ty(out, *t);
                out.extend_from_slice(bytes);
            }
        }
    }
}

/// A GGUF v3 file with this metadata and no tensors.
pub fn gguf_bytes(kvs: &[(String, V)]) -> Vec<u8> {
    let mut out = b"GGUF".to_vec();
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes());
    out.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
    for (k, v) in kvs {
        string(&mut out, k.as_bytes());
        v.encode(&mut out);
    }
    out
}

/// Metadata as an editable list.
#[derive(Debug, Clone, Default)]
pub struct Meta(pub Vec<(String, V)>);

impl Meta {
    pub fn set(mut self, key: &str, v: V) -> Meta {
        self.0.retain(|(k, _)| k != key);
        self.0.push((key.to_string(), v));
        self
    }

    pub fn remove(mut self, key: &str) -> Meta {
        self.0.retain(|(k, _)| k != key);
        self
    }

    pub fn bytes(&self) -> Vec<u8> {
        gguf_bytes(&self.0)
    }

    /// Built with [`llama_lists`], the lists of `llama.polyp` plus llama.cpp's FIM lists.
    pub fn build(&self) -> Result<Tokenizer, TokenizerError> {
        self.build_with(&llama_lists())
    }

    pub fn build_with(&self, lists: &TokenLists) -> Result<Tokenizer, TokenizerError> {
        let file = GgufFile::from_bytes(self.bytes()).expect("a valid GGUF file");
        Tokenizer::from_gguf_with_lists(&file, lists)
    }

    /// Built without token lists: the metadata's EOG ids and token types only (with
    /// `llama.polyp`'s BOS/EOS defaults and `pre_tokenizers`, which every file needs that lacks the
    /// keys or is byte-level BPE (`gpt2`)).
    pub fn build_bare(&self) -> Result<Tokenizer, TokenizerError> {
        self.build_with(&llama_defaults())
    }

    /// Built with no definition data at all ([`Tokenizer::from_gguf`]).
    pub fn build_without_definition(&self) -> Result<Tokenizer, TokenizerError> {
        let file = GgufFile::from_bytes(self.bytes()).expect("a valid GGUF file");
        Tokenizer::from_gguf(&file)
    }
}

/// A small SentencePiece-style (`llama`) vocabulary: `<unk>`, `<s>`, `</s>`, byte tokens for
/// `\n` and the three bytes of `€`, `▁`, letters, a few merged tokens, a control token
/// `<|user|>` and a user-defined token `<tag>`.
pub fn spm() -> Meta {
    // (text, type, score)
    let toks: Vec<(&str, i32, f32)> = vec![
        ("<unk>", 2, 0.0),
        ("<s>", 3, 0.0),
        ("</s>", 3, 0.0),
        ("<0x0A>", 6, 0.0),
        ("<0xE2>", 6, 0.0),
        ("<0x82>", 6, 0.0),
        ("<0xAC>", 6, 0.0),
        ("▁", 1, -1.0),
        ("a", 1, -2.0),
        ("b", 1, -3.0),
        ("c", 1, -4.0),
        ("▁a", 1, -1.5),
        ("ab", 1, -1.2),
        ("▁ab", 1, -1.1),
        ("bc", 1, -5.0),
        ("<|user|>", 3, 0.0),
        ("<tag>", 4, 0.0),
        ("<|end|>", 4, 0.0),
    ];
    Meta::default()
        .set("general.name", s("Synthetic"))
        .set("tokenizer.ggml.model", s("llama"))
        .set(
            "tokenizer.ggml.tokens",
            V::Strs(toks.iter().map(|t| t.0.to_string()).collect()),
        )
        .set(
            "tokenizer.ggml.token_type",
            V::I32s(toks.iter().map(|t| t.1).collect()),
        )
        .set(
            "tokenizer.ggml.scores",
            V::F32s(toks.iter().map(|t| t.2).collect()),
        )
        .set("tokenizer.ggml.bos_token_id", V::U32(1))
        .set("tokenizer.ggml.eos_token_id", V::U32(2))
        .set("tokenizer.ggml.unknown_token_id", V::U32(0))
}

/// The id of `text` in [`spm`].
pub fn spm_id(text: &str) -> u32 {
    let Some(V::Strs(t)) = spm()
        .0
        .iter()
        .find(|(k, _)| k == "tokenizer.ggml.tokens")
        .map(|(_, v)| v.clone())
    else {
        unreachable!()
    };
    t.iter().position(|x| x == text).expect("token") as u32
}

/// The byte-level BPE byte-to-character table.
pub fn byte_char(b: u8) -> char {
    let printable = |b: u32| {
        (0x21..=0x7E).contains(&b) || (0xA1..=0xAC).contains(&b) || (0xAE..=0xFF).contains(&b)
    };
    let b = u32::from(b);
    if printable(b) {
        return char::from_u32(b).expect("char");
    }
    let n = (0..b).filter(|&x| !printable(x)).count() as u32;
    char::from_u32(256 + n).expect("char")
}

/// A small byte-level BPE (`gpt2`) vocabulary: the 256 byte characters (ids 0–255), `Ġa`, `ab`,
/// `Ġab`, `<|begin_of_text|>` (control), `<|end_of_text|>` (control), `<|eot_id|>` (normal type,
/// EOG by name), `<tag>` (user-defined); merges `Ġ a`, `a b`, `Ġa b`.
pub fn bpe() -> Meta {
    let mut toks: Vec<String> = (0..=255u8).map(|b| byte_char(b).to_string()).collect();
    let mut types = vec![1i32; 256];
    for (t, ty) in [
        ("Ġa", 1),
        ("ab", 1),
        ("Ġab", 1),
        ("<|begin_of_text|>", 3),
        ("<|end_of_text|>", 3),
        ("<|eot_id|>", 1),
        ("<tag>", 4),
    ] {
        toks.push(t.to_string());
        types.push(ty);
    }
    Meta::default()
        .set("tokenizer.ggml.model", s("gpt2"))
        .set("tokenizer.ggml.pre", s("llama-bpe"))
        .set("tokenizer.ggml.tokens", V::Strs(toks))
        .set("tokenizer.ggml.token_type", V::I32s(types))
        .set("tokenizer.ggml.merges", strs(&["Ġ a", "a b", "Ġa b"]))
        .set("tokenizer.ggml.bos_token_id", V::U32(259))
        .set("tokenizer.ggml.eos_token_id", V::U32(260))
}

/// A fresh directory under the target's temp dir.
pub fn temp_dir(name: &str) -> PathBuf {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("pipelines-{name}-{}-{n}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create a temp dir");
    dir
}

/// A byte-level `tokenizer.json` with the 256 byte characters, `Ġa`, `ab`, `Ġab` and added tokens
/// `<s>` (special, 259), `</s>` (special, 260), `<tag>` (not special, 261), and a post-processor
/// that adds `<s>`.
pub fn hf_json() -> serde_json::Value {
    let mut vocab = serde_json::Map::new();
    for b in 0..=255u8 {
        vocab.insert(byte_char(b).to_string(), serde_json::json!(b));
    }
    vocab.insert("Ġa".into(), serde_json::json!(256));
    vocab.insert("ab".into(), serde_json::json!(257));
    vocab.insert("Ġab".into(), serde_json::json!(258));
    serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [
            {"id": 259, "content": "<s>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 260, "content": "</s>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 261, "content": "<tag>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false}
        ],
        "normalizer": null,
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": GPT2}, "behavior": "Isolated", "invert": false},
            {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false}
        ]},
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [{"SpecialToken": {"id": "<s>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}],
            "pair": [{"Sequence": {"id": "A", "type_id": 0}}, {"Sequence": {"id": "B", "type_id": 1}}],
            "special_tokens": {"<s>": {"id": "<s>", "ids": [259], "tokens": ["<s>"]}}
        },
        "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
        "model": {
            "type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null,
            "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false, "ignore_merges": false,
            "vocab": vocab,
            "merges": [["Ġ", "a"], ["a", "b"], ["Ġa", "b"]]
        }
    })
}

/// Writes an HF directory with these files (name, contents).
pub fn hf_dir(name: &str, files: &[(&str, String)]) -> PathBuf {
    let dir = temp_dir(name);
    for (f, text) in files {
        std::fs::write(dir.join(f), text).expect("write");
    }
    dir
}

pub fn hf_default(name: &str) -> PathBuf {
    hf_dir(
        name,
        &[
            ("tokenizer.json", hf_json().to_string()),
            (
                "tokenizer_config.json",
                r#"{"bos_token": "<s>", "eos_token": {"content": "</s>"}}"#.to_string(),
            ),
        ],
    )
}
