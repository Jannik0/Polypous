//! Shared helpers of the integration tests: minimal definitions, synthetic model sources and
//! diagnostic queries.

#![allow(dead_code)]
#![allow(clippy::unwrap_used, clippy::expect_used)] // Test code: a panic is a test failure.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use polypous_formats::safetensors::{Dtype, WriteTensor, write_file};
use polypous_polyp::diag::{Code, Diagnostics};
use polypous_polyp::hyper::LoadValues;
use polypous_polyp::polyp::Polyp;
use polypous_polyp::source::SourceFormat;
use polypous_polyp::validate::{self, Report, ValidateOptions};
use serde_json::{Value, json};

/// A minimal valid definition: one `graph` task with one linear layer whose size comes from
/// `config.json`'s `hidden_size`.
pub fn def() -> Value {
    json!({
        "format": "polypous.polyp", "format_version": 1,
        "id": "test.min", "version": "1.0.0", "name": "Minimal",
        "requires": { "polypous": ">=0.0.0", "opsets": { "core": 1, "nn": 1 } },
        "match": [ { "source": "hf", "config": { "model_type": "tiny" } } ],
        "hyperparameters": {
            "hidden": { "type": "int", "from": { "hf": "hidden_size" } }
        },
        "graphs": { "g": {
            "format": "polypous.graph", "format_version": 1, "opsets": { "core": 1, "nn": 1 },
            "dims": { "batch": {} },
            "inputs": [ { "name": "x", "dtype": "float", "shape": ["batch", "${hidden}"] } ],
            "outputs": [ { "name": "y", "value": "fc" } ],
            "params": [ { "name": "fc.weight", "dtype": "float", "shape": ["${hidden}", "${hidden}"] } ],
            "nodes": [ { "id": "fc", "op": "nn.linear", "inputs": { "x": "x" }, "params": { "weight": "fc.weight" } } ]
        } },
        "weights": { "g": { "rules": [ { "param": "fc.weight", "hf": "w" } ] } },
        "pipeline": { "task": "graph", "graph": "g" }
    })
}

/// A minimal `text-generation` definition: embedding, one attention with a KV cache, output
/// projection; vocabulary and sizes from `config.json` and the tensors.
pub fn text_def() -> Value {
    json!({
        "format": "polypous.polyp", "format_version": 1,
        "id": "test.lm", "version": "1.0.0", "name": "Tiny LM",
        "requires": { "polypous": ">=0.0.0", "opsets": { "core": 1, "nn": 1, "transformer": 1 } },
        "match": [ { "source": "hf", "config": { "model_type": "tinylm" } } ],
        "hyperparameters": {
            "vocab": { "type": "int", "expr": "tensor_dim('embed', 0)" },
            "max_ctx": { "type": "int", "from": { "hf": "max_position_embeddings" }, "default": 64 }
        },
        "graphs": { "decoder": {
            "format": "polypous.graph", "format_version": 1,
            "opsets": { "core": 1, "nn": 1, "transformer": 1 },
            "dims": { "batch": { "max": 1 }, "seq": {}, "ctx": {} },
            "inputs": [
                { "name": "tokens", "dtype": "${@load.index_dtype}", "shape": ["batch", "seq"] },
                { "name": "past", "dtype": "${@load.index_dtype}", "shape": [1] }
            ],
            "outputs": [ { "name": "logits", "value": "head" } ],
            "params": [
                { "name": "embed.weight", "dtype": "float", "shape": ["${vocab}", 8] },
                { "name": "head.weight", "dtype": "float", "shape": ["${vocab}", 8] }
            ],
            "state": [
                { "name": "k", "dtype": "${@load.kv_cache_dtype}", "shape": ["batch", 2, "ctx", 4] },
                { "name": "v", "dtype": "${@load.kv_cache_dtype}", "shape": ["batch", 2, "ctx", 4] }
            ],
            "nodes": [
                { "id": "embed", "op": "nn.embedding", "inputs": { "ids": "tokens" }, "params": { "weight": "embed.weight" } },
                { "id": "heads", "op": "core.reshape", "inputs": { "x": "embed" }, "attrs": { "shape": ["batch", "seq", 2, 4] } },
                { "id": "qkv", "op": "core.transpose", "inputs": { "x": "heads" }, "attrs": { "dim0": 1, "dim1": 2 } },
                { "id": "attn", "op": "transformer.attention",
                  "inputs": { "q": "qkv", "k": "qkv", "v": "qkv", "k_cache": "k", "v_cache": "v", "past": "past" },
                  "attrs": { "mask": "causal" } },
                { "id": "back", "op": "core.transpose", "inputs": { "x": "attn" }, "attrs": { "dim0": 1, "dim1": 2 } },
                { "id": "merged", "op": "core.reshape", "inputs": { "x": "back" }, "attrs": { "shape": ["batch", "seq", 8] } },
                { "id": "head", "op": "nn.linear", "inputs": { "x": "merged" }, "params": { "weight": "head.weight" } }
            ],
            "state_updates": { "k": "attn:k_cache", "v": "attn:v_cache" }
        } },
        "weights": { "decoder": { "rules": [
            { "param": "embed.weight", "hf": "embed" },
            { "param": "head.weight", "hf": "head" }
        ] } },
        "pipeline": {
            "task": "text-generation", "graph": "decoder",
            "io": { "tokens": "tokens", "past": "past", "logits": "logits" },
            "context": { "dim": "ctx", "limit": "${max_ctx}", "default": "${min(max_ctx, 32)}" },
            "components": {
                "tokenizer": { "kind": "auto" },
                "chat_template": { "kind": "from_model", "fallback": { "template": "{% for m in messages %}{{ m['content'] }}{% endfor %}" } },
                "sampler": { "kind": "greedy" }
            },
            "defaults": { "temperature": 0, "top_k": 1 }
        }
    })
}

/// Sets the value at an RFC 6901 pointer (creating object members).
pub fn set(v: &mut Value, pointer: &str, new: Value) {
    let (parent, last) = pointer.rsplit_once('/').expect("a pointer");
    let target = if parent.is_empty() {
        &mut *v
    } else {
        v.pointer_mut(parent)
            .unwrap_or_else(|| panic!("no {parent}"))
    };
    match target {
        Value::Object(m) => {
            m.insert(last.replace("~1", "/").replace("~0", "~"), new);
        }
        Value::Array(a) => {
            let i: usize = last.parse().expect("an index");
            if i == a.len() {
                a.push(new);
            } else {
                a[i] = new;
            }
        }
        _ => panic!("not a container at {parent}"),
    }
}

/// Removes the value at a pointer.
pub fn remove(v: &mut Value, pointer: &str) {
    let (parent, last) = pointer.rsplit_once('/').expect("a pointer");
    match v.pointer_mut(parent).expect("parent") {
        Value::Object(m) => {
            m.remove(last);
        }
        Value::Array(a) => {
            a.remove(last.parse::<usize>().expect("an index"));
        }
        _ => panic!("not a container"),
    }
}

/// Statically validates a definition.
pub fn parse(v: &Value) -> Diagnostics {
    Polyp::parse(v.to_string().as_bytes()).diagnostics
}

/// Every `(code, pointer)` of the diagnostics.
pub fn codes(d: &Diagnostics) -> Vec<(String, String)> {
    d.items
        .iter()
        .map(|x| (x.code.as_str().to_string(), x.pointer.clone()))
        .collect()
}

/// Asserts that `d` has `code` at `pointer` (a prefix match with `*` at the end).
#[track_caller]
pub fn assert_code(d: &Diagnostics, code: &str, pointer: &str) {
    let found = d.items.iter().any(|x| {
        x.code.as_str() == code
            && match pointer.strip_suffix('*') {
                Some(prefix) => x.pointer.starts_with(prefix),
                None => x.pointer == pointer,
            }
    });
    assert!(found, "expected {code} at {pointer}, got:\n{d}");
}

/// Asserts that `d` has no errors.
#[track_caller]
pub fn assert_valid(d: &Diagnostics) {
    assert!(!d.has_errors(), "expected no errors, got:\n{d}");
}

/// A new, empty directory for one call. The name gets the process id and a per-process counter,
/// so tests that run at the same time (the short and the long fuzz run with `--include-ignored`)
/// never share or delete each other's directory.
pub fn temp_dir(name: &str) -> PathBuf {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("polyp-{name}-{}-{n}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create a temp dir");
    dir
}

/// An F32 tensor of zeros.
pub struct F32 {
    pub shape: Vec<usize>,
    pub data: Vec<u8>,
}

pub fn zeros(shape: &[usize]) -> F32 {
    let n: usize = shape.iter().product();
    F32 {
        shape: shape.to_vec(),
        data: vec![0; n * 4],
    }
}

/// Writes an HF directory: `config.json`, `model.safetensors` with the tensors, and optionally a
/// `tokenizer.json` with `vocab` ids.
pub fn hf_dir(name: &str, config: Value, tensors: &[(&str, F32)], vocab: Option<usize>) -> PathBuf {
    let dir = temp_dir(name);
    std::fs::write(dir.join("config.json"), config.to_string()).expect("config");
    let list: Vec<(&str, WriteTensor<'_>)> = tensors
        .iter()
        .map(|(n, t)| {
            (
                *n,
                WriteTensor::new(Dtype::F32, &t.shape, &t.data).expect("tensor"),
            )
        })
        .collect();
    write_file(dir.join("model.safetensors"), list, &BTreeMap::new()).expect("safetensors");
    if let Some(n) = vocab {
        let v: serde_json::Map<String, Value> =
            (0..n).map(|i| (format!("t{i}"), json!(i))).collect();
        let tok = json!({ "version": "1.0", "added_tokens": [], "model": { "type": "BPE", "vocab": v, "merges": [] } });
        std::fs::write(dir.join("tokenizer.json"), tok.to_string()).expect("tokenizer");
    }
    dir
}

/// The minimal model for [`def`]: `hidden_size` 4 and `w` `[4, 4]`.
pub fn tiny_hf(name: &str) -> PathBuf {
    hf_dir(
        name,
        json!({ "model_type": "tiny", "hidden_size": 4 }),
        &[("w", zeros(&[4, 4]))],
        None,
    )
}

/// The model for [`text_def`]: 16 token ids, `embed` and `head` `[16, 8]`.
pub fn tiny_lm(name: &str) -> PathBuf {
    hf_dir(
        name,
        json!({ "model_type": "tinylm", "max_position_embeddings": 64 }),
        &[("embed", zeros(&[16, 8])), ("head", zeros(&[16, 8]))],
        Some(16),
    )
}

/// Validates a definition against a model.
pub fn with_model(v: &Value, model: &Path) -> Report {
    with_model_format(v, model, SourceFormat::Auto)
}

/// Validates a definition against a model read as `format`.
pub fn with_model_format(v: &Value, model: &Path, format: SourceFormat) -> Report {
    validate::validate(
        v.to_string().as_bytes(),
        &ValidateOptions {
            weights: Some((model.to_path_buf(), format)),
            load: LoadValues::default(),
        },
        None,
    )
    .expect("the model source opens")
}

/// A small GGUF fixture of `fixtures/small/gguf/`.
pub fn gguf_fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!("../../fixtures/small/gguf/{name}.gguf"))
}

/// Whether `d` has a diagnostic with `code`.
pub fn has(d: &Diagnostics, code: Code) -> bool {
    d.has(code)
}

/// A GGUF metadata value for [`gguf_file`].
pub enum GgufKv {
    /// `STRING`.
    Str(String),
    /// `UINT32`.
    U32(u32),
    /// `ARRAY` of `STRING`.
    StrArr(Vec<String>),
    /// `ARRAY` of `UINT32`.
    U32Arr(Vec<u32>),
    /// `ARRAY` of `FLOAT32`.
    F32Arr(Vec<f32>),
}

/// A GGUF v3 file with `kvs` as its metadata and no tensors (formats.md §2), in a new temp dir.
pub fn gguf_file(name: &str, kvs: &[(&str, GgufKv)]) -> PathBuf {
    fn string(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }
    let mut b = Vec::new();
    b.extend_from_slice(b"GGUF");
    b.extend_from_slice(&3u32.to_le_bytes());
    b.extend_from_slice(&0u64.to_le_bytes());
    b.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
    for (key, v) in kvs {
        string(&mut b, key);
        let array_header = |b: &mut Vec<u8>, elem: u32, n: usize| {
            b.extend_from_slice(&9u32.to_le_bytes());
            b.extend_from_slice(&elem.to_le_bytes());
            b.extend_from_slice(&(n as u64).to_le_bytes());
        };
        match v {
            GgufKv::Str(s) => {
                b.extend_from_slice(&8u32.to_le_bytes());
                string(&mut b, s);
            }
            GgufKv::U32(x) => {
                b.extend_from_slice(&4u32.to_le_bytes());
                b.extend_from_slice(&x.to_le_bytes());
            }
            GgufKv::StrArr(items) => {
                array_header(&mut b, 8, items.len());
                for s in items {
                    string(&mut b, s);
                }
            }
            GgufKv::U32Arr(items) => {
                array_header(&mut b, 4, items.len());
                for x in items {
                    b.extend_from_slice(&x.to_le_bytes());
                }
            }
            GgufKv::F32Arr(items) => {
                array_header(&mut b, 6, items.len());
                for x in items {
                    b.extend_from_slice(&x.to_le_bytes());
                }
            }
        }
    }
    // The (empty) data section starts at the default alignment.
    while b.len() % 32 != 0 {
        b.push(0);
    }
    let path = temp_dir(name).join("model.gguf");
    std::fs::write(&path, b).expect("write the GGUF file");
    path
}
