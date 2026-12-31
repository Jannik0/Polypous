//! `polyps/qwen2.polyp` (#152) against the tiny LLM fixtures of testing-strategy.md §3.13 and the
//! Qwen2 vocabularies of §3.14: `qwen2_gqa`'s HF checkpoint and every GGUF type end to end
//! (§12 steps 1, 3–7) with the full resolved weight map (the q/k/v biases included), whose byte
//! ranges are checked against the readers' views of the files; `match` in both directions (the
//! Qwen2 files select `qwen2.polyp` only, the Llama and Mistral files never select it); the
//! hyperparameters of Qwen2.5-0.5B-Instruct's vocabulary-only GGUF, which has the model's metadata
//! but no tensors; and the checks that refuse a sliding window and RoPE scaling.
//!
//! The models: `python tools/reference/fetch_fixtures.py 'llm-tiny-*' tokenizer-qwen25-vocab.gguf
//! ggml-vocab-qwen2`; without them these tests print SKIPPED and pass.

#![allow(clippy::unwrap_used, clippy::expect_used)] // Test code: a panic is a test failure.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use polypous_formats::gguf::GgufFile;
use polypous_formats::safetensors::SafetensorsFile;
use polypous_polyp::diag::{Code, Severity};
use polypous_polyp::expr::Val;
use polypous_polyp::hyper::LoadValues;
use polypous_polyp::model::SourceKind;
use polypous_polyp::polyp::{CheckOptions, Mode, ModelCheck, Polyp};
use polypous_polyp::registry::Registry;
use polypous_polyp::source::{ModelSource, SourceFormat};

const GGUF_TYPES: &[&str] = &["f16", "q8_0", "q4_k_m", "q5_k_m", "q6_k"];
/// The v1 models, which load through `llama.polyp` and `mistral.polyp`.
const OTHER_MODELS: &[&str] = &["llama_mha", "llama_gqa", "mistral_swa"];

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn parse(name: &str) -> Arc<Polyp> {
    let o = Polyp::parse(&std::fs::read(root().join("polyps").join(name)).unwrap());
    assert!(!o.diagnostics.has_errors(), "{}", o.diagnostics);
    o.polyp.unwrap()
}

fn cache() -> PathBuf {
    root().join("fixtures/cache")
}

/// The files of `model` (`(label, path)`, the HF directory last), or `None` if one is missing.
fn files(model: &str) -> Option<Vec<(String, PathBuf)>> {
    let dir = cache().join("llm-tiny").join(model);
    let mut out: Vec<(String, PathBuf)> = GGUF_TYPES
        .iter()
        .map(|t| (t.to_string(), dir.join(format!("{model}-{t}.gguf"))))
        .collect();
    out.push(("hf".to_string(), dir.clone()));
    out.iter()
        .all(|(_, p)| p.is_file() || p.join("model.safetensors").exists())
        .then_some(out)
}

fn fetched(paths: &[Option<Vec<(String, PathBuf)>>]) -> bool {
    let ok = paths.iter().all(Option::is_some);
    if !ok {
        eprintln!(
            "SKIPPED: the tiny LLM fixtures are not in fixtures/cache/llm-tiny \
             (python tools/reference/fetch_fixtures.py 'llm-tiny-*')"
        );
    }
    ok
}

fn check(p: &Polyp, source: &ModelSource, mode: Mode) -> ModelCheck {
    p.check_model(
        source,
        &CheckOptions {
            load: &LoadValues::default(),
            mode,
            components: None,
            on_stage: None,
        },
    )
}

fn hyper<'a>(r: &'a ModelCheck, name: &str) -> &'a Val {
    &r.hyperparameters
        .iter()
        .find(|(k, _)| k == name)
        .unwrap_or_else(|| panic!("no hyperparameter {name}"))
        .1
}

/// The bytes at `range` of `file` equal the reader's view of `tensor`.
fn assert_bytes_match(file: &Path, tensor: &str, range: &std::ops::Range<u64>, kind: SourceKind) {
    let bytes = std::fs::read(file).unwrap();
    let at = &bytes[range.start as usize..range.end as usize];
    match kind {
        SourceKind::Gguf => {
            let f = GgufFile::open(file).unwrap();
            assert_eq!(at, f.tensor(tensor).unwrap().data(), "{tensor}");
        }
        SourceKind::Hf => {
            let f = SafetensorsFile::open(file).unwrap();
            assert_eq!(at, f.tensor(tensor).unwrap().data(), "{tensor}");
        }
    }
}

#[test]
fn qwen2_gqa_validates_with_the_full_weight_map() {
    let all = files("qwen2_gqa");
    if !fetched(std::slice::from_ref(&all)) {
        return;
    }
    let p = parse("qwen2.polyp");
    for (label, path) in all.unwrap() {
        let source = ModelSource::open(&path, SourceFormat::Auto).unwrap();
        let r = check(&p, &source, Mode::Validate);
        assert!(
            r.diagnostics
                .items
                .iter()
                .all(|d| d.severity == Severity::Warning && d.code != Code::NotMatched),
            "{label}:\n{}",
            r.diagnostics
        );
        assert_eq!(r.score, Some(1), "{label}");
        assert_eq!(r.tensors_unmapped, 0, "{label}");
        for (name, want) in [
            ("n_layers", Val::Int(2)),
            ("hidden", Val::Int(256)),
            ("n_heads", Val::Int(4)),
            ("n_kv_heads", Val::Int(2)),
            ("head_dim", Val::Int(64)),
            ("rope_theta", Val::Float(1_000_000.0)),
            ("vocab", Val::Int(512)),
            ("tied", Val::Bool(true)),
            ("use_swa", Val::Bool(false)),
        ] {
            assert_eq!(hyper(&r, name), &want, "{label} {name}");
        }
        let g = &r.graphs[0];
        let map = &r.weight_maps[0];
        let params: Vec<&str> = g.graph.params.iter().map(|p| p.name.as_str()).collect();
        let entries: Vec<&str> = map.entries.iter().map(|e| e.param.as_str()).collect();
        assert_eq!(params, entries, "{label}");
        // embed, norm (tied: no head) and 12 per layer: 9 as Llama's plus the three biases.
        assert_eq!(params.len(), 2 + 12 * 2, "{label}");
        for x in ["q", "k", "v"] {
            let bias = map
                .entries
                .iter()
                .find(|e| e.param == format!("layers.1.attn_{x}.bias"))
                .unwrap();
            let want = if label == "hf" {
                format!("model.layers.1.self_attn.{x}_proj.bias")
            } else {
                format!("blk.1.attn_{x}.bias")
            };
            assert_eq!(bias.tensor, want, "{label}");
        }
        for e in &map.entries {
            assert_bytes_match(&e.file, &e.tensor, &e.byte_range, source.kind());
            assert!(e.host_transform.is_empty());
        }
        // rotate_half from both sources, full attention, the biases on q/k/v only.
        let json = g.graph.to_json();
        assert!(json.contains("\"rotate_half\""), "{label}");
        assert!(!json.contains("\"interleaved\""), "{label}");
        assert!(!json.contains("\"sliding\""), "{label}");
        assert_eq!(json.matches("\"bias\"").count(), 3, "{label}");
        let l = check(&p, &source, Mode::Load);
        assert!(!l.diagnostics.has_errors(), "{}", l.diagnostics);
        assert_eq!(l.weight_maps, r.weight_maps);
    }
}

/// `match` both ways: `qwen2.polyp` selects the Qwen2 files and no other tiny model's, and
/// `llama.polyp` and `mistral.polyp` select no Qwen2 file; the registry agrees.
#[test]
fn qwen2_polyp_and_the_other_definitions_never_match_each_others_files() {
    let qwen2 = files("qwen2_gqa");
    let others: Vec<_> = OTHER_MODELS.iter().map(|m| files(m)).collect();
    if !fetched(std::slice::from_ref(&qwen2)) || !fetched(&others) {
        return;
    }
    let q = parse("qwen2.polyp");
    let llama = parse("llama.polyp");
    let mistral = parse("mistral.polyp");
    let registry = Registry::builtin(None).unwrap();
    for (label, path) in qwen2.unwrap() {
        let source = ModelSource::open(&path, SourceFormat::Auto).unwrap();
        assert_eq!(q.match_score(&source), Some(1), "qwen2_gqa {label}");
        assert_eq!(llama.match_score(&source), None, "qwen2_gqa {label}");
        assert_eq!(mistral.match_score(&source), None, "qwen2_gqa {label}");
        let s = registry.resolve(&source).unwrap();
        assert_eq!(s.polyp.id(), "polypous.qwen2", "qwen2_gqa {label}");
    }
    for (model, all) in OTHER_MODELS.iter().zip(others) {
        for (label, path) in all.unwrap() {
            let source = ModelSource::open(&path, SourceFormat::Auto).unwrap();
            assert_eq!(q.match_score(&source), None, "{model} {label}");
            let s = registry.resolve(&source).unwrap();
            assert_ne!(s.polyp.id(), "polypous.qwen2", "{model} {label}");
        }
    }
}

/// Qwen2.5-0.5B-Instruct's vocabulary-only GGUF (testing-strategy.md §3.14) and llama.cpp's
/// `ggml-vocab-qwen2`: both match, their hyperparameters come from the metadata (`vocab` from the
/// tokenizer, as the files have no tensors), every check passes, and the only errors are the
/// missing tensors.
#[test]
fn qwen2_vocabulary_files_pass_the_metadata_checks() {
    let p = parse("qwen2.polyp");
    let cases = [
        // (file, n_layers, hidden, ffn, heads, kv heads, vocab)
        ("tokenizer/qwen25/vocab.gguf", 24, 896, 4864, 14, 2, 151_936),
        (
            "tokenizer/ggml-vocab-qwen2.gguf",
            32,
            4096,
            11008,
            32,
            32,
            151_936,
        ),
    ];
    for (rel, layers, hidden, ffn, heads, kv, vocab) in cases {
        let path = cache().join(rel);
        if !path.exists() {
            eprintln!(
                "SKIPPED: {} is not fetched (python tools/reference/fetch_fixtures.py \
                 tokenizer-qwen25-vocab.gguf ggml-vocab-qwen2)",
                path.display()
            );
            continue;
        }
        let source = ModelSource::open(&path, SourceFormat::Auto).unwrap();
        let r = check(&p, &source, Mode::Validate);
        assert_eq!(r.score, Some(1), "{rel}");
        for (name, want) in [
            ("n_layers", Val::Int(layers)),
            ("hidden", Val::Int(hidden)),
            ("ffn", Val::Int(ffn)),
            ("n_heads", Val::Int(heads)),
            ("n_kv_heads", Val::Int(kv)),
            ("head_dim", Val::Int(hidden / heads)),
            ("rope_theta", Val::Float(1_000_000.0)),
            ("max_ctx", Val::Int(32768)),
            ("vocab", Val::Int(vocab)),
            ("rope_scaling", Val::Str("none".into())),
        ] {
            assert_eq!(hyper(&r, name), &want, "{rel} {name}");
        }
        let errors: Vec<_> = r
            .diagnostics
            .items
            .iter()
            .filter(|d| d.severity == Severity::Error)
            .collect();
        // embed and norm, 12 per layer; tied (no output.weight in the file).
        assert_eq!(errors.len(), 2 + 12 * layers as usize, "{rel}");
        assert!(
            errors.iter().all(|d| d.code == Code::MissingTensor),
            "{rel}:\n{}",
            r.diagnostics
        );
    }
}

/// A copy of `qwen2_gqa`'s HF directory with `config.json` changed by `edit`.
fn hf_variant(name: &str, edit: impl FnOnce(&mut serde_json::Value)) -> PathBuf {
    let src = cache().join("llm-tiny/qwen2_gqa");
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("qwen2-{name}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    for f in [
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
    ] {
        std::fs::copy(src.join(f), dir.join(f)).unwrap();
    }
    let mut c: serde_json::Value =
        serde_json::from_slice(&std::fs::read(src.join("config.json")).unwrap()).unwrap();
    edit(&mut c);
    std::fs::write(dir.join("config.json"), c.to_string()).unwrap();
    dir
}

/// transformers applies Qwen2's sliding window only with `use_sliding_window` true, a
/// `sliding_window`, and to the layers that `layer_types` marks (by default those from
/// `max_window_layers` on): `qwen2.polyp` loads full attention and refuses every config that
/// would have a sliding layer, and RoPE scaling (Qwen2.5's optional YaRN), with `check_failed`.
/// With the window on, a `layer_types` that marks every layer `full_attention` (as transformers 5
/// writes into re-saved configs, and as `qwen2_gqa`'s own config has) loads (#248); before #248
/// any `layer_types` was refused there.
#[test]
fn qwen2_refuses_a_sliding_window_and_rope_scaling() {
    if !fetched(&[files("qwen2_gqa")]) {
        return;
    }
    let p = parse("qwen2.polyp");
    type Edit = fn(&mut serde_json::Value);
    let cases: [(&str, Edit, bool); 7] = [
        // Qwen2.5's published configs: a window, but use_sliding_window false.
        ("swa-off", |c| c["sliding_window"] = 32768.into(), true),
        (
            "swa-on",
            |c| {
                c["use_sliding_window"] = true.into();
                c["sliding_window"] = 16.into();
                c["max_window_layers"] = 1.into();
                c.as_object_mut().unwrap().remove("layer_types");
            },
            false,
        ),
        // Every layer below max_window_layers: no sliding layer.
        (
            "swa-on-no-layer",
            |c| {
                c["use_sliding_window"] = true.into();
                c["sliding_window"] = 16.into();
                c["max_window_layers"] = 2.into();
                c.as_object_mut().unwrap().remove("layer_types");
            },
            true,
        ),
        // layer_types decides over max_window_layers: every layer full loads (qwen2_gqa's own
        // list is ["full_attention", "full_attention"]), even with max_window_layers 0.
        (
            "swa-on-layer-types",
            |c| {
                assert_eq!(
                    c["layer_types"],
                    serde_json::json!(["full_attention", "full_attention"])
                );
                c["use_sliding_window"] = true.into();
                c["sliding_window"] = 16.into();
                c["max_window_layers"] = 0.into();
            },
            true,
        ),
        // A sliding entry with the window on: refused.
        (
            "swa-on-layer-types-sliding",
            |c| {
                c["use_sliding_window"] = true.into();
                c["sliding_window"] = 16.into();
                c["max_window_layers"] = 2.into();
                c["layer_types"] = serde_json::json!(["full_attention", "sliding_attention"]);
            },
            false,
        ),
        (
            "yarn",
            |c| {
                c["rope_parameters"] = serde_json::json!({
                    "rope_type": "yarn", "rope_theta": 1_000_000.0, "factor": 4.0,
                    "original_max_position_embeddings": 32768
                });
            },
            false,
        ),
        (
            "yarn-old",
            |c| {
                c.as_object_mut().unwrap().remove("rope_parameters");
                c["rope_theta"] = 1_000_000.0.into();
                c["rope_scaling"] = serde_json::json!({ "type": "yarn", "factor": 4.0 });
            },
            false,
        ),
    ];
    for (name, edit, ok) in cases {
        let dir = hf_variant(name, edit);
        let source = ModelSource::open(&dir, SourceFormat::Auto).unwrap();
        let r = check(&p, &source, Mode::Load);
        if ok {
            assert!(!r.diagnostics.has_errors(), "{name}:\n{}", r.diagnostics);
            let json = r.graphs[0].graph.to_json();
            assert!(!json.contains("\"sliding\""), "{name}");
        } else {
            let codes: Vec<Code> = r.diagnostics.items.iter().map(|d| d.code).collect();
            assert_eq!(codes, [Code::CheckFailed], "{name}:\n{}", r.diagnostics);
        }
    }
}

/// `layer_types` (#248): its length is checked whenever it is present (also with the window off),
/// its contents only when the window could apply; a sliding entry names the layer, and a
/// non-string element is `metadata_type`.
#[test]
fn qwen2_checks_layer_types() {
    if !fetched(&[files("qwen2_gqa")]) {
        return;
    }
    let p = parse("qwen2.polyp");
    type Edit = fn(&mut serde_json::Value);
    let cases: [(&str, Edit, Option<&str>); 5] = [
        // The window off: the contents don't matter.
        (
            "lt-sliding-swa-off",
            |c| c["layer_types"] = serde_json::json!(["sliding_attention", "sliding_attention"]),
            None,
        ),
        (
            "lt-short",
            |c| c["layer_types"] = serde_json::json!(["full_attention"]),
            Some("config.json's layer_types has 1 entries for 2 layers."),
        ),
        (
            "lt-long-swa-on",
            |c| {
                c["use_sliding_window"] = true.into();
                c["sliding_window"] = 16.into();
                c["layer_types"] =
                    serde_json::json!(["full_attention", "full_attention", "full_attention"]);
            },
            Some("config.json's layer_types has 3 entries for 2 layers."),
        ),
        (
            "lt-first-sliding",
            |c| {
                c["use_sliding_window"] = true.into();
                c["sliding_window"] = 16.into();
                c["layer_types"] = serde_json::json!(["full_attention", "sliding_attention"]);
            },
            Some("(use_sliding_window, from layer 1 of 2) is not supported"),
        ),
        // No window value: transformers applies none.
        (
            "lt-sliding-no-window",
            |c| {
                c["use_sliding_window"] = true.into();
                c.as_object_mut().unwrap().remove("sliding_window");
                c["layer_types"] = serde_json::json!(["sliding_attention", "sliding_attention"]);
            },
            None,
        ),
    ];
    for (name, edit, message) in cases {
        let dir = hf_variant(name, edit);
        let source = ModelSource::open(&dir, SourceFormat::Auto).unwrap();
        let r = check(&p, &source, Mode::Load);
        match message {
            None => assert!(!r.diagnostics.has_errors(), "{name}:\n{}", r.diagnostics),
            Some(m) => {
                let codes: Vec<Code> = r.diagnostics.items.iter().map(|d| d.code).collect();
                assert_eq!(codes, [Code::CheckFailed], "{name}:\n{}", r.diagnostics);
                let got = &r.diagnostics.items[0].message;
                assert!(got.contains(m), "{name}: {got}");
            }
        }
    }
    let dir = hf_variant("lt-int", |c| {
        c["layer_types"] = serde_json::json!(["full_attention", null]);
    });
    let source = ModelSource::open(&dir, SourceFormat::Auto).unwrap();
    let r = check(&p, &source, Mode::Load);
    let codes: Vec<Code> = r.diagnostics.items.iter().map(|d| d.code).collect();
    assert_eq!(codes, [Code::MetadataType], "{}", r.diagnostics);
}
