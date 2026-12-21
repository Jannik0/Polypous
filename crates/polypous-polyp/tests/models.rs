//! The Llama-style test definition (`tests/data/llama.polyp`) against the tiny LLM fixtures of
//! testing-strategy.md §3.13: every GGUF type and the HF checkpoint of `llama_mha`, `llama_gqa`
//! and `mistral_swa`, end to end (§12 steps 1, 3–7) with the full resolved weight map, whose byte
//! ranges are checked against the readers' views of the files.
//!
//! The models are fetched with `python tools/reference/fetch_fixtures.py 'llm-tiny-*'`; without
//! them these tests print SKIPPED and pass.

#![allow(clippy::unwrap_used, clippy::expect_used)] // Test code: a panic is a test failure.

mod common;

use std::path::{Path, PathBuf};

use polypous_formats::gguf::GgufFile;
use polypous_formats::safetensors::SafetensorsFile;
use polypous_polyp::diag::{Code, Severity};
use polypous_polyp::hyper::LoadValues;
use polypous_polyp::model::SourceKind;
use polypous_polyp::polyp::{CheckOptions, Mode, ModelCheck, Polyp};
use polypous_polyp::registry::Registry;
use polypous_polyp::source::{ModelSource, SourceFormat};

const MODELS: &[&str] = &["llama_mha", "llama_gqa", "mistral_swa"];
const GGUF_TYPES: &[&str] = &["f16", "q8_0", "q4_k_m", "q5_k_m", "q6_k"];

fn definition() -> std::sync::Arc<Polyp> {
    let bytes = std::fs::read(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/llama.polyp"
    ))
    .unwrap();
    let o = Polyp::parse(&bytes);
    assert!(!o.diagnostics.has_errors(), "{}", o.diagnostics);
    o.polyp.unwrap()
}

fn cache() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/cache/llm-tiny")
}

/// Every source of the tiny models: `(model, label, path)`; `None` if not fetched.
fn sources() -> Option<Vec<(&'static str, String, PathBuf)>> {
    let mut out = Vec::new();
    for m in MODELS {
        let dir = cache().join(m);
        for t in GGUF_TYPES {
            out.push((*m, t.to_string(), dir.join(format!("{m}-{t}.gguf"))));
        }
        out.push((*m, "hf".to_string(), dir.clone()));
    }
    if out
        .iter()
        .all(|(_, _, p)| p.exists() && (p.is_file() || p.join("model.safetensors").exists()))
    {
        Some(out)
    } else {
        eprintln!(
            "SKIPPED: the tiny LLM fixtures are not in fixtures/cache/llm-tiny \
             (python tools/reference/fetch_fixtures.py 'llm-tiny-*')"
        );
        None
    }
}

/// Mistral's HF checkpoint (`llama.polyp`'s HF match is `llama` alone, polyp-format.md §9.6).
fn mistral_hf(model: &str, label: &str) -> bool {
    model == "mistral_swa" && label == "hf"
}

fn check(p: &Polyp, source: &ModelSource, mode: Mode, load: &LoadValues) -> ModelCheck {
    p.check_model(
        source,
        &CheckOptions {
            load,
            mode,
            components: None,
        },
    )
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
fn every_tiny_model_validates_with_the_full_weight_map() {
    let Some(sources) = sources() else { return };
    let p = definition();
    let load = LoadValues::default();
    for (model, label, path) in sources {
        let source = ModelSource::open(&path, SourceFormat::Auto).unwrap();
        let r = check(&p, &source, Mode::Validate, &load);
        assert!(
            !r.diagnostics.has_errors(),
            "{model} {label}:\n{}",
            r.diagnostics
        );
        // Mistral's HF checkpoint matches `mistral.polyp`, not `llama.polyp` (polyp-format.md
        // §9.6, owner decision on PR 206; `mistral.polyp` is #150's): it is checked anyway.
        let matched = !mistral_hf(model, &label);
        assert!(
            r.diagnostics.items.iter().all(
                |d| d.severity == Severity::Warning && (d.code != Code::NotMatched || !matched)
            ),
            "{model} {label}:\n{}",
            r.diagnostics
        );
        assert_eq!(
            r.score,
            if matched { Some(1) } else { None },
            "{model} {label}"
        );
        let g = &r.graphs[0];
        let map = &r.weight_maps[0];
        // One entry per declared param, in declaration order.
        let params: Vec<&str> = g.graph.params.iter().map(|p| p.name.as_str()).collect();
        let entries: Vec<&str> = map.entries.iter().map(|e| e.param.as_str()).collect();
        assert_eq!(params, entries, "{model} {label}");
        let layers = if *model == *"llama_gqa" { 3 } else { 2 };
        let tied = *model == *"llama_gqa";
        let freqs = tied && label != "hf";
        assert_eq!(
            params.len(),
            2 + 9 * layers + usize::from(!tied) + if freqs { layers } else { 0 },
            "{model} {label}"
        );
        for e in &map.entries {
            assert_bytes_match(&e.file, &e.tensor, &e.byte_range, source.kind());
            assert!(e.host_transform.is_empty());
        }
        // The rope_freqs params all map to the one tensor.
        if freqs {
            let n = map
                .entries
                .iter()
                .filter(|e| e.tensor == "rope_freqs.weight")
                .count();
            assert_eq!(n, layers);
        }
        // The variant nodes: ntk_by_parts scaling (`rope_type: "llama3"` in config.json),
        // rope_freqs from GGUF, the window.
        let json = g.graph.to_json();
        assert_eq!(
            json.contains("\"ntk_by_parts\""),
            *model == *"llama_gqa" && label == "hf",
            "{model} {label}"
        );
        assert_eq!(json.contains("freq_factors"), freqs, "{model} {label}");
        assert_eq!(
            json.contains("\"sliding\""),
            *model == *"mistral_swa" && label == "hf",
            "{model} {label}"
        );
        let style = if label == "hf" {
            "\"rotate_half\""
        } else {
            "\"interleaved\""
        };
        assert!(json.contains(style), "{model} {label}");
        // Loading checks the pipeline's graph only, with the same map.
        let l = check(&p, &source, Mode::Load, &load);
        assert!(!l.diagnostics.has_errors(), "{}", l.diagnostics);
        assert_eq!(l.weight_maps, r.weight_maps);
    }
}

#[test]
fn load_options_reach_the_graph() {
    let Some(sources) = sources() else { return };
    let p = definition();
    let (_, _, path) = &sources[GGUF_TYPES.len()];
    let source = ModelSource::open(path, SourceFormat::Auto).unwrap();
    let load = LoadValues {
        compute_dtype: "f16".into(),
        kv_cache_dtype: "bf16".into(),
        index_dtype: "i32".into(),
    };
    let r = check(&p, &source, Mode::Validate, &load);
    assert!(!r.diagnostics.has_errors(), "{}", r.diagnostics);
    let json = r.graphs[0].graph.to_json();
    assert!(
        json.contains("\"bf16\"") && json.contains("\"i32\""),
        "{json}"
    );
}

#[test]
fn the_registry_selects_the_definition_for_every_tiny_model() {
    let Some(sources) = sources() else { return };
    let mut registry = Registry::new();
    registry
        .register_path(Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/data/llama.polyp"
        )))
        .unwrap();
    for (model, label, path) in sources {
        let source = ModelSource::open(&path, SourceFormat::Auto).unwrap();
        if mistral_hf(model, &label) {
            // Only `mistral.polyp` (#150) matches it.
            assert_eq!(
                registry.resolve(&source).unwrap_err().code,
                Code::NoMatchingDefinition
            );
            continue;
        }
        let s = registry.resolve(&source).unwrap();
        assert_eq!(
            (s.polyp.id(), s.score),
            ("test.llama", Some(1)),
            "{model} {label}"
        );
    }
}

#[test]
fn a_mismatched_checkpoint_is_reported_precisely() {
    // llama_mha's definition values with llama_gqa's tensors: swap a tensor name so the shape
    // differs and check the diagnostics name the param, the tensor and both shapes.
    let Some(_) = sources() else { return };
    let text = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/llama.polyp"
    ))
    .unwrap()
    .replace("\"blk.{i}.attn_k.weight\"", "\"blk.{i}.attn_q.weight\"");
    let o = Polyp::parse(text.as_bytes());
    let p = o.polyp.unwrap();
    let source = ModelSource::open(
        &cache().join("llama_gqa/llama_gqa-q4_k_m.gguf"),
        SourceFormat::Auto,
    )
    .unwrap();
    let r = check(&p, &source, Mode::Validate, &LoadValues::default());
    let shapes: Vec<_> = r
        .diagnostics
        .items
        .iter()
        .filter(|d| d.code == Code::WeightShapeMismatch)
        .collect();
    assert_eq!(shapes.len(), 3, "{}", r.diagnostics);
    assert!(
        shapes[0].message.contains("layers.0.attn_k.weight")
            && shapes[0].message.contains("[128, 256]"),
        "{}",
        shapes[0]
    );
    assert_eq!(shapes[0].tensor.as_deref(), Some("blk.0.attn_q.weight"));
}
