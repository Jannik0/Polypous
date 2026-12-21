//! The built-in definitions (`polyps/llama.polyp`, `polyps/mistral.polyp`) against the tiny LLM
//! fixtures of testing-strategy.md §3.13: every GGUF type and the HF checkpoint of `llama_mha`,
//! `llama_gqa` and `mistral_swa`, end to end (§12 steps 1, 3–7) with the full resolved weight map,
//! whose byte ranges are checked against the readers' views of the files. `mistral_swa`'s HF
//! checkpoint matches `mistral.polyp`; every GGUF file matches `llama.polyp`, and `mistral_swa`'s
//! GGUF files also load through `mistral.polyp` when it is chosen, as full attention (§9.6).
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

fn polyps_file(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!("../../polyps/{name}"))
}

fn parse(name: &str) -> std::sync::Arc<Polyp> {
    let o = Polyp::parse(&std::fs::read(polyps_file(name)).unwrap());
    assert!(!o.diagnostics.has_errors(), "{}", o.diagnostics);
    o.polyp.unwrap()
}

/// `polyps/llama.polyp`.
fn definition() -> std::sync::Arc<Polyp> {
    parse("llama.polyp")
}

/// `polyps/mistral.polyp`.
fn mistral() -> std::sync::Arc<Polyp> {
    parse("mistral.polyp")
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

/// Mistral's HF checkpoint (`llama.polyp`'s HF match is `llama` alone; `mistral.polyp` matches
/// it, polyp-format.md §9.6).
fn mistral_hf(model: &str, label: &str) -> bool {
    model == "mistral_swa" && label == "hf"
}

/// The definition that `match` selects for a source: `mistral.polyp` for Mistral's HF checkpoint,
/// `llama.polyp` for everything else.
fn matching(model: &str, label: &str) -> std::sync::Arc<Polyp> {
    if mistral_hf(model, label) {
        mistral()
    } else {
        definition()
    }
}

fn check(p: &Polyp, source: &ModelSource, mode: Mode, load: &LoadValues) -> ModelCheck {
    p.check_model(
        source,
        &CheckOptions {
            load,
            mode,
            components: None,
            on_stage: None,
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
    let load = LoadValues::default();
    for (model, label, path) in sources {
        let p = matching(model, &label);
        let source = ModelSource::open(&path, SourceFormat::Auto).unwrap();
        let r = check(&p, &source, Mode::Validate, &load);
        assert!(
            !r.diagnostics.has_errors(),
            "{model} {label}:\n{}",
            r.diagnostics
        );
        assert!(
            r.diagnostics
                .items
                .iter()
                .all(|d| d.severity == Severity::Warning),
            "{model} {label}:\n{}",
            r.diagnostics
        );
        assert!(
            r.diagnostics
                .items
                .iter()
                .all(|d| d.code != Code::NotMatched),
            "{model} {label}:\n{}",
            r.diagnostics
        );
        assert_eq!(r.score, Some(1), "{model} {label}");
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

/// `mistral_swa`'s GGUF files through `mistral.polyp` chosen explicitly: no `match` (a
/// `not_matched` warning in validation), and full attention, as the files have no window key
/// (polyp-format.md §9.6); the same graph as through `llama.polyp`.
#[test]
fn mistral_gguf_files_load_through_mistral_polyp_as_full_attention() {
    let Some(_) = sources() else { return };
    let m = mistral();
    let l = definition();
    let load = LoadValues::default();
    for t in GGUF_TYPES {
        let path = cache().join(format!("mistral_swa/mistral_swa-{t}.gguf"));
        let source = ModelSource::open(&path, SourceFormat::Auto).unwrap();
        assert_eq!(m.match_score(&source), None, "{t}");
        let r = check(&m, &source, Mode::Validate, &load);
        assert!(!r.diagnostics.has_errors(), "{t}:\n{}", r.diagnostics);
        assert!(
            r.diagnostics
                .items
                .iter()
                .any(|d| d.code == Code::NotMatched),
            "{t}:\n{}",
            r.diagnostics
        );
        let json = r.graphs[0].graph.to_json();
        assert!(!json.contains("\"sliding\""), "{t}");
        assert!(json.contains("\"interleaved\""), "{t}");
        let window = r
            .hyperparameters
            .iter()
            .find(|(k, _)| k == "sliding_window");
        assert_eq!(
            window.map(|(_, v)| v.clone()),
            Some(polypous_polyp::expr::Val::Int(0)),
            "{t}"
        );
        let through_llama = check(&l, &source, Mode::Load, &load);
        let through_mistral = check(&m, &source, Mode::Load, &load);
        assert!(!through_mistral.diagnostics.has_errors());
        assert_eq!(
            through_llama.weight_maps, through_mistral.weight_maps,
            "{t}"
        );
        assert_eq!(
            through_llama.graphs[0].graph.to_json(),
            through_mistral.graphs[0].graph.to_json(),
            "{t}"
        );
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
    let registry = Registry::builtin(None).unwrap();
    for (model, label, path) in sources {
        let source = ModelSource::open(&path, SourceFormat::Auto).unwrap();
        let s = registry.resolve(&source).unwrap();
        let id = if mistral_hf(model, &label) {
            "polypous.mistral"
        } else {
            "polypous.llama"
        };
        assert_eq!((s.polyp.id(), s.score), (id, Some(1)), "{model} {label}");
    }
}

#[test]
fn a_mismatched_checkpoint_is_reported_precisely() {
    // llama_mha's definition values with llama_gqa's tensors: swap a tensor name so the shape
    // differs and check the diagnostics name the param, the tensor and both shapes.
    let Some(_) = sources() else { return };
    let text = std::fs::read_to_string(polyps_file("llama.polyp"))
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

/// A Mistral `config.json` whose `sliding_window` is null (or absent) is full attention
/// (polyp-format.md §8.2, §9.6): `mistral_swa`'s HF checkpoint with the window removed.
#[test]
fn mistral_without_a_window_is_full_attention() {
    let Some(_) = sources() else { return };
    let src = cache().join("mistral_swa");
    let config: serde_json::Value =
        serde_json::from_slice(&std::fs::read(src.join("config.json")).unwrap()).unwrap();
    for (name, window) in [("null", Some(serde_json::Value::Null)), ("absent", None)] {
        let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("mistral-window-{name}"));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        for f in [
            "model.safetensors",
            "tokenizer.json",
            "tokenizer_config.json",
        ] {
            std::fs::copy(src.join(f), dir.join(f)).unwrap();
        }
        let mut c = config.clone();
        match &window {
            Some(v) => c["sliding_window"] = v.clone(),
            None => {
                c.as_object_mut().unwrap().remove("sliding_window");
            }
        }
        std::fs::write(dir.join("config.json"), c.to_string()).unwrap();
        let source = ModelSource::open(&dir, SourceFormat::Auto).unwrap();
        let r = check(&mistral(), &source, Mode::Load, &LoadValues::default());
        assert!(!r.diagnostics.has_errors(), "{name}:\n{}", r.diagnostics);
        let json = r.graphs[0].graph.to_json();
        assert!(!json.contains("\"sliding\""), "{name}");
        assert!(json.contains("\"causal\""), "{name}");
    }
}
