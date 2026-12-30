//! The built-in definitions (`polyps/llama.polyp`, `polyps/mistral.polyp`) against the tiny LLM
//! fixtures of testing-strategy.md §3.13: every GGUF type and the HF checkpoint of `llama_mha`,
//! `llama_gqa` and `mistral_swa`, end to end (§12 steps 1, 3–7) with the full resolved weight map,
//! whose byte ranges are checked against the readers' views of the files. `mistral_swa`'s HF
//! checkpoint matches `mistral.polyp`; every GGUF file matches `llama.polyp`, and `mistral_swa`'s
//! GGUF files also load through `mistral.polyp` when it is chosen, as full attention (§9.6).
//! `gemma2_swa` (#153) has its own tests at the end, through `polyps/gemma2.polyp`, and is skipped
//! on its own when its files (release `fixtures-llm-tiny-v2`) are missing.
//!
//! The models are fetched with `python tools/reference/fetch_fixtures.py 'llm-tiny-*'`; without
//! them these tests print SKIPPED and pass.

#![allow(clippy::unwrap_used, clippy::expect_used)] // Test code: a panic is a test failure.

mod common;

use std::path::{Path, PathBuf};

use polypous_formats::gguf::GgufFile;
use polypous_formats::safetensors::SafetensorsFile;
use polypous_polyp::diag::{Code, Severity};
use polypous_polyp::expr::Val;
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

// ---- Gemma 2 (`polyps/gemma2.polyp`, #153; testing-strategy.md §3.13's `gemma2_swa`) ----

/// `polyps/gemma2.polyp`.
fn gemma2() -> std::sync::Arc<Polyp> {
    parse("gemma2.polyp")
}

/// `gemma2_swa`'s sources: `(label, path)`; `None` if not fetched (its release is
/// `fixtures-llm-tiny-v2`, separate from the v1 models above).
fn gemma2_sources() -> Option<Vec<(String, PathBuf)>> {
    let dir = cache().join("gemma2_swa");
    let mut out: Vec<(String, PathBuf)> = GGUF_TYPES
        .iter()
        .map(|t| (t.to_string(), dir.join(format!("gemma2_swa-{t}.gguf"))))
        .collect();
    out.push(("hf".to_string(), dir.clone()));
    if out
        .iter()
        .all(|(_, p)| p.is_file() || p.join("model.safetensors").exists())
    {
        Some(out)
    } else {
        eprintln!(
            "SKIPPED: gemma2_swa is not in fixtures/cache/llm-tiny \
             (python tools/reference/fetch_fixtures.py 'llm-tiny-*')"
        );
        None
    }
}

fn hyper(r: &ModelCheck, name: &str) -> polypous_polyp::expr::Val {
    r.hyperparameters
        .iter()
        .find(|(k, _)| k == name)
        .unwrap_or_else(|| panic!("no hyperparameter {name}"))
        .1
        .clone()
}

/// Every source of `gemma2_swa` through `gemma2.polyp`: matched, the full weight map (four norms
/// per layer, the HF norms with the `add` transform, polyp-format.md §10.3), the two layers of the
/// body (sliding and causal), `rotate_half` from both sources, and the attention scale per source:
/// `query_pre_attn_scalar` 96 from `config.json`, `head_dim` 128 for the GGUF files (llama.cpp's
/// rule, §9.6).
#[test]
fn gemma2_files_validate_with_the_full_weight_map() {
    use polypous_polyp::expr::Val;
    let Some(sources) = gemma2_sources() else {
        return;
    };
    let p = gemma2();
    let load = LoadValues::default();
    for (label, path) in sources {
        let source = ModelSource::open(&path, SourceFormat::Auto).unwrap();
        let r = check(&p, &source, Mode::Validate, &load);
        assert!(!r.diagnostics.has_errors(), "{label}:\n{}", r.diagnostics);
        assert!(
            r.diagnostics.items.is_empty(),
            "{label}:\n{}",
            r.diagnostics
        );
        assert_eq!(r.score, Some(1), "{label}");
        let g = &r.graphs[0];
        let map = &r.weight_maps[0];
        let params: Vec<&str> = g.graph.params.iter().map(|p| p.name.as_str()).collect();
        let entries: Vec<&str> = map.entries.iter().map(|e| e.param.as_str()).collect();
        assert_eq!(params, entries, "{label}");
        // Tied: the embedding, 4 layers of 11 tensors (4 norms), the final norm.
        assert_eq!(params.len(), 1 + 11 * 4 + 1, "{label}");
        assert!(
            params.contains(&"layers.1.b.post_ffn_norm.weight"),
            "{label}"
        );
        let hf = label == "hf";
        for e in &map.entries {
            assert_bytes_match(&e.file, &e.tensor, &e.byte_range, source.kind());
            let norm = e.param.ends_with("norm.weight");
            assert_eq!(
                !e.host_transform.is_empty(),
                hf && norm,
                "{label} {}",
                e.param
            );
        }
        // Layer 2i is the body's `a`, 2i + 1 its `b`.
        let b0 = map
            .entries
            .iter()
            .find(|e| e.param == "layers.0.b.attn_q.weight")
            .unwrap();
        let want = if hf {
            "model.layers.1.self_attn.q_proj.weight"
        } else {
            "blk.1.attn_q.weight"
        };
        assert_eq!(b0.tensor, want);
        let json = g.graph.to_json();
        assert!(
            json.contains("\"sliding\"") && json.contains("\"causal\""),
            "{label}"
        );
        assert!(json.contains("\"rotate_half\"") && !json.contains("\"interleaved\""));
        assert!(json.contains("\"nn.gelu_tanh\"") && json.contains("\"core.tanh\""));
        let scalar = if hf { 96.0 } else { 128.0 };
        assert_eq!(
            hyper(&r, "query_pre_attn_scalar"),
            Val::Float(scalar),
            "{label}"
        );
        assert_eq!(hyper(&r, "attn_softcap"), Val::Float(10.0), "{label}");
        assert_eq!(hyper(&r, "final_softcap"), Val::Float(30.0), "{label}");
        assert_eq!(hyper(&r, "sliding_window"), Val::Int(8), "{label}");
        let l = check(&p, &source, Mode::Load, &load);
        assert!(!l.diagnostics.has_errors(), "{}", l.diagnostics);
        assert_eq!(l.weight_maps, r.weight_maps);
    }
}

/// `match` in both directions: Gemma 2's files match `gemma2.polyp` only, and the v1 models'
/// files never match it.
#[test]
fn gemma2_and_the_llama_family_match_only_their_own_files() {
    let (Some(gemma), Some(v1)) = (gemma2_sources(), sources()) else {
        return;
    };
    let registry = Registry::builtin(None).unwrap();
    let (g, l, m) = (gemma2(), definition(), mistral());
    for (label, path) in gemma {
        let source = ModelSource::open(&path, SourceFormat::Auto).unwrap();
        assert_eq!(l.match_score(&source), None, "{label}");
        assert_eq!(m.match_score(&source), None, "{label}");
        let s = registry.resolve(&source).unwrap();
        assert_eq!(
            (s.polyp.id(), s.score),
            ("polypous.gemma2", Some(1)),
            "{label}"
        );
    }
    for (model, label, path) in v1 {
        let source = ModelSource::open(&path, SourceFormat::Auto).unwrap();
        assert_eq!(g.match_score(&source), None, "{model} {label}");
    }
}

/// A copy of `gemma2_swa`'s HF checkpoint with `config.json` changed by `edit`.
fn gemma2_hf_with(name: &str, edit: impl FnOnce(&mut serde_json::Value)) -> PathBuf {
    let src = cache().join("gemma2_swa");
    let mut config: serde_json::Value =
        serde_json::from_slice(&std::fs::read(src.join("config.json")).unwrap()).unwrap();
    edit(&mut config);
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("gemma2-{name}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    for f in [
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
    ] {
        std::fs::copy(src.join(f), dir.join(f)).unwrap();
    }
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
    dir
}

/// A change to a `config.json`.
type ConfigEdit = fn(&mut serde_json::Value);

/// What the definition can't load is `check_failed` (`UnsupportedModel`) with a message: an odd
/// layer count (the body holds two layers, polyp-format.md §9.6), and a `config.json` without
/// `query_pre_attn_scalar` or a softcap, or with RoPE scaling or another activation.
#[test]
fn gemma2_rejects_what_it_cannot_express() {
    let Some(_) = gemma2_sources() else { return };
    let cases: [(&str, ConfigEdit, &str); 6] = [
        (
            "odd",
            |c| c["num_hidden_layers"] = 3.into(),
            "3 layers can't be paired",
        ),
        (
            "no-scalar",
            |c| c["query_pre_attn_scalar"] = serde_json::Value::Null,
            "query_pre_attn_scalar",
        ),
        (
            "no-attn-cap",
            |c| {
                c.as_object_mut().unwrap().remove("attn_logit_softcapping");
            },
            "attn_logit_softcapping",
        ),
        (
            "no-final-cap",
            |c| c["final_logit_softcapping"] = serde_json::Value::Null,
            "final_logit_softcapping",
        ),
        (
            "rope",
            |c| c["rope_parameters"]["rope_type"] = "linear".into(),
            "RoPE scaling 'linear'",
        ),
        (
            "gelu",
            |c| c["hidden_activation"] = "gelu".into(),
            "not 'gelu'",
        ),
    ];
    for (name, edit, message) in cases {
        let dir = gemma2_hf_with(name, edit);
        let source = ModelSource::open(&dir, SourceFormat::Auto).unwrap();
        let r = check(&gemma2(), &source, Mode::Load, &LoadValues::default());
        let failed: Vec<_> = r
            .diagnostics
            .items
            .iter()
            .filter(|d| d.code == Code::CheckFailed)
            .collect();
        assert_eq!(failed.len(), 1, "{name}:\n{}", r.diagnostics);
        assert!(failed[0].message.contains(message), "{name}: {}", failed[0]);
    }
}

/// transformers' `layer_types` (#248): when `config.json` has it, it must have one entry per layer
/// and be exactly the alternation the graph builds (`sliding_attention` at even layers,
/// `full_attention` at odd ones), else `check_failed` naming the first layer that differs; a
/// non-string element is `metadata_type`. Without it the default alternation applies.
#[test]
fn gemma2_checks_layer_types() {
    let Some(_) = gemma2_sources() else { return };
    let s = |v: &[&str]| serde_json::Value::from(v.to_vec());
    // gemma2_swa's own config has the matching list; also without it.
    for (name, edit) in [
        ("lt-own", (|_| {}) as ConfigEdit),
        ("lt-none", |c| {
            c.as_object_mut().unwrap().remove("layer_types");
        }),
    ] {
        let dir = gemma2_hf_with(name, edit);
        let source = ModelSource::open(&dir, SourceFormat::Auto).unwrap();
        let r = check(&gemma2(), &source, Mode::Load, &LoadValues::default());
        assert!(!r.diagnostics.has_errors(), "{name}:\n{}", r.diagnostics);
        assert_eq!(hyper(&r, "layer_types_mismatch"), Val::Int(-1), "{name}");
    }
    let own: serde_json::Value =
        serde_json::from_slice(&std::fs::read(cache().join("gemma2_swa/config.json")).unwrap())
            .unwrap();
    assert_eq!(
        own["layer_types"],
        s(&[
            "sliding_attention",
            "full_attention",
            "sliding_attention",
            "full_attention"
        ])
    );
    let cases: [(&str, ConfigEdit, &str); 4] = [
        (
            "lt-wrong",
            |c| {
                c["layer_types"] = serde_json::json!([
                    "sliding_attention",
                    "full_attention",
                    "full_attention",
                    "full_attention"
                ])
            },
            "marks layer 2 'full_attention'; Gemma 2 alternates sliding_attention (even layers) \
             and full_attention (odd layers), so it must be sliding_attention.",
        ),
        (
            "lt-swapped",
            |c| {
                c["layer_types"] = serde_json::json!([
                    "full_attention",
                    "sliding_attention",
                    "full_attention",
                    "sliding_attention"
                ])
            },
            "marks layer 0 'full_attention'",
        ),
        (
            "lt-short",
            |c| c["layer_types"] = serde_json::json!(["sliding_attention", "full_attention"]),
            "layer_types has 2 entries for 4 layers.",
        ),
        (
            "lt-empty",
            |c| c["layer_types"] = serde_json::json!([]),
            "layer_types has 0 entries for 4 layers.",
        ),
    ];
    for (name, edit, message) in cases {
        let dir = gemma2_hf_with(name, edit);
        let source = ModelSource::open(&dir, SourceFormat::Auto).unwrap();
        let r = check(&gemma2(), &source, Mode::Load, &LoadValues::default());
        let codes: Vec<Code> = r.diagnostics.items.iter().map(|d| d.code).collect();
        assert_eq!(codes, [Code::CheckFailed], "{name}:\n{}", r.diagnostics);
        let m = &r.diagnostics.items[0].message;
        assert!(m.contains(message), "{name}: {m}");
    }
    // A non-string element is the wrong metadata type for a `string[]`.
    let dir = gemma2_hf_with("lt-int", |c| {
        c["layer_types"] = serde_json::json!([
            "sliding_attention",
            1,
            "sliding_attention",
            "full_attention"
        ])
    });
    let source = ModelSource::open(&dir, SourceFormat::Auto).unwrap();
    let r = check(&gemma2(), &source, Mode::Load, &LoadValues::default());
    let codes: Vec<Code> = r.diagnostics.items.iter().map(|d| d.code).collect();
    assert_eq!(codes, [Code::MetadataType], "{}", r.diagnostics);
    assert!(
        r.diagnostics.items[0]
            .message
            .contains("element 1 is not a string"),
        "{}",
        r.diagnostics
    );
}

/// llama.cpp's scale rule for the 46-layer model (testing-strategy.md §3.13): no tiny model has
/// 46 layers, so a copy of the F16 file with `gemma2.block_count` patched to 46 in its header
/// (the same size, a valid file whose layers 4–45 are missing) checks the hyperparameter:
/// `hidden // heads` = 256 // 4 = 64, not `key_length` 128. The graph isn't tested this way.
#[test]
fn gemma2_gguf_scale_follows_llama_cpp_for_46_layers() {
    use polypous_polyp::expr::Val;
    let Some(_) = gemma2_sources() else { return };
    let mut bytes = std::fs::read(cache().join("gemma2_swa/gemma2_swa-f16.gguf")).unwrap();
    let key = b"gemma2.block_count";
    let at = bytes.windows(key.len()).position(|w| w == key).unwrap() + key.len();
    // The value type (GGUF UINT32 = 4) and the value 4.
    assert_eq!(&bytes[at..at + 8], &[4, 0, 0, 0, 4, 0, 0, 0]);
    bytes[at + 4] = 46;
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("gemma2-46-layers.gguf");
    std::fs::write(&path, &bytes).unwrap();
    let source = ModelSource::open(&path, SourceFormat::Auto).unwrap();
    let r = check(&gemma2(), &source, Mode::Validate, &LoadValues::default());
    assert_eq!(hyper(&r, "n_layers"), Val::Int(46));
    assert_eq!(hyper(&r, "query_pre_attn_scalar"), Val::Float(64.0));
    assert!(
        r.diagnostics
            .items
            .iter()
            .any(|d| d.code == Code::MissingTensor)
    );
}
