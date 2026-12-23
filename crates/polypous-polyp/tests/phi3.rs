//! `polyps/phi3.polyp` against the tiny Phi-3 model `phi3_fused` (testing-strategy.md §3.13, the v2
//! models; #154): every GGUF type and the HF checkpoint end to end (§12 steps 1, 3–7) with the full
//! resolved weight map, whose byte ranges are checked against the readers' views of the files;
//! `match` in both directions against `llama.polyp` and `mistral.polyp`; and the long-context RoPE
//! rejection of #129 D7 (polyp-format.md §9.6): `config_longrope.json`, `config_su.json`, and a
//! GGUF file with the converter's `rope_factors_long`/`rope_factors_short` tensors.
//!
//! The model files are on the release `fixtures-llm-tiny-v2` (`python
//! tools/reference/fetch_fixtures.py 'llm-tiny-*'`, or generated with `gen_llm_tiny.py`); without
//! them these tests print SKIPPED and pass.

#![allow(clippy::unwrap_used, clippy::expect_used)] // Test code: a panic is a test failure.

use std::path::{Path, PathBuf};

use polypous_formats::gguf::GgufFile;
use polypous_formats::safetensors::SafetensorsFile;
use polypous_polyp::diag::{Code, Severity};
use polypous_polyp::hyper::LoadValues;
use polypous_polyp::model::SourceKind;
use polypous_polyp::polyp::{CheckOptions, Mode, ModelCheck, Polyp};
use polypous_polyp::registry::Registry;
use polypous_polyp::source::{ModelSource, SourceFormat};

const MODEL: &str = "phi3_fused";
const GGUF_TYPES: &[&str] = &["f16", "q8_0", "q4_k_m", "q5_k_m", "q6_k"];
/// The tiny models of the other built-in definitions (the v1 models).
const OTHERS: &[&str] = &["llama_mha", "llama_gqa", "mistral_swa"];

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn parse(name: &str) -> std::sync::Arc<Polyp> {
    let o = Polyp::parse(&std::fs::read(root().join("polyps").join(name)).unwrap());
    assert!(!o.diagnostics.has_errors(), "{}", o.diagnostics);
    o.polyp.unwrap()
}

fn cache() -> PathBuf {
    root().join("fixtures/cache/llm-tiny")
}

/// The sources of `model`: `(label, path)` for every GGUF type and the HF directory; `None`
/// (with a SKIPPED line) if one isn't there.
fn sources(model: &str) -> Option<Vec<(String, PathBuf)>> {
    let dir = cache().join(model);
    let mut out: Vec<(String, PathBuf)> = GGUF_TYPES
        .iter()
        .map(|t| (t.to_string(), dir.join(format!("{model}-{t}.gguf"))))
        .collect();
    out.push(("hf".to_string(), dir.clone()));
    if out
        .iter()
        .all(|(_, p)| p.is_file() || p.join("model.safetensors").exists())
    {
        Some(out)
    } else {
        eprintln!(
            "SKIPPED: {model} is not in fixtures/cache/llm-tiny \
             (python tools/reference/fetch_fixtures.py 'llm-tiny-*')"
        );
        None
    }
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

fn hyper(r: &ModelCheck, name: &str) -> polypous_polyp::expr::Val {
    r.hyperparameters
        .iter()
        .find(|(k, _)| k == name)
        .unwrap_or_else(|| panic!("no hyperparameter {name}"))
        .1
        .clone()
}

#[test]
fn phi3_fused_validates_with_the_full_weight_map() {
    use polypous_polyp::expr::Val;
    let Some(sources) = sources(MODEL) else {
        return;
    };
    let p = parse("phi3.polyp");
    for (label, path) in sources {
        let source = ModelSource::open(&path, SourceFormat::Auto).unwrap();
        let r = check(&p, &source, Mode::Validate);
        assert!(!r.diagnostics.has_errors(), "{label}:\n{}", r.diagnostics);
        // Not even a warning: every tensor is mapped, and `match` selects it.
        assert!(
            r.diagnostics
                .items
                .iter()
                .all(|d| d.severity == Severity::Warning && d.code != Code::NotMatched),
            "{label}:\n{}",
            r.diagnostics
        );
        assert!(
            r.diagnostics.items.is_empty(),
            "{label}:\n{}",
            r.diagnostics
        );
        assert_eq!(r.score, Some(1), "{label}");
        // The values of testing-strategy.md §3.13: partial rotary 48 of 64, the padded vocabulary.
        assert_eq!(hyper(&r, "head_dim"), Val::Int(64), "{label}");
        assert_eq!(hyper(&r, "rotary_dim"), Val::Int(48), "{label}");
        assert_eq!(hyper(&r, "vocab"), Val::Int(576), "{label}");
        assert_eq!(hyper(&r, "n_kv_heads"), Val::Int(2), "{label}");
        assert_eq!(hyper(&r, "sliding_window"), Val::Int(0), "{label}");
        assert_eq!(hyper(&r, "tied"), Val::Bool(false), "{label}");
        let g = &r.graphs[0];
        let map = &r.weight_maps[0];
        let params: Vec<&str> = g.graph.params.iter().map(|p| p.name.as_str()).collect();
        let entries: Vec<&str> = map.entries.iter().map(|e| e.param.as_str()).collect();
        assert_eq!(params, entries, "{label}");
        // embed, norm, head and six per layer, two layers.
        assert_eq!(params.len(), 3 + 6 * 2, "{label}");
        for e in &map.entries {
            assert_bytes_match(&e.file, &e.tensor, &e.byte_range, source.kind());
            // The fused weights load as stored (quantized ones stay quantized): the graph splits
            // their outputs (graph-ir.md §3.4.3).
            assert!(e.host_transform.is_empty(), "{label} {}", e.param);
        }
        let fused = |param: &str| map.entries.iter().find(|e| e.param == param).unwrap();
        assert_eq!(
            fused("layers.1.attn_qkv.weight").shape,
            [512, 256],
            "{label}"
        );
        assert_eq!(
            fused("layers.1.ffn_gate_up.weight").shape,
            [1024, 256],
            "{label}"
        );
        let json = g.graph.to_json();
        assert!(json.contains("\"core.split\""), "{label}");
        assert!(json.contains("\"rotary_dim\": 48"), "{label}: {json}");
        assert!(json.contains("\"rotate_half\""), "{label}");
        assert!(!json.contains("\"interleaved\""), "{label}");
        assert!(!json.contains("\"sliding\""), "{label}");
        // Loading checks the pipeline's graph only, with the same map.
        let l = check(&p, &source, Mode::Load);
        assert!(!l.diagnostics.has_errors(), "{}", l.diagnostics);
        assert_eq!(l.weight_maps, r.weight_maps);
    }
}

/// `match` in both directions (polyp-format.md §7.2): the registry selects `phi3.polyp` for every
/// `phi3_fused` file, `llama.polyp` and `mistral.polyp` match none of them, and `phi3.polyp`
/// matches none of the v1 models' files.
#[test]
fn match_selects_phi3_polyp_for_phi3_files_only() {
    let Some(phi3) = sources(MODEL) else { return };
    let registry = Registry::builtin(None).unwrap();
    let (p, llama, mistral) = (
        parse("phi3.polyp"),
        parse("llama.polyp"),
        parse("mistral.polyp"),
    );
    for (label, path) in &phi3 {
        let source = ModelSource::open(path, SourceFormat::Auto).unwrap();
        let s = registry.resolve(&source).unwrap();
        assert_eq!(
            (s.polyp.id(), s.score),
            ("polypous.phi3", Some(1)),
            "{label}"
        );
        assert_eq!(llama.match_score(&source), None, "{label}");
        assert_eq!(mistral.match_score(&source), None, "{label}");
    }
    for model in OTHERS {
        let Some(others) = sources(model) else { return };
        for (label, path) in &others {
            let source = ModelSource::open(path, SourceFormat::Auto).unwrap();
            assert_eq!(p.match_score(&source), None, "{model} {label}");
            let s = registry.resolve(&source).unwrap();
            assert_ne!(s.polyp.id(), "polypous.phi3", "{model} {label}");
        }
    }
}

/// `phi3_fused`'s HF directory with `config.json` replaced by `config` (a file of
/// `fixtures/small/llm/phi3_fused/`), in a temporary directory.
fn hf_with_config(config: &str) -> PathBuf {
    let src = cache().join(MODEL);
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("phi3-{config}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    for f in [
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
    ] {
        std::fs::copy(src.join(f), dir.join(f)).unwrap();
    }
    std::fs::copy(
        root().join("fixtures/small/llm").join(MODEL).join(config),
        dir.join("config.json"),
    )
    .unwrap();
    dir
}

/// #129 D7: long-context RoPE is not supported in M3. Both configs of step 1 fail the definition's
/// `checks` (`check_failed`, an `UnsupportedModel` code) with a message that names the type.
#[test]
fn long_rope_configs_fail_with_the_scaling_type() {
    let Some(_) = sources(MODEL) else { return };
    let p = parse("phi3.polyp");
    for (config, kind) in [
        ("config_longrope.json", "longrope"),
        ("config_su.json", "su"),
    ] {
        let source = ModelSource::open(&hf_with_config(config), SourceFormat::Auto).unwrap();
        assert_eq!(p.match_score(&source), Some(1), "{config}");
        let r = check(&p, &source, Mode::Load);
        let failed: Vec<_> = r
            .diagnostics
            .items
            .iter()
            .filter(|d| d.severity == Severity::Error)
            .collect();
        assert_eq!(failed.len(), 1, "{config}:\n{}", r.diagnostics);
        assert_eq!(failed[0].code, Code::CheckFailed, "{config}");
        assert!(
            failed[0]
                .message
                .contains(&format!("RoPE scaling type '{kind}'")),
            "{config}: {}",
            failed[0].message
        );
        assert!(r.graphs.is_empty() && r.weight_maps.is_empty(), "{config}");
    }
}

/// A copy of the GGUF file at `src` with extra `F32` tensors appended, `(name, values)`: the tensor
/// count raised, their infos after the file's, their data after its data (GGUF v3, formats.md
/// §2.1). The metadata is copied byte for byte.
fn gguf_with_tensors(src: &Path, dst: &Path, extra: &[(&str, &[f32])]) {
    let f = GgufFile::open(src).unwrap();
    let bytes = std::fs::read(src).unwrap();
    let align = f.alignment();
    let data = f.data_offset() as usize;
    let infos: Vec<_> = f.tensors().collect();
    let info_len = |name: &str, ndims: usize| 8 + name.len() + 4 + 8 * ndims + 4 + 8;
    let section: usize = infos
        .iter()
        .map(|t| info_len(t.name(), t.shape().len()))
        .sum();
    // The tensor infos start where the first one's name is and end at most `align - 1` bytes
    // before the data (the padding).
    let first = infos[0].name();
    let mut probe = (first.len() as u64).to_le_bytes().to_vec();
    probe.extend_from_slice(first.as_bytes());
    let starts: Vec<usize> = (0..align as usize)
        .filter_map(|pad| data.checked_sub(section + pad))
        .filter(|&k| bytes[k..].starts_with(&probe))
        .filter(|&k| bytes[k + section..data].iter().all(|&b| b == 0))
        .collect();
    assert_eq!(starts.len(), 1, "the tensor infos of {}", src.display());
    let end = starts[0] + section;
    let pad = |n: usize| (n as u64).next_multiple_of(align) as usize;
    let mut out = bytes[..8].to_vec();
    out.extend_from_slice(&(infos.len() as u64 + extra.len() as u64).to_le_bytes());
    out.extend_from_slice(&bytes[16..end]);
    let mut offset = pad(bytes.len() - data);
    let mut tail = Vec::new();
    for (name, values) in extra {
        out.extend_from_slice(&(name.len() as u64).to_le_bytes());
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(&1u32.to_le_bytes()); // one dim
        out.extend_from_slice(&(values.len() as u64).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // GGML_TYPE_F32
        out.extend_from_slice(&(offset as u64).to_le_bytes());
        let mut d: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        d.resize(pad(d.len()), 0);
        offset += d.len();
        tail.extend(d);
    }
    out.resize(pad(out.len()), 0);
    let mut old = bytes[data..].to_vec();
    old.resize(pad(old.len()), 0);
    out.extend(old);
    out.extend(tail);
    std::fs::write(dst, out).unwrap();
}

/// #129 D7 for GGUF: llama.cpp's converter at the reference commit writes long-context RoPE as
/// the tensors `rope_factors_long.weight` and `rope_factors_short.weight` (`F32`,
/// `[rotary_dim / 2]`; testing-strategy.md §3.13 has no such file, since the tiny config has no
/// `long_factor`). `phi3_fused`'s F16 file with them added fails the definition's `checks`.
#[test]
fn a_gguf_file_with_long_rope_factors_fails() {
    let Some(_) = sources(MODEL) else { return };
    let p = parse("phi3.polyp");
    let src = cache().join(MODEL).join(format!("{MODEL}-f16.gguf"));
    let factors = [1.0f32; 24];
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
    for (name, extra) in [
        (
            "both",
            vec![
                ("rope_factors_long.weight", &factors[..]),
                ("rope_factors_short.weight", &factors[..]),
            ],
        ),
        ("long", vec![("rope_factors_long.weight", &factors[..])]),
    ] {
        let dst = dir.join(format!("phi3-rope-factors-{name}.gguf"));
        gguf_with_tensors(&src, &dst, &extra);
        // The copy reads back with the file's tensors unchanged.
        let (a, b) = (GgufFile::open(&src).unwrap(), GgufFile::open(&dst).unwrap());
        assert_eq!(b.tensor_count(), a.tensor_count() + extra.len());
        assert_eq!(
            b.tensor("blk.1.attn_qkv.weight").unwrap().data(),
            a.tensor("blk.1.attn_qkv.weight").unwrap().data()
        );
        assert_eq!(
            b.tensor("rope_factors_long.weight").unwrap().data(),
            &factors
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>()[..]
        );
        let source = ModelSource::open(&dst, SourceFormat::Auto).unwrap();
        assert_eq!(p.match_score(&source), Some(1), "{name}");
        let r = check(&p, &source, Mode::Load);
        let failed: Vec<_> = r
            .diagnostics
            .items
            .iter()
            .filter(|d| d.severity == Severity::Error)
            .collect();
        assert_eq!(failed.len(), 1, "{name}:\n{}", r.diagnostics);
        assert_eq!(failed[0].code, Code::CheckFailed, "{name}");
        assert!(
            failed[0].message.contains("RoPE scaling type longrope"),
            "{name}: {}",
            failed[0].message
        );
    }
    // The unchanged file passes.
    let source = ModelSource::open(&src, SourceFormat::Auto).unwrap();
    assert!(!check(&p, &source, Mode::Load).diagnostics.has_errors());
}
