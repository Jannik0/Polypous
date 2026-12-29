//! Pretrained models through the facade (public-api.md §1.5, issue #150 part A): the registry
//! (`register_polyp`, `register_polyp_json`, `polyps`, the chat-template check at registration),
//! `Engine::load` with its options, events, cancellation and error rows, the new `ModelInfo`
//! fields, `Model::run` without a session, `save` and `close`. The numerical comparison with
//! PyTorch is `llm_tiny.rs`.
//!
//! The tiny models: `python tools/reference/fetch_fixtures.py 'llm-tiny-*'`; tests that need them
//! print `SKIPPED` and pass without them.

#![allow(clippy::unwrap_used, clippy::expect_used)] // Test code: a panic is a test failure.
#![allow(clippy::result_large_err)] // `polypous::Error` is large by design (public-api.md §2 rule 7).

use std::path::{Path, PathBuf};

use polypous::{
    CancellationToken, DefinitionRef, DeviceId, Dtype, Engine, EngineConfig, ErrorKind,
    KvCacheDtype, LoadEvent, LoadOptions, LoadStage, ModelSource, NamedTensor, PolypOrigin, Task,
    TensorData,
};
use serde_json::{Value, json};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn tmp(name: &str) -> PathBuf {
    let d = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("pretrained-{name}"));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// An engine whose only device is an available CPU. No probe runs.
/// The number of built-in definitions: the files of `polyps/`.
fn builtins() -> usize {
    std::fs::read_dir(root().join("polyps"))
        .unwrap()
        .filter(|e| {
            e.as_ref()
                .unwrap()
                .path()
                .extension()
                .is_some_and(|x| x == "polyp")
        })
        .count()
}

fn cpu_engine() -> Engine {
    let cpu = json!({
        "id": {"backend": "cpu"}, "backend": "cpu", "name": "test cpu", "vendor": null,
        "driver": null, "kind": "cpu", "dedicated_memory": null, "free_memory": null,
        "unified_memory": true,
        "identity": { "pci_bus_id": null, "luid": null, "registry_id": null },
        "capabilities": { "f16": true, "bf16": true, "subgroup_size_min": null,
            "subgroup_size_max": null, "max_buffer_size": null, "max_shared_memory": null,
            "compute_units": null },
        "status": {"state": "available", "isolated": true}, "physical_gpu": null, "primary": false
    });
    let config = json!({ "probe_report": { "devices": [cpu], "isolated": true } });
    Engine::new(EngineConfig::from_json(&config.to_string()).unwrap()).unwrap()
}

/// A tiny model file or directory, or `None` with a `SKIPPED` line.
fn tiny(rel: &str) -> Option<PathBuf> {
    let p = root().join("fixtures/cache/llm-tiny").join(rel);
    let ok = if p.is_dir() {
        p.join("model.safetensors").exists()
    } else {
        p.exists()
    };
    if ok {
        Some(p)
    } else {
        eprintln!(
            "SKIPPED: {} is not fetched (python tools/reference/fetch_fixtures.py 'llm-tiny-*')",
            p.display()
        );
        None
    }
}

/// `polyps/llama.polyp` as JSON, to derive test definitions from.
fn llama_json() -> Value {
    serde_json::from_slice(&std::fs::read(root().join("polyps/llama.polyp")).unwrap()).unwrap()
}

/// A test definition: `llama.polyp` with another id (and its match).
fn test_def(id: &str, version: &str) -> Value {
    let mut v = llama_json();
    v["id"] = json!(id);
    v["version"] = json!(version);
    v
}

fn load(
    engine: &Engine,
    source: ModelSource,
    options: LoadOptions,
) -> (Result<polypous::Model, polypous::Error>, Vec<LoadEvent>) {
    let mut events = Vec::new();
    let r = engine.load(source, options, &CancellationToken::new(), |e| {
        events.push(e)
    });
    (r, events)
}

fn f32_options() -> LoadOptions {
    let mut o = LoadOptions::default();
    o.kv_cache_dtype = KvCacheDtype::F32;
    o
}

// ---- JSON forms ----

#[test]
fn options_and_events_json() {
    let o = LoadOptions::default();
    assert_eq!(
        o.to_json(),
        r#"{"device":null,"compute_dtype":"f32","kv_cache_dtype":"f16","definition":null}"#
    );
    assert_eq!(LoadOptions::from_json("{}").unwrap(), o);
    let o = LoadOptions::from_json(
        r#"{"device": {"backend": "cpu"}, "kv_cache_dtype": "compute", "compute_dtype": "f16",
            "definition": {"id": "polypous.llama"}}"#,
    )
    .unwrap();
    assert_eq!(o.device, Some(DeviceId::Cpu));
    assert_eq!(o.kv_cache_dtype, KvCacheDtype::Compute);
    assert_eq!(o.definition, Some(DefinitionRef::id("polypous.llama")));
    assert_eq!(
        LoadOptions::from_json(r#"{"definition": {"path": "my.polyp"}}"#)
            .unwrap()
            .definition,
        Some(DefinitionRef::path("my.polyp"))
    );
    for bad in [
        r#"{"x": 1}"#,
        r#"{"kv_cache_dtype": "f8"}"#,
        r#"{"definition": {"id": "a", "path": "b"}}"#,
        r#"{"definition": {"name": "a"}}"#,
        "[]",
    ] {
        assert_eq!(
            LoadOptions::from_json(bad).unwrap_err().kind,
            ErrorKind::InvalidInput,
            "{bad}"
        );
    }
    assert_eq!(
        LoadEvent::StageStarted {
            stage: LoadStage::OpenSource
        }
        .to_json(),
        r#"{"event":"stage_started","stage":"open_source"}"#
    );
    let e: LoadEvent = serde_json::from_str(
        r#"{"event":"weights_progress","params_done":1,"params_total":2,"bytes_done":3,"bytes_total":4}"#,
    )
    .unwrap();
    assert!(matches!(
        e,
        LoadEvent::WeightsProgress { params_done: 1, ref param, tensor: None, .. } if param.is_empty()
    ));
    let e = LoadEvent::WeightsProgress {
        param: "output.weight".into(),
        tensor: Some("output.weight".into()),
        params_done: 1,
        params_total: 2,
        bytes_done: 3,
        bytes_total: 4,
    };
    assert_eq!(
        e.to_json(),
        r#"{"event":"weights_progress","param":"output.weight","tensor":"output.weight","params_done":1,"params_total":2,"bytes_done":3,"bytes_total":4}"#
    );
}

// ---- the registry ----

#[test]
fn the_builtins_are_registered() {
    let engine = cpu_engine();
    let polyps = engine.polyps();
    let ids: Vec<&str> = polyps.iter().map(|p| p.id.as_str()).collect();
    assert_eq!(
        ids,
        [
            "polypous.gemma2",
            "polypous.llama",
            "polypous.mistral",
            "polypous.phi3",
            "polypous.qwen2"
        ]
    );
    assert!(
        polyps
            .iter()
            .all(|p| p.origin == PolypOrigin::Builtin && p.file.is_none())
    );
    assert_eq!(
        polyps
            .iter()
            .find(|p| p.id == "polypous.llama")
            .unwrap()
            .to_json(),
        r#"{"id":"polypous.llama","version":"1.0.0","name":"Llama-style decoder-only transformer","origin":"builtin","file":null}"#
    );
}

#[test]
fn registration_replaces_skips_and_reports() {
    let engine = cpu_engine();
    let r = engine
        .register_polyp_json(&test_def("test.llama", "1.0.0").to_string())
        .unwrap();
    assert_eq!(
        r.to_json(),
        r#"{"registered":[{"id":"test.llama","version":"1.0.0","file":null,"replaced":null}],"skipped":[]}"#
    );
    // A higher version of a built-in replaces it.
    let newer = test_def("polypous.llama", "1.1.0").to_string();
    let r = engine.register_polyp_json(&newer).unwrap();
    assert_eq!(r.registered[0].replaced.as_deref(), Some("1.0.0"));
    let p = engine
        .polyps()
        .into_iter()
        .find(|p| p.id == "polypous.llama")
        .unwrap();
    assert_eq!(
        (p.version.as_str(), p.origin),
        ("1.1.0", PolypOrigin::Registered)
    );
    // The same or a lower version is skipped.
    let r = engine
        .register_polyp_json(&test_def("polypous.llama", "1.0.0").to_string())
        .unwrap();
    assert!(r.registered.is_empty());
    assert_eq!(r.skipped.len(), 1);
    // Files and directories.
    let dir = tmp("register-dir");
    std::fs::write(dir.join("a.polyp"), test_def("test.a", "1.0.0").to_string()).unwrap();
    std::fs::write(dir.join("b.polyp"), test_def("test.b", "2.0.0").to_string()).unwrap();
    let r = engine.register_polyp(&dir).unwrap();
    assert_eq!(r.registered.len(), 2);
    assert_eq!(
        r.registered[0].file.as_deref(),
        Some(dir.join("a.polyp").as_path())
    );
    let listed = engine.polyps();
    let b = listed.iter().find(|p| p.id == "test.b").unwrap();
    assert_eq!(b.file.as_deref(), Some(dir.join("b.polyp").as_path()));
    // Another engine has only the built-ins (no global state).
    assert_eq!(cpu_engine().polyps().len(), builtins());
}

#[test]
fn registration_errors() {
    let engine = cpu_engine();
    // A file that can't be read.
    let e = engine.register_polyp("/nonexistent/x.polyp").unwrap_err();
    assert_eq!(e.kind, ErrorKind::Io);
    assert_eq!(
        e.context.operation.as_deref(),
        Some("engine_register_polyp")
    );
    assert!(
        e.message.starts_with("Could not register the definition: "),
        "{}",
        e.message
    );
    // An invalid definition: nothing is registered, all or nothing over a directory.
    let dir = tmp("register-invalid");
    std::fs::write(dir.join("a.polyp"), test_def("test.a", "1.0.0").to_string()).unwrap();
    std::fs::write(dir.join("b.polyp"), "{}").unwrap();
    let e = engine.register_polyp(&dir).unwrap_err();
    assert_eq!(e.kind, ErrorKind::InvalidInput);
    assert_eq!(
        e.context.file.as_deref(),
        Some(dir.join("b.polyp").to_str().unwrap())
    );
    assert_eq!(e.context.pointer.as_deref(), Some(""));
    assert!(e.context.details.is_some());
    assert_eq!(engine.polyps().len(), builtins());
    // The reserved prefix.
    let e = engine
        .register_polyp_json(&test_def("polypous.other", "1.0.0").to_string())
        .unwrap_err();
    assert_eq!(e.kind, ErrorKind::InvalidInput);
    assert!(e.context.details.unwrap().contains("reserved_id"));
}

/// PR 225: a chat template that doesn't compile is `invalid_component` at registration, for the
/// `from_model` fallback and for an `inline` template.
#[test]
fn a_template_that_does_not_compile_is_refused_at_registration() {
    let engine = cpu_engine();
    let mut v = test_def("test.bad", "1.0.0");
    v["pipeline"]["components"]["chat_template"]["fallback"]["template"] =
        json!("{% for m in messages %}");
    let e = engine.register_polyp_json(&v.to_string()).unwrap_err();
    assert_eq!(e.kind, ErrorKind::InvalidInput);
    assert_eq!(
        e.context.pointer.as_deref(),
        Some("/pipeline/components/chat_template/fallback/template")
    );
    assert!(
        e.context
            .details
            .as_deref()
            .unwrap()
            .contains("invalid_component")
    );
    let mut v = test_def("test.bad", "1.0.0");
    v["pipeline"]["components"]["chat_template"] =
        json!({"kind": "inline", "template": "{% if %}"});
    let dir = tmp("register-template");
    std::fs::write(dir.join("bad.polyp"), v.to_string()).unwrap();
    let e = engine.register_polyp(dir.join("bad.polyp")).unwrap_err();
    assert_eq!(e.kind, ErrorKind::InvalidInput);
    assert_eq!(
        e.context.pointer.as_deref(),
        Some("/pipeline/components/chat_template/template")
    );
    assert_eq!(engine.polyps().len(), builtins());
    // The same definition with a valid template registers.
    v["pipeline"]["components"]["chat_template"] =
        json!({"kind": "inline", "template": "{{ messages[0]['content'] }}"});
    engine.register_polyp_json(&v.to_string()).unwrap();
}

// ---- loading ----

/// The events of a load, in order (public-api.md §1.5, §4), and what the model reports.
#[test]
fn a_gguf_load_reports_its_events_and_info() {
    let Some(path) = tiny("llama_gqa/llama_gqa-q4_k_m.gguf") else {
        return;
    };
    let engine = cpu_engine();
    let (model, events) = load(&engine, ModelSource::path(&path), f32_options());
    let model = model.unwrap();
    let names: Vec<String> = events
        .iter()
        .map(|e| {
            let v: Value = serde_json::from_str(&e.to_json()).unwrap();
            match v["event"].as_str().unwrap() {
                "stage_started" => v["stage"].as_str().unwrap().to_string(),
                other => other.to_string(),
            }
        })
        .collect();
    let stages = [
        "open_source",
        "select_definition",
        "definition_selected",
        "hyperparameters",
        "instantiate",
        "components",
    ];
    assert_eq!(&names[..6], &stages);
    // The tiny GGUF has no chat template: the fallback, with a warning at `components`.
    assert_eq!(names[6], "warning");
    let w: Value = serde_json::from_str(&events[6].to_json()).unwrap();
    assert_eq!(w["code"], "chat_template_fallback");
    assert_eq!(w["tensor"], Value::Null);
    assert_eq!(&names[7..9], &["resolve_weights", "plan"]);
    assert_eq!(names[9], "upload_weights");
    let progress: Vec<&LoadEvent> = events
        .iter()
        .filter(|e| matches!(e, LoadEvent::WeightsProgress { .. }))
        .collect();
    let info = model.info();
    assert_eq!(progress.len(), info.params.len());
    for (i, e) in progress.iter().enumerate() {
        let LoadEvent::WeightsProgress {
            param,
            tensor,
            params_done,
            params_total,
            bytes_done,
            bytes_total,
        } = e
        else {
            unreachable!()
        };
        // The params in declaration order, each with its file tensor (a GGUF file of a weight
        // map names every one).
        assert_eq!(param, &info.params[i].name);
        assert!(tensor.as_deref().is_some_and(|t| !t.is_empty()), "{param}");
        assert_eq!(*params_done, i as u64 + 1);
        assert_eq!(*params_total, info.params.len() as u64);
        assert!(bytes_done <= bytes_total);
        if i + 1 == progress.len() {
            assert_eq!(bytes_done, bytes_total);
        }
    }
    assert_eq!(names.last().unwrap(), "loaded");
    assert_eq!(names.len(), 10 + progress.len() + 1);
    let LoadEvent::DefinitionSelected {
        id,
        origin,
        score,
        file,
        ..
    } = &events[2]
    else {
        panic!("{:?}", events[2])
    };
    assert_eq!(
        (id.as_str(), *origin, *score, file.as_ref()),
        ("polypous.llama", PolypOrigin::Builtin, Some(1), None)
    );
    let LoadEvent::Loaded { info: loaded } = events.last().unwrap() else {
        panic!()
    };
    assert_eq!(loaded, &info);
    // ModelInfo: definition, task, storage and quantized.
    let v: Value = serde_json::to_value(&info).unwrap();
    assert_eq!(
        v["definition"],
        json!({"id": "polypous.llama", "version": "1.0.0", "origin": "builtin", "file": null})
    );
    assert_eq!(v["task"], "text-generation");
    assert_eq!(info.task, Some(Task::TextGeneration));
    let param = |n: &str| info.params.iter().find(|p| p.name == n).unwrap();
    let q = param("layers.0.attn_q.weight");
    assert_eq!(
        (q.storage.as_str(), q.quantized, q.dtype),
        ("q4_k", true, Dtype::F32)
    );
    // Tied: the embedding is the output projection; Q6_K there (testing-strategy.md §3.13).
    let embed = param("embed.weight");
    assert_eq!((embed.storage.as_str(), embed.quantized), ("q6_k", true));
    let norm = param("norm.weight");
    assert_eq!((norm.storage.as_str(), norm.quantized), ("f32", false));
    // rope_freqs.weight, mapped to every layer's freq_factors (PR 157).
    let ff = param("layers.2.rope_freqs");
    assert_eq!(
        (ff.storage.as_str(), ff.quantized, ff.dtype),
        ("f32", false, Dtype::F32)
    );
    assert_eq!(info.compute_dtype, polypous::ComputeDtype::F32);
    assert!(info.state.iter().all(|s| s.dtype == Dtype::F32));
    assert_eq!(info.state.len(), 6);
    // `save` is unsupported; `close` frees the weights.
    let dir = tmp("save");
    let e = model
        .save(dir.join("g.json"), dir.join("w.safetensors"))
        .unwrap_err();
    assert_eq!(e.kind, ErrorKind::UnsupportedOperation);
    model.close();
    let e = model
        .run(vec![], vec![], &CancellationToken::new())
        .unwrap_err();
    assert_eq!(e.kind, ErrorKind::InvalidInput);
}

/// The default KV cache is f16; `compute` follows the compute dtype; a graph model has neither a
/// definition nor a task.
#[test]
fn kv_cache_dtypes_and_hf_loads() {
    let Some(dir) = tiny("mistral_swa") else {
        return;
    };
    let engine = cpu_engine();
    let (model, events) = load(&engine, ModelSource::hf_dir(&dir), LoadOptions::default());
    let model = model.unwrap();
    let info = model.info();
    assert!(info.state.iter().all(|s| s.dtype == Dtype::F16));
    assert_eq!(info.definition.as_ref().unwrap().id, "polypous.mistral");
    assert!(
        info.params
            .iter()
            .all(|p| p.storage == "f16" || p.storage == "f32")
    );
    assert!(info.params.iter().all(|p| !p.quantized));
    assert!(
        events
            .iter()
            .any(|e| matches!(e, LoadEvent::DefinitionSelected { score: Some(1), .. }))
    );
    let mut o = LoadOptions::default();
    o.kv_cache_dtype = KvCacheDtype::Compute;
    o.compute_dtype = polypous::ComputeDtype::F16;
    let (model, _) = load(&engine, ModelSource::hf_dir(&dir), o);
    let info = model.unwrap().info();
    assert_eq!(info.compute_dtype, polypous::ComputeDtype::F16);
    assert!(info.state.iter().all(|s| s.dtype == Dtype::F16));
}

/// A definition by id and by file; the explicit `mistral.polyp` for a Mistral GGUF.
#[test]
fn definitions_by_request() {
    let Some(path) = tiny("mistral_swa/mistral_swa-q8_0.gguf") else {
        return;
    };
    let engine = cpu_engine();
    let mut o = f32_options();
    o.definition = Some(DefinitionRef::id("polypous.mistral"));
    let (model, events) = load(&engine, ModelSource::gguf(&path), o);
    let info = model.unwrap().info();
    assert_eq!(info.definition.unwrap().id, "polypous.mistral");
    assert!(events.iter().any(|e| matches!(
        e,
        LoadEvent::DefinitionSelected {
            score: None,
            origin: PolypOrigin::Builtin,
            ..
        }
    )));
    // A file, used without registering it.
    let dir = tmp("by-path");
    let file = dir.join("mine.polyp");
    std::fs::write(&file, test_def("test.mine", "1.0.0").to_string()).unwrap();
    let mut o = f32_options();
    o.definition = Some(DefinitionRef::path(&file));
    let (model, events) = load(&engine, ModelSource::path(&path), o);
    let info = model.unwrap().info();
    let d = info.definition.unwrap();
    assert_eq!(
        (d.id.as_str(), d.origin, d.file.as_deref()),
        ("test.mine", PolypOrigin::File, Some(file.as_path()))
    );
    assert!(events.iter().any(|e| matches!(
        e,
        LoadEvent::DefinitionSelected {
            origin: PolypOrigin::File,
            score: None,
            ..
        }
    )));
    assert_eq!(engine.polyps().len(), builtins());
}

/// `Model::run` without a session: the pipeline's graph with the KV caches given as values.
#[test]
fn run_is_stateless_with_state_as_values() {
    let Some(path) = tiny("llama_mha/llama_mha-f16.gguf") else {
        return;
    };
    let engine = cpu_engine();
    let model = load(&engine, ModelSource::path(&path), f32_options())
        .0
        .unwrap();
    let info = model.info();
    let ctx = 8u64;
    let zeros = || -> Vec<NamedTensor> {
        info.state
            .iter()
            .map(|s| {
                let shape = vec![1, 4, ctx, 64];
                let n = shape.iter().product::<u64>() as usize * 4;
                NamedTensor::new(
                    s.name.clone(),
                    TensorData::new(Dtype::F32, shape, vec![0; n]).unwrap(),
                )
            })
            .collect()
    };
    let i64s = |v: &[i64]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let run = |ids: &[i64], past: i64, state| {
        model
            .run(
                vec![
                    NamedTensor::new(
                        "tokens",
                        TensorData::new(Dtype::I64, vec![1, ids.len() as u64], i64s(ids)).unwrap(),
                    ),
                    NamedTensor::new(
                        "past",
                        TensorData::new(Dtype::I64, vec![1], i64s(&[past])).unwrap(),
                    ),
                ],
                state,
                &CancellationToken::new(),
            )
            .unwrap()
    };
    let a = run(&[0, 5, 9], 0, zeros());
    let b = run(&[0, 5, 9], 0, zeros());
    // The same values give the same logits: nothing is kept between calls.
    assert_eq!(a.output("logits"), b.output("logits"));
    assert_eq!(a.output("logits").unwrap().shape, vec![1, 1, 512]);
    // Feeding the returned state continues the sequence.
    let c = run(&[7], 3, a.state.clone());
    let d = run(&[0, 5, 9, 7], 0, zeros());
    let close = |x: &TensorData, y: &TensorData| {
        let f = |t: &TensorData| -> Vec<f32> {
            t.bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect()
        };
        f(x).iter()
            .zip(f(y))
            .all(|(a, b)| (a - b).abs() <= 1e-4 + 1e-4 * b.abs())
    };
    assert!(close(
        c.output("logits").unwrap(),
        d.output("logits").unwrap()
    ));
}

/// The token is checked before each stage and after each uploaded param: cancelling at any event
/// gives `Cancelled`, and no `loaded` event.
#[test]
fn cancellation_at_every_stage() {
    let Some(path) = tiny("llama_mha/llama_mha-q4_k_m.gguf") else {
        return;
    };
    let engine = cpu_engine();
    // The number of events of a full load.
    let (_, all) = load(&engine, ModelSource::path(&path), f32_options());
    assert!(matches!(all.last(), Some(LoadEvent::Loaded { .. })));
    for at in 0..all.len() - 1 {
        let cancel = CancellationToken::new();
        let mut seen = Vec::new();
        let r = engine.load(ModelSource::path(&path), f32_options(), &cancel, |e| {
            if seen.len() == at {
                cancel.cancel();
            }
            seen.push(e);
        });
        let e = r.unwrap_err();
        assert_eq!(
            e.kind,
            ErrorKind::Cancelled,
            "cancelled at event {at}: {}",
            e.message
        );
        assert_eq!(e.context.operation.as_deref(), Some("engine_load"));
        assert!(!seen.iter().any(|e| matches!(e, LoadEvent::Loaded { .. })));
        // The token is checked before the next stage and after each param: no stage starts
        // and no further param is uploaded after the cancel.
        assert!(
            !seen[at + 1..].iter().any(|e| matches!(
                e,
                LoadEvent::StageStarted { .. } | LoadEvent::WeightsProgress { .. }
            )),
            "cancelled at event {at}: {:?}",
            &seen[at + 1..]
        );
    }
    // A token cancelled before the call.
    let cancel = CancellationToken::new();
    cancel.cancel();
    let mut n = 0;
    let e = engine
        .load(ModelSource::path(&path), f32_options(), &cancel, |_| n += 1)
        .unwrap_err();
    assert_eq!((e.kind, n), (ErrorKind::Cancelled, 0));
}

/// The rows of public-api.md §1.5's error table that concern loading.
#[test]
fn load_errors() {
    let engine = cpu_engine();
    let opts = f32_options;
    let err = |source: ModelSource, o: LoadOptions| load(&engine, source, o).0.unwrap_err();
    // Device unknown.
    let mut o = opts();
    o.device = Some(DeviceId::parse("cuda:7").unwrap());
    let e = err(ModelSource::path("x.gguf"), o);
    assert_eq!(e.kind, ErrorKind::BackendUnavailable);
    assert_eq!(e.context.device.as_deref(), Some("cuda:7"));
    // A model file that can't be read.
    let e = err(ModelSource::gguf("/nonexistent/m.gguf"), opts());
    assert_eq!(e.kind, ErrorKind::Io);
    assert_eq!(e.context.file.as_deref(), Some("/nonexistent/m.gguf"));
    assert_eq!(e.context.operation.as_deref(), Some("engine_load"));
    assert!(
        e.message.starts_with("Could not load the model: "),
        "{}",
        e.message
    );
    // Unknown model format.
    let dir = tmp("errors");
    let bin = dir.join("model.bin");
    std::fs::write(&bin, b"not a model").unwrap();
    let e = err(ModelSource::path(&bin), opts());
    assert_eq!(e.kind, ErrorKind::UnsupportedModel);
    assert!(e.context.file.is_some());
    // A malformed GGUF header.
    let bad = dir.join("bad.gguf");
    std::fs::write(&bad, b"GGUF\x03\x00\x00\x00").unwrap();
    let e = err(ModelSource::path(&bad), opts());
    assert_eq!(e.kind, ErrorKind::InvalidInput, "{}", e.message);
    // A GGUF version Polypous doesn't support.
    let v9 = dir.join("v9.gguf");
    let mut bytes = b"GGUF".to_vec();
    bytes.extend(9u32.to_le_bytes());
    bytes.extend(0u64.to_le_bytes());
    bytes.extend(0u64.to_le_bytes());
    std::fs::write(&v9, bytes).unwrap();
    let e = err(ModelSource::path(&v9), opts());
    assert_eq!(e.kind, ErrorKind::UnsupportedModel, "{}", e.message);
    // An HF directory with malformed JSON: `UnsupportedModel` (`metadata_type`), naming the
    // directory, as polyp-format.md §6.2 and `polyp validate` have it (owner decision on PR 232).
    let hf = dir.join("hf");
    std::fs::create_dir_all(&hf).unwrap();
    std::fs::write(hf.join("config.json"), "{").unwrap();
    let e = err(ModelSource::path(&hf), opts());
    assert_eq!(e.kind, ErrorKind::UnsupportedModel, "{}", e.message);
    assert!(e.context.details.unwrap().contains("metadata_type"));
    assert_eq!(e.context.file.as_deref(), Some(hf.to_str().unwrap()));
    // An HF directory with a malformed safetensors header: `InvalidInput`, as a GGUF header.
    let st = dir.join("hf-bad-weights");
    std::fs::create_dir_all(&st).unwrap();
    std::fs::write(st.join("config.json"), r#"{"model_type": "llama"}"#).unwrap();
    std::fs::write(
        st.join("model.safetensors"),
        b"\x08\x00\x00\x00\x00\x00\x00\x00{\"a\":",
    )
    .unwrap();
    let e = err(ModelSource::path(&st), opts());
    assert_eq!(e.kind, ErrorKind::InvalidInput, "{}", e.message);
    assert!(
        e.context
            .file
            .as_deref()
            .unwrap()
            .ends_with("model.safetensors"),
        "{:?}",
        e.context.file
    );
    // A definition file that can't be read, or is invalid.
    let Some(gguf) = tiny("llama_mha/llama_mha-q8_0.gguf") else {
        return;
    };
    let mut o = opts();
    o.definition = Some(DefinitionRef::path("/nonexistent/d.polyp"));
    let e = err(ModelSource::path(&gguf), o);
    assert_eq!(e.kind, ErrorKind::Io);
    let invalid = dir.join("invalid.polyp");
    std::fs::write(&invalid, "{}").unwrap();
    let mut o = opts();
    o.definition = Some(DefinitionRef::path(&invalid));
    let e = err(ModelSource::path(&gguf), o);
    assert_eq!(e.kind, ErrorKind::InvalidInput);
    assert_eq!(e.context.file.as_deref(), Some(invalid.to_str().unwrap()));
    // An unknown id.
    let mut o = opts();
    o.definition = Some(DefinitionRef::id("test.none"));
    let e = err(ModelSource::path(&gguf), o);
    assert_eq!(e.kind, ErrorKind::InvalidInput);
    assert!(e.context.details.unwrap().contains("unknown_definition"));
    // Ambiguous: two definitions match equally well.
    let engine2 = cpu_engine();
    engine2
        .register_polyp_json(&test_def("test.twin", "1.0.0").to_string())
        .unwrap();
    let e = load(&engine2, ModelSource::path(&gguf), opts())
        .0
        .unwrap_err();
    assert_eq!(e.kind, ErrorKind::InvalidInput);
    assert!(
        e.message.contains("polypous.llama") && e.message.contains("test.twin"),
        "{}",
        e.message
    );
    // No definition matches.
    let Some(mha) = tiny("llama_mha") else { return };
    let other = dir.join("unsupported");
    std::fs::create_dir_all(&other).unwrap();
    for f in [
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
    ] {
        std::fs::copy(mha.join(f), other.join(f)).unwrap();
    }
    let mut config: Value =
        serde_json::from_slice(&std::fs::read(mha.join("config.json")).unwrap()).unwrap();
    config["model_type"] = json!("gpt_neox");
    std::fs::write(other.join("config.json"), config.to_string()).unwrap();
    let e = err(ModelSource::path(&other), opts());
    assert_eq!(e.kind, ErrorKind::UnsupportedModel);
    assert!(e.message.contains("gpt_neox"), "{}", e.message);
    // The model doesn't fit the definition: a failing check.
    let mut v = test_def("test.strict", "1.0.0");
    v["checks"] = json!([{ "expr": "n_layers > 100", "message": "Needs more than 100 layers, not ${n_layers}." }]);
    let strict = dir.join("strict.polyp");
    std::fs::write(&strict, v.to_string()).unwrap();
    let mut o = opts();
    o.definition = Some(DefinitionRef::path(&strict));
    let e = err(ModelSource::path(&gguf), o);
    assert_eq!(e.kind, ErrorKind::UnsupportedModel);
    assert_eq!(
        e.message,
        "Could not load the model: Needs more than 100 layers, not 2."
    );
    assert_eq!(e.context.pointer.as_deref(), Some("/checks/0"));
    assert_eq!(e.context.file.as_deref(), Some(strict.to_str().unwrap()));
    // A tensor with the wrong shape (a definition whose rule maps the wrong tensor).
    let text = std::fs::read_to_string(root().join("polyps/llama.polyp"))
        .unwrap()
        .replace("\"blk.{i}.ffn_up.weight\"", "\"blk.{i}.ffn_down.weight\"")
        .replace("\"polypous.llama\"", "\"test.shape\"");
    let shape = dir.join("shape.polyp");
    std::fs::write(&shape, text).unwrap();
    let mut o = opts();
    o.definition = Some(DefinitionRef::path(&shape));
    let e = err(ModelSource::path(&gguf), o);
    assert_eq!(e.kind, ErrorKind::UnsupportedModel);
    assert_eq!(e.context.tensor.as_deref(), Some("blk.0.ffn_down.weight"));
    // `text_generation`-free checks of the model handle are in the other tests; a graph model
    // reports no definition.
}

/// A model from `load_graph` has no definition and no task, and its params report their storage.
#[test]
fn graph_models_report_no_definition() {
    let engine = cpu_engine();
    let graph = polypous::Graph::from_json(
        r#"{"format": "polypous.graph", "format_version": 1, "opsets": {"nn": 1},
            "dims": {"batch": {}},
            "inputs": [{"name": "x", "dtype": "float", "shape": ["batch", 2]}],
            "outputs": [{"name": "y", "value": "fc"}],
            "params": [{"name": "w", "dtype": "float", "shape": [3, 2]}],
            "nodes": [{"id": "fc", "op": "nn.linear", "inputs": {"x": "x"}, "params": {"weight": "w"}}]}"#,
    )
    .unwrap();
    let dir = tmp("graph");
    let w = dir.join("w.safetensors");
    polypous::tensor_file::write(
        &w,
        &[NamedTensor::new(
            "w",
            TensorData::new(Dtype::F16, vec![3, 2], vec![0; 12]).unwrap(),
        )],
    )
    .unwrap();
    let mut o = polypous::GraphLoadOptions::default();
    o.weights = Some(w);
    let model = engine
        .load_graph(&graph, o, &CancellationToken::new())
        .unwrap();
    let v: Value = serde_json::to_value(model.info()).unwrap();
    assert_eq!(v["definition"], Value::Null);
    assert_eq!(v["task"], Value::Null);
    assert_eq!(v["params"][0]["storage"], "f16");
    assert_eq!(v["params"][0]["quantized"], false);
}

fn _assert_handles() {
    fn is<T: Send + Sync + 'static>() {}
    is::<Engine>();
    is::<polypous::Model>();
    let _ = Path::new("");
}

/// A KV cache dtype the device lacks is `UnsupportedOperation` naming the device (public-api.md
/// §1.5): `bf16` on Vulkan (docs/status.md §4, #173). On CUDA `bf16` works, so there the load
/// succeeds.
#[cfg(any(feature = "vulkan", feature = "cuda", feature = "metal"))]
#[test]
#[ignore = "gpu"]
fn a_kv_cache_dtype_the_device_lacks_is_unsupported() {
    let Some(path) = tiny("llama_mha/llama_mha-q4_k_m.gguf") else {
        return;
    };
    let dir = tmp("gpu-probe");
    let mut config = EngineConfig::default();
    config.software_rasterizers =
        std::env::var("POLYPOUS_TEST_SOFTWARE_VULKAN").is_ok_and(|v| v == "1");
    config.probe_cache_dir = Some(dir.join("probe-cache"));
    let engine = Engine::new(config).unwrap();
    let devices: Vec<_> = engine
        .devices()
        .into_iter()
        .filter(|d| d.backend != polypous::BackendKind::Cpu && d.status.is_available())
        .collect();
    assert!(!devices.is_empty(), "no available GPU device");
    for d in devices {
        let mut o = LoadOptions::default();
        o.device = Some(d.id);
        o.kv_cache_dtype = KvCacheDtype::Bf16;
        let r = load(&engine, ModelSource::path(&path), o).0;
        if d.capabilities.bf16 {
            r.unwrap();
            eprintln!("SUMMARY bf16 kv cache {}: loads", d.id);
        } else {
            let e = r.unwrap_err();
            assert_eq!(
                e.kind,
                ErrorKind::UnsupportedOperation,
                "{}: {}",
                d.id,
                e.message
            );
            assert_eq!(e.context.device.as_deref(), Some(d.id.to_string().as_str()));
            eprintln!("SUMMARY bf16 kv cache {}: unsupported_operation", d.id);
        }
    }
}
