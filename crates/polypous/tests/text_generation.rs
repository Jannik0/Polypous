//! Text generation through the facade (public-api.md §1.5, pipelines.md §2; issue #150 part B):
//! `Model::text_generation`, `TextGeneration` (`new_session`, `info`, `tokenize`, `detokenize`,
//! `render_prompt`), `TextSession` (`generate`, `reset`, `info`, `tokens`, `close`), the closed
//! state after `Model::close`, the JSON forms, and every error row of §1.5's table and of
//! pipelines.md §2.8 that the facade maps. The numerical comparison with llama.cpp is
//! `llm_tiny_llamacpp.rs`.
//!
//! The tiny models: `python tools/reference/fetch_fixtures.py 'llm-tiny-*'`; tests that need them
//! print `SKIPPED` and pass without them.

#![allow(clippy::unwrap_used, clippy::expect_used)] // Test code: a panic is a test failure.
#![allow(clippy::result_large_err)] // `polypous::Error` is large by design (public-api.md §2 rule 7).

use std::path::{Path, PathBuf};

use polypous::text::{ContextOverflow, FinishReason, StopReason};
use polypous::{
    CancellationToken, DefinitionRef, Dtype, Engine, EngineConfig, Error, ErrorKind, KvCacheDtype,
    LoadOptions, Message, Model, ModelSource, NamedTensor, TensorData, TextEvent, TextGeneration,
    TextRequest, TextSession, TextSessionOptions,
};
use serde_json::{Value, json};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn tmp(name: &str) -> PathBuf {
    let d = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("text-{name}"));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// An engine whose only device is an available CPU. No probe runs.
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

const GGUF: &str = "llama_gqa/llama_gqa-q4_k_m.gguf";

/// The prompt `short` of `fixtures/small/llm/tiny.json` and its ids.
fn short_prompt() -> (String, Vec<u32>) {
    let suite: Value = serde_json::from_slice(
        &std::fs::read(root().join("fixtures/small/llm/tiny.json")).unwrap(),
    )
    .unwrap();
    let p = &suite["prompts"][0];
    assert_eq!(p["name"], "short");
    (
        p["text"].as_str().unwrap().to_string(),
        p["ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| u32::try_from(v.as_u64().unwrap()).unwrap())
            .collect(),
    )
}

fn load_with(engine: &Engine, path: &Path, definition: Option<DefinitionRef>) -> Model {
    let mut o = LoadOptions::default();
    o.definition = definition;
    engine
        .load(
            ModelSource::path(path),
            o,
            &CancellationToken::new(),
            |_| {},
        )
        .unwrap_or_else(|e| panic!("load: {} {:?}", e.message, e.context))
}

/// `polyps/llama.polyp` with `edit` applied, written to `dir`; its `DefinitionRef`.
fn variant(dir: &Path, name: &str, edit: impl FnOnce(&mut Value)) -> DefinitionRef {
    let mut v: Value =
        serde_json::from_slice(&std::fs::read(root().join("polyps/llama.polyp")).unwrap()).unwrap();
    v["id"] = json!(format!("test.{name}"));
    edit(&mut v);
    let file = dir.join(format!("{name}.polyp"));
    std::fs::write(&file, serde_json::to_string_pretty(&v).unwrap()).unwrap();
    DefinitionRef::path(file)
}

fn greedy(request: TextRequest, max_tokens: u32) -> TextRequest {
    let mut r = request;
    r.temperature = Some(0.0);
    r.max_tokens = Some(Some(max_tokens));
    r
}

/// Asserts kind, operation and message prefix.
#[track_caller]
fn assert_error(e: &Error, kind: ErrorKind, operation: &str, prefix: &str) {
    assert_eq!(e.kind, kind, "{e:?}");
    assert_eq!(e.context.operation.as_deref(), Some(operation), "{e:?}");
    assert!(
        e.message.starts_with(&format!("{prefix}: ")),
        "{}",
        e.message
    );
    assert!(e.message.ends_with(['.', '!', '?']), "{}", e.message);
}

fn _assert_handles() {
    fn is<T: Clone + Send + Sync + 'static>() {}
    is::<TextGeneration>();
    is::<TextSession>();
    is::<TextRequest>();
    is::<TextSessionOptions>();
}

// ---- JSON forms ----

#[test]
fn json_forms_and_readers() {
    let r = polypous::text::request_from_json(
        r#"{"messages": [{"role": "user", "content": "Hi"}], "temperature": 0, "max_tokens": 4}"#,
    )
    .unwrap();
    assert_eq!(r.messages().unwrap(), &[Message::user("Hi")]);
    assert_eq!(polypous::text::request_from_json(&r.to_json()).unwrap(), r);
    let e =
        polypous::text::request_from_json(r#"{"prompt": "x", "temperature": 1e-7}"#).unwrap_err();
    assert_error(
        &e,
        ErrorKind::InvalidInput,
        "text_request_from_json",
        "The input is not valid",
    );
    assert_eq!(e.context.pointer.as_deref(), Some("/temperature"));
    // `From<PipelineError>`: the same kind and context, no prefix.
    let p = TextRequest::from_json(r#"{"prompt": "x", "temperature": 1e-7}"#).unwrap_err();
    let e2 = Error::from(p);
    assert_eq!(e2.kind, ErrorKind::InvalidInput);
    assert_eq!(e2.context.pointer.as_deref(), Some("/temperature"));

    let o = polypous::text::session_options_from_json(
        r#"{"max_context": 64, "context_overflow": "truncate_oldest", "prefill_chunk": 8}"#,
    )
    .unwrap();
    assert_eq!(o.max_context, Some(64));
    assert_eq!(o.context_overflow, ContextOverflow::TruncateOldest);
    assert_eq!(
        o.to_json(),
        r#"{"max_context":64,"context_overflow":"truncate_oldest","prefill_chunk":8}"#
    );
    assert_eq!(
        TextSessionOptions::default().to_json(),
        r#"{"max_context":null,"context_overflow":"error","prefill_chunk":512}"#
    );
    for bad in [r#"{"max_ctx": 1}"#, "[]", r#"{"prefill_chunk": 1.5}"#] {
        let e = polypous::text::session_options_from_json(bad).unwrap_err();
        assert_eq!(e.kind, ErrorKind::InvalidInput, "{bad}");
        assert_eq!(
            e.context.operation.as_deref(),
            Some("text_session_options_from_json")
        );
    }
    let p =
        polypous::text::rendered_prompt_from_json(r#"{"text": null, "tokens": [1, 2]}"#).unwrap();
    assert_eq!(p.tokens, vec![1, 2]);
    assert_eq!(p.to_json(), r#"{"text":null,"tokens":[1,2]}"#);
    assert!(polypous::text::rendered_prompt_from_json("{}").is_err());
}

// ---- TextGeneration ----

#[test]
fn info_tokenize_detokenize_and_render_prompt() {
    let Some(path) = tiny(GGUF) else { return };
    let engine = cpu_engine();
    let model = load_with(&engine, &path, None);
    let chat = model.text_generation().unwrap();
    let info: Value = serde_json::from_str(&chat.info().to_json()).unwrap();
    assert_eq!(
        info,
        json!({
            "tokenizer": "gguf", "n_vocab": 512,
            "bos": {"id": 0, "text": info["bos"]["text"]},
            "eos": {"id": 1, "text": info["eos"]["text"]},
            "add_bos": true, "add_eos": false, "eog": [1],
            "chat_template": "fallback",
            "context": {"limit": 512, "default": 512},
            "defaults": {"max_tokens": null, "temperature": 0.8, "top_k": 40, "top_p": 0.95,
                         "min_p": 0.05, "repeat_penalty": 1.0, "repeat_last_n": 64}
        })
    );

    let (text, ids) = short_prompt();
    assert_eq!(chat.tokenize(&text, true).unwrap(), ids);
    assert_eq!(chat.tokenize(&text, false).unwrap(), ids[1..]);
    // Special tokens are parsed.
    let bos = chat.info().bos.unwrap();
    assert_eq!(chat.tokenize(&bos.text, false).unwrap(), vec![bos.id]);
    assert_eq!(chat.detokenize(&ids[1..]).unwrap(), text);
    assert_eq!(chat.detokenize(&[]).unwrap(), "");
    let e = chat.detokenize(&[ids[1], 512]).unwrap_err();
    assert_error(
        &e,
        ErrorKind::InvalidInput,
        "text_detokenize",
        "Could not detokenize the ids",
    );
    assert_eq!(e.context.pointer.as_deref(), Some("/1"));

    let p = chat.render_prompt(&TextRequest::prompt(&text)).unwrap();
    assert_eq!((p.text, p.tokens), (None, ids.clone()));
    let p = chat
        .render_prompt(&TextRequest::chat(vec![Message::user("Hi")]))
        .unwrap();
    let rendered = p.text.unwrap();
    assert!(
        rendered.starts_with(&format!("{}<|start_header_id|>user", bos.text)),
        "{rendered}"
    );
    assert_eq!(p.tokens[0], bos.id);
    // Contents are plain text by default, parsed with the opt-in (pipelines.md §2.2.1).
    let mut r = TextRequest::chat(vec![Message::user(bos.text.clone())]);
    let plain = chat.render_prompt(&r).unwrap().tokens;
    r.parse_special_in_content = Some(true);
    let parsed = chat.render_prompt(&r).unwrap().tokens;
    assert_eq!(parsed.iter().filter(|&&t| t == bos.id).count(), 2);
    assert_eq!(plain.iter().filter(|&&t| t == bos.id).count(), 1);
    // The request's errors, before any session.
    let mut bad = TextRequest::prompt("x");
    bad.top_p = Some(2.0);
    let e = chat.render_prompt(&bad).unwrap_err();
    assert_error(
        &e,
        ErrorKind::InvalidInput,
        "text_render_prompt",
        "Could not render the prompt",
    );
    assert_eq!(e.context.pointer.as_deref(), Some("/top_p"));
}

// ---- sessions ----

#[test]
fn greedy_generation_events_prefix_reuse_and_reset() {
    let Some(path) = tiny(GGUF) else { return };
    let engine = cpu_engine();
    let model = load_with(&engine, &path, None);
    let chat = model.text_generation().unwrap();
    let session = chat
        .new_session(TextSessionOptions {
            max_context: Some(128),
            prefill_chunk: 5,
            ..TextSessionOptions::default()
        })
        .unwrap();
    let info: Value = serde_json::from_str(&session.info().to_json()).unwrap();
    assert_eq!(info["max_context"], 128);
    assert_eq!(info["tokens"], 0);
    assert_eq!(info["kv_cache_dtype"], "f16");
    assert!(info["kv_cache_bytes"].as_u64().unwrap() > 0);

    let (text, ids) = short_prompt();
    let mut events = Vec::new();
    let result = session
        .generate(
            greedy(TextRequest::prompt(&text), 8),
            &CancellationToken::new(),
            |e| events.push(e),
        )
        .unwrap();
    assert_eq!(result.finish_reason, FinishReason::Length);
    assert_eq!(result.tokens.len(), 8);
    assert_eq!(result.usage.prompt_tokens, ids.len() as u64);
    assert_eq!(result.usage.cached_tokens, 0);
    assert_eq!(result.usage.completion_tokens, 8);
    assert!(
        matches!(events[0], TextEvent::PromptProcessed { prompt_tokens, .. } if prompt_tokens == ids.len() as u64)
    );
    let mut text_out = String::new();
    let mut token_ids = Vec::new();
    for e in &events[1..events.len() - 1] {
        let TextEvent::Token { id, text_delta } = e else {
            panic!("{e:?}")
        };
        token_ids.push(*id);
        text_out.push_str(text_delta);
    }
    let TextEvent::Finished {
        text_delta,
        result: r,
    } = events.last().unwrap()
    else {
        panic!()
    };
    text_out.push_str(text_delta);
    assert_eq!(**r, result);
    assert_eq!(token_ids, result.tokens);
    assert_eq!(text_out, result.text);
    assert_eq!(chat.detokenize(&result.tokens).unwrap(), result.text);
    // The last sampled token isn't processed (`length`).
    let mut expected = ids.clone();
    expected.extend(&result.tokens[..7]);
    assert_eq!(session.tokens(), expected);
    assert_eq!(session.info().tokens, expected.len() as u64);
    // The JSON forms of events and results.
    let v: Value = serde_json::from_str(&events.last().unwrap().to_json()).unwrap();
    assert_eq!(v["event"], "finished");
    assert_eq!(v["result"]["finish_reason"], "length");
    assert_eq!(v["result"]["stop"], Value::Null);

    // The same prompt again: prefix reuse, greedy gives the same tokens.
    let again = session
        .generate(
            greedy(TextRequest::prompt(&text), 8),
            &CancellationToken::new(),
            |_| {},
        )
        .unwrap();
    assert_eq!(again.usage.cached_tokens, ids.len() as u64 - 1);
    assert_eq!(again.tokens, result.tokens);
    // A clone is the same session.
    assert_eq!(session.clone().tokens(), session.tokens());

    session.reset().unwrap();
    assert!(session.tokens().is_empty());
    let fresh = session
        .generate(
            greedy(TextRequest::prompt(&text), 8),
            &CancellationToken::new(),
            |_| {},
        )
        .unwrap();
    assert_eq!(fresh.usage.cached_tokens, 0);
    assert_eq!(fresh.tokens, result.tokens);

    // A cancelled call returns its partial result.
    let cancel = CancellationToken::new();
    let r = session
        .generate(greedy(TextRequest::prompt("Alice"), 16), &cancel, |e| {
            if matches!(e, TextEvent::Token { .. }) {
                cancel.cancel();
            }
        })
        .unwrap();
    assert_eq!(r.finish_reason, FinishReason::Cancelled);
    assert_eq!(r.tokens.len(), 1);

    // A chat request with an EOG or length finish, and a stop string.
    let r = session
        .generate(
            greedy(TextRequest::chat(vec![Message::user("Alice")]), 4),
            &CancellationToken::new(),
            |_| {},
        )
        .unwrap();
    assert!(matches!(
        r.finish_reason,
        FinishReason::Length | FinishReason::Stop
    ));
    let mut req = greedy(TextRequest::prompt(&text), 8);
    let stop: String = result.text.chars().skip(2).take(2).collect();
    if !stop.trim().is_empty() {
        req.stop = vec![stop.clone()];
        let r = session
            .generate(req, &CancellationToken::new(), |_| {})
            .unwrap();
        assert_eq!(r.finish_reason, FinishReason::Stop);
        assert_eq!(r.stop, Some(StopReason::String { string: stop }));
    }
}

/// `session.close()` (public-api.md §1.5): later calls on any clone are `InvalidInput`, `info`
/// still works, idempotent; from the callback of a running `generate` it doesn't wait.
#[test]
fn session_close() {
    let Some(path) = tiny(GGUF) else { return };
    let engine = cpu_engine();
    let model = load_with(&engine, &path, None);
    let chat = model.text_generation().unwrap();
    let options = TextSessionOptions {
        max_context: Some(32),
        ..TextSessionOptions::default()
    };
    let session = chat.new_session(options.clone()).unwrap();
    let clone = session.clone();
    session
        .generate(
            greedy(TextRequest::prompt("Alice"), 2),
            &CancellationToken::new(),
            |_| {},
        )
        .unwrap();
    session.close();
    session.close();
    let info = clone.info();
    assert_eq!(
        (info.max_context, info.tokens, info.kv_cache_bytes),
        (32, 0, 0)
    );
    let e = clone
        .generate(
            TextRequest::prompt("Alice"),
            &CancellationToken::new(),
            |_| {},
        )
        .unwrap_err();
    assert_error(
        &e,
        ErrorKind::InvalidInput,
        "text_generate",
        "Text generation failed",
    );
    assert!(e.message.contains("closed"), "{}", e.message);
    let e = clone.reset().unwrap_err();
    assert_error(
        &e,
        ErrorKind::InvalidInput,
        "text_session_reset",
        "Could not reset the session",
    );

    // From the callback: the call finishes, then the caches are freed.
    let session = chat.new_session(options).unwrap();
    let inner = session.clone();
    let mut tokens = 0;
    let r = session
        .generate(
            greedy(TextRequest::prompt("Alice"), 4),
            &CancellationToken::new(),
            |e| {
                if matches!(e, TextEvent::Token { .. }) {
                    tokens += 1;
                    inner.close();
                }
            },
        )
        .unwrap();
    assert_eq!(r.tokens.len(), 4);
    assert_eq!(tokens, 4);
    assert_eq!(session.info().kv_cache_bytes, 0);
    assert!(
        session
            .generate(TextRequest::prompt("A"), &CancellationToken::new(), |_| {})
            .is_err()
    );
}

/// After `Model::close`, every session of the model and the `TextGeneration` fail with
/// `InvalidInput`; `info` still works (public-api.md §1.5).
#[test]
fn model_close_ends_every_handle() {
    let Some(path) = tiny(GGUF) else { return };
    let engine = cpu_engine();
    let model = load_with(&engine, &path, None);
    let chat = model.text_generation().unwrap();
    let session = chat
        .new_session(TextSessionOptions {
            max_context: Some(32),
            ..TextSessionOptions::default()
        })
        .unwrap();
    session
        .generate(
            greedy(TextRequest::prompt("Alice"), 2),
            &CancellationToken::new(),
            |_| {},
        )
        .unwrap();
    let info_before = chat.info();
    model.close();
    model.close();

    let closed = |e: Error, op: &str, prefix: &str| {
        assert_error(&e, ErrorKind::InvalidInput, op, prefix);
        assert!(e.message.contains("model was closed"), "{}", e.message);
    };
    closed(
        session
            .generate(
                TextRequest::prompt("Alice"),
                &CancellationToken::new(),
                |_| {},
            )
            .unwrap_err(),
        "text_generate",
        "Text generation failed",
    );
    closed(
        session.reset().unwrap_err(),
        "text_session_reset",
        "Could not reset the session",
    );
    let info = session.info();
    assert_eq!(
        (info.max_context, info.tokens, info.kv_cache_bytes),
        (32, 0, 0)
    );
    assert!(session.tokens().is_empty());
    session.close();
    closed(
        chat.new_session(TextSessionOptions::default()).unwrap_err(),
        "text_new_session",
        "Could not create the session",
    );
    closed(
        chat.tokenize("Alice", true).unwrap_err(),
        "text_tokenize",
        "Could not tokenize the text",
    );
    closed(
        chat.detokenize(&[2]).unwrap_err(),
        "text_detokenize",
        "Could not detokenize the ids",
    );
    closed(
        chat.render_prompt(&TextRequest::prompt("Alice"))
            .unwrap_err(),
        "text_render_prompt",
        "Could not render the prompt",
    );
    assert_eq!(chat.info(), info_before);
    closed(
        model.text_generation().unwrap_err(),
        "model_text_generation",
        "Text generation failed",
    );
}

/// `Model::close` from the callback of a running `generate`: that call finishes, later ones fail.
#[test]
fn model_close_during_generate() {
    let Some(path) = tiny(GGUF) else { return };
    let engine = cpu_engine();
    let model = load_with(&engine, &path, None);
    let chat = model.text_generation().unwrap();
    let session = chat
        .new_session(TextSessionOptions {
            max_context: Some(32),
            ..TextSessionOptions::default()
        })
        .unwrap();
    let r = session
        .generate(
            greedy(TextRequest::prompt("Alice"), 3),
            &CancellationToken::new(),
            |e| {
                if matches!(e, TextEvent::PromptProcessed { .. }) {
                    model.close();
                }
            },
        )
        .unwrap();
    assert_eq!(r.tokens.len(), 3);
    assert_eq!(session.info().kv_cache_bytes, 0);
    assert!(
        session
            .generate(TextRequest::prompt("A"), &CancellationToken::new(), |_| {})
            .is_err()
    );
}

// ---- errors ----

#[test]
fn text_generation_needs_the_task() {
    let engine = cpu_engine();
    // A model from `load_graph` has no task.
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
            TensorData::new(Dtype::F32, vec![3, 2], vec![0; 24]).unwrap(),
        )],
    )
    .unwrap();
    let mut o = polypous::GraphLoadOptions::default();
    o.weights = Some(w);
    let model = engine
        .load_graph(&graph, o, &CancellationToken::new())
        .unwrap();
    let e = model.text_generation().unwrap_err();
    assert_error(
        &e,
        ErrorKind::UnsupportedOperation,
        "model_text_generation",
        "Text generation failed",
    );

    // A definition whose task is `graph`.
    let Some(path) = tiny(GGUF) else { return };
    let def = variant(&dir, "graphtask", |v| {
        v["pipeline"] = json!({"task": "graph", "graph": "decoder"});
    });
    let model = load_with(&engine, &path, Some(def));
    assert_eq!(model.info().task, Some(polypous::Task::Graph));
    let e = model.text_generation().unwrap_err();
    assert_error(
        &e,
        ErrorKind::UnsupportedOperation,
        "model_text_generation",
        "Text generation failed",
    );
    assert!(e.message.contains("`graph`"), "{}", e.message);
}

#[test]
fn session_option_and_request_errors() {
    let Some(path) = tiny(GGUF) else { return };
    let engine = cpu_engine();
    let model = load_with(&engine, &path, None);
    let chat = model.text_generation().unwrap();
    for (options, pointer) in [
        (
            TextSessionOptions {
                max_context: Some(0),
                ..TextSessionOptions::default()
            },
            "/max_context",
        ),
        (
            TextSessionOptions {
                max_context: Some(513),
                ..TextSessionOptions::default()
            },
            "/max_context",
        ),
        (
            TextSessionOptions {
                prefill_chunk: 0,
                ..TextSessionOptions::default()
            },
            "/prefill_chunk",
        ),
        (
            TextSessionOptions {
                prefill_chunk: 65_537,
                ..TextSessionOptions::default()
            },
            "/prefill_chunk",
        ),
    ] {
        let e = chat.new_session(options).unwrap_err();
        assert_error(
            &e,
            ErrorKind::InvalidInput,
            "text_new_session",
            "Could not create the session",
        );
        assert_eq!(e.context.pointer.as_deref(), Some(pointer));
    }

    let session = chat
        .new_session(TextSessionOptions {
            max_context: Some(8),
            ..TextSessionOptions::default()
        })
        .unwrap();
    let gen_err = |r: TextRequest| {
        session
            .generate(r, &CancellationToken::new(), |_| {})
            .unwrap_err()
    };
    // An invalid request, with its pointer.
    let mut r = TextRequest::prompt("Alice");
    r.temperature = Some(1e-7);
    let e = gen_err(r);
    assert_error(
        &e,
        ErrorKind::InvalidInput,
        "text_generate",
        "Text generation failed",
    );
    assert_eq!(e.context.pointer.as_deref(), Some("/temperature"));
    // A prompt longer than the context: the counts in `details`.
    let (text, _) = short_prompt();
    let e = gen_err(TextRequest::prompt(&text));
    assert_error(
        &e,
        ErrorKind::InvalidInput,
        "text_generate",
        "Text generation failed",
    );
    assert!(e.context.details.as_deref().unwrap().contains('8'), "{e:?}");
    // The session is busy: a `generate` from the callback.
    let inner = session.clone();
    let mut nested = None;
    session
        .generate(
            greedy(TextRequest::prompt("A"), 1),
            &CancellationToken::new(),
            |_| {
                if nested.is_none() {
                    nested = Some(
                        inner
                            .generate(TextRequest::prompt("A"), &CancellationToken::new(), |_| {})
                            .unwrap_err(),
                    );
                }
            },
        )
        .unwrap();
    let e = nested.unwrap();
    assert_error(
        &e,
        ErrorKind::InvalidInput,
        "text_generate",
        "Text generation failed",
    );
    assert!(e.message.contains("busy"), "{}", e.message);
}

/// The chat-template rows of pipelines.md §2.8: no template, `raise_exception`, another
/// template error.
#[test]
fn chat_template_errors() {
    let Some(path) = tiny(GGUF) else { return };
    let engine = cpu_engine();
    let dir = tmp("templates");
    let gen_err = |def: DefinitionRef| {
        let model = load_with(&engine, &path, Some(def));
        let chat = model.text_generation().unwrap();
        let session = chat
            .new_session(TextSessionOptions {
                max_context: Some(16),
                ..TextSessionOptions::default()
            })
            .unwrap();
        let req = TextRequest::chat(vec![Message::user("Alice")]);
        let rendered = chat.render_prompt(&req).unwrap_err();
        let e = session
            .generate(req, &CancellationToken::new(), |_| {})
            .unwrap_err();
        assert_eq!(rendered.kind, e.kind);
        (chat, e)
    };
    // No template: the tiny GGUF has none, and this definition no fallback.
    let (chat, e) = gen_err(variant(&dir, "notemplate", |v| {
        v["pipeline"]["components"]["chat_template"] = json!({"kind": "from_model"});
    }));
    assert_eq!(chat.info().chat_template, None);
    assert_error(
        &e,
        ErrorKind::UnsupportedOperation,
        "text_generate",
        "Text generation failed",
    );
    let (chat, e) = gen_err(variant(&dir, "raise", |v| {
        v["pipeline"]["components"]["chat_template"] =
            json!({"kind": "inline", "template": "{{ raise_exception('no chats here') }}"});
    }));
    assert_eq!(
        chat.info().chat_template,
        Some(polypous::text::ChatTemplateOrigin::Inline)
    );
    assert_error(
        &e,
        ErrorKind::InvalidInput,
        "text_generate",
        "Text generation failed",
    );
    assert!(
        e.context
            .details
            .as_deref()
            .unwrap()
            .contains("no chats here"),
        "{e:?}"
    );
    let (_, e) = gen_err(variant(&dir, "broken", |v| {
        v["pipeline"]["components"]["chat_template"] =
            json!({"kind": "inline", "template": "{{ messages[0]['content'] + 1 }}"});
    }));
    assert_error(
        &e,
        ErrorKind::UnsupportedModel,
        "text_generate",
        "Text generation failed",
    );
    assert!(
        e.context
            .details
            .as_deref()
            .unwrap()
            .starts_with("chat_template_error"),
        "{e:?}"
    );
}

/// An HF model gives the same greedy tokens through the facade as its GGUF F16 file (same
/// weights, an f32 cache: the PyTorch cases show both are within 3e-4 of one reference).
#[test]
fn hf_and_gguf_sessions_agree() {
    let (Some(hf), Some(f16)) = (tiny("llama_mha"), tiny("llama_mha/llama_mha-f16.gguf")) else {
        return;
    };
    let engine = cpu_engine();
    let (text, _) = short_prompt();
    let mut out = Vec::new();
    for path in [hf, f16] {
        let mut o = LoadOptions::default();
        o.kv_cache_dtype = KvCacheDtype::F32;
        let model = engine
            .load(
                ModelSource::path(&path),
                o,
                &CancellationToken::new(),
                |_| {},
            )
            .unwrap();
        let chat = model.text_generation().unwrap();
        let session = chat.new_session(TextSessionOptions::default()).unwrap();
        assert_eq!(session.info().kv_cache_dtype, "f32");
        let r = session
            .generate(
                greedy(TextRequest::prompt(&text), 8),
                &CancellationToken::new(),
                |_| {},
            )
            .unwrap();
        out.push((chat.info().tokenizer, r.tokens));
    }
    assert_eq!(out[0].0, polypous::text::TokenizerKind::HfJson);
    assert_eq!(out[1].0, polypous::text::TokenizerKind::Gguf);
    assert_eq!(out[0].1, out[1].1);
}
