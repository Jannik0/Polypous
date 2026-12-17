//! The generation loop on the real runtime (`docs/specs/pipelines.md` §2.6, §2.7, §2.9 "Loop"):
//! a tiny decoder graph with KV caches (`io.tokens`, `io.past`, the logits of every position) and
//! a small SentencePiece-style vocabulary built from GGUF metadata in the test, so the loop runs
//! with the real tokenizer and runtime and no test seam.
//!
//! The graph is a lookup-table language model: the embedding is the identity, so the logits after
//! token `t` are column `t` of the head (10 at `next[t]`, 0 elsewhere), plus a small contribution
//! of a causal attention over the KV caches (at most 0.02, so greedy decoding follows `next`).
//! Variants fail on demand: an embedding without the row of the last id (an `InvalidInput` from
//! the embedding node when that id is processed), and a NaN row (non-finite logits).
//!
//! ```text
//! cargo test -p polypous-pipelines --test generation                                     # CPU
//! VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json POLYPOUS_TEST_SOFTWARE_VULKAN=1 \
//!   cargo test -p polypous-pipelines --features polypous-runtime/vulkan --test generation -- --include-ignored
//! ```

#![allow(clippy::unwrap_used, clippy::expect_used)] // Test code: a panic is a test failure.

mod common;

use std::collections::BTreeMap;
use std::sync::mpsc;
use std::sync::{Arc, Mutex};

use common::{Meta, V, llama_lists, s};
use polypous_backend::device::DeviceId;
use polypous_formats::safetensors::{
    Dtype as StorageDtype, SafetensorsFile, WriteTensor, serialize,
};
use polypous_ir::Graph;
use polypous_pipelines::{
    CancellationToken, ChatTemplate, ContextOverflow, FinishReason, GenerationDefaults, Message,
    PipelineError, PipelineErrorKind, PromptRenderer, SamplerKind, StopReason, TextEvent,
    TextGenerationConfig, TextPipeline, TextRequest, TextResult, TextSession, TextSessionOptions,
};
use polypous_runtime::{Model, Plan, PlanOptions, WeightFile};
use serde_json::json;

const N_VOCAB: usize = 16;
const EOS: u32 = 2;
const E2: u32 = 3;
const X82: u32 = 4;
const AC: u32 = 5;
const A: u32 = 7;
const B: u32 = 8;
const C: u32 = 9;
const AB: u32 = 11;
const X: u32 = 12;
const Y: u32 = 13;
const Z: u32 = 14;
const USER: u32 = 15;

/// The vocabulary: `<unk>`, `<s>`, `</s>` (EOS, EOG), the bytes of `€`, `▁`, letters, `▁a`,
/// `ab`, and a control token `<|user|>`.
fn tokenizer_meta() -> Meta {
    let toks: [(&str, i32, f32); N_VOCAB] = [
        ("<unk>", 2, 0.0),
        ("<s>", 3, 0.0),
        ("</s>", 3, 0.0),
        ("<0xE2>", 6, 0.0),
        ("<0x82>", 6, 0.0),
        ("<0xAC>", 6, 0.0),
        ("▁", 1, -1.0),
        ("a", 1, -2.0),
        ("b", 1, -3.0),
        ("c", 1, -4.0),
        ("▁a", 1, -1.5),
        ("ab", 1, -1.2),
        ("x", 1, -2.0),
        ("y", 1, -2.0),
        ("z", 1, -2.0),
        ("<|user|>", 3, 0.0),
    ];
    Meta::default()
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
        .set("tokenizer.ggml.eos_token_id", V::U32(EOS))
        .set("tokenizer.ggml.unknown_token_id", V::U32(0))
}

/// Each message is `<|user|>` and its content (the role isn't rendered).
const TEMPLATE: &str = "{% for m in messages %}<|user|>{{ m['content'] }}{% endfor %}";

fn renderer() -> PromptRenderer {
    let tokenizer = tokenizer_meta().build_with(&llama_lists()).unwrap();
    PromptRenderer::new(tokenizer, Some(ChatTemplate::compile(TEMPLATE).unwrap()))
}

/// The lookup-table model: `next[t]` follows `t`.
#[derive(Clone)]
struct Lm {
    next: [u32; N_VOCAB],
    /// An embedding row of NaN.
    nan: Option<u32>,
    /// Embedding rows (`N_VOCAB − 1`: the last id fails in the embedding node).
    rows: usize,
}

impl Lm {
    fn new() -> Lm {
        Lm {
            next: [EOS; N_VOCAB],
            nan: None,
            rows: N_VOCAB,
        }
    }

    fn with(mut self, chain: &[(u32, u32)]) -> Lm {
        for &(from, to) in chain {
            self.next[from as usize] = to;
        }
        self
    }
}

fn graph(rows: usize) -> Graph {
    let doc = json!({
        "format": "polypous.graph", "format_version": 1,
        "opsets": { "core": 1, "nn": 1, "transformer": 1 },
        "dims": { "seq": { "max": 64 }, "ctx": { "max": 64 } },
        "inputs": [
            { "name": "tokens", "dtype": "i64", "shape": [1, "seq"] },
            { "name": "past", "dtype": "i64", "shape": [1] }
        ],
        "params": [
            { "name": "emb", "dtype": "float", "shape": [rows, N_VOCAB] },
            { "name": "head", "dtype": "float", "shape": [N_VOCAB, N_VOCAB] },
            { "name": "mix", "dtype": "float", "shape": [N_VOCAB, N_VOCAB] }
        ],
        "state": [
            { "name": "k_cache", "dtype": "f32", "shape": [1, 1, "ctx", N_VOCAB], "init": "zeros" },
            { "name": "v_cache", "dtype": "f32", "shape": [1, 1, "ctx", N_VOCAB], "init": "zeros" }
        ],
        "outputs": [ { "name": "logits", "value": "out" } ],
        "state_updates": { "k_cache": "attn:k_cache", "v_cache": "attn:v_cache" },
        "nodes": [
            { "id": "x", "op": "nn.embedding", "inputs": { "ids": "tokens" }, "params": { "weight": "emb" } },
            { "id": "q", "op": "core.unsqueeze", "inputs": { "x": "x" }, "attrs": { "dim": 1 } },
            { "id": "attn", "op": "transformer.attention",
              "inputs": { "q": "q", "k": "q", "v": "q", "k_cache": "k_cache", "v_cache": "v_cache", "past": "past" },
              "attrs": { "mask": "causal" } },
            { "id": "a", "op": "core.squeeze", "inputs": { "x": "attn" }, "attrs": { "dim": [1] } },
            { "id": "h1", "op": "nn.linear", "inputs": { "x": "x" }, "params": { "weight": "head" } },
            { "id": "h2", "op": "nn.linear", "inputs": { "x": "a" }, "params": { "weight": "mix" } },
            { "id": "out", "op": "core.add", "inputs": { "a": "h1", "b": "h2" } }
        ]
    });
    Graph::from_json(&serde_json::to_vec(&doc).unwrap())
        .unwrap_or_else(|r| panic!("invalid test graph:\n{r}"))
}

fn bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn model(lm: &Lm, device: DeviceId) -> Arc<Model> {
    let mut emb = vec![0.0f32; lm.rows * N_VOCAB];
    for i in 0..lm.rows {
        emb[i * N_VOCAB + i] = 1.0;
    }
    if let Some(t) = lm.nan {
        let t = t as usize;
        emb[t * N_VOCAB..(t + 1) * N_VOCAB].fill(f32::NAN);
    }
    let mut head = vec![0.0f32; N_VOCAB * N_VOCAB];
    for (t, &n) in lm.next.iter().enumerate() {
        head[n as usize * N_VOCAB + t] = 10.0;
    }
    let mix: Vec<f32> = (0..N_VOCAB * N_VOCAB)
        .map(|k| 0.001 * ((k * 7 % 5) as f32))
        .collect();
    let tensors = [
        ("emb", vec![lm.rows, N_VOCAB], bytes(&emb)),
        ("head", vec![N_VOCAB, N_VOCAB], bytes(&head)),
        ("mix", vec![N_VOCAB, N_VOCAB], bytes(&mix)),
    ];
    let writes: Vec<(String, WriteTensor<'_>)> = tensors
        .iter()
        .map(|(n, shape, b)| {
            (
                (*n).to_string(),
                WriteTensor::new(StorageDtype::F32, shape, b).unwrap(),
            )
        })
        .collect();
    let file = SafetensorsFile::from_bytes(serialize(writes, &BTreeMap::new()).unwrap()).unwrap();
    let plan = Plan::new(&graph(lm.rows), PlanOptions::new(device)).unwrap();
    Arc::new(Model::load(plan, &WeightFile::from(file)).unwrap())
}

fn config(sampler: SamplerKind) -> TextGenerationConfig {
    TextGenerationConfig {
        tokens: "tokens".into(),
        past: "past".into(),
        logits: "logits".into(),
        context_dim: "ctx".into(),
        context_limit: 64,
        context_default: 32,
        // Greedy unless a request sets a temperature.
        defaults: GenerationDefaults {
            temperature: Some(0.0),
            ..GenerationDefaults::default()
        },
        sampler,
    }
}

fn pipeline(lm: &Lm, device: DeviceId) -> TextPipeline {
    TextPipeline::new(model(lm, device), renderer(), config(SamplerKind::Standard)).unwrap()
}

fn session(p: &TextPipeline, max_context: u64, prefill_chunk: u32) -> TextSession {
    p.new_session(&TextSessionOptions {
        max_context: Some(max_context),
        prefill_chunk,
        ..TextSessionOptions::default()
    })
    .unwrap()
}

fn prompt(text: &str, max_tokens: Option<u32>) -> TextRequest {
    let mut r = TextRequest::prompt(text);
    r.max_tokens = Some(max_tokens);
    r
}

fn prompt_tokens(text: &str) -> Vec<u32> {
    renderer()
        .render_prompt(&TextRequest::prompt(text))
        .unwrap()
        .tokens
}

/// One call's events and result.
struct Run {
    events: Vec<TextEvent>,
    result: Result<TextResult, PipelineError>,
}

impl Run {
    fn ok(&self) -> &TextResult {
        self.result.as_ref().unwrap()
    }

    /// The `text_delta`s of the token events.
    fn deltas(&self) -> Vec<&str> {
        self.events
            .iter()
            .filter_map(|e| match e {
                TextEvent::Token { text_delta, .. } => Some(text_delta.as_str()),
                _ => None,
            })
            .collect()
    }

    fn finished_delta(&self) -> &str {
        match self.events.last() {
            Some(TextEvent::Finished { text_delta, .. }) => text_delta,
            other => panic!("the last event is not `finished`: {other:?}"),
        }
    }
}

/// Checks §2.7's order (`prompt_processed` at most once and first, `token`s, `finished` last
/// on success, none on an error) and that the deltas concatenate to `result.text`, and that the
/// token events' ids are the result's tokens.
fn check(run: &Run) {
    let names: Vec<&str> = run.events.iter().map(TextEvent::name).collect();
    let pp = names.iter().filter(|n| **n == "prompt_processed").count();
    assert!(pp <= 1, "{names:?}");
    if pp == 1 {
        assert_eq!(names[0], "prompt_processed", "{names:?}");
    }
    match &run.result {
        Ok(result) => {
            assert_eq!(names.last(), Some(&"finished"), "{names:?}");
            assert_eq!(names.iter().filter(|n| **n == "finished").count(), 1);
            let mut text = String::new();
            let mut ids = Vec::new();
            for e in &run.events {
                match e {
                    TextEvent::Token { id, text_delta } => {
                        text.push_str(text_delta);
                        ids.push(*id);
                    }
                    TextEvent::Finished {
                        text_delta,
                        result: r,
                    } => {
                        text.push_str(text_delta);
                        assert_eq!(**r, *result);
                    }
                    _ => {}
                }
            }
            assert_eq!(text, result.text, "the deltas concatenate to the text");
            assert_eq!(ids, result.tokens, "one token event per generated token");
            assert_eq!(result.usage.completion_tokens, result.tokens.len() as u64);
            assert_eq!(
                pp == 1,
                result.finish_reason != FinishReason::Cancelled
                    || result.timings.prompt_ms.is_some()
            );
        }
        Err(_) => assert!(!names.contains(&"finished"), "{names:?}"),
    }
}

fn run_with(session: &TextSession, request: &TextRequest, cancel: &CancellationToken) -> Run {
    let mut events = Vec::new();
    let result = session.generate(request, cancel, |e| events.push(e));
    let run = Run { events, result };
    check(&run);
    run
}

fn run(session: &TextSession, request: &TextRequest) -> Run {
    run_with(session, request, &CancellationToken::new())
}

// ---- scenarios, run on the CPU and on every GPU ----

fn stop_strings(device: DeviceId) {
    let p = pipeline(&Lm::new().with(&[(X, A), (A, B), (B, C), (C, X)]), device);
    let s = session(&p, 32, 512);
    let stop = |stops: &[&str], max: Option<u32>| {
        let mut r = prompt("x", max);
        r.stop = stops.iter().map(|s| (*s).to_string()).collect();
        run(&s, &r)
    };
    // "bc" across two tokens: "b" is held back, "c" completes it.
    let r = stop(&["bc"], None);
    assert_eq!(r.ok().text, "a");
    assert_eq!(r.ok().tokens, [A, B, C]);
    assert_eq!(r.deltas(), ["a", "", ""]);
    assert_eq!(r.finished_delta(), "");
    assert_eq!(r.ok().finish_reason, FinishReason::Stop);
    assert_eq!(
        r.ok().stop,
        Some(StopReason::String {
            string: "bc".into()
        })
    );
    // A held-back prefix that doesn't continue is released with the next token.
    let r = stop(&["bd"], Some(4));
    assert_eq!(r.deltas(), ["a", "", "bc", "x"]);
    assert_eq!(r.ok().text, "abcx");
    assert_eq!(r.ok().finish_reason, FinishReason::Length);
    // Held back at the end: the finished event carries it.
    let r = stop(&["bd"], Some(2));
    assert_eq!(r.deltas(), ["a", ""]);
    assert_eq!(r.finished_delta(), "b");
    assert_eq!(r.ok().text, "ab");

    let p = pipeline(&Lm::new().with(&[(X, Z), (Z, AB), (AB, C)]), device);
    let s = session(&p, 32, 512);
    let stop = |stops: &[&str]| {
        let mut r = prompt("x", None);
        r.stop = stops.iter().map(|s| (*s).to_string()).collect();
        run(&s, &r)
    };
    // The first occurrence wins: "za" at 0 before "b" at 2, both completed by the token "ab".
    let r = stop(&["b", "za"]);
    assert_eq!(r.ok().text, "");
    assert_eq!(r.ok().tokens, [Z, AB]);
    assert_eq!(
        r.ok().stop,
        Some(StopReason::String {
            string: "za".into()
        })
    );
    // At the same position, the longest.
    let r = stop(&["za", "zab"]);
    assert_eq!(
        r.ok().stop,
        Some(StopReason::String {
            string: "zab".into()
        })
    );
    // A stop string inside one token's piece: the piece's text before it is emitted.
    let r = stop(&["a"]);
    assert_eq!(r.ok().text, "z");
    assert_eq!(r.deltas(), ["z", ""]);
    let r = stop(&["b"]);
    assert_eq!(r.ok().text, "za");
    assert_eq!(r.deltas(), ["z", "a"]);
    // No stop string: the EOG id ends it, unemitted and uncounted.
    let r = stop(&[]);
    assert_eq!(r.ok().text, "zabc");
    assert_eq!(r.ok().tokens, [Z, AB, C]);
    assert_eq!(r.ok().stop, Some(StopReason::Eog { token: EOS }));
}

fn utf8_hold_back(device: DeviceId) {
    // `€` split over three byte tokens.
    let p = pipeline(&Lm::new().with(&[(X, E2), (E2, X82), (X82, AC)]), device);
    let s = session(&p, 32, 512);
    let r = run(&s, &prompt("x", None));
    assert_eq!(r.deltas(), ["", "", "€"]);
    assert_eq!(r.ok().text, "€");
    assert_eq!(r.ok().tokens, [E2, X82, AC]);
    // Stopped by `max_tokens` inside the character: U+FFFD in the finished event.
    let r = run(&s, &prompt("x", Some(2)));
    assert_eq!(r.deltas(), ["", ""]);
    assert_eq!(r.finished_delta(), "\u{FFFD}");
    assert_eq!(r.ok().text, "\u{FFFD}");
    // An invalid byte in the middle is U+FFFD at once.
    let p = pipeline(&Lm::new().with(&[(X, AC), (AC, A)]), device);
    let s = session(&p, 32, 512);
    let r = run(&s, &prompt("x", None));
    assert_eq!(r.deltas(), ["\u{FFFD}", "a"]);
}

fn prefix_reuse(device: DeviceId) {
    // Every prompt is followed by EOS: the session tokens are the prompt.
    let p = pipeline(&Lm::new(), device);
    let s = session(&p, 32, 512);
    let r = run(&s, &prompt("xy", None));
    assert_eq!(r.ok().usage.cached_tokens, 0);
    assert_eq!(s.tokens(), prompt_tokens("xy"));
    // A continued conversation costs only its new tokens.
    let r = run(&s, &prompt("xyz", None));
    assert_eq!(r.ok().usage.prompt_tokens, 5);
    assert_eq!(r.ok().usage.cached_tokens, 4);
    assert_eq!(s.tokens(), prompt_tokens("xyz"));
    // The same prompt again: `c = |P| − 1`, the last token is processed again.
    let r = run(&s, &prompt("xyz", None));
    assert_eq!(r.ok().usage.cached_tokens, 4);
    match &r.events[0] {
        TextEvent::PromptProcessed {
            prompt_tokens,
            cached_tokens,
            ..
        } => assert_eq!((*prompt_tokens, *cached_tokens), (5, 4)),
        other => panic!("{other:?}"),
    }
    // A new conversation shares only `<s> ▁`.
    let r = run(&s, &prompt("zz", None));
    assert_eq!(r.ok().usage.cached_tokens, 2);
    assert_eq!(s.tokens(), prompt_tokens("zz"));

    // Generated tokens stay in the session: "x" generates y and z, so "xyz" reuses all but one.
    let p = pipeline(&Lm::new().with(&[(X, Y), (Y, Z)]), device);
    let s = session(&p, 32, 512);
    let r = run(&s, &prompt("x", None));
    assert_eq!(r.ok().tokens, [Y, Z]);
    assert_eq!(s.tokens(), prompt_tokens("xyz"));
    let r = run(&s, &prompt("xyz", None));
    assert_eq!(r.ok().usage.cached_tokens, 4);
    // A token sampled but not processed (`length`) isn't a session token.
    let r = run(&s, &prompt("x", Some(1)));
    assert_eq!(r.ok().tokens, [Y]);
    assert_eq!(s.tokens(), prompt_tokens("x"));
}

fn chunked_prefill(device: DeviceId) {
    let lm = Lm::new().with(&[(X, Y), (Y, Z), (Z, X)]);
    let p = pipeline(&lm, device);
    let text = "xyzxyzxyz";
    let mut reference: Option<(Vec<u32>, Vec<u32>)> = None;
    for chunk in [1u32, 2, 3, 4, 7, 512] {
        let s = session(&p, 32, chunk);
        let r = run(&s, &prompt(text, Some(5)));
        let got = (r.ok().tokens.clone(), s.tokens());
        assert_eq!(
            s.tokens().len(),
            prompt_tokens(text).len() + 4,
            "chunk {chunk}"
        );
        match &reference {
            None => reference = Some(got),
            Some(want) => assert_eq!(&got, want, "chunk {chunk}"),
        }
        // A continued prompt (the session holds "xyzxyzxyz" and the generated "xyzx"): chunk
        // boundaries count from the reused prefix.
        let r = run(&s, &prompt("xyzxyzxyzxyzxyz", Some(1)));
        assert_eq!(r.ok().usage.cached_tokens, 15, "chunk {chunk}");
        assert_eq!(r.ok().tokens, [X], "chunk {chunk}");
    }
}

fn limits(device: DeviceId) {
    let p = pipeline(&Lm::new().with(&[(X, Y), (Y, Z), (Z, X)]), device);
    let n_prompt = prompt_tokens("x").len() as u64;
    assert_eq!(n_prompt, 3);
    // max_tokens.
    let s = session(&p, 32, 512);
    let r = run(&s, &prompt("x", Some(3)));
    assert_eq!(r.ok().finish_reason, FinishReason::Length);
    assert_eq!(r.ok().tokens, [Y, Z, X]);
    assert_eq!(r.ok().stop, None);
    // context_full: N = |P| + 2 holds two generated tokens; the third can't be processed.
    let s = session(&p, n_prompt + 2, 512);
    let r = run(&s, &prompt("x", None));
    assert_eq!(r.ok().finish_reason, FinishReason::ContextFull);
    assert_eq!(r.ok().tokens, [Y, Z, X]);
    assert_eq!(s.tokens().len() as u64, n_prompt + 2);
    // |P| = N: one token, then context_full.
    let s = session(&p, n_prompt, 512);
    let r = run(&s, &prompt("x", None));
    assert_eq!(r.ok().finish_reason, FinishReason::ContextFull);
    assert_eq!(r.ok().tokens, [Y]);
    // |P| > N: InvalidInput naming both counts, before the session is touched.
    let s = session(&p, n_prompt - 1, 512);
    let r = run(&s, &prompt("x", None));
    let e = r.result.unwrap_err();
    assert_eq!(e.kind(), PipelineErrorKind::InvalidInput);
    assert!(
        e.details()
            .unwrap()
            .contains("3 prompt tokens, max_context 2"),
        "{e}"
    );
    assert!(r.events.is_empty());
}

fn failure_in_the_middle(device: DeviceId) {
    // The embedding has no row for USER: processing it fails after Y was processed.
    let mut lm = Lm::new().with(&[(X, Y), (Y, USER)]);
    lm.rows = N_VOCAB - 1;
    let p = pipeline(&lm, device);
    let s = session(&p, 32, 512);
    let r = run(&s, &prompt("x", None));
    let names: Vec<&str> = r.events.iter().map(TextEvent::name).collect();
    assert_eq!(names, ["prompt_processed", "token", "token"]);
    let e = r.result.unwrap_err();
    assert_eq!(e.kind(), PipelineErrorKind::InvalidInput, "{e}");
    assert_eq!(e.node(), Some("x"), "{e}");
    assert_eq!(e.device(), Some(device.to_string().as_str()));
    // The session tokens are the ones processed before the failed call; no reset.
    assert_eq!(s.tokens(), [prompt_tokens("x"), vec![Y]].concat());
    // The next request reuses them (they equal its prompt: `c = |P| − 1`).
    let r = run(&s, &prompt("xy", Some(1)));
    assert_eq!(r.ok().usage.cached_tokens, 3);
    assert_eq!(r.ok().tokens, [USER]);

    // Non-finite logits after Z: Internal with the id and the step, and the session is reset.
    let mut lm = Lm::new().with(&[(X, Z)]);
    lm.nan = Some(Z);
    let p = pipeline(&lm, device);
    let s = session(&p, 32, 512);
    let r = run(&s, &prompt("x", None));
    let e = r.result.unwrap_err();
    assert_eq!(e.kind(), PipelineErrorKind::Internal);
    assert!(e.details().unwrap().contains("at step 1"), "{e}");
    assert!(s.tokens().is_empty());
    let r = run(&s, &prompt("xy", Some(1)));
    assert_eq!(r.ok().usage.cached_tokens, 0);
    assert!(r.ok().tokens.is_empty());
    assert_eq!(r.ok().stop, Some(StopReason::Eog { token: EOS }));
}

fn all_scenarios(device: DeviceId) {
    stop_strings(device);
    utf8_hold_back(device);
    prefix_reuse(device);
    chunked_prefill(device);
    limits(device);
    failure_in_the_middle(device);
}

#[test]
fn scenarios_cpu() {
    all_scenarios(DeviceId::Cpu);
}

/// Every GPU device of the compiled-in GPU backends (lavapipe with
/// `POLYPOUS_TEST_SOFTWARE_VULKAN=1`).
#[test]
#[ignore = "gpu"]
fn scenarios_gpu() {
    use polypous_backend::device::{BackendKind, EnumerateOptions, list_devices};
    let options = EnumerateOptions {
        software_rasterizers: std::env::var("POLYPOUS_TEST_SOFTWARE_VULKAN")
            .is_ok_and(|v| v == "1"),
    };
    let devices: Vec<DeviceId> = list_devices()
        .into_iter()
        .filter(|id| id.backend() != BackendKind::Cpu && !options.skips(*id))
        .collect();
    assert!(
        !devices.is_empty(),
        "no GPU device found for the compiled-in GPU backends"
    );
    for device in devices {
        eprintln!("generation scenarios on {device}");
        all_scenarios(device);
        eprintln!("SUMMARY generation {device} ok");
    }
}

// ---- CPU only ----

#[test]
fn truncate_oldest() {
    let p = pipeline(&Lm::new(), DeviceId::Cpu);
    let s = p
        .new_session(&TextSessionOptions {
            max_context: Some(10),
            context_overflow: ContextOverflow::TruncateOldest,
            ..TextSessionOptions::default()
        })
        .unwrap();
    // Each message is 3 tokens (`<|user|> ▁ x`), plus `<s>`: 13 tokens.
    let chat = |m: Vec<Message>, max: Option<u32>| {
        let mut r = TextRequest::chat(m);
        r.max_tokens = Some(max);
        r
    };
    let four = vec![
        Message::system("x"),
        Message::user("y"),
        Message::assistant("z"),
        Message::user("x"),
    ];
    // reserve = min(1, 10 // 2) = 1: dropping user "y" and (user-first rule) assistant "z"
    // leaves 7 + 1 ≤ 10.
    let r = run(&s, &chat(four.clone(), Some(1)));
    assert_eq!(r.ok().truncated_messages, 2);
    assert_eq!(r.ok().usage.prompt_tokens, 7);
    let kept = renderer()
        .render_prompt(&TextRequest::chat(vec![four[0].clone(), four[3].clone()]))
        .unwrap()
        .tokens;
    assert_eq!(s.tokens(), kept);
    // reserve = 10 // 4 = 2 with `max_tokens: null`: the same.
    let r = run(&s, &chat(four.clone(), None));
    assert_eq!(r.ok().truncated_messages, 2);
    // Without a system message the oldest user message goes first.
    let r = run(
        &s,
        &chat(
            vec![
                Message::user("y"),
                Message::assistant("z"),
                Message::user("x"),
            ],
            Some(4),
        ),
    );
    // 10 tokens + reserve 4 > 10: drop user "y" and assistant "z": 4 + 4 ≤ 10.
    assert_eq!(r.ok().truncated_messages, 2);
    assert_eq!(r.ok().usage.prompt_tokens, 4);
    // The last message is never dropped: still too long is InvalidInput.
    let r = run(
        &s,
        &chat(
            vec![Message::system("x"), Message::user("xyzxyzxyzx")],
            None,
        ),
    );
    let e = r.result.unwrap_err();
    assert_eq!(e.kind(), PipelineErrorKind::InvalidInput);
    // A prompt that fits but not with the reserve, with nothing left to drop, is generated.
    let r = run(
        &s,
        &chat(vec![Message::system("x"), Message::user("xyz")], None),
    );
    assert_eq!(r.ok().truncated_messages, 0);
    assert_eq!(r.ok().usage.prompt_tokens, 9);
    // `prompt` acts like `error`: a fitting prompt isn't truncated, a long one fails.
    let r = run(&s, &prompt("xyzxyz", None));
    assert_eq!(r.ok().truncated_messages, 0);
    let r = run(&s, &prompt("xyzxyzxyz", None));
    assert_eq!(
        r.result.unwrap_err().kind(),
        PipelineErrorKind::InvalidInput
    );

    // `error` (the default) doesn't truncate.
    let s = session(&p, 10, 512);
    let r = run(&s, &chat(four, Some(1)));
    let e = r.result.unwrap_err();
    assert!(
        e.details()
            .unwrap()
            .contains("13 prompt tokens, max_context 10"),
        "{e}"
    );
}

#[test]
fn cancellation() {
    let p = pipeline(&Lm::new().with(&[(X, Y), (Y, Z), (Z, X)]), DeviceId::Cpu);
    let s = session(&p, 32, 512);
    run(&s, &prompt("xyz", Some(1)));
    // Before the prompt: no prompt_processed, nothing generated; the session keeps the reused
    // prefix (it was truncated to it).
    let cancel = CancellationToken::new();
    cancel.cancel();
    let r = run_with(&s, &prompt("xy", None), &cancel);
    assert_eq!(r.ok().finish_reason, FinishReason::Cancelled);
    assert!(r.ok().tokens.is_empty());
    let names: Vec<&str> = r.events.iter().map(TextEvent::name).collect();
    assert_eq!(names, ["finished"]);
    assert_eq!(r.ok().usage.prompt_tokens, 4);
    assert_eq!(r.ok().timings.prompt_ms, None);
    assert_eq!(s.tokens(), prompt_tokens("xy")[..3].to_vec());
    // While decoding: cancelled in the second token's callback. That token is emitted and part
    // of the result; its call is cancelled by the runtime, so it isn't a session token.
    let cancel = CancellationToken::new();
    let mut events = Vec::new();
    let mut n = 0;
    let result = s.generate(&prompt("x", None), &cancel, |e| {
        if matches!(e, TextEvent::Token { .. }) {
            n += 1;
            if n == 2 {
                cancel.cancel();
            }
        }
        events.push(e);
    });
    let r = Run { events, result };
    check(&r);
    assert_eq!(r.ok().finish_reason, FinishReason::Cancelled);
    assert_eq!(r.ok().tokens, [Y, Z]);
    assert_eq!(s.tokens(), [prompt_tokens("x"), vec![Y]].concat());
    assert!(r.ok().timings.prompt_ms.is_some());
}

#[test]
fn busy_session() {
    let p = pipeline(&Lm::new().with(&[(X, Y), (Y, Z), (Z, X)]), DeviceId::Cpu);
    let s = session(&p, 32, 512);
    // From its own callback: generate and reset fail at once; tokens and info work.
    let inner = s.clone();
    let mut seen = Vec::new();
    let r = s.generate(&prompt("x", Some(2)), &CancellationToken::new(), |e| {
        if let TextEvent::Token { .. } = e {
            let g = inner.generate(&prompt("x", Some(1)), &CancellationToken::new(), |_| {});
            seen.push(g.unwrap_err());
            seen.push(inner.reset().unwrap_err());
            assert!(!inner.tokens().is_empty());
            assert_eq!(inner.info().max_context, 32);
        }
    });
    assert_eq!(r.unwrap().tokens.len(), 2);
    assert_eq!(seen.len(), 4);
    for e in &seen {
        assert_eq!(e.kind(), PipelineErrorKind::InvalidInput);
        assert!(e.message().contains("busy"), "{e}");
    }
    // From another thread, while the first call waits in its callback.
    let (entered_tx, entered_rx) = mpsc::channel();
    let (go_tx, go_rx) = mpsc::channel::<()>();
    let other = s.clone();
    let worker = std::thread::spawn(move || {
        let go_rx = Mutex::new(go_rx);
        other
            .generate(&prompt("x", Some(1)), &CancellationToken::new(), |e| {
                if let TextEvent::Token { .. } = e {
                    entered_tx.send(()).unwrap();
                    go_rx.lock().unwrap().recv().unwrap();
                }
            })
            .map(|r| r.tokens)
    });
    entered_rx.recv().unwrap();
    let e = s
        .generate(&prompt("x", Some(1)), &CancellationToken::new(), |_| {})
        .unwrap_err();
    assert!(e.message().contains("busy"), "{e}");
    assert!(s.reset().unwrap_err().message().contains("busy"));
    go_tx.send(()).unwrap();
    assert_eq!(worker.join().unwrap().unwrap(), [Y]);
    // Free again.
    assert!(run(&s, &prompt("x", Some(1))).result.is_ok());
}

#[test]
fn seed_reset_close_and_info() {
    let p = pipeline(&Lm::new().with(&[(X, Y), (Y, Z), (Z, X)]), DeviceId::Cpu);
    let s = session(&p, 32, 512);
    let info = s.info();
    assert_eq!(info.max_context, 32);
    assert_eq!(info.kv_cache_dtype, "f32");
    assert_eq!(info.kv_cache_bytes, 2 * 32 * 16 * 4);
    // The seed: the request's, or drawn below 2^53.
    let mut r = prompt("x", Some(1));
    r.seed = Some(u64::MAX);
    assert_eq!(run(&s, &r).ok().seed, u64::MAX);
    let drawn: Vec<u64> = (0..4)
        .map(|_| run(&s, &prompt("x", Some(1))).ok().seed)
        .collect();
    assert!(drawn.iter().all(|&d| d < 1 << 53), "{drawn:?}");
    assert!(drawn.windows(2).any(|w| w[0] != w[1]), "{drawn:?}");
    // The same seed gives the same draws (temperature 1, a fresh session and after a reset).
    let sampled = |s: &TextSession| {
        let mut r = prompt("x", Some(8));
        r.temperature = Some(1.0);
        r.seed = Some(42);
        run(s, &r).ok().tokens.clone()
    };
    let first = sampled(&s);
    s.reset().unwrap();
    assert!(s.tokens().is_empty());
    assert_eq!(s.info().tokens, 0);
    assert_eq!(sampled(&s), first);
    assert_eq!(sampled(&session(&p, 32, 3)), first);
    // close: later calls fail, info still works, idempotent.
    let clone = s.clone();
    s.close();
    s.close();
    let e = clone
        .generate(&prompt("x", None), &CancellationToken::new(), |_| {})
        .unwrap_err();
    assert_eq!(e.kind(), PipelineErrorKind::InvalidInput);
    assert!(e.message().contains("closed"), "{e}");
    assert!(clone.reset().is_err());
    assert_eq!(clone.info().kv_cache_bytes, 0);
    // close from the callback: the call finishes, then the session is closed.
    let s = session(&p, 32, 512);
    let inner = s.clone();
    let r = s.generate(&prompt("x", Some(3)), &CancellationToken::new(), |e| {
        if let TextEvent::Token { .. } = e {
            inner.close();
        }
    });
    assert_eq!(r.unwrap().tokens.len(), 3);
    assert!(
        s.generate(&prompt("x", None), &CancellationToken::new(), |_| {})
            .is_err()
    );
}

#[test]
fn session_options_and_contract() {
    let p = pipeline(&Lm::new(), DeviceId::Cpu);
    // The default context is `context.default`.
    assert_eq!(
        p.new_session(&TextSessionOptions::default())
            .unwrap()
            .info()
            .max_context,
        32
    );
    for (max_context, chunk, pointer) in [
        (Some(0), 512, "/max_context"),
        (Some(65), 512, "/max_context"),
        (Some(8), 0, "/prefill_chunk"),
        (Some(8), 65_537, "/prefill_chunk"),
    ] {
        let e = p
            .new_session(&TextSessionOptions {
                max_context,
                prefill_chunk: chunk,
                ..TextSessionOptions::default()
            })
            .unwrap_err();
        assert_eq!(e.kind(), PipelineErrorKind::InvalidInput);
        assert_eq!(e.pointer(), Some(pointer));
    }
    assert!(
        p.new_session(&TextSessionOptions {
            max_context: Some(64),
            prefill_chunk: 65_536,
            ..TextSessionOptions::default()
        })
        .is_ok()
    );
    // The graph contract.
    let mut c = config(SamplerKind::Greedy);
    c.tokens = "nope".into();
    let e = TextPipeline::new(model(&Lm::new(), DeviceId::Cpu), renderer(), c).unwrap_err();
    assert_eq!(e.kind(), PipelineErrorKind::UnsupportedModel);
    let mut c = config(SamplerKind::Greedy);
    c.context_dim = "seq".into();
    assert!(TextPipeline::new(model(&Lm::new(), DeviceId::Cpu), renderer(), c).is_err());
    // An invalid request fails before the session is touched.
    let s = session(&p, 32, 512);
    let mut r = prompt("x", None);
    r.top_p = Some(2.0);
    let e = run(&s, &r).result.unwrap_err();
    assert_eq!(e.pointer(), Some("/top_p"));
    // The greedy kind ignores the temperature.
    let p = TextPipeline::new(
        model(&Lm::new().with(&[(X, Y), (Y, Z), (Z, X)]), DeviceId::Cpu),
        renderer(),
        config(SamplerKind::Greedy),
    )
    .unwrap();
    let mut r = prompt("x", Some(3));
    r.temperature = Some(100.0);
    assert_eq!(run(&session(&p, 32, 512), &r).ok().tokens, [Y, Z, X]);
}

#[test]
fn handles_are_send_sync_static() {
    fn check<T: Clone + Send + Sync + 'static>() {}
    check::<TextSession>();
    check::<TextPipeline>();
}
