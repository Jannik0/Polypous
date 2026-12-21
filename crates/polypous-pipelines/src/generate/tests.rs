//! The failures of the loop that a CPU graph can't produce (pipelines.md §2.6.4, §2.6.6), on a
//! decoder that fails on demand: device errors (`Backend`, `OutOfMemory`) and the reset after
//! them, a reset that fails, a `Cancelled` from the runtime during the prompt, cancellation
//! between prompt chunks, and a panic. The loop on the real runtime is tested in
//! `tests/generation.rs`.

#![allow(clippy::unwrap_used, clippy::expect_used)] // Test code: a panic is a test failure.

use std::sync::{Arc, Mutex};

use polypous_backend::device::DeviceId;
use polypous_formats::gguf::GgufFile;
use polypous_ir::Graph;
use polypous_runtime::{CancellationToken, Model, Plan, PlanOptions};

use super::*;
use crate::tokenizer::Tokenizer;

const N: usize = 14;
const EOS: u32 = 2;

/// A GGUF file with a SentencePiece-style (`llama`) vocabulary: `<unk>`, `<s>`, `</s>`, `▁`,
/// `a`–`d`, and the byte tokens of `é`, `€` and `0xFF`.
fn tokenizer() -> Tokenizer {
    fn string(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }
    let tokens = [
        "<unk>", "<s>", "</s>", "▁", "a", "b", "c", "d", "<0xC3>", "<0xA9>", "<0xE2>", "<0x82>",
        "<0xAC>", "<0xFF>",
    ];
    let types = [2i32, 3, 3, 1, 1, 1, 1, 1, 6, 6, 6, 6, 6, 6];
    let mut kv: Vec<(&str, u32, Vec<u8>)> = Vec::new();
    let mut v = Vec::new();
    string(&mut v, "llama");
    kv.push(("tokenizer.ggml.model", 8, v));
    let mut v = 8u32.to_le_bytes().to_vec();
    v.extend_from_slice(&(tokens.len() as u64).to_le_bytes());
    for t in tokens {
        string(&mut v, t);
    }
    kv.push(("tokenizer.ggml.tokens", 9, v));
    let mut v = 5u32.to_le_bytes().to_vec();
    v.extend_from_slice(&(types.len() as u64).to_le_bytes());
    types
        .iter()
        .for_each(|t| v.extend_from_slice(&t.to_le_bytes()));
    kv.push(("tokenizer.ggml.token_type", 9, v));
    let mut v = 6u32.to_le_bytes().to_vec();
    v.extend_from_slice(&(tokens.len() as u64).to_le_bytes());
    (0..tokens.len()).for_each(|i| v.extend_from_slice(&(-(i as f32)).to_le_bytes()));
    kv.push(("tokenizer.ggml.scores", 9, v));
    kv.push((
        "tokenizer.ggml.bos_token_id",
        4,
        1u32.to_le_bytes().to_vec(),
    ));
    kv.push(("tokenizer.ggml.eos_token_id", 4, EOS.to_le_bytes().to_vec()));
    kv.push(("tokenizer.ggml.add_bos_token", 7, vec![1]));
    kv.push(("tokenizer.ggml.add_eos_token", 7, vec![0]));
    let mut out = b"GGUF".to_vec();
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes());
    out.extend_from_slice(&(kv.len() as u64).to_le_bytes());
    for (k, ty, v) in kv {
        string(&mut out, k);
        out.extend_from_slice(&ty.to_le_bytes());
        out.extend_from_slice(&v);
    }
    Tokenizer::from_gguf(&GgufFile::from_bytes(out).unwrap()).unwrap()
}

/// A model to hold in the pipeline (the fake decoder never runs it).
fn any_model() -> Arc<Model> {
    let graph = Graph::from_json(
        br#"{
          "format": "polypous.graph", "format_version": 1, "opsets": { "nn": 1 },
          "inputs": [ { "name": "x", "dtype": "f32", "shape": [2] } ],
          "outputs": [ { "name": "y", "value": "act" } ],
          "nodes": [ { "id": "act", "op": "nn.relu", "inputs": { "x": "x" } } ]
        }"#,
    )
    .unwrap();
    Arc::new(
        Model::without_weights(Plan::new(&graph, PlanOptions::new(DeviceId::Cpu)).unwrap())
            .unwrap(),
    )
}

#[derive(Default)]
struct Log {
    calls: Vec<(Vec<u32>, usize)>,
    resets: usize,
    truncates: Vec<usize>,
}

/// Greedy-friendly logits: the next id is `a` (4) after anything; fails as told.
struct Fake {
    log: Arc<Mutex<Log>>,
    /// Call index → the error kind it fails with.
    fail: Vec<(usize, PipelineErrorKind)>,
    /// Call index that cancels `cancel` after it succeeds.
    cancel_after: Option<(usize, CancellationToken)>,
    panic_at: Option<usize>,
    reset_fails: bool,
}

impl Decoder for Fake {
    fn call(
        &mut self,
        tokens: &[u32],
        past: usize,
        _cancel: &CancellationToken,
    ) -> Result<Vec<f32>, PipelineError> {
        let mut log = self.log.lock().unwrap();
        let i = log.calls.len();
        log.calls.push((tokens.to_vec(), past));
        drop(log);
        assert!(self.panic_at != Some(i), "boom in call {i}");
        if let Some((_, kind)) = self.fail.iter().find(|(k, _)| *k == i) {
            return Err(PipelineError::new(*kind, format!("injected {kind:?}")));
        }
        if let Some((k, c)) = &self.cancel_after
            && *k == i
        {
            c.cancel();
        }
        let mut l = vec![0.0f32; N];
        l[4] = 5.0;
        Ok(l)
    }

    fn truncate(&mut self, n: usize) -> Result<(), PipelineError> {
        self.log.lock().unwrap().truncates.push(n);
        Ok(())
    }

    fn reset(&mut self) -> Result<(), PipelineError> {
        self.log.lock().unwrap().resets += 1;
        if self.reset_fails {
            Err(PipelineError::new(
                PipelineErrorKind::OutOfMemory,
                "reset failed",
            ))
        } else {
            Ok(())
        }
    }
}

fn fake() -> Fake {
    Fake {
        log: Arc::default(),
        fail: Vec::new(),
        cancel_after: None,
        panic_at: None,
        reset_fails: false,
    }
}

fn session(f: Fake, chunk: u32) -> TextSession {
    let renderer = PromptRenderer::new(tokenizer(), None);
    let io = Arc::new(GraphIo {
        tokens: "tokens".into(),
        tokens_dtype: Dtype::I64,
        past: "past".into(),
        past_dtype: Dtype::I64,
        logits: "logits".into(),
        context_dim: "ctx".into(),
        batch_symbol: None,
    });
    let pipeline = TextPipeline {
        inner: Arc::new(PipelineInner {
            model: any_model(),
            renderer,
            config: TextGenerationConfig {
                tokens: "tokens".into(),
                past: "past".into(),
                logits: "logits".into(),
                context_dim: "ctx".into(),
                context_limit: 64,
                context_default: 64,
                defaults: GenerationDefaults {
                    temperature: Some(0.0),
                    ..GenerationDefaults::default()
                },
                sampler: SamplerKind::Standard,
            },
            io,
            kv_cache_dtype: "f16".into(),
        }),
    };
    let options = TextSessionOptions {
        prefill_chunk: chunk,
        ..TextSessionOptions::default()
    };
    pipeline.session_with(Box::new(f), 64, &options, 0)
}

fn request(text: &str, max: u32) -> TextRequest {
    let mut r = TextRequest::prompt(text);
    r.max_tokens = Some(Some(max));
    r
}

fn generate(
    s: &TextSession,
    r: &TextRequest,
    c: &CancellationToken,
) -> (Vec<&'static str>, Result<TextResult, PipelineError>) {
    let mut names = Vec::new();
    let result = s.generate(r, c, |e| names.push(e.name()));
    (names, result)
}

#[test]
fn device_errors_reset_the_session() {
    for kind in [
        PipelineErrorKind::Backend,
        PipelineErrorKind::OutOfMemory,
        PipelineErrorKind::Internal,
    ] {
        // The prompt "abcd" is `<s> ▁ a b c d` (6 tokens); chunks of 2: calls 0–2, then decoding.
        let mut f = fake();
        f.fail = vec![(4, kind)];
        let log = Arc::clone(&f.log);
        let s = session(f, 2);
        let (names, r) = generate(&s, &request("abcd", 8), &CancellationToken::new());
        assert_eq!(r.unwrap_err().kind(), kind);
        assert_eq!(names, ["prompt_processed", "token", "token"]);
        assert_eq!(log.lock().unwrap().resets, 1, "{kind:?}");
        assert!(s.tokens().is_empty(), "{kind:?}");
        // The next call starts from an empty session.
        let (_, r) = generate(&s, &request("abcd", 1), &CancellationToken::new());
        assert_eq!(r.unwrap().usage.cached_tokens, 0);
    }
    // Other errors keep the session tokens processed before the failed call: here the prompt's
    // first chunk.
    for kind in [
        PipelineErrorKind::InvalidInput,
        PipelineErrorKind::UnsupportedOperation,
    ] {
        let mut f = fake();
        f.fail = vec![(1, kind)];
        let log = Arc::clone(&f.log);
        let s = session(f, 2);
        let (names, r) = generate(&s, &request("abcd", 8), &CancellationToken::new());
        assert_eq!(r.unwrap_err().kind(), kind);
        assert!(names.is_empty());
        assert_eq!(log.lock().unwrap().resets, 0);
        assert_eq!(s.tokens().len(), 2);
    }
}

#[test]
fn a_failed_reset_is_retried_before_the_next_call() {
    let mut f = fake();
    f.fail = vec![(0, PipelineErrorKind::Backend)];
    f.reset_fails = true;
    let log = Arc::clone(&f.log);
    let s = session(f, 512);
    let (_, r) = generate(&s, &request("ab", 1), &CancellationToken::new());
    assert_eq!(r.unwrap_err().kind(), PipelineErrorKind::Backend);
    assert_eq!(log.lock().unwrap().resets, 1);
    // The reset fails again: its error is returned, before the prompt.
    let (_, r) = generate(&s, &request("ab", 1), &CancellationToken::new());
    assert_eq!(r.unwrap_err().kind(), PipelineErrorKind::OutOfMemory);
    assert_eq!(log.lock().unwrap().resets, 2);
    assert_eq!(log.lock().unwrap().calls.len(), 1);
    // `reset` reports it too.
    assert_eq!(
        s.reset().unwrap_err().kind(),
        PipelineErrorKind::OutOfMemory
    );
}

#[test]
fn cancellation_during_the_prompt() {
    // Cancelled by the runtime in the second chunk: no prompt_processed, the first chunk stays.
    let mut f = fake();
    f.fail = vec![(1, PipelineErrorKind::Cancelled)];
    let log = Arc::clone(&f.log);
    let s = session(f, 2);
    let (names, r) = generate(&s, &request("abcd", 8), &CancellationToken::new());
    let r = r.unwrap();
    assert_eq!(r.finish_reason, FinishReason::Cancelled);
    assert_eq!(names, ["finished"]);
    assert_eq!(s.tokens().len(), 2);
    assert_eq!(log.lock().unwrap().resets, 0);
    // Cancelled between chunks: checked before each chunk.
    let c = CancellationToken::new();
    let mut f = fake();
    f.cancel_after = Some((0, c.clone()));
    let log = Arc::clone(&f.log);
    let s = session(f, 2);
    let (names, r) = generate(&s, &request("abcd", 8), &c);
    assert_eq!(r.unwrap().finish_reason, FinishReason::Cancelled);
    assert_eq!(names, ["finished"]);
    assert_eq!(log.lock().unwrap().calls.len(), 1);
    assert_eq!(s.tokens().len(), 2);
    // Cancelled by the runtime while decoding: the token is in the result, not the session.
    let mut f = fake();
    f.fail = vec![(1, PipelineErrorKind::Cancelled)];
    let s = session(f, 512);
    let (names, r) = generate(&s, &request("ab", 8), &CancellationToken::new());
    let r = r.unwrap();
    assert_eq!(r.finish_reason, FinishReason::Cancelled);
    assert_eq!(r.tokens, [4]);
    assert_eq!(names, ["prompt_processed", "token", "finished"]);
    assert_eq!(s.tokens().len(), 4);
}

#[test]
fn chunks_and_prefix_reuse_reach_the_decoder() {
    let f = fake();
    let log = Arc::clone(&f.log);
    let s = session(f, 4);
    // `<s> ▁ a b c d c` (7 tokens) in chunks of 4 at past 0 and 4; then two decode steps.
    let (_, r) = generate(&s, &request("abcdc", 3), &CancellationToken::new());
    assert_eq!(r.unwrap().tokens, [4, 4, 4]);
    let calls: Vec<(usize, usize)> = log
        .lock()
        .unwrap()
        .calls
        .iter()
        .map(|(t, p)| (t.len(), *p))
        .collect();
    assert_eq!(calls, [(4, 0), (3, 4), (1, 7), (1, 8)]);
    // The session holds the prompt and two generated tokens (9); "abcdcaa" is exactly those
    // (`c = |P| − 1 = 8`): one call of the last token.
    log.lock().unwrap().calls.clear();
    let (_, r) = generate(&s, &request("abcdcaa", 1), &CancellationToken::new());
    assert_eq!(r.unwrap().usage.cached_tokens, 8);
    assert_eq!(log.lock().unwrap().calls, [(vec![4], 8)]);
    assert_eq!(log.lock().unwrap().truncates, [0, 8]);
}

#[test]
fn a_panic_is_internal_and_resets() {
    let mut f = fake();
    f.panic_at = Some(1);
    let log = Arc::clone(&f.log);
    let s = session(f, 512);
    let (_, r) = generate(&s, &request("ab", 4), &CancellationToken::new());
    let e = r.unwrap_err();
    assert_eq!(e.kind(), PipelineErrorKind::Internal);
    assert!(e.details().unwrap().contains("boom"), "{e}");
    assert_eq!(log.lock().unwrap().resets, 1);
    assert!(s.tokens().is_empty());
    // The session is usable afterwards; the busy flag was released.
    let (_, r) = generate(&s, &request("ab", 1), &CancellationToken::new());
    assert!(r.is_ok());
    // A panic in the callback is handled the same way.
    let r = s.generate(&request("ab", 2), &CancellationToken::new(), |e| {
        assert!(!matches!(e, TextEvent::Token { .. }), "callback panic");
    });
    assert_eq!(r.unwrap_err().kind(), PipelineErrorKind::Internal);
    assert!(
        s.generate(&request("ab", 1), &CancellationToken::new(), |_| {})
            .is_ok()
    );
}

#[test]
fn messages_without_a_template_are_unsupported() {
    let s = session(fake(), 512);
    let (_, r) = generate(
        &s,
        &TextRequest::chat(vec![crate::Message::user("a")]),
        &CancellationToken::new(),
    );
    assert_eq!(
        r.unwrap_err().kind(),
        PipelineErrorKind::UnsupportedOperation
    );
}

/// The reply text of `bytes` while generation continues: lossy UTF-8 without an incomplete
/// sequence at the end.
fn text_without_incomplete_tail(bytes: &[u8]) -> String {
    let mut end = bytes.len();
    for back in 1..=3.min(bytes.len()) {
        let start = bytes.len() - back;
        if let Err(e) = std::str::from_utf8(&bytes[start..])
            && e.error_len().is_none()
            && e.valid_up_to() == 0
            && bytes[start] >= 0xC0
        {
            end = start;
            break;
        }
    }
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

/// Seeded fuzz of the stream (§2.6.5 step 4) against a direct reference: after each id, the
/// first stop string that occurs in the reply text so far (the lowest position; at the same
/// position the longest) ends it. The deltas concatenate to the expected text, and nothing
/// is emitted that the result doesn't keep.
#[test]
fn stream_fuzz_against_a_reference() {
    use super::stream::{Pushed, ReplyStream};
    let t = tokenizer();
    let mut z: u64 = 0x5EED;
    let mut next = move |n: usize| {
        z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
        (polypous_ir::rng::mix(z) % n as u64) as usize
    };
    const PARTS: [&str; 9] = ["a", "b", "ab", "c", "d", " ", "é", "€", "\u{FFFD}"];
    for case in 0..3000 {
        let ids: Vec<u32> = (0..1 + next(12)).map(|_| 2 + next(N - 2) as u32).collect();
        let stops: Vec<String> = (0..next(4))
            .map(|_| (0..1 + next(3)).map(|_| PARTS[next(PARTS.len())]).collect())
            .collect();
        // The reference.
        let mut expect: Option<String> = None;
        for k in 1..=ids.len() {
            let text = text_without_incomplete_tail(&t.reply_bytes(&ids[..k]));
            let mut best: Option<(usize, usize)> = None;
            for s in &stops {
                if let Some(p) = text.find(s.as_str()) {
                    best = match best {
                        Some((bp, bl)) if bp < p || (bp == p && bl >= s.len()) => Some((bp, bl)),
                        _ => Some((p, s.len())),
                    };
                }
            }
            if let Some((p, _)) = best {
                expect = Some(text[..p].to_string());
                break;
            }
        }
        let mut stream = ReplyStream::new(t.detokenizer(), &stops);
        let mut out = String::new();
        let mut stopped = false;
        for &id in &ids {
            match stream.push(id) {
                Pushed::Text(d) => out.push_str(&d),
                Pushed::Stop { text, .. } => {
                    out.push_str(&text);
                    stopped = true;
                    break;
                }
            }
        }
        out.push_str(&stream.finish());
        let want = expect.clone().unwrap_or_else(|| t.decode(&ids));
        assert_eq!(stopped, expect.is_some(), "case {case}: {ids:?} {stops:?}");
        assert_eq!(out, want, "case {case}: {ids:?} {stops:?}");
        assert_eq!(stream.text(), want, "case {case}");
    }
}
