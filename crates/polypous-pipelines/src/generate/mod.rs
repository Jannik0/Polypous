//! Text sessions and the generation loop (`docs/specs/pipelines.md` §2.6–§2.8, runtime.md §7,
//! public-api.md §1.5).
//!
//! - [`TextPipeline`]: a loaded text-generation model: the runtime [`Model`], the
//!   [`PromptRenderer`] (tokenizer and chat template) and the definition's pipeline values
//!   ([`TextGenerationConfig`]: `io`, `context`, `defaults`, the sampler kind). An `Arc` handle.
//!   The facade's `TextGeneration` (#150) wraps it.
//! - [`TextSession`]: one runtime session (its KV caches, allocated once at `max_context`) and the
//!   session tokens. [`TextSession::generate`] runs one request: render and tokenize the prompt,
//!   fit it (§2.6.2), reuse the common prefix (§2.6.3), process the rest in chunks (§2.6.4), then
//!   sample, stream and feed back one token at a time (§2.6.5), with the failures of §2.6.6.
//!
//! The loop runs on a crate-internal [`Decoder`](decoder::Decoder) (the runtime session), so its
//! unit tests can also inject the device errors a CPU graph can't produce.

mod decoder;
mod fit;
mod stream;
pub mod types;

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Instant;

use polypous_ir::Dtype;
use polypous_polyp::model::SamplerComponent;
use polypous_polyp::pipeline::PipelineValues;
use polypous_runtime::{CancellationToken, Model};
use serde::Serialize;

use crate::error::{PipelineError, PipelineErrorKind};
use crate::prompt::PromptRenderer;
use crate::request::{MAX_COUNT, TextInput, TextRequest};
use crate::sampler::{SamplerKind, SamplerParams, sample};
use decoder::{Decoder, GraphIo, RuntimeDecoder};
use stream::{Pushed, ReplyStream};
pub use types::{
    ContextOverflow, DEFAULT_PREFILL_CHUNK, FinishReason, MAX_PREFILL_CHUNK, StopReason, TextEvent,
    TextResult, TextSessionInfo, TextSessionOptions, Timings, Usage,
};

/// The largest seed drawn when a request has none (§1): below `2^53`, so JavaScript keeps it
/// exact.
pub const DRAWN_SEED_LIMIT: u64 = 1 << 53;

/// The request defaults of a definition (polyp-format.md §11.2 `defaults`): each field the
/// definition sets. An absent request field takes this value, then the built-in default (§2.1).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct GenerationDefaults {
    /// `max_tokens` (a definition's `null` is no default: the built-in is null too).
    pub max_tokens: Option<u32>,
    /// `temperature`.
    pub temperature: Option<f64>,
    /// `top_k`.
    pub top_k: Option<u32>,
    /// `top_p`.
    pub top_p: Option<f64>,
    /// `min_p`.
    pub min_p: Option<f64>,
    /// `repeat_penalty`.
    pub repeat_penalty: Option<f64>,
    /// `repeat_last_n`.
    pub repeat_last_n: Option<u32>,
}

impl GenerationDefaults {
    /// The defaults of `PipelineValues::defaults` (field name, value).
    ///
    /// # Errors
    ///
    /// `Internal` for an unknown field or an integer field whose value isn't an integer in
    /// range (the definition's checks rule both out).
    pub fn from_pairs(pairs: &[(String, f64)]) -> Result<GenerationDefaults, PipelineError> {
        let mut d = GenerationDefaults::default();
        for (k, v) in pairs {
            let int = || -> Result<u32, PipelineError> {
                if v.fract() == 0.0 && (0.0..=f64::from(MAX_COUNT)).contains(v) {
                    // Integral and in range.
                    Ok(*v as u32)
                } else {
                    Err(PipelineError::internal(format!(
                        "the definition's default `{k}` is {v}, not an integer 0–{MAX_COUNT}"
                    )))
                }
            };
            match k.as_str() {
                "max_tokens" => d.max_tokens = Some(int()?),
                "temperature" => d.temperature = Some(*v),
                "top_k" => d.top_k = Some(int()?),
                "top_p" => d.top_p = Some(*v),
                "min_p" => d.min_p = Some(*v),
                "repeat_penalty" => d.repeat_penalty = Some(*v),
                "repeat_last_n" => d.repeat_last_n = Some(int()?),
                other => {
                    return Err(PipelineError::internal(format!(
                        "unknown request default `{other}`"
                    )));
                }
            }
        }
        Ok(d)
    }

    /// The defaults after the built-in ones (§2.1), as `TextGenerationInfo.defaults` reports them.
    pub fn resolved(&self) -> ResolvedDefaults {
        let b = SamplerParams::default();
        ResolvedDefaults {
            max_tokens: self.max_tokens,
            temperature: self.temperature.unwrap_or(b.temperature),
            top_k: self.top_k.unwrap_or(b.top_k),
            top_p: self.top_p.unwrap_or(b.top_p),
            min_p: self.min_p.unwrap_or(b.min_p),
            repeat_penalty: self.repeat_penalty.unwrap_or(b.repeat_penalty),
            repeat_last_n: self.repeat_last_n.unwrap_or(b.repeat_last_n),
        }
    }
}

/// The request defaults after the definition's and the built-in ones (public-api.md §1.5,
/// `TextGenerationInfo.defaults`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct ResolvedDefaults {
    /// Null: no limit.
    pub max_tokens: Option<u32>,
    /// `temperature`.
    pub temperature: f64,
    /// `top_k`.
    pub top_k: u32,
    /// `top_p`.
    pub top_p: f64,
    /// `min_p`.
    pub min_p: f64,
    /// `repeat_penalty`.
    pub repeat_penalty: f64,
    /// `repeat_last_n`.
    pub repeat_last_n: u32,
}

/// The context lengths of a definition (polyp-format.md §11.2), as `TextGenerationInfo.context`
/// reports them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct ContextInfo {
    /// `context.limit`: the largest `max_context`.
    pub limit: u64,
    /// `context.default`: the `max_context` of a session that sets none.
    pub default: u64,
}

/// What a loaded text-generation model offers (public-api.md §1.5, `TextGenerationInfo` JSON):
/// its tokenizer, chat template, context and request defaults. Plain data, `to_json`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TextGenerationInfo {
    /// `"gguf"` or `"hf_json"`.
    pub tokenizer: crate::tokenizer::TokenizerKind,
    /// The vocabulary size: token ids are below it.
    pub n_vocab: u32,
    /// The BOS token, or null.
    pub bos: Option<crate::tokenizer::SpecialToken>,
    /// The EOS token, or null.
    pub eos: Option<crate::tokenizer::SpecialToken>,
    /// Whether `encode` with `add_special` adds the BOS token.
    pub add_bos: bool,
    /// Whether `encode` with `add_special` adds the EOS token.
    pub add_eos: bool,
    /// The end-of-generation ids (§2.3.4), sorted.
    pub eog: Vec<u32>,
    /// Where the chat template comes from: `"model"`, `"fallback"`, `"inline"`, or null (none:
    /// `messages` requests are `UnsupportedOperation`).
    pub chat_template: Option<crate::chat::ChatTemplateOrigin>,
    /// The context lengths.
    pub context: ContextInfo,
    /// The request defaults after the definition's and the built-in ones (§2.1).
    pub defaults: ResolvedDefaults,
}

impl TextGenerationInfo {
    /// The info of a model with this renderer and config; `chat_template` is where the renderer's
    /// template came from (`None` without a template).
    pub fn new(
        renderer: &PromptRenderer,
        config: &TextGenerationConfig,
        chat_template: Option<crate::chat::ChatTemplateOrigin>,
    ) -> TextGenerationInfo {
        let t = renderer.tokenizer();
        let mut eog = t.eog().to_vec();
        eog.sort_unstable();
        eog.dedup();
        TextGenerationInfo {
            tokenizer: t.kind(),
            n_vocab: t.n_vocab(),
            bos: t.bos().cloned(),
            eos: t.eos().cloned(),
            add_bos: t.adds_bos(),
            add_eos: t.adds_eos(),
            eog,
            chat_template: renderer.template().and(chat_template),
            context: ContextInfo {
                limit: config.context_limit,
                default: config.context_default,
            },
            defaults: config.defaults.resolved(),
        }
    }

    /// The JSON form.
    pub fn to_json(&self) -> String {
        serde_json::to_string(self).unwrap_or_default()
    }
}

/// The definition's text-generation values (polyp-format.md §11.2) a [`TextPipeline`] needs.
#[derive(Debug, Clone, PartialEq)]
pub struct TextGenerationConfig {
    /// `io.tokens`: the graph input of token ids.
    pub tokens: String,
    /// `io.past`: the graph input of the cached positions.
    pub past: String,
    /// `io.logits`: the graph output of the logits.
    pub logits: String,
    /// `context.dim`: the state symbol of the context length.
    pub context_dim: String,
    /// `context.limit`, ≥ 1.
    pub context_limit: u64,
    /// `context.default`, 1 … `context_limit`.
    pub context_default: u64,
    /// `defaults`.
    pub defaults: GenerationDefaults,
    /// The sampler component's kind.
    pub sampler: SamplerKind,
}

impl TextGenerationConfig {
    /// The config of an evaluated `text-generation` pipeline (`polypous_polyp`'s
    /// [`PipelineValues`] and the definition's sampler component).
    ///
    /// # Errors
    ///
    /// `UnsupportedOperation` if the values have no `io` or `context` (not a text-generation
    /// pipeline); `Internal` for values the definition's checks rule out.
    pub fn from_values(
        values: &PipelineValues,
        sampler: &SamplerComponent,
    ) -> Result<TextGenerationConfig, PipelineError> {
        let not_text = || {
            PipelineError::new(
                PipelineErrorKind::UnsupportedOperation,
                "The model's pipeline is not text generation.",
            )
        };
        let (tokens, past, logits) = values.io.clone().ok_or_else(not_text)?;
        let (dim, limit, default) = values.context.clone().ok_or_else(not_text)?;
        let limit = u64::try_from(limit)
            .ok()
            .filter(|&l| l >= 1)
            .ok_or_else(|| PipelineError::internal(format!("context.limit {limit} is below 1")))?;
        let default = u64::try_from(default)
            .ok()
            .filter(|&d| (1..=limit).contains(&d))
            .ok_or_else(|| {
                PipelineError::internal(format!("context.default {default} is outside 1…{limit}"))
            })?;
        Ok(TextGenerationConfig {
            tokens,
            past,
            logits,
            context_dim: dim,
            context_limit: limit,
            context_default: default,
            defaults: GenerationDefaults::from_pairs(&values.defaults)?,
            sampler: SamplerKind::from(sampler),
        })
    }
}

struct PipelineInner {
    model: Arc<Model>,
    renderer: PromptRenderer,
    config: TextGenerationConfig,
    io: Arc<GraphIo>,
    kv_cache_dtype: String,
}

/// A loaded text-generation model (pipelines.md §2): the runtime model, the tokenizer and chat
/// template, and the definition's values. A cheap-to-clone `Arc` handle, `Send + Sync`; sessions
/// share its weights.
#[derive(Clone)]
pub struct TextPipeline {
    inner: Arc<PipelineInner>,
}

impl std::fmt::Debug for TextPipeline {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TextPipeline")
            .field("config", &self.inner.config)
            .field("tokenizer", self.inner.renderer.tokenizer())
            .finish_non_exhaustive()
    }
}

fn mismatch(what: String) -> PipelineError {
    PipelineError::new(
        PipelineErrorKind::UnsupportedModel,
        "The model's graph doesn't fit the text-generation pipeline.",
    )
    .with_details(format!("pipeline_graph_mismatch: {what}"))
}

impl TextPipeline {
    /// A pipeline of `model` with this renderer and config. Checks the graph contract of
    /// polyp-format.md §11.2 that the loop relies on (the definition's checks already ran it for
    /// a loaded model): the inputs `io.tokens` (`i64` or `i32`, `[b, s]` with `b` the literal 1
    /// or a symbol) and `io.past` (`i64` or `i32`, `[1]`), the output `io.logits` (a float dtype,
    /// `[b, 1 or s, V]` with `V` a literal ≥ the tokenizer's `n_vocab`), and `context.dim` in a
    /// state shape.
    ///
    /// # Errors
    ///
    /// `UnsupportedModel` (`pipeline_graph_mismatch` in `details`) naming what doesn't fit.
    pub fn new(
        model: Arc<Model>,
        renderer: PromptRenderer,
        config: TextGenerationConfig,
    ) -> Result<TextPipeline, PipelineError> {
        let analysis = model.plan().analysis();
        let input = |name: &str| analysis.inputs.iter().find(|v| v.name == name);
        let int = |d: Dtype| matches!(d, Dtype::I64 | Dtype::I32);
        let tokens = input(&config.tokens)
            .ok_or_else(|| mismatch(format!("no graph input `{}`", config.tokens)))?;
        let past = input(&config.past)
            .ok_or_else(|| mismatch(format!("no graph input `{}`", config.past)))?;
        if !int(tokens.info.dtype) || tokens.info.shape.len() != 2 {
            return Err(mismatch(format!(
                "input `{}` must be i64 or i32 with shape [b, s]",
                config.tokens
            )));
        }
        if !int(past.info.dtype)
            || past.info.shape.len() != 1
            || past.info.shape[0].as_literal() != Some(1)
        {
            return Err(mismatch(format!(
                "input `{}` must be i64 or i32 with shape [1]",
                config.past
            )));
        }
        let b = &tokens.info.shape[0];
        let batch_symbol = match b.as_literal() {
            Some(1) => None,
            Some(_) => {
                return Err(mismatch(format!(
                    "input `{}`'s first dim must be 1 or a symbol",
                    config.tokens
                )));
            }
            None => {
                let symbols = b.symbols();
                if symbols.len() != 1 {
                    return Err(mismatch(format!(
                        "input `{}`'s first dim must be 1 or a symbol",
                        config.tokens
                    )));
                }
                symbols.into_iter().next()
            }
        };
        let in_state = |s: &str| {
            analysis
                .state
                .iter()
                .any(|e| e.info.shape.iter().any(|d| d.symbols().contains(s)))
        };
        let batch_symbol = batch_symbol.filter(|s| in_state(s));
        if !in_state(&config.context_dim) {
            return Err(mismatch(format!(
                "the context symbol `{}` appears in no state shape",
                config.context_dim
            )));
        }
        let logits = analysis
            .outputs
            .iter()
            .find(|v| v.name == config.logits)
            .ok_or_else(|| mismatch(format!("no graph output `{}`", config.logits)))?;
        let n_vocab = u64::from(renderer.tokenizer().n_vocab());
        let v_ok = logits.info.shape.len() == 3
            && logits.info.shape[2]
                .as_literal()
                .is_some_and(|v| u64::try_from(v).is_ok_and(|v| v >= n_vocab));
        if !logits.info.dtype.is_float() || !v_ok {
            return Err(mismatch(format!(
                "output `{}` must be a float tensor [b, s, V] with V a literal ≥ n_vocab {n_vocab}",
                config.logits
            )));
        }
        let kv_cache_dtype = analysis
            .state
            .first()
            .map(|e| e.info.dtype.as_str().to_string())
            .ok_or_else(|| mismatch("the graph has no state entry".into()))?;
        let io = Arc::new(GraphIo {
            tokens: config.tokens.clone(),
            tokens_dtype: tokens.info.dtype,
            past: config.past.clone(),
            past_dtype: past.info.dtype,
            logits: config.logits.clone(),
            context_dim: config.context_dim.clone(),
            batch_symbol,
        });
        Ok(TextPipeline {
            inner: Arc::new(PipelineInner {
                model,
                renderer,
                config,
                io,
                kv_cache_dtype,
            }),
        })
    }

    /// The runtime model.
    pub fn model(&self) -> &Arc<Model> {
        &self.inner.model
    }

    /// The tokenizer and chat template (`tokenize`, `detokenize`, `render_prompt`).
    pub fn renderer(&self) -> &PromptRenderer {
        &self.inner.renderer
    }

    /// The definition's values.
    pub fn config(&self) -> &TextGenerationConfig {
        &self.inner.config
    }

    /// The request defaults after the definition's and the built-in ones.
    pub fn defaults(&self) -> ResolvedDefaults {
        self.inner.config.defaults.resolved()
    }

    /// Creates a session (§2.6.1): its runtime session with `context.dim = max_context` and the
    /// batch symbol 1, KV caches allocated once; the session tokens empty.
    ///
    /// # Errors
    ///
    /// `InvalidInput` (pointer `/max_context`, `/prefill_chunk`) for an option out of range;
    /// the runtime's errors creating the session (`OutOfMemory` if a cache doesn't fit, before
    /// anything is allocated).
    pub fn new_session(&self, options: &TextSessionOptions) -> Result<TextSession, PipelineError> {
        let config = &self.inner.config;
        let max_context = options.max_context.unwrap_or(config.context_default);
        if !(1..=config.context_limit).contains(&max_context) {
            return Err(PipelineError::request(
                "/max_context",
                format!(
                    "`max_context` {max_context} is out of range (1–{})",
                    config.context_limit
                ),
            ));
        }
        if !(1..=MAX_PREFILL_CHUNK).contains(&options.prefill_chunk) {
            return Err(PipelineError::request(
                "/prefill_chunk",
                format!(
                    "`prefill_chunk` {} is out of range (1–{MAX_PREFILL_CHUNK})",
                    options.prefill_chunk
                ),
            ));
        }
        let decoder = RuntimeDecoder::new(
            Arc::clone(&self.inner.model),
            Arc::clone(&self.inner.io),
            max_context,
        )?;
        let kv_cache_bytes = decoder
            .session
            .filled()
            .iter()
            .filter_map(|(name, _)| decoder.session.state_entry(name))
            .map(|t| t.shape().iter().product::<usize>() as u64 * t.dtype().size_bytes() as u64)
            .sum();
        Ok(self.session_with(Box::new(decoder), max_context, options, kv_cache_bytes))
    }

    fn session_with(
        &self,
        decoder: Box<dyn Decoder + Send>,
        max_context: u64,
        options: &TextSessionOptions,
        kv_cache_bytes: u64,
    ) -> TextSession {
        TextSession {
            inner: Arc::new(SessionInner {
                pipeline: self.clone(),
                max_context,
                overflow: options.context_overflow,
                prefill_chunk: options.prefill_chunk as usize,
                kv_cache_dtype: self.inner.kv_cache_dtype.clone(),
                kv_cache_bytes,
                busy: AtomicBool::new(false),
                closed: AtomicBool::new(false),
                state: Mutex::new(SessionState {
                    decoder: Some(decoder),
                    needs_reset: false,
                }),
                tokens: Mutex::new(Vec::new()),
            }),
        }
    }
}

struct SessionState {
    /// `None` after `close`.
    decoder: Option<Box<dyn Decoder + Send>>,
    /// A reset after a device error failed; the next call resets first.
    needs_reset: bool,
}

struct SessionInner {
    pipeline: TextPipeline,
    max_context: u64,
    overflow: ContextOverflow,
    prefill_chunk: usize,
    kv_cache_dtype: String,
    kv_cache_bytes: u64,
    /// Set while `generate` or `reset` runs.
    busy: AtomicBool,
    closed: AtomicBool,
    state: Mutex<SessionState>,
    /// The session tokens (§2.6), kept up to date by the loop; never held across a callback.
    tokens: Mutex<Vec<u32>>,
}

/// A text-generation session (§2.6, public-api.md §1.5): one runtime session with its KV caches
/// and the session tokens. A cheap-to-clone `Arc` handle, `Clone + Send + Sync + 'static`; clones
/// are the same session. One `generate` at a time: another call while one runs (from a clone,
/// another thread, or the running call's own callback) fails at once with `InvalidInput`.
#[derive(Clone)]
pub struct TextSession {
    inner: Arc<SessionInner>,
}

impl std::fmt::Debug for TextSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TextSession")
            .field("info", &self.info())
            .finish_non_exhaustive()
    }
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    // A panic while the lock was held is caught by `generate`, which leaves the data consistent.
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn busy_error() -> PipelineError {
    PipelineError::new(PipelineErrorKind::InvalidInput, "The session is busy.").with_details(
        "another call runs on this session (a clone, another thread, or its own callback)",
    )
}

fn closed_error() -> PipelineError {
    PipelineError::new(PipelineErrorKind::InvalidInput, "The session is closed.")
}

/// Clears the busy flag when dropped.
struct BusyGuard<'a>(&'a AtomicBool);

impl Drop for BusyGuard<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::SeqCst);
    }
}

impl TextSession {
    fn acquire(&self) -> Result<BusyGuard<'_>, PipelineError> {
        self.inner
            .busy
            .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
            .map_err(|_| busy_error())?;
        Ok(BusyGuard(&self.inner.busy))
    }

    /// The pipeline the session belongs to.
    pub fn pipeline(&self) -> &TextPipeline {
        &self.inner.pipeline
    }

    /// Runs one request (§2.6). Blocks; events are delivered in order on the calling thread.
    /// Returns `Ok` also when cancelled (`finish_reason: "cancelled"`).
    ///
    /// # Errors
    ///
    /// The errors of pipelines.md §2.8: an invalid request (before the session is touched); the
    /// session busy or closed; the template's and tokenizer's errors; an empty prompt or one
    /// longer than the context; a failed session call (the runtime's kind, with `node` and
    /// `device`; the session tokens are the ones processed before it, and after `Backend`,
    /// `OutOfMemory` or `Internal` the session is reset); a non-finite logit (`Internal`, the
    /// session is reset); a panic (`Internal`, the session is reset). No `finished` event is sent
    /// for an error.
    pub fn generate(
        &self,
        request: &TextRequest,
        cancel: &CancellationToken,
        mut on_event: impl FnMut(TextEvent),
    ) -> Result<TextResult, PipelineError> {
        request.validate()?;
        let _busy = self.acquire()?;
        if self.inner.closed.load(Ordering::SeqCst) {
            return Err(closed_error());
        }
        let start = Instant::now();
        let seed = match request.seed {
            Some(s) => s,
            None => draw_seed()?,
        };
        let mut state = lock(&self.inner.state);
        let inner = &self.inner;
        let result = {
            let SessionState {
                decoder,
                needs_reset,
            } = &mut *state;
            let Some(decoder) = decoder.as_mut() else {
                return Err(closed_error());
            };
            if *needs_reset {
                decoder.reset()?;
                *needs_reset = false;
                lock(&inner.tokens).clear();
            }
            let ctx = Loop {
                renderer: &inner.pipeline.inner.renderer,
                config: &inner.pipeline.inner.config,
                max_context: inner.max_context as usize,
                prefill_chunk: inner.prefill_chunk,
                overflow: inner.overflow,
                tokens: &inner.tokens,
            };
            let run = catch_unwind(AssertUnwindSafe(|| {
                ctx.run(&mut **decoder, request, seed, start, cancel, &mut on_event)
            }));
            let result = match run {
                Ok(r) => r,
                Err(p) => Err(PipelineError::internal(format!(
                    "panic during text generation: {}",
                    panic_message(&*p)
                ))),
            };
            // §2.6.6: reset after a device error, a non-finite logit or a panic.
            if let Err(e) = &result
                && e.kind().is_device_error()
            {
                lock(&inner.tokens).clear();
                if decoder.reset().is_err() {
                    *needs_reset = true;
                }
            }
            result
        };
        if inner.closed.load(Ordering::SeqCst) {
            // `close` during this call: free the caches now that it finished.
            state.decoder = None;
            lock(&inner.tokens).clear();
        }
        result
    }

    /// Empties the session (§2.6): the session tokens and the KV caches (runtime.md §7.5).
    ///
    /// # Errors
    ///
    /// `InvalidInput` while `generate` runs or after `close`; the runtime's error if the reset
    /// fails.
    pub fn reset(&self) -> Result<(), PipelineError> {
        let _busy = self.acquire()?;
        let mut state = lock(&self.inner.state);
        let Some(decoder) = state.decoder.as_mut() else {
            return Err(closed_error());
        };
        lock(&self.inner.tokens).clear();
        let r = decoder.reset();
        state.needs_reset = r.is_err();
        if self.inner.closed.load(Ordering::SeqCst) {
            // `close` while this reset ran.
            state.decoder = None;
        }
        r
    }

    /// The session's state (public-api.md §1.5). Works at any time, also after `close` (then
    /// `tokens` and `kv_cache_bytes` are 0).
    pub fn info(&self) -> TextSessionInfo {
        let closed =
            self.inner.closed.load(Ordering::SeqCst) && !self.inner.busy.load(Ordering::SeqCst);
        TextSessionInfo {
            max_context: self.inner.max_context,
            tokens: lock(&self.inner.tokens).len() as u64,
            kv_cache_dtype: self.inner.kv_cache_dtype.clone(),
            kv_cache_bytes: if closed { 0 } else { self.inner.kv_cache_bytes },
        }
    }

    /// The session tokens (§2.6).
    pub fn tokens(&self) -> Vec<u32> {
        lock(&self.inner.tokens).clone()
    }

    /// Frees the KV caches (public-api.md §2 rule 2). Idempotent; later calls on any clone are
    /// `InvalidInput`, `info` still works. During a running `generate` (also from its callback)
    /// it doesn't wait: that call finishes as usual and frees the caches when it returns.
    pub fn close(&self) {
        self.inner.closed.store(true, Ordering::SeqCst);
        if let Ok(_busy) = self.acquire() {
            let mut state = lock(&self.inner.state);
            state.decoder = None;
            lock(&self.inner.tokens).clear();
        }
    }
}

fn panic_message(payload: &(dyn std::any::Any + Send)) -> String {
    payload
        .downcast_ref::<&str>()
        .map(|s| (*s).to_string())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "a panic without a message".to_string())
}

/// A seed from the operating system's random source, below `2^53` (§1).
fn draw_seed() -> Result<u64, PipelineError> {
    getrandom::u64().map(|s| s % DRAWN_SEED_LIMIT).map_err(|e| {
        PipelineError::internal(format!("the operating system's random source failed: {e}"))
    })
}

/// The parameters of one request after the defaults (§2.1).
#[derive(Debug, Clone, Copy)]
struct Resolved {
    max_tokens: Option<u32>,
    sampler: SamplerParams,
}

fn resolve(request: &TextRequest, d: &GenerationDefaults) -> Resolved {
    let b = SamplerParams::default();
    Resolved {
        max_tokens: match request.max_tokens {
            Some(given) => given,
            None => d.max_tokens,
        },
        sampler: SamplerParams {
            temperature: request
                .temperature
                .or(d.temperature)
                .unwrap_or(b.temperature),
            top_k: request.top_k.or(d.top_k).unwrap_or(b.top_k),
            top_p: request.top_p.or(d.top_p).unwrap_or(b.top_p),
            min_p: request.min_p.or(d.min_p).unwrap_or(b.min_p),
            repeat_penalty: request
                .repeat_penalty
                .or(d.repeat_penalty)
                .unwrap_or(b.repeat_penalty),
            repeat_last_n: request
                .repeat_last_n
                .or(d.repeat_last_n)
                .unwrap_or(b.repeat_last_n),
        },
    }
}

fn ms(since: Instant) -> f64 {
    since.elapsed().as_secs_f64() * 1000.0
}

/// One call's loop.
struct Loop<'a> {
    renderer: &'a PromptRenderer,
    config: &'a TextGenerationConfig,
    max_context: usize,
    prefill_chunk: usize,
    overflow: ContextOverflow,
    tokens: &'a Mutex<Vec<u32>>,
}

/// How a call ended, before the `finished` event.
struct Ending {
    reason: FinishReason,
    stop: Option<StopReason>,
}

impl Loop<'_> {
    fn run(
        &self,
        decoder: &mut dyn Decoder,
        request: &TextRequest,
        seed: u64,
        start: Instant,
        cancel: &CancellationToken,
        on_event: &mut dyn FnMut(TextEvent),
    ) -> Result<TextResult, PipelineError> {
        let params = resolve(request, &self.config.defaults);
        let tokenizer = self.renderer.tokenizer();
        let n_vocab = tokenizer.n_vocab();
        let n = self.max_context;

        // §2.2, §2.6.2: the prompt tokens.
        let reserve = match params.max_tokens {
            Some(m) => (m as usize).min(n / 2),
            None => n / 4,
        };
        let truncate = self.overflow == ContextOverflow::TruncateOldest
            && matches!(request.input, TextInput::Messages(_));
        let (prompt, truncated) = fit::fit(self.renderer, request, n, truncate, reserve)?;

        // §2.6.3: prefix reuse.
        let mut st = lock(self.tokens).clone();
        let mut c = st.iter().zip(&prompt).take_while(|(a, b)| a == b).count();
        if c == prompt.len() {
            c -= 1;
        }
        decoder.truncate(c)?;
        st.truncate(c);
        lock(self.tokens).truncate(c);

        let usage = |completion: usize| Usage {
            prompt_tokens: prompt.len() as u64,
            cached_tokens: c as u64,
            completion_tokens: completion as u64,
        };
        let mut reply = ReplyStream::new(tokenizer.detokenizer(), &request.stop);
        let mut generated: Vec<u32> = Vec::new();
        let finish = |ending: Ending,
                      reply: &mut ReplyStream,
                      generated: Vec<u32>,
                      prompt_done: Option<(f64, Instant)>,
                      on_event: &mut dyn FnMut(TextEvent)| {
            let delta = reply.finish();
            let completion = generated.len();
            let timings = match prompt_done {
                None => Timings::default(),
                Some((prompt_ms, at)) => {
                    let generation_ms = ms(at);
                    let processed = (prompt.len() - c) as f64;
                    Timings {
                        prompt_ms: Some(prompt_ms),
                        generation_ms: Some(generation_ms),
                        prompt_tokens_per_second: (prompt_ms > 0.0)
                            .then(|| processed / (prompt_ms / 1000.0)),
                        tokens_per_second: (generation_ms > 0.0 && completion > 0)
                            .then(|| completion as f64 / (generation_ms / 1000.0)),
                    }
                }
            };
            let result = TextResult {
                text: reply.text().to_string(),
                tokens: generated,
                finish_reason: ending.reason,
                stop: ending.stop,
                usage: usage(completion),
                truncated_messages: truncated,
                seed,
                timings,
            };
            on_event(TextEvent::Finished {
                text_delta: delta,
                result: Box::new(result.clone()),
            });
            result
        };
        let cancelled = || Ending {
            reason: FinishReason::Cancelled,
            stop: None,
        };

        // §2.6.4: the prompt in chunks.
        let mut logits = Vec::new();
        for chunk in prompt[c..].chunks(self.prefill_chunk) {
            if cancel.is_cancelled() {
                return Ok(finish(cancelled(), &mut reply, generated, None, on_event));
            }
            match decoder.call(chunk, st.len(), cancel) {
                Ok(l) => logits = l,
                Err(e) if e.kind() == PipelineErrorKind::Cancelled => {
                    return Ok(finish(cancelled(), &mut reply, generated, None, on_event));
                }
                Err(e) => return Err(e),
            }
            st.extend_from_slice(chunk);
            lock(self.tokens).extend_from_slice(chunk);
        }
        let prompt_ms = ms(start);
        let prompt_done = Some((prompt_ms, Instant::now()));
        on_event(TextEvent::PromptProcessed {
            prompt_tokens: prompt.len() as u64,
            cached_tokens: c as u64,
            elapsed_ms: prompt_ms,
        });

        // §2.6.5: decoding.
        let mut step: u64 = 0;
        loop {
            // 1.
            if cancel.is_cancelled() {
                return Ok(finish(
                    cancelled(),
                    &mut reply,
                    generated,
                    prompt_done,
                    on_event,
                ));
            }
            // 2.
            let t = sample(
                &logits,
                n_vocab,
                &st,
                &params.sampler,
                self.config.sampler,
                seed,
                step,
            )
            .map_err(|e| PipelineError::from_sample(e, step))?;
            // 3.
            if tokenizer.is_eog(t) {
                let ending = Ending {
                    reason: FinishReason::Stop,
                    stop: Some(StopReason::Eog { token: t }),
                };
                return Ok(finish(ending, &mut reply, generated, prompt_done, on_event));
            }
            // 4.
            generated.push(t);
            match reply.push(t) {
                Pushed::Stop { text, stop } => {
                    on_event(TextEvent::Token {
                        id: t,
                        text_delta: text,
                    });
                    let ending = Ending {
                        reason: FinishReason::Stop,
                        stop: Some(StopReason::String { string: stop }),
                    };
                    return Ok(finish(ending, &mut reply, generated, prompt_done, on_event));
                }
                Pushed::Text(text) => on_event(TextEvent::Token {
                    id: t,
                    text_delta: text,
                }),
            }
            // 5.
            if params
                .max_tokens
                .is_some_and(|m| generated.len() >= m as usize)
            {
                let ending = Ending {
                    reason: FinishReason::Length,
                    stop: None,
                };
                return Ok(finish(ending, &mut reply, generated, prompt_done, on_event));
            }
            // 6.
            if st.len() >= n {
                let ending = Ending {
                    reason: FinishReason::ContextFull,
                    stop: None,
                };
                return Ok(finish(ending, &mut reply, generated, prompt_done, on_event));
            }
            // 7.
            match decoder.call(&[t], st.len(), cancel) {
                Ok(l) => logits = l,
                Err(e) if e.kind() == PipelineErrorKind::Cancelled => {
                    return Ok(finish(
                        cancelled(),
                        &mut reply,
                        generated,
                        prompt_done,
                        on_event,
                    ));
                }
                Err(e) => return Err(e),
            }
            st.push(t);
            lock(self.tokens).push(t);
            step += 1;
        }
    }
}

#[cfg(test)]
mod tests;
