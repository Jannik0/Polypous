//! Text generation: [`Model::text_generation`], [`TextGeneration`] and [`TextSession`]
//! (public-api.md §1.5, pipelines.md §2).
//!
//! A thin layer over `polypous-pipelines`, which owns every behavior: rendering and tokenizing
//! the prompt, fitting it, prefix reuse, chunked prefill, sampling, streaming, stop strings,
//! cancellation and the failures of pipelines.md §2.6.6. The plain-data types without a fallible
//! method (messages, events, results, infos and the nested types) are `polypous-pipelines`' own,
//! re-exported unchanged here (owner decision D3 of #149, as `training.rs` does for
//! `polypous-train`). The facade adds:
//!
//! - the handles [`TextGeneration`] and [`TextSession`] (`Arc` inside, `Send + Sync + 'static`);
//! - the closed state of the model: [`Model::close`] releases every text-generation handle and
//!   session of the model (see "Closing" below), and each call checks it first;
//! - the error mapping: `PipelineError`'s kinds 1:1 to [`ErrorKind`], every context field, the
//!   message prefixes and `context.operation` of public-api.md §1.5 (`pipeline_error`);
//! - its own types for the inputs whose methods return an error: [`TextRequest`],
//!   [`TextSessionOptions`] and [`RenderedPrompt`], with the same fields and the same JSON as the
//!   pipeline's (tested byte for byte), whose `from_json` and `validate` return [`Error`]; they
//!   convert to and from the pipeline's types;
//! - panics caught at the boundary (public-api.md §2 rule 8).
//!
//! **Closing** (public-api.md §1.5, "Details settled with #150 part B"). [`Model::close`] frees
//! the weights and, at the same time, every session's KV caches: each `TextGeneration` and
//! `TextSession` of the model drops its pipeline handle (the runtime model's `Arc`) and each
//! session is closed. A `generate` that runs at that moment finishes first (it holds its own
//! handle), and the weights and its caches are freed when it returns. Every later call on the
//! model's handles is `InvalidInput`, except the infos: [`TextGeneration::info`] keeps its data,
//! [`TextSession::info`] reports `tokens` and `kv_cache_bytes` 0. The tokenizer and chat template
//! are freed with the last handle.

use std::sync::{Arc, PoisonError, RwLock};

pub use polypous_pipelines::{
    ChatTemplateOrigin, ContextInfo, ContextOverflow, FinishReason, JsonNumber, JsonValue, Message,
    ResolvedDefaults, SpecialToken, StopReason, TextEvent, TextGenerationInfo, TextInput,
    TextResult, TextSessionInfo, Timings, TokenizerKind, Usage,
};
use polypous_pipelines::{PipelineError, PipelineErrorKind, TextPipeline};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::cancel::CancellationToken;
use crate::error::{Error, ErrorKind, guard};
use crate::model::{Model, Release, Task, sentence};

/// The message prefix of [`Model::text_generation`]'s and [`TextSession::generate`]'s errors.
const GENERATE: &str = "Text generation failed";
/// The message prefix of [`TextGeneration::new_session`]'s errors.
const NEW_SESSION: &str = "Could not create the session";
/// The message prefix of [`TextSession::reset`]'s errors.
const RESET: &str = "Could not reset the session";
/// The message prefix of [`TextGeneration::tokenize`]'s errors.
const TOKENIZE: &str = "Could not tokenize the text";
/// The message prefix of [`TextGeneration::detokenize`]'s errors.
const DETOKENIZE: &str = "Could not detokenize the ids";
/// The message prefix of [`TextGeneration::render_prompt`]'s errors.
const RENDER: &str = "Could not render the prompt";
/// The message prefix of [`TextRequest::from_json`]'s and [`TextRequest::validate`]'s errors.
const REQUEST: &str = "The request is not valid";
/// The message prefix of [`TextSessionOptions::from_json`]'s errors.
const SESSION_OPTIONS: &str = "The session options are not valid";

// ---- errors ----

/// The facade's kind for a pipeline kind: the same name (pipelines.md §2.8).
fn error_kind(kind: PipelineErrorKind) -> ErrorKind {
    match kind {
        PipelineErrorKind::InvalidInput => ErrorKind::InvalidInput,
        PipelineErrorKind::UnsupportedOperation => ErrorKind::UnsupportedOperation,
        PipelineErrorKind::UnsupportedModel => ErrorKind::UnsupportedModel,
        PipelineErrorKind::Io => ErrorKind::Io,
        PipelineErrorKind::InvalidGraph => ErrorKind::InvalidGraph,
        PipelineErrorKind::OutOfMemory => ErrorKind::OutOfMemory,
        PipelineErrorKind::BackendUnavailable => ErrorKind::BackendUnavailable,
        PipelineErrorKind::Backend => ErrorKind::Backend,
        PipelineErrorKind::Cancelled => ErrorKind::Cancelled,
        // `Internal`, and any kind added later: a bug until the facade maps it.
        _ => ErrorKind::Internal,
    }
}

/// `text` with a leading "The " lowercased, to follow a prefix (`Text generation failed: the
/// session is busy.`).
fn after_prefix(text: &str) -> String {
    match text.strip_prefix("The ") {
        Some(rest) => format!("the {rest}"),
        None => text.to_string(),
    }
}

/// The context of `source` on `error`: `pointer`, `node`, `device`, and `details` (with the
/// diagnostic code first where `source` has one, `chat_template_error: …`).
fn with_context(mut error: Error, source: &PipelineError) -> Error {
    if let Some(pointer) = source.pointer() {
        error = error.with_pointer(pointer);
    }
    if let Some(node) = source.node() {
        error = error.with_node(node);
    }
    if let Some(device) = source.device() {
        error = error.with_device(device);
    }
    let details = match (source.code(), source.details()) {
        (Some(code), Some(d)) if !d.starts_with(code) => Some(format!("{code}: {d}")),
        (Some(code), None) => Some(code.to_string()),
        (_, d) => d.map(str::to_string),
    };
    if let Some(details) = details {
        error = error.with_details(details);
    }
    error
}

/// An error of a text-generation call: `<prefix>: <description>` with every context field of
/// `source` (public-api.md §1.5, "Errors"; pipelines.md §2.8).
pub(crate) fn pipeline_error(prefix: &str, source: &PipelineError) -> Error {
    let message = sentence(format!("{prefix}: {}", after_prefix(source.message())));
    with_context(Error::new(error_kind(source.kind()), message), source)
}

/// An error of reading or checking an input type: `<prefix>: <description>` (a pipeline message
/// that already starts with the prefix keeps its own), with every context field of `source`.
fn reader_error(prefix: &str, source: &PipelineError) -> Error {
    let lead = format!("{}: ", prefix.to_lowercase());
    let message = source.message();
    let rest = message.strip_prefix(lead.as_str()).unwrap_or(message);
    let message = sentence(format!("{prefix}: {}", after_prefix(rest)));
    with_context(Error::new(error_kind(source.kind()), message), source)
}

/// [`guard`] for a text-generation call: errors are `<prefix>: …` (a caught panic too) with
/// `context.operation`.
fn text_guard<T>(
    operation: &str,
    prefix: &str,
    body: impl FnOnce() -> Result<T, Error>,
) -> Result<T, Error> {
    guard(operation, body).map_err(|mut error| {
        if !error.message.starts_with(prefix) {
            error.message = sentence(format!("{prefix}: {}", after_prefix(&error.message)));
        }
        error
    })
}

/// The error of a call on a handle of a closed model.
fn model_closed() -> Error {
    Error::new(
        ErrorKind::InvalidInput,
        "The model was closed and can't be used any more.",
    )
}

// ---- the input types ----

/// A text-generation request (pipelines.md §2.1): exactly one of `messages` and `prompt`, and
/// the optional sampling and template fields. The facade's own type, so its `from_json` and
/// `validate` return [`Error`]; its fields and JSON are those of `polypous-pipelines`'
/// `TextRequest`, which it converts to and from.
///
/// `None` means absent (the definition's default, then the built-in one). `max_tokens`
/// distinguishes absent (`None`) from JSON `null` (`Some(None)`: no limit).
///
/// JSON: `{"messages": [{"role": "user", "content": "Hi"}], "temperature": 0, "max_tokens": 32}`
/// or `{"prompt": "Once upon a time"}`; unknown fields are rejected.
#[derive(Clone, Debug, PartialEq)]
pub struct TextRequest {
    /// `messages` or `prompt`.
    pub input: TextInput,
    /// Most tokens to generate, 1–1,048,576; `Some(None)` is JSON `null`: until another stop
    /// condition.
    pub max_tokens: Option<Option<u32>>,
    /// Exactly `0` (greedy), or `1e-6`–`100`.
    pub temperature: Option<f64>,
    /// 0–1,048,576; `0` turns it off.
    pub top_k: Option<u32>,
    /// 0–1; `1` turns it off.
    pub top_p: Option<f64>,
    /// 0–1; `0` turns it off.
    pub min_p: Option<f64>,
    /// Above 0, at most 100; `1` turns it off.
    pub repeat_penalty: Option<f64>,
    /// 0–1,048,576 recent tokens penalized; `0` turns it off.
    pub repeat_last_n: Option<u32>,
    /// The seed (pipelines.md §1); `None` (absent or `null`): drawn by the pipeline.
    pub seed: Option<u64>,
    /// 0–16 stop strings, each 1–256 bytes (empty: absent).
    pub stop: Vec<String>,
    /// Passed to the chat template (default `true`); must be absent with `prompt`.
    pub add_generation_prompt: Option<bool>,
    /// Extra template variables (default `{}`); must be absent with `prompt`.
    pub chat_template_kwargs: Option<Vec<(String, JsonValue)>>,
    /// `false` (default): special-token texts in message contents are ordinary text; `true`: they
    /// are parsed, as llama.cpp and transformers do (pipelines.md §2.2.1). Must be absent with
    /// `prompt`.
    pub parse_special_in_content: Option<bool>,
}

impl From<TextRequest> for polypous_pipelines::TextRequest {
    fn from(r: TextRequest) -> Self {
        let mut p = polypous_pipelines::TextRequest::prompt(String::new());
        p.input = r.input;
        p.max_tokens = r.max_tokens;
        p.temperature = r.temperature;
        p.top_k = r.top_k;
        p.top_p = r.top_p;
        p.min_p = r.min_p;
        p.repeat_penalty = r.repeat_penalty;
        p.repeat_last_n = r.repeat_last_n;
        p.seed = r.seed;
        p.stop = r.stop;
        p.add_generation_prompt = r.add_generation_prompt;
        p.chat_template_kwargs = r.chat_template_kwargs;
        p.parse_special_in_content = r.parse_special_in_content;
        p
    }
}

impl From<polypous_pipelines::TextRequest> for TextRequest {
    fn from(p: polypous_pipelines::TextRequest) -> Self {
        TextRequest {
            input: p.input,
            max_tokens: p.max_tokens,
            temperature: p.temperature,
            top_k: p.top_k,
            top_p: p.top_p,
            min_p: p.min_p,
            repeat_penalty: p.repeat_penalty,
            repeat_last_n: p.repeat_last_n,
            seed: p.seed,
            stop: p.stop,
            add_generation_prompt: p.add_generation_prompt,
            chat_template_kwargs: p.chat_template_kwargs,
            parse_special_in_content: p.parse_special_in_content,
        }
    }
}

impl TextRequest {
    /// A request with these messages and every other field absent.
    pub fn chat(messages: Vec<Message>) -> TextRequest {
        polypous_pipelines::TextRequest::chat(messages).into()
    }

    /// A request with this prompt and every other field absent.
    pub fn prompt(text: impl Into<String>) -> TextRequest {
        polypous_pipelines::TextRequest::prompt(text).into()
    }

    /// The messages, or `None` for a `prompt` request.
    pub fn messages(&self) -> Option<&[Message]> {
        match &self.input {
            TextInput::Messages(m) => Some(m),
            TextInput::Prompt(_) => None,
        }
    }

    /// The pipeline's request (a copy).
    fn pipeline(&self) -> polypous_pipelines::TextRequest {
        self.clone().into()
    }

    /// Parses and checks a request (pipelines.md §2.1).
    ///
    /// # Errors
    ///
    /// [`ErrorKind::InvalidInput`] with `context.pointer` at the offending value (`""` for the
    /// whole request: not JSON, not an object, over 32 MiB, neither or both of `messages` and
    /// `prompt`), `context.operation` `text_request_from_json` and the message `The request is
    /// not valid: …`.
    pub fn from_json(json: &str) -> Result<TextRequest, Error> {
        text_guard("text_request_from_json", REQUEST, || {
            polypous_pipelines::TextRequest::from_json(json)
                .map(TextRequest::from)
                .map_err(|e| reader_error(REQUEST, &e))
        })
    }

    /// The JSON form: the fields in pipelines.md §2.1's order, absent ones left out.
    pub fn to_json(&self) -> String {
        self.pipeline().to_json()
    }

    /// Checks the ranges and limits of pipelines.md §2.1 for a request built in Rust (what
    /// [`from_json`](Self::from_json) checks after the JSON types). `generate` and
    /// `render_prompt` run the same checks.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::InvalidInput`] with the pointer the value would have in the JSON form
    /// (`context.operation` `text_request_validate`).
    pub fn validate(&self) -> Result<(), Error> {
        text_guard("text_request_validate", REQUEST, || {
            self.pipeline()
                .validate()
                .map_err(|e| reader_error(REQUEST, &e))
        })
    }
}

impl Serialize for TextRequest {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        self.pipeline().serialize(s)
    }
}

impl<'de> Deserialize<'de> for TextRequest {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        polypous_pipelines::TextRequest::deserialize(d).map(TextRequest::from)
    }
}

/// The options of a new text session (public-api.md §1.5). The facade's own type, so its
/// `from_json` returns [`Error`]; its fields and JSON are those of `polypous-pipelines`'
/// `TextSessionOptions`.
///
/// JSON: an object, every field optional, unknown fields rejected:
/// `{"max_context": null, "context_overflow": "error", "prefill_chunk": 512}`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextSessionOptions {
    /// Context length in tokens, 1 … the definition's `context.limit`; `None` (null): the
    /// definition's `context.default`.
    pub max_context: Option<u64>,
    /// What a prompt that doesn't fit does (pipelines.md §2.6.2).
    pub context_overflow: ContextOverflow,
    /// Most prompt tokens per graph call, 1–65,536 (pipelines.md §2.6.4).
    pub prefill_chunk: u32,
}

impl Default for TextSessionOptions {
    fn default() -> Self {
        polypous_pipelines::TextSessionOptions::default().into()
    }
}

impl From<TextSessionOptions> for polypous_pipelines::TextSessionOptions {
    fn from(o: TextSessionOptions) -> Self {
        polypous_pipelines::TextSessionOptions {
            max_context: o.max_context,
            context_overflow: o.context_overflow,
            prefill_chunk: o.prefill_chunk,
        }
    }
}

impl From<polypous_pipelines::TextSessionOptions> for TextSessionOptions {
    fn from(o: polypous_pipelines::TextSessionOptions) -> Self {
        TextSessionOptions {
            max_context: o.max_context,
            context_overflow: o.context_overflow,
            prefill_chunk: o.prefill_chunk,
        }
    }
}

impl TextSessionOptions {
    /// Parses the JSON form. The ranges are checked by [`TextGeneration::new_session`].
    ///
    /// # Errors
    ///
    /// [`ErrorKind::InvalidInput`] (`context.pointer` `""`, `context.operation`
    /// `text_session_options_from_json`, the message `The session options are not valid: …`) for
    /// text that isn't the JSON form.
    pub fn from_json(json: &str) -> Result<TextSessionOptions, Error> {
        text_guard("text_session_options_from_json", SESSION_OPTIONS, || {
            polypous_pipelines::TextSessionOptions::from_json(json)
                .map(TextSessionOptions::from)
                .map_err(|e| reader_error(SESSION_OPTIONS, &e))
        })
    }

    /// The JSON form.
    pub fn to_json(&self) -> String {
        polypous_pipelines::TextSessionOptions::from(self.clone()).to_json()
    }
}

impl Serialize for TextSessionOptions {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        polypous_pipelines::TextSessionOptions::from(self.clone()).serialize(s)
    }
}

impl<'de> Deserialize<'de> for TextSessionOptions {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        polypous_pipelines::TextSessionOptions::deserialize(d).map(TextSessionOptions::from)
    }
}

/// The prompt of a request without a session ([`TextGeneration::render_prompt`]): `text` is the
/// rendered chat template with the original contents (`None` for a `prompt` request), `tokens`
/// the prompt tokens. JSON: `{"text": string or null, "tokens": [ids]}`, the same as
/// `polypous-pipelines`' `RenderedPrompt`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RenderedPrompt {
    /// The rendered text, or `None` for a `prompt` request.
    pub text: Option<String>,
    /// The prompt tokens.
    pub tokens: Vec<u32>,
}

impl From<polypous_pipelines::RenderedPrompt> for RenderedPrompt {
    fn from(p: polypous_pipelines::RenderedPrompt) -> Self {
        RenderedPrompt {
            text: p.text,
            tokens: p.tokens,
        }
    }
}

impl From<RenderedPrompt> for polypous_pipelines::RenderedPrompt {
    fn from(p: RenderedPrompt) -> Self {
        polypous_pipelines::RenderedPrompt {
            text: p.text,
            tokens: p.tokens,
        }
    }
}

impl RenderedPrompt {
    /// The JSON form.
    pub fn to_json(&self) -> String {
        polypous_pipelines::RenderedPrompt::from(self.clone()).to_json()
    }
}

impl Serialize for RenderedPrompt {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        polypous_pipelines::RenderedPrompt::from(self.clone()).serialize(s)
    }
}

// ---- TextGeneration ----

/// A text-generation model's task handle (public-api.md §1.5): the tokenizer, chat template,
/// sampler and defaults; shares the model's weights. From [`Model::text_generation`].
///
/// A cheap-to-clone handle (`Arc` inside), `Clone + Send + Sync + 'static`. After
/// [`Model::close`] every call but [`TextGeneration::info`] fails with
/// [`ErrorKind::InvalidInput`].
#[derive(Clone)]
pub struct TextGeneration {
    inner: Arc<GenerationInner>,
}

struct GenerationInner {
    model: Model,
    /// `None` after [`Model::close`].
    pipeline: RwLock<Option<TextPipeline>>,
    info: TextGenerationInfo,
}

impl Release for GenerationInner {
    fn release(&self) {
        drop(
            self.pipeline
                .write()
                .unwrap_or_else(PoisonError::into_inner)
                .take(),
        );
    }
}

impl std::fmt::Debug for TextGeneration {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TextGeneration")
            .field("info", &self.inner.info)
            .finish_non_exhaustive()
    }
}

impl Model {
    /// The model's text-generation handle (public-api.md §1.5).
    ///
    /// # Errors
    ///
    /// With `context.operation` `model_text_generation` and messages `Text generation failed: …`:
    /// [`ErrorKind::UnsupportedOperation`] if the model's task isn't `text-generation` (a model
    /// from [`Engine::load_graph`](crate::Engine::load_graph) has none);
    /// [`ErrorKind::InvalidInput`] after [`Model::close`].
    pub fn text_generation(&self) -> Result<TextGeneration, Error> {
        text_guard("model_text_generation", GENERATE, || {
            let _deadline = self.device_scope()?;
            let text = match self.pretrained() {
                None => {
                    return Err(Error::new(
                        ErrorKind::UnsupportedOperation,
                        "the model was loaded as a graph and has no task; load it with a definition (`Engine::load`) for text generation",
                    ));
                }
                Some(p) => match (&p.task, &p.text) {
                    (Task::TextGeneration, Some(text)) => text,
                    (task, _) => {
                        return Err(Error::new(
                            ErrorKind::UnsupportedOperation,
                            format!(
                                "the model's task is `{}`, not `text-generation`",
                                task.as_str()
                            ),
                        ));
                    }
                },
            };
            let info = TextGenerationInfo::new(&text.renderer, &text.config, text.chat_template);
            let inner = self.attach(|runtime| {
                let pipeline =
                    TextPipeline::new(runtime, text.renderer.clone(), text.config.clone())
                        .map_err(|e| pipeline_error(GENERATE, &e))?;
                Ok(Arc::new(GenerationInner {
                    model: self.clone(),
                    pipeline: RwLock::new(Some(pipeline)),
                    info,
                }))
            })?;
            Ok(TextGeneration { inner })
        })
    }
}

impl TextGeneration {
    /// The pipeline, or the closed-model error.
    fn pipeline(&self) -> Result<TextPipeline, Error> {
        self.inner
            .pipeline
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
            .ok_or_else(model_closed)
    }

    /// Creates a session with its KV caches, allocated once at `max_context` positions
    /// (pipelines.md §2.6.1). Blocks while it allocates.
    ///
    /// # Errors
    ///
    /// With `context.operation` `text_new_session` and messages `Could not create the session: …`:
    /// [`ErrorKind::InvalidInput`] for `max_context` or `prefill_chunk` out of range
    /// (`context.pointer` `/max_context`, `/prefill_chunk`) and after [`Model::close`];
    /// [`ErrorKind::OutOfMemory`] if a cache doesn't fit the device; the runtime's other kinds.
    pub fn new_session(&self, options: TextSessionOptions) -> Result<TextSession, Error> {
        text_guard("text_new_session", NEW_SESSION, || {
            let pipeline = self.pipeline()?;
            let model = &self.inner.model;
            let _deadline = model.device_scope()?;
            let inner = self.inner.model.attach(|_| {
                let session = pipeline
                    .new_session(&options.into())
                    .map_err(|e| pipeline_error(NEW_SESSION, &e))?;
                let info = session.info();
                Ok(Arc::new(SessionInner {
                    session: RwLock::new(Some(session)),
                    max_context: info.max_context,
                    kv_cache_dtype: info.kv_cache_dtype,
                    device: model.backend_device(),
                    device_timeout: model.device_timeout(),
                }))
            })?;
            Ok(TextSession { inner })
        })
    }

    /// The tokenizer, chat template, context and defaults (public-api.md §1.5). Works at any
    /// time, also after [`Model::close`].
    pub fn info(&self) -> TextGenerationInfo {
        self.inner.info.clone()
    }

    /// The tokenizer's `encode` with special tokens parsed (pipelines.md §2.3); `add_special`
    /// adds the BOS and EOS ids as the tokenizer does.
    ///
    /// # Errors
    ///
    /// With `context.operation` `text_tokenize` and messages `Could not tokenize the text: …`:
    /// [`ErrorKind::UnsupportedModel`] if a split pattern exceeds its scan budget (pipelines.md
    /// §2.3.9); [`ErrorKind::Internal`] if the tokenizer fails; [`ErrorKind::InvalidInput`] after
    /// [`Model::close`].
    pub fn tokenize(&self, text: &str, add_special: bool) -> Result<Vec<u32>, Error> {
        text_guard("text_tokenize", TOKENIZE, || {
            let pipeline = self.pipeline()?;
            pipeline
                .renderer()
                .tokenizer()
                .encode(text, add_special)
                .map_err(|e| pipeline_error(TOKENIZE, &PipelineError::from(e)))
        })
    }

    /// The reply text of `ids` (pipelines.md §2.3.5): their pieces, without the leading spaces
    /// the tokenizer strips, as UTF-8 with each invalid sequence replaced by U+FFFD.
    ///
    /// # Errors
    ///
    /// With `context.operation` `text_detokenize` and messages `Could not detokenize the ids: …`:
    /// [`ErrorKind::InvalidInput`] for an id ≥ `n_vocab` (`context.pointer` `/<index>`) and after
    /// [`Model::close`].
    pub fn detokenize(&self, ids: &[u32]) -> Result<String, Error> {
        text_guard("text_detokenize", DETOKENIZE, || {
            let pipeline = self.pipeline()?;
            let tokenizer = pipeline.renderer().tokenizer();
            let n_vocab = tokenizer.n_vocab();
            if let Some((i, id)) = ids.iter().enumerate().find(|(_, id)| **id >= n_vocab) {
                return Err(Error::new(
                    ErrorKind::InvalidInput,
                    format!("token id {id} at index {i} is not below n_vocab {n_vocab}"),
                )
                .with_pointer(format!("/{i}")));
            }
            Ok(tokenizer.decode(ids))
        })
    }

    /// The prompt of `request` without a session (pipelines.md §2.2, §2.2.1): `text` is the
    /// rendered template with the original contents (`None` for a `prompt` request), `tokens`
    /// the prompt tokens.
    ///
    /// # Errors
    ///
    /// With `context.operation` `text_render_prompt` and messages `Could not render the prompt:
    /// …`: the request's errors as [`TextSession::generate`] reports them before it touches a
    /// session (pipelines.md §2.8: an invalid request, `messages` without a template, template
    /// errors, the tokenizer's, an empty prompt); [`ErrorKind::InvalidInput`] after
    /// [`Model::close`].
    pub fn render_prompt(&self, request: &TextRequest) -> Result<RenderedPrompt, Error> {
        text_guard("text_render_prompt", RENDER, || {
            let pipeline = self.pipeline()?;
            pipeline
                .renderer()
                .render_prompt(&request.pipeline())
                .map(RenderedPrompt::from)
                .map_err(|e| pipeline_error(RENDER, &e))
        })
    }
}

// ---- TextSession ----

/// A text-generation session (public-api.md §1.5, pipelines.md §2.6): its KV caches and the
/// session tokens. From [`TextGeneration::new_session`].
///
/// A cheap-to-clone handle (`Arc` inside), `Clone + Send + Sync + 'static`; clones are the same
/// session. One [`generate`](TextSession::generate) at a time: another call while one runs (a
/// clone, another thread, or the running call's own callback) fails at once with
/// [`ErrorKind::InvalidInput`].
#[derive(Clone)]
pub struct TextSession {
    inner: Arc<SessionInner>,
}

struct SessionInner {
    /// `None` after [`Model::close`].
    session: RwLock<Option<polypous_pipelines::TextSession>>,
    max_context: u64,
    kv_cache_dtype: String,
    /// The model's device and the engine's deadline of blocking waits on it.
    device: polypous_backend::device::DeviceId,
    device_timeout: std::time::Duration,
}

impl Release for SessionInner {
    fn release(&self) {
        let session = self
            .session
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        // A running `generate` holds its own handle: the caches are freed when it returns.
        if let Some(s) = session {
            s.close();
        }
    }
}

impl std::fmt::Debug for TextSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TextSession")
            .field("info", &self.info())
            .finish_non_exhaustive()
    }
}

/// Test-only fault injection (the `test-fault-injection` feature, never in a release build): the
/// milliseconds of `POLYPOUS_TEST_TOKEN_DELAY_MS`, slept after each `token` event, so the CLI's
/// Ctrl-C tests can interrupt a generation of the tiny models (which otherwise finishes within
/// milliseconds).
#[cfg(feature = "test-fault-injection")]
fn token_delay() -> Option<std::time::Duration> {
    std::env::var("POLYPOUS_TEST_TOKEN_DELAY_MS")
        .ok()?
        .parse()
        .ok()
        .map(std::time::Duration::from_millis)
}

impl TextSession {
    /// The pipeline session, or the closed-model error.
    fn session(&self) -> Result<polypous_pipelines::TextSession, Error> {
        self.inner
            .session
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
            .ok_or_else(model_closed)
    }

    /// Runs one request (pipelines.md §2.6). Blocks; `on_event` gets the [`TextEvent`]s in
    /// order on the calling thread: `prompt_processed`, a `token` per emitted token, `finished`
    /// last. Returns `Ok` also when cancelled (`finish_reason: "cancelled"`).
    ///
    /// # Errors
    ///
    /// With `context.operation` `text_generate` and messages `Text generation failed: …`, the
    /// errors of pipelines.md §2.8 with their kinds and context: an invalid request
    /// (`InvalidInput`, `context.pointer`), `messages` without a chat template
    /// (`UnsupportedOperation`), `raise_exception` (`InvalidInput`), other template errors
    /// (`UnsupportedModel`), an empty prompt or one longer than the context (`InvalidInput`), the
    /// session busy or closed or its model closed (`InvalidInput`), a non-finite logit
    /// (`Internal`), a failed session call (the runtime's kind, `context.node` and
    /// `context.device`), a split pattern over its budget (`UnsupportedModel`), a panic
    /// (`Internal`). No `finished` event is sent for an error.
    pub fn generate(
        &self,
        request: TextRequest,
        cancel: &CancellationToken,
        mut on_event: impl FnMut(TextEvent),
    ) -> Result<TextResult, Error> {
        text_guard("text_generate", GENERATE, || {
            let session = self.session()?;
            let _deadline = self.device_scope()?;
            #[cfg(feature = "test-fault-injection")]
            let delay = token_delay();
            session
                .generate(&request.into(), cancel.runtime(), |event| {
                    #[cfg(feature = "test-fault-injection")]
                    let is_token = matches!(event, TextEvent::Token { .. });
                    on_event(event);
                    #[cfg(feature = "test-fault-injection")]
                    if is_token && let Some(d) = delay {
                        std::thread::sleep(d);
                    }
                })
                .map_err(|e| pipeline_error(GENERATE, &e))
        })
    }

    /// Empties the session: the session tokens and the KV caches (pipelines.md §2.6, runtime.md
    /// §7.5).
    ///
    /// # Errors
    ///
    /// With `context.operation` `text_session_reset` and messages `Could not reset the session:
    /// …`: [`ErrorKind::InvalidInput`] while `generate` runs, after [`TextSession::close`] and
    /// after [`Model::close`]; the runtime's error if the reset fails.
    pub fn reset(&self) -> Result<(), Error> {
        text_guard("text_session_reset", RESET, || {
            let _deadline = self.device_scope()?;
            self.session()?
                .reset()
                .map_err(|e| pipeline_error(RESET, &e))
        })
    }

    /// The engine's deadline on the session's device for the rest of a call
    /// ([`crate::engine::device_scope`]).
    fn device_scope(&self) -> Result<polypous_backend::device::DeviceTimeoutScope, Error> {
        crate::engine::device_scope(self.inner.device, self.inner.device_timeout)
    }

    /// `{"max_context", "tokens", "kv_cache_dtype", "kv_cache_bytes"}` (public-api.md §1.5).
    /// Works at any time: after [`TextSession::close`] or [`Model::close`], `tokens` and
    /// `kv_cache_bytes` are 0 once the caches are freed.
    pub fn info(&self) -> TextSessionInfo {
        match self
            .inner
            .session
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .as_ref()
        {
            Some(s) => s.info(),
            None => TextSessionInfo {
                max_context: self.inner.max_context,
                tokens: 0,
                kv_cache_dtype: self.inner.kv_cache_dtype.clone(),
                kv_cache_bytes: 0,
            },
        }
    }

    /// The session tokens (pipelines.md §2.6): the ids whose keys and values are in the caches.
    /// Empty after [`TextSession::close`] or [`Model::close`].
    pub fn tokens(&self) -> Vec<u32> {
        self.inner
            .session
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .as_ref()
            .map(polypous_pipelines::TextSession::tokens)
            .unwrap_or_default()
    }

    /// Frees the KV caches now (public-api.md §2 rule 2). It doesn't wait for a running
    /// `generate` (so its callback may call it): that call finishes as usual and frees the caches
    /// when it returns. Later calls on any clone are [`ErrorKind::InvalidInput`]; `info` still
    /// works. Idempotent.
    pub fn close(&self) {
        let _ = guard("text_session_close", || {
            if let Some(s) = self
                .inner
                .session
                .read()
                .unwrap_or_else(PoisonError::into_inner)
                .as_ref()
            {
                s.close();
            }
            Ok(())
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// pipelines.md §2.8: every kind maps to the facade's kind of the same name, with the
    /// prefix and every context field.
    #[test]
    fn pipeline_errors_map_kind_message_and_context() {
        for kind in [
            PipelineErrorKind::InvalidInput,
            PipelineErrorKind::UnsupportedOperation,
            PipelineErrorKind::UnsupportedModel,
            PipelineErrorKind::Io,
            PipelineErrorKind::Internal,
            PipelineErrorKind::InvalidGraph,
            PipelineErrorKind::OutOfMemory,
            PipelineErrorKind::BackendUnavailable,
            PipelineErrorKind::Backend,
            PipelineErrorKind::Cancelled,
        ] {
            let source = PipelineError::new(kind, "The session is busy.")
                .with_pointer("/messages/0")
                .with_details("why");
            let e = pipeline_error(GENERATE, &source);
            assert_eq!(e.kind.as_str(), kind.as_str());
            assert_eq!(e.message, "Text generation failed: the session is busy.");
            assert_eq!(e.context.pointer.as_deref(), Some("/messages/0"));
            assert_eq!(e.context.details.as_deref(), Some("why"));
        }
        // A failed session call: `node` and `device`.
        let runtime = polypous_runtime::RuntimeError::Cancelled {
            before: "layers[3]/attn".into(),
        };
        let source = PipelineError::from_runtime(&runtime, "vulkan:discrete_gpu:0");
        let e = pipeline_error(GENERATE, &source);
        assert_eq!(e.kind, ErrorKind::Cancelled);
        assert_eq!(e.context.device.as_deref(), Some("vulkan:discrete_gpu:0"));
        assert_eq!(e.context.node.as_deref(), Some("layers[3]/attn"));
        // A message that doesn't start with "The " is kept; a sentence gets its full stop.
        let source = PipelineError::new(PipelineErrorKind::InvalidInput, "`max_context` 0 is out");
        assert_eq!(
            pipeline_error(NEW_SESSION, &source).message,
            "Could not create the session: `max_context` 0 is out."
        );
    }

    /// The facade's input types have the JSON of the pipeline's for the same value, both ways,
    /// so the two can't drift apart.
    #[test]
    fn the_facade_types_have_the_pipelines_json() {
        let requests = [
            r#"{"prompt":"x"}"#,
            r#"{"messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"Hi"}],"max_tokens":null,"temperature":0,"top_k":5,"top_p":0.9,"min_p":0.1,"repeat_penalty":1.1,"repeat_last_n":16,"seed":18446744073709551615,"stop":["\n\n","END"],"add_generation_prompt":false,"chat_template_kwargs":{"a":[1,2.5,{"b":null}],"c":"d"},"parse_special_in_content":true}"#,
            r#"{"prompt":"y","max_tokens":32,"temperature":0.8}"#,
        ];
        for json in requests {
            let p = polypous_pipelines::TextRequest::from_json(json).unwrap();
            let f = TextRequest::from_json(json).unwrap();
            assert_eq!(f.to_json(), p.to_json(), "{json}");
            assert_eq!(serde_json::to_string(&f).unwrap(), p.to_json());
            assert_eq!(polypous_pipelines::TextRequest::from(f.clone()), p);
            assert_eq!(TextRequest::from(p.clone()), f);
            assert_eq!(serde_json::from_str::<TextRequest>(json).unwrap(), f);
        }
        assert_eq!(
            TextRequest::chat(vec![Message::user("Hi")]).to_json(),
            polypous_pipelines::TextRequest::chat(vec![Message::user("Hi")]).to_json()
        );
        for json in [
            "{}",
            r#"{"max_context":64,"context_overflow":"truncate_oldest","prefill_chunk":8}"#,
            r#"{"max_context":null}"#,
        ] {
            let p = polypous_pipelines::TextSessionOptions::from_json(json).unwrap();
            let f = TextSessionOptions::from_json(json).unwrap();
            assert_eq!(f.to_json(), p.to_json(), "{json}");
            assert_eq!(serde_json::to_string(&f).unwrap(), p.to_json());
            assert_eq!(polypous_pipelines::TextSessionOptions::from(f.clone()), p);
        }
        assert_eq!(
            TextSessionOptions::default().to_json(),
            polypous_pipelines::TextSessionOptions::default().to_json()
        );
        for (text, tokens) in [(None, vec![1, 2]), (Some("a\"b".to_string()), vec![])] {
            let p = polypous_pipelines::RenderedPrompt { text, tokens };
            let f = RenderedPrompt::from(p.clone());
            assert_eq!(f.to_json(), p.to_json());
            assert_eq!(serde_json::to_string(&f).unwrap(), p.to_json());
            assert_eq!(polypous_pipelines::RenderedPrompt::from(f), p);
        }
    }

    #[test]
    fn reader_errors_are_facade_errors() {
        let e = TextRequest::from_json(r#"{"prompt": "x", "temperature": 1e-7}"#).unwrap_err();
        assert_eq!(e.kind, ErrorKind::InvalidInput);
        assert_eq!(
            e.context.operation.as_deref(),
            Some("text_request_from_json")
        );
        assert_eq!(e.context.pointer.as_deref(), Some("/temperature"));
        assert!(
            e.message.starts_with("The request is not valid: "),
            "{}",
            e.message
        );
        let mut r = TextRequest::prompt("x");
        r.top_p = Some(2.0);
        let e = r.validate().unwrap_err();
        assert_eq!(
            e.context.operation.as_deref(),
            Some("text_request_validate")
        );
        assert_eq!(e.context.pointer.as_deref(), Some("/top_p"));
        for bad in [r#"{"max_ctx": 1}"#, "[]", r#"{"prefill_chunk": 1.5}"#] {
            let e = TextSessionOptions::from_json(bad).unwrap_err();
            assert_eq!(e.kind, ErrorKind::InvalidInput, "{bad}");
            assert_eq!(
                e.context.operation.as_deref(),
                Some("text_session_options_from_json")
            );
            assert!(
                e.message.starts_with("The session options are not valid: ")
                    && !e
                        .message
                        .contains("not valid: the session options are not valid"),
                "{}",
                e.message
            );
        }
    }

    #[test]
    fn a_panic_is_internal_with_the_prefix() {
        let e = text_guard::<()>("text_generate", GENERATE, || panic!("boom")).unwrap_err();
        assert_eq!(e.kind, ErrorKind::Internal);
        assert!(
            e.message.starts_with("Text generation failed: "),
            "{}",
            e.message
        );
        assert_eq!(e.context.operation.as_deref(), Some("text_generate"));
    }
}
