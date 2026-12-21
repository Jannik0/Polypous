//! Text generation: [`Model::text_generation`], [`TextGeneration`] and [`TextSession`]
//! (public-api.md §1.5, pipelines.md §2).
//!
//! A thin layer over `polypous-pipelines`, which owns every behavior: rendering and tokenizing
//! the prompt, fitting it, prefix reuse, chunked prefill, sampling, streaming, stop strings,
//! cancellation and the failures of pipelines.md §2.6.6. The plain-data types (requests, messages,
//! events, results, options and infos) are `polypous-pipelines`' own, re-exported unchanged here
//! (owner decision D3 of #149). The facade adds:
//!
//! - the handles [`TextGeneration`] and [`TextSession`] (`Arc` inside, `Send + Sync + 'static`);
//! - the closed state of the model: [`Model::close`] releases every text-generation handle and
//!   session of the model (see "Closing" below), and each call checks it first;
//! - the error mapping: `PipelineError`'s kinds 1:1 to [`ErrorKind`], every context field, the
//!   message prefixes and `context.operation` of public-api.md §1.5 (`pipeline_error`);
//! - the JSON readers that return [`Error`] ([`request_from_json`],
//!   [`session_options_from_json`], [`rendered_prompt_from_json`]);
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
    RenderedPrompt, ResolvedDefaults, SpecialToken, StopReason, TextEvent, TextGenerationInfo,
    TextInput, TextRequest, TextResult, TextSessionInfo, TextSessionOptions, Timings,
    TokenizerKind, Usage,
};
use polypous_pipelines::{PipelineError, PipelineErrorKind, TextPipeline};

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
/// The message prefix of the JSON readers' errors.
const READ: &str = "The input is not valid";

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

impl From<PipelineError> for Error {
    /// The same kind and context, the pipeline's message unchanged (no prefix). For an app that
    /// calls a re-exported type's own `from_json`; the facade's calls use their prefixes.
    fn from(source: PipelineError) -> Error {
        with_context(
            Error::new(error_kind(source.kind()), source.message().to_string()),
            &source,
        )
    }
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

// ---- JSON readers ----

/// Reads a [`TextRequest`] from its JSON form (pipelines.md §2.1), with the facade's error:
/// `InvalidInput` with `context.pointer` and `context.operation` `text_request_from_json`.
/// Equivalent to `TextRequest::from_json` (which returns the pipeline's error).
///
/// # Errors
///
/// [`ErrorKind::InvalidInput`] for every violation of pipelines.md §2.1.
pub fn request_from_json(json: &str) -> Result<TextRequest, Error> {
    text_guard("text_request_from_json", READ, || {
        TextRequest::from_json(json).map_err(|e| pipeline_error(READ, &e))
    })
}

/// Reads [`TextSessionOptions`] from their JSON form (public-api.md §1.5), with the facade's
/// error (`context.operation` `text_session_options_from_json`). The ranges are checked by
/// [`TextGeneration::new_session`].
///
/// # Errors
///
/// [`ErrorKind::InvalidInput`] for text that isn't the JSON form.
pub fn session_options_from_json(json: &str) -> Result<TextSessionOptions, Error> {
    text_guard("text_session_options_from_json", READ, || {
        TextSessionOptions::from_json(json).map_err(|e| pipeline_error(READ, &e))
    })
}

/// Reads a [`RenderedPrompt`] from its JSON form, with the facade's error (`context.operation`
/// `rendered_prompt_from_json`).
///
/// # Errors
///
/// [`ErrorKind::InvalidInput`] for text that isn't the JSON form.
pub fn rendered_prompt_from_json(json: &str) -> Result<RenderedPrompt, Error> {
    text_guard("rendered_prompt_from_json", READ, || {
        RenderedPrompt::from_json(json).map_err(|e| pipeline_error(READ, &e))
    })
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
            let inner = self.inner.model.attach(|_| {
                let session = pipeline
                    .new_session(&options)
                    .map_err(|e| pipeline_error(NEW_SESSION, &e))?;
                let info = session.info();
                Ok(Arc::new(SessionInner {
                    session: RwLock::new(Some(session)),
                    max_context: info.max_context,
                    kv_cache_dtype: info.kv_cache_dtype,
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
                .render_prompt(request)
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
            #[cfg(feature = "test-fault-injection")]
            let delay = token_delay();
            session
                .generate(&request, cancel.runtime(), |event| {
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
            self.session()?
                .reset()
                .map_err(|e| pipeline_error(RESET, &e))
        })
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
            let plain = Error::from(source);
            assert_eq!(plain.kind.as_str(), kind.as_str());
            assert_eq!(plain.message, "The session is busy.");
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
