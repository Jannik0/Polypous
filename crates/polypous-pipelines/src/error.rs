//! The error of the text-generation pipeline (`docs/specs/pipelines.md` §2.8).
//!
//! [`PipelineError`] carries one of the kinds of §2.8 ([`PipelineErrorKind`]), which the facade
//! (#150) maps 1:1 to `polypous::ErrorKind`, a message for users, and the context fields of
//! `polypous::ErrorContext` that §2.8 names: `pointer` (an invalid request) and `details` (a
//! template's message, minijinja's message, the counts). [`PipelineError::code`] names the
//! diagnostic code of `polyp-format.md` §3.4 where one applies (`chat_template_error`,
//! `unsupported_tokenizer`), so a load-time failure can be reported as a diagnostic too.
//!
//! A failed session call keeps the runtime's kind (runtime.md §5) and carries `node` and `device`
//! ([`PipelineError::from_runtime`]); a non-finite logit is `Internal` with the id and the step
//! ([`PipelineError::from_sample`]).

use std::fmt;

use polypous_runtime::{ErrorKind as RuntimeKind, RuntimeError};

use crate::sampler::SampleError;
use crate::tokenizer::TokenizerError;

/// The kind of a [`PipelineError`]: the `polypous::ErrorKind` the facade maps it to (pipelines.md
/// §2.8, public-api.md §2 rule 7).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum PipelineErrorKind {
    /// An invalid request (§2.1, with `pointer`), `raise_exception` in the chat template (with
    /// `details`), an empty prompt.
    InvalidInput,
    /// `messages` for a model without a chat template (§2.4).
    UnsupportedOperation,
    /// The model's tokenizer or chat template can't be used: any chat-template error other than
    /// `raise_exception` while rendering (`chat_template_error`), a split pattern over its scan
    /// budget (`unsupported_tokenizer`).
    UnsupportedModel,
    /// A file of the model source can't be read.
    Io,
    /// A broken invariant or a panic inside a component (a bug), a non-finite logit (§2.5), or a
    /// failed session call of that kind.
    Internal,
    /// A failed session call (runtime.md §5): the graph failed validation.
    InvalidGraph,
    /// A failed session call: a buffer doesn't fit the device, or memory ran out.
    OutOfMemory,
    /// A failed session call: the device can't be used.
    BackendUnavailable,
    /// A failed session call: the backend failed while running.
    Backend,
    /// A session call was cancelled. The generation loop turns it into the finish reason
    /// `cancelled` (§2.6.4, §2.6.5); it is returned only where no partial result exists.
    Cancelled,
}

impl PipelineErrorKind {
    /// The kind's name, as `polypous::ErrorKind`'s JSON writes it (`invalid_input`, …).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::InvalidInput => "invalid_input",
            Self::UnsupportedOperation => "unsupported_operation",
            Self::UnsupportedModel => "unsupported_model",
            Self::Io => "io",
            Self::Internal => "internal",
            Self::InvalidGraph => "invalid_graph",
            Self::OutOfMemory => "out_of_memory",
            Self::BackendUnavailable => "backend_unavailable",
            Self::Backend => "backend",
            Self::Cancelled => "cancelled",
        }
    }

    /// Whether a session call that failed with this kind leaves the device buffers untrusted, so
    /// the pipeline resets the session (§2.6.6, runtime.md §7.4): `Backend`, `OutOfMemory`,
    /// `Internal`.
    pub fn is_device_error(self) -> bool {
        matches!(self, Self::Backend | Self::OutOfMemory | Self::Internal)
    }
}

impl From<RuntimeKind> for PipelineErrorKind {
    fn from(k: RuntimeKind) -> Self {
        match k {
            RuntimeKind::InvalidInput => Self::InvalidInput,
            RuntimeKind::InvalidGraph => Self::InvalidGraph,
            RuntimeKind::UnsupportedModel => Self::UnsupportedModel,
            RuntimeKind::UnsupportedOperation => Self::UnsupportedOperation,
            RuntimeKind::Io => Self::Io,
            RuntimeKind::OutOfMemory => Self::OutOfMemory,
            RuntimeKind::BackendUnavailable => Self::BackendUnavailable,
            RuntimeKind::Backend => Self::Backend,
            RuntimeKind::Cancelled => Self::Cancelled,
            // `Internal` and kinds added later: a bug, or unknown to this version.
            _ => Self::Internal,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Inner {
    kind: PipelineErrorKind,
    message: String,
    code: Option<&'static str>,
    pointer: Option<String>,
    details: Option<String>,
    node: Option<String>,
    device: Option<String>,
}

/// An error of a text-generation request or of the chat template (pipelines.md §2.8). Boxed, so
/// `Result<_, PipelineError>` stays one pointer wide.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PipelineError(Box<Inner>);

/// The diagnostic code of a chat template that can't be used (polyp-format.md §3.4).
pub const CHAT_TEMPLATE_ERROR: &str = "chat_template_error";
/// The diagnostic code of a tokenizer that can't be used (polyp-format.md §3.4).
pub const UNSUPPORTED_TOKENIZER: &str = "unsupported_tokenizer";

impl PipelineError {
    /// A new error of `kind` with a message for users.
    pub fn new(kind: PipelineErrorKind, message: impl Into<String>) -> Self {
        Self(Box::new(Inner {
            kind,
            message: message.into(),
            code: None,
            pointer: None,
            details: None,
            node: None,
            device: None,
        }))
    }

    /// `InvalidInput` at `pointer` (an invalid request, §2.1).
    pub(crate) fn request(pointer: impl Into<String>, message: impl Into<String>) -> Self {
        Self::new(PipelineErrorKind::InvalidInput, message).with_pointer(pointer)
    }

    /// `UnsupportedModel` with the code `chat_template_error` and `details`.
    pub(crate) fn chat_template(message: impl Into<String>, details: impl Into<String>) -> Self {
        let mut e = Self::new(PipelineErrorKind::UnsupportedModel, message).with_details(details);
        e.0.code = Some(CHAT_TEMPLATE_ERROR);
        e
    }

    /// `Internal`, with the technical message in `details`.
    pub(crate) fn internal(details: impl Into<String>) -> Self {
        Self::new(
            PipelineErrorKind::Internal,
            "Polypous ran into an internal error. Please report this as a bug.",
        )
        .with_details(details)
    }

    /// A failed session call (§2.8): the runtime's kind, its message, and `node` (the node path,
    /// where the runtime names one) and `device` (the model's device, `cuda:0`).
    pub fn from_runtime(e: &RuntimeError, device: impl Into<String>) -> Self {
        let mut err = Self::new(e.kind().into(), format!("the model's graph failed: {e}"))
            .with_details(e.to_string());
        err.0.node = e.node().map(str::to_string);
        err.0.device = Some(device.into());
        err
    }

    /// A device operation outside a session call that failed (`what`: "could not read the
    /// logits"), with `device` (§2.8): `OutOfMemory` for a device out-of-memory (runtime.md §5,
    /// "Device out of memory"), else `Backend`.
    pub(crate) fn from_device(
        what: &str,
        e: &polypous_backend::TensorError,
        device: impl Into<String>,
    ) -> Self {
        let kind = match e {
            polypous_backend::TensorError::OutOfMemory { .. } => PipelineErrorKind::OutOfMemory,
            _ => PipelineErrorKind::Backend,
        };
        let mut err = Self::new(kind, format!("{what}: {e}")).with_details(e.to_string());
        err.0.device = Some(device.into());
        err
    }

    /// A draw that failed (§2.5 step 1): `Internal` with the id and the step in `details`
    /// (§2.8).
    pub fn from_sample(e: SampleError, step: u64) -> Self {
        Self::new(
            PipelineErrorKind::Internal,
            "The model produced invalid logits (NaN or infinite).",
        )
        .with_details(format!("{e}, at step {step}"))
    }

    /// The kind.
    pub fn kind(&self) -> PipelineErrorKind {
        self.0.kind
    }

    /// The message, for users.
    pub fn message(&self) -> &str {
        &self.0.message
    }

    /// The diagnostic code of polyp-format.md §3.4, where one applies: `chat_template_error`
    /// (a chat template that doesn't compile or fails to render), `unsupported_tokenizer`.
    pub fn code(&self) -> Option<&'static str> {
        self.0.code
    }

    /// `context.pointer`: the JSON pointer (RFC 6901) into the request (`/messages/2/role`; `""`
    /// for the whole request).
    pub fn pointer(&self) -> Option<&str> {
        self.0.pointer.as_deref()
    }

    /// `context.details`: the template's message (`raise_exception`), minijinja's message, the
    /// tokenizer's message.
    pub fn details(&self) -> Option<&str> {
        self.0.details.as_deref()
    }

    /// `context.node`: the node path of a failed session call (`layers[3]/attn`).
    pub fn node(&self) -> Option<&str> {
        self.0.node.as_deref()
    }

    /// `context.device`: the device of a failed session call (`cuda:0`).
    pub fn device(&self) -> Option<&str> {
        self.0.device.as_deref()
    }

    /// Sets `context.pointer`.
    #[must_use]
    pub fn with_pointer(mut self, pointer: impl Into<String>) -> Self {
        self.0.pointer = Some(pointer.into());
        self
    }

    /// Sets `context.details`.
    #[must_use]
    pub fn with_details(mut self, details: impl Into<String>) -> Self {
        self.0.details = Some(details.into());
        self
    }
}

impl fmt::Display for PipelineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0.message)?;
        if let Some(p) = &self.0.pointer {
            write!(f, " (at `{p}`)")?;
        }
        if let Some(d) = &self.0.details
            && *d != self.0.message
        {
            write!(f, ": {d}")?;
        }
        Ok(())
    }
}

impl std::error::Error for PipelineError {}

impl From<TokenizerError> for PipelineError {
    /// `Unsupported` is `UnsupportedModel` (`unsupported_tokenizer`: a split pattern over its scan
    /// budget, §2.8), `Io` is `Io`, `Internal` is `Internal`.
    fn from(e: TokenizerError) -> Self {
        match e {
            TokenizerError::Unsupported(m) => {
                let mut err = PipelineError::new(
                    PipelineErrorKind::UnsupportedModel,
                    "the model's tokenizer can't tokenize this text",
                )
                .with_details(m);
                err.0.code = Some(UNSUPPORTED_TOKENIZER);
                err
            }
            TokenizerError::Io(m) => {
                PipelineError::new(PipelineErrorKind::Io, m.clone()).with_details(m)
            }
            TokenizerError::Internal(m) => PipelineError::internal(m),
        }
    }
}
