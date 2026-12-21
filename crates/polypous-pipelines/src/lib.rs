//! Task pipelines for Polypous.
//!
//! Responsibility: task pipelines and their built-in components (tokenizers, chat templates,
//! samplers, mel spectrogram, diffusion schedulers, image codecs).
//!
//! - [`request`]: the text-generation request (`pipelines.md` §2.1) and [`RenderedPrompt`].
//! - [`tokenizer`]: the tokenizer component of text generation (`pipelines.md` §2.3).
//! - [`chat`]: the chat template component (`pipelines.md` §2.4), rendered with minijinja.
//! - [`prompt`]: from a request to prompt tokens (`pipelines.md` §2.2, §2.2.1),
//!   [`PromptRenderer::render_prompt`].
//! - [`sampler`]: the sampler (`pipelines.md` §2.5): the chain in `f64` and the draw from the
//!   Polypous generator.
//! - [`generate`]: [`TextPipeline`] (a loaded model with its tokenizer, template and definition
//!   values), [`TextSession`] and the generation loop (`pipelines.md` §2.6–§2.7), with the plain
//!   data [`TextSessionOptions`], [`TextEvent`], [`TextResult`] and [`TextSessionInfo`].
//! - [`error`]: [`PipelineError`], whose kinds and context map 1:1 to `polypous::Error`
//!   (`pipelines.md` §2.8).
//! - [`hook::TokenizerHook`]: compiles a definition's chat templates when it is validated, and
//!   builds the tokenizer and compiles the model's chat template when a `.polyp` is checked against
//!   a model (`polyp-format.md` §11.2, §12 step 6).
//!
//! See `docs/architecture.md` §2 and `docs/specs/pipelines.md`.

pub mod chat;
pub mod error;
pub mod generate;
pub mod hook;
pub mod prompt;
pub mod request;
pub mod sampler;
pub mod tokenizer;

pub use chat::{ChatTemplate, ChatTemplateOrigin, LoadedChatTemplate, RenderVars};
pub use error::{PipelineError, PipelineErrorKind};
pub use generate::{
    ContextInfo, ContextOverflow, FinishReason, GenerationDefaults, ResolvedDefaults, StopReason,
    TextEvent, TextGenerationConfig, TextGenerationInfo, TextPipeline, TextResult, TextSession,
    TextSessionInfo, TextSessionOptions, Timings, Usage,
};
pub use hook::{BuiltComponents, ComponentBuilder, TokenizerHook};
pub use polypous_runtime::CancellationToken;
pub use prompt::PromptRenderer;
pub use request::{JsonNumber, JsonValue, Message, RenderedPrompt, TextInput, TextRequest};
pub use sampler::{SamplerKind, SamplerParams};
pub use tokenizer::{
    Detokenizer, Fragment, SpecialToken, Tokenizer, TokenizerError, TokenizerKind, TokenizerWarning,
};
