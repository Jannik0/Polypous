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
//! - [`error`]: [`PipelineError`], whose kinds and context map 1:1 to `polypous::Error`
//!   (`pipelines.md` §2.8).
//! - [`hook::TokenizerHook`]: compiles a definition's chat templates when it is validated, and
//!   builds the tokenizer and compiles the model's chat template when a `.polyp` is checked against
//!   a model (`polyp-format.md` §11.2, §12 step 6).
//!
//! See `docs/architecture.md` §2 and `docs/specs/pipelines.md`.

pub mod chat;
pub mod error;
pub mod hook;
pub mod prompt;
pub mod request;
pub mod tokenizer;

pub use chat::{ChatTemplate, ChatTemplateOrigin, LoadedChatTemplate, RenderVars};
pub use error::{PipelineError, PipelineErrorKind};
pub use hook::TokenizerHook;
pub use prompt::PromptRenderer;
pub use request::{JsonNumber, JsonValue, Message, RenderedPrompt, TextInput, TextRequest};
pub use tokenizer::{
    Detokenizer, Fragment, SpecialToken, Tokenizer, TokenizerError, TokenizerKind,
};
