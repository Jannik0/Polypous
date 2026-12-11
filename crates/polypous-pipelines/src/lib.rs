//! Task pipelines for Polypous.
//!
//! Responsibility: task pipelines and their built-in components (tokenizers, chat templates,
//! samplers, mel spectrogram, diffusion schedulers, image codecs).
//!
//! - [`tokenizer`]: the tokenizer component of text generation (`pipelines.md` §2.3).
//! - [`hook::TokenizerHook`]: builds the tokenizer when a `.polyp` is checked against a model
//!   (`polyp-format.md` §12 step 6).
//!
//! See `docs/architecture.md` §2 and `docs/specs/pipelines.md`.

pub mod hook;
pub mod tokenizer;

pub use hook::TokenizerHook;
pub use tokenizer::{
    Detokenizer, Fragment, SpecialToken, Tokenizer, TokenizerError, TokenizerKind,
};
