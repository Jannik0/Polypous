//! The component hook of `polypous-polyp` (`docs/specs/polyp-format.md` §11.2, §12 step 6).
//!
//! - Without a model ([`ComponentHook::check_definition`]): compiles the definition's chat
//!   templates, the `inline` template or the `from_model` fallback (pipelines.md §2.4), and
//!   reports `invalid_component` for one that doesn't compile.
//! - With a model ([`ComponentHook::check_components`]): builds the `.polyp`'s tokenizer for the
//!   model source, so that `polyp validate --weights` and `Engine::load` report an
//!   `unsupported_tokenizer` error for a tokenizer that can't be used, and compiles the model's own
//!   chat template (`from_model`): one that doesn't compile is a `chat_template_error` warning
//!   (the fallback, if any, is used), one that can't be read a `chat_template_error` error.

use polypous_polyp::diag::{Code, Diagnostic, Diagnostics};
use polypous_polyp::model::{ChatTemplateComponent, Components};
use polypous_polyp::pipeline::ComponentHook;
use polypous_polyp::source::ModelSource;

use crate::chat::{self, ChatTemplate};
use crate::error::PipelineErrorKind;
use crate::tokenizer::{Tokenizer, TokenizerError};

/// Builds the tokenizer (pipelines.md §2.3) and compiles the chat templates (§2.4) of a
/// definition's components.
#[derive(Debug, Clone, Copy, Default)]
pub struct TokenizerHook;

/// The pointer of the tokenizer component.
const POINTER: &str = "/pipeline/components/tokenizer";
/// The pointer of the chat-template component.
const CHAT_POINTER: &str = "/pipeline/components/chat_template";

impl ComponentHook for TokenizerHook {
    fn check_definition(&self, components: &Components, out: &mut Diagnostics) {
        if let Some((text, pointer)) = chat::definition_templates(&components.chat_template)
            && let Err(e) = ChatTemplate::compile(text)
        {
            out.error(
                Code::InvalidComponent,
                pointer,
                format!(
                    "the chat template doesn't compile: {}",
                    e.details().unwrap_or(e.message())
                ),
            );
        }
    }

    fn check_components(
        &self,
        source: &ModelSource,
        components: &Components,
        out: &mut Diagnostics,
    ) {
        match Tokenizer::from_source(source, &components.tokenizer) {
            Ok(_) => {}
            Err(TokenizerError::Unsupported(m) | TokenizerError::Internal(m)) => {
                out.error(Code::UnsupportedTokenizer, POINTER, m);
            }
            Err(TokenizerError::Io(m)) => out.push(
                Diagnostic::error(Code::UnsupportedTokenizer, POINTER, m)
                    .with_tensor(source.path().display().to_string()),
            ),
        }
        if let ChatTemplateComponent::FromModel { .. } = components.chat_template {
            match chat::model_template_text(source) {
                Ok(Some(text)) => {
                    if let Err(e) = ChatTemplate::compile(&text) {
                        out.push(Diagnostic::warning(
                            Code::ChatTemplateError,
                            CHAT_POINTER,
                            format!(
                                "the model's chat template doesn't compile; the fallback, if any, is used: {}",
                                e.details().unwrap_or(e.message())
                            ),
                        ));
                    }
                }
                Ok(None) => {}
                Err(e) => {
                    let m = e.details().unwrap_or(e.message()).to_string();
                    let d = Diagnostic::error(Code::ChatTemplateError, CHAT_POINTER, m);
                    out.push(if e.kind() == PipelineErrorKind::Io {
                        d.with_tensor(source.path().display().to_string())
                    } else {
                        d
                    });
                }
            }
        }
    }
}
