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
//! - [`ComponentBuilder`]: the same checks for `Engine::load`, keeping what it built (the
//!   tokenizer and the chat template the model uses, [`BuiltComponents`]) for the loaded model.

use std::sync::{Mutex, PoisonError};

use polypous_polyp::diag::{Code, Diagnostic, Diagnostics};
use polypous_polyp::model::{ChatTemplateComponent, Components};
use polypous_polyp::pipeline::ComponentHook;
use polypous_polyp::source::ModelSource;

use crate::chat::{self, ChatTemplate, LoadedChatTemplate};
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
        let _ = build_tokenizer(source, components, out);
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
                Err(e) => template_error(source, &e, out),
            }
        }
    }
}

/// Builds the tokenizer, reporting `unsupported_tokenizer` for one that can't be used.
fn build_tokenizer(
    source: &ModelSource,
    components: &Components,
    out: &mut Diagnostics,
) -> Option<Tokenizer> {
    match Tokenizer::from_source(source, &components.tokenizer) {
        Ok(t) => Some(t),
        Err(TokenizerError::Unsupported(m) | TokenizerError::Internal(m)) => {
            out.error(Code::UnsupportedTokenizer, POINTER, m);
            None
        }
        Err(TokenizerError::Io(m)) => {
            out.push(
                Diagnostic::error(Code::UnsupportedTokenizer, POINTER, m)
                    .with_tensor(source.path().display().to_string()),
            );
            None
        }
    }
}

/// A chat template that can't be read: `chat_template_error`, with the model path for `Io`.
fn template_error(source: &ModelSource, e: &crate::error::PipelineError, out: &mut Diagnostics) {
    let m = e.details().unwrap_or(e.message()).to_string();
    let d = Diagnostic::error(Code::ChatTemplateError, CHAT_POINTER, m);
    out.push(if e.kind() == PipelineErrorKind::Io {
        d.with_tensor(source.path().display().to_string())
    } else {
        d
    });
}

/// What [`ComponentBuilder`] built for a model (polyp-format.md §12 step 6): the tokenizer and
/// the chat template the model uses, with their warnings. A loaded text-generation model keeps
/// them for its `PromptRenderer` (`TextPipeline::new`).
#[derive(Debug, Clone)]
pub struct BuiltComponents {
    /// The tokenizer (pipelines.md §2.3), with the definition's token lists.
    pub tokenizer: Tokenizer,
    /// The chat template (§2.4): the model's, the fallback, the inline one, or none.
    pub chat_template: LoadedChatTemplate,
}

/// The component hook of `Engine::load`: the checks of [`TokenizerHook`], keeping the built
/// tokenizer and chat template ([`ComponentBuilder::take`]) instead of dropping them, so a load
/// builds them once. The model's template that doesn't compile is not a diagnostic here but a
/// warning of [`LoadedChatTemplate::warnings`] (`chat_template_error`), as are
/// `chat_template_fallback` and `no_chat_template`.
#[derive(Debug, Default)]
pub struct ComponentBuilder {
    built: Mutex<Option<BuiltComponents>>,
}

impl ComponentBuilder {
    /// A builder that has built nothing yet.
    pub fn new() -> ComponentBuilder {
        ComponentBuilder::default()
    }

    /// What the last successful [`ComponentHook::check_components`] built, taken out.
    pub fn take(&self) -> Option<BuiltComponents> {
        self.built
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
    }
}

impl ComponentHook for ComponentBuilder {
    fn check_definition(&self, components: &Components, out: &mut Diagnostics) {
        TokenizerHook.check_definition(components, out);
    }

    fn check_components(
        &self,
        source: &ModelSource,
        components: &Components,
        out: &mut Diagnostics,
    ) {
        let tokenizer = build_tokenizer(source, components, out);
        let chat_template = match chat::load(source, &components.chat_template) {
            Ok(t) => Some(t),
            Err(e) => {
                template_error(source, &e, out);
                None
            }
        };
        if let (Some(tokenizer), Some(chat_template)) = (tokenizer, chat_template) {
            *self.built.lock().unwrap_or_else(PoisonError::into_inner) = Some(BuiltComponents {
                tokenizer,
                chat_template,
            });
        }
    }
}
