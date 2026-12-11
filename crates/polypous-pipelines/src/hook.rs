//! The component hook of `polypous-polyp` (`docs/specs/polyp-format.md` §12 step 6): builds the
//! `.polyp`'s tokenizer for the model source, so that `polyp validate --weights` and
//! `Engine::load` report an `unsupported_tokenizer` diagnostic for a tokenizer that can't be
//! used. Chat templates are not checked here yet (#149).

use polypous_polyp::diag::{Code, Diagnostic, Diagnostics};
use polypous_polyp::model::Components;
use polypous_polyp::pipeline::ComponentHook;
use polypous_polyp::source::ModelSource;

use crate::tokenizer::{Tokenizer, TokenizerError};

/// Builds the tokenizer of a definition's components (pipelines.md §2.3).
#[derive(Debug, Clone, Copy, Default)]
pub struct TokenizerHook;

/// The pointer of the tokenizer component.
const POINTER: &str = "/pipeline/components/tokenizer";

impl ComponentHook for TokenizerHook {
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
    }
}
