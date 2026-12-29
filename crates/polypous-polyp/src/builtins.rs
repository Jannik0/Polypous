//! The built-in definitions (`docs/specs/polyp-format.md` §7.3, §13): the files of `polyps/`,
//! compiled in. Each `Engine` parses and validates them when it is created
//! ([`Registry::builtin`]); a test validates every file of `polyps/` and checks that this list
//! holds all of them.

use crate::pipeline::ComponentHook;
use crate::registry::{RegisterError, Registry};

/// Every file of `polyps/`: `(file name, contents)`, sorted by name.
pub const BUILTINS: &[(&str, &[u8])] = &[
    (
        "gemma2.polyp",
        include_bytes!("../../../polyps/gemma2.polyp"),
    ),
    ("llama.polyp", include_bytes!("../../../polyps/llama.polyp")),
    (
        "mistral.polyp",
        include_bytes!("../../../polyps/mistral.polyp"),
    ),
    ("phi3.polyp", include_bytes!("../../../polyps/phi3.polyp")),
    ("qwen2.polyp", include_bytes!("../../../polyps/qwen2.polyp")),
];

impl Registry {
    /// A registry with the built-in definitions of [`BUILTINS`], checked with the component
    /// hook if one is given (the facade passes `polypous-pipelines`' `TokenizerHook`).
    ///
    /// # Errors
    ///
    /// [`RegisterError::Invalid`] naming the first built-in that doesn't validate (a bug, §7.3).
    pub fn builtin(hook: Option<&dyn ComponentHook>) -> Result<Registry, RegisterError> {
        Registry::with_builtins_checked(BUILTINS, hook)
    }
}
