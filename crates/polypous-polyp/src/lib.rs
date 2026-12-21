//! `.polyp` architecture definitions for Polypous.
//!
//! Responsibility: `.polyp` schema, parsing, validation, hyperparameter expression evaluation,
//! match rules, weight-name mapping.
//!
//! - [`polyp::Polyp`]: a parsed, statically valid definition (`polyp-format.md` §3–§11), and
//!   [`polyp::Polyp::check_model`]: §12 steps 3–7 against a model (hyperparameters and checks,
//!   instantiation, the pipeline contract, components, the resolved weight maps).
//! - [`validate::validate`]: `polyp validate` (§13).
//! - [`registry::Registry`]: an engine's definitions, resolution by request or `match` (§7), and
//!   [`builtins::BUILTINS`], the files of `polyps/` compiled in (§7.3).
//! - [`source::ModelSource`]: a GGUF file or an HF directory, headers only (§6).
//! - [`weights::ResolvedWeightMap`]: what the runtime loads (§10.7), and
//!   [`weights::apply_host_transform`].
//! - [`expr`], [`template`]: the expression language (§5).
//! - [`model`]: the typed file, and [`model::schema_json`], the JSON Schema (§3.5).
//! - [`diag`]: the codes of §3.4.
//! - [`split_pattern::SplitPattern`]: the pre-tokenizer pattern language and its compile limits
//!   (`pipelines.md` §2.3.9), checked when a definition is validated.
//!
//! Pure Rust, with no GPU or Burn dependency. `.polyp` files are data only (ADR-0006). See
//! `docs/architecture.md` §2 and `docs/specs/polyp-format.md`.

// `Diagnostic` (code, pointer, message and the optional graph, node and tensor) is the error value
// of internal steps; it is returned by value on the cold error path, so its size doesn't matter.
#![allow(clippy::result_large_err)]

pub mod builtins;
pub(crate) mod check;
pub mod diag;
pub mod expr;
pub mod hyper;
pub mod instantiate;
pub mod json;
pub mod limits;
pub mod model;
pub(crate) mod parse;
pub mod pipeline;
pub mod polyp;
pub mod registry;
pub mod source;
pub mod split_pattern;
pub mod template;
pub mod validate;
pub mod version;
pub mod weights;
