//! `.polyp` architecture definitions for Polypous.
//!
//! Responsibility: `.polyp` schema, parsing, validation, hyperparameter expression evaluation,
//! match rules, weight-name mapping.
//!
//! Pure Rust, with no GPU or Burn dependency. `.polyp` files are data only (ADR-0006). See
//! `docs/architecture.md` §2 and `docs/specs/polyp-format.md`.

// `Diagnostic` (code, pointer, message and the optional graph, node and tensor) is the error value
// of internal steps; it is returned by value on the cold error path, so its size doesn't matter.
#![allow(clippy::result_large_err)]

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
pub mod source;
pub mod template;
pub mod version;
pub mod weights;
