//! Model file format readers for Polypous.
//!
//! Responsibility: memory-mapped safetensors (single + sharded) and GGUF readers; tensor metadata;
//! lazy tensor views; GGUF metadata KV access.
//!
//! Pure Rust, with no GPU or Burn dependency and no dependency on other Polypous crates. See
//! `docs/architecture.md` §2 and the format spec, `docs/specs/formats.md`.
//!
//! - [`safetensors`]: reader (mmap, sharded) and writer, `docs/specs/formats.md` §1.
//! - [`gguf`]: reader (mmap), metadata and tensor views, `docs/specs/formats.md` §2.
//! - [`TensorValues`], [`f16_to_f32`], [`bf16_to_f32`]: decoded values, shared by both readers
//!   (also re-exported from [`safetensors`]).
//!
//! Every model file is untrusted input: the readers validate before they expose data, use checked
//! arithmetic for every offset and size, and return errors instead of panicking.

pub mod gguf;
mod mmap;
pub mod safetensors;
mod values;

pub use values::{TensorValues, bf16_to_f32, f16_to_f32};
