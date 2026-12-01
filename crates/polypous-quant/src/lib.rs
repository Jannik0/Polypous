//! Quantization support for Polypous.
//!
//! Responsibility: quantized tensor representation, GGUF block formats, dequantization, quantized
//! matmul/matvec kernels (CubeCL for GPUs, SIMD Rust for CPU).
//!
//! See `docs/architecture.md` §2 and `docs/specs/quantization.md`.

// Spike of #129 (ADR-0015, Proposed): off by default, not part of the API.
#[cfg(feature = "spike")]
#[doc(hidden)]
pub mod spike;
