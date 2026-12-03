//! Quantization support for Polypous.
//!
//! Responsibility: quantized tensor representation, GGUF block formats, dequantization, quantized
//! matmul/matvec kernels (CubeCL for GPUs, SIMD Rust for CPU). See `docs/architecture.md` §2,
//! `docs/specs/quantization.md` and ADR-0015.
//!
//! - [`QTensor`] ([`QStorage`], [`QChunk`], [`HostBlocks`]): a quantized parameter in one of the
//!   native formats ([`QuantFormat`]), its GGUF blocks unchanged on a device (row chunks of `i32`
//!   words) or in host memory (owned, or shared with a memory-mapped file), quantization.md §3.
//! - [`dequantize_host`]: every [`BlockType`] (the native and the fallback types of §1) to `f32`,
//!   bit-exact with gguf-py 0.19.0 (§2.3, §2.6).
//! - [`dequantize`], [`qmatvec`], [`qmatmul`], [`qget_rows`]: the operations of §4. In this
//!   version they run on the CPU (the scalar reference kernels of §5.2); GPU kernels (#144) and
//!   SIMD and threads (#143) come next.
//!
//! No Burn or CubeCL type appears in this crate's API (ADR-0007); device storage is
//! `polypous-backend`'s `DynTensor`, and the CPU kernels read it in place through the backend's
//! kernel-access helper (ADR-0015 decision 2).

mod block_type;
mod cpu;
mod dequant;
mod error;
mod half;
mod ops;
mod qtensor;
mod tables;

#[cfg(test)]
mod fixture_tests;
#[cfg(test)]
mod test_support;

pub use block_type::{BlockType, QuantFormat};
pub use error::{Error, QuantErrorKind, Result};
pub use ops::{dequantize, dequantize_host, qget_rows, qmatmul, qmatvec};
pub use qtensor::{HostBlocks, QChunk, QStorage, QTensor};
