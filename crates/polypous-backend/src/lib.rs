//! Compute backend for Polypous.
//!
//! Responsibility: Burn integration: `BackendKind` enum, device discovery/probing, `DynTensor`
//! (dynamic rank + dtype), implementations of every IR op, cross-device transfer, autodiff wrapper.
//!
//! Together with `polypous-quant`, the only crate allowed to use Burn (ADR-0007). See
//! `docs/architecture.md` §2.

pub mod device;
pub mod ops;
pub mod probe;
// Spike of #129 (ADR-0015, Proposed): off by default, not part of the API.
#[cfg(feature = "spike")]
#[doc(hidden)]
pub mod quant_spike;
pub mod tensor;

pub use ops::Scalar;
pub use tensor::{DType, DynTensor, Gradients, TensorData, TensorError};
