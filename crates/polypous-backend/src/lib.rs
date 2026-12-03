//! Compute backend for Polypous.
//!
//! Responsibility: Burn integration: `BackendKind` enum, device discovery/probing, `DynTensor`
//! (dynamic rank + dtype), implementations of every IR op, cross-device transfer, autodiff wrapper.
//!
//! Together with `polypous-quant`, the only crate allowed to use Burn (ADR-0007). See
//! `docs/architecture.md` §2.

pub mod device;
// The kernel-access helper of ADR-0015 (decision 2), for `polypous-quant` only: not part of the
// documented API.
#[doc(hidden)]
pub mod kernel_access;
pub mod ops;
pub mod probe;
pub mod tensor;

pub use ops::Scalar;
pub use tensor::{DType, DynTensor, Gradients, TensorData, TensorError};
