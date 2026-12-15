//! Graph runtime for Polypous.
//!
//! Responsibility: graph interpreter, executable plan compilation, placement planner, weight
//! residency (resident / streamed), prefetching, KV/state management. M1 implements the
//! single-device interpreter of `docs/specs/runtime.md`, with M3's quantized and mapped weights,
//! the `transformer` ops and sessions; placement and streaming (M4) come later. See `docs/architecture.md` §2.
//!
//! - [`Plan`]: a validated graph compiled for one device and compute dtype (runtime.md §1):
//!   device check, topological order, value lifetimes.
//! - [`Model`]: a plan with its weights loaded from a [`WeightFile`] or, with
//!   [`Model::from_weight_map`], from a `.polyp` definition's resolved weight map (GGUF or
//!   safetensors; quantized weights kept quantized for `nn.linear` and `nn.embedding`), with a
//!   progress callback and a cancellation token ([`LoadOptions`]) (runtime.md §2); and
//!   [`Model::run`], one call with inputs and state by name (runtime.md §3).
//! - [`Model::run_with`] and [`Plan::run`]: a call in a [`RunMode`] (inference or training,
//!   runtime.md §3.1), with the loaded params or with [`Params`] given by the caller (§3.2). A
//!   training-mode call returns the new `batch_norm` running statistics (§3.3).
//! - [`Session`]: a model's state between calls (runtime.md §7): KV caches written in place by
//!   their attention node, `filled`, failed and cancelled calls, `reset` and `truncate`.
//! - [`CancellationToken`] (runtime.md §4) and [`RuntimeError`] with its [`ErrorKind`]
//!   (runtime.md §5).
//!
//! IR nodes map onto `polypous-backend`'s [`DynTensor`](polypous_backend::DynTensor) ops
//! ([`ops::MAPPED_OPS`]). No Burn type appears here (ADR-0007).
//!
//! ```
//! use polypous_backend::{DType, DynTensor, TensorData};
//! use polypous_backend::device::DeviceId;
//! use polypous_ir::Graph;
//! use polypous_runtime::{Model, Plan, PlanOptions, RunOptions};
//!
//! let graph = Graph::from_json(br#"{
//!   "format": "polypous.graph", "format_version": 1, "opsets": { "nn": 1 },
//!   "dims": { "batch": {} },
//!   "inputs": [ { "name": "x", "dtype": "float", "shape": ["batch", 2] } ],
//!   "outputs": [ { "name": "y", "value": "act" } ],
//!   "nodes": [ { "id": "act", "op": "nn.relu", "inputs": { "x": "x" } } ]
//! }"#).expect("valid graph");
//! let plan = Plan::new(&graph, PlanOptions::new(DeviceId::Cpu))?;
//! let model = Model::without_weights(plan)?;
//!
//! let bytes = [-1.0f32, 2.0].iter().flat_map(|v| v.to_le_bytes()).collect();
//! let x = DynTensor::from_data(&TensorData::new(DType::F32, vec![1, 2], bytes)?, DeviceId::Cpu)?;
//! let out = model.run(vec![("x".into(), x)], vec![], &RunOptions::default())?;
//! assert_eq!(out.output("y").map(|t| t.shape()), Some(vec![1, 2]));
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

mod cancel;
mod error;
mod exec;
pub mod ops;
mod plan;
mod session;
mod weights;

pub use cancel::CancellationToken;
pub use error::{
    ErrorKind, ParamProblem, Result, RuntimeError, SessionProblem, WeightProblem, gguf_error_kind,
};
pub use exec::{Model, Params, RunMode, RunOptions, RunOutput, TraceStep};
pub use plan::{Plan, PlanOptions, ScheduledStep};
pub use session::Session;
pub use weights::{LoadOptions, LoadProgress, WeightFile};
