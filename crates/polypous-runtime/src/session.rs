//! Sessions (`docs/specs/runtime.md` §7): a graph's state kept between calls, KV caches written in
//! place, the filled length of each cache, failed and cancelled calls, reset and truncation.

use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

use polypous_backend::device::DeviceId;
use polypous_backend::{DType, DynTensor, Scalar, TensorError, kernel_access};

use crate::error::{ErrorKind, Result, RuntimeError, SessionProblem};
use crate::exec::{CallState, Model, Params, RunMode, RunOptions, SessionState, execute};
use crate::ops::to_backend_dtype;

/// A model's state between calls (runtime.md §7), for example the KV caches of a conversation.
///
/// A session belongs to one [`Model`] (shared through an `Arc`, so many sessions of one model can
/// run concurrently on different threads) and lives on the model's device. Calls on one session
/// are sequential: [`Session::run`] takes `&mut self`.
///
/// ```
/// use std::sync::Arc;
/// use polypous_backend::device::DeviceId;
/// use polypous_backend::{DType, DynTensor, TensorData};
/// use polypous_ir::Graph;
/// use polypous_runtime::{Model, Plan, PlanOptions, RunOptions, Session};
///
/// // A running sum: `total` is state, updated by every call.
/// let graph = Graph::from_json(br#"{
///   "format": "polypous.graph", "format_version": 1, "opsets": { "core": 1 },
///   "dims": { "n": { "max": 8 } },
///   "inputs": [ { "name": "x", "dtype": "f32", "shape": ["n"] } ],
///   "state": [ { "name": "total", "dtype": "f32", "shape": ["n"], "init": "zeros" } ],
///   "outputs": [ { "name": "y", "value": "add" } ],
///   "state_updates": { "total": "add" },
///   "nodes": [ { "id": "add", "op": "core.add", "inputs": { "a": "total", "b": "x" } } ]
/// }"#).expect("valid graph");
/// let model = Arc::new(Model::without_weights(Plan::new(&graph, PlanOptions::new(DeviceId::Cpu))?)?);
/// let mut session = Session::new(model, &[("n", 2)])?;
/// let bytes: Vec<u8> = [1.0f32, 2.0].iter().flat_map(|v| v.to_le_bytes()).collect();
/// let x = || DynTensor::from_data(&TensorData::new(DType::F32, vec![2], bytes.clone()).unwrap(), DeviceId::Cpu);
/// session.run(vec![("x".into(), x()?)], None, &RunOptions::default())?;
/// let out = session.run(vec![("x".into(), x()?)], None, &RunOptions::default())?;
/// assert_eq!(out[0].1.to_data()?.bytes, [2.0f32, 4.0].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug)]
pub struct Session {
    model: Arc<Model>,
    /// Parallel to `analysis.state`. `None` only while a call holds a KV cache, or after a
    /// device error lost it (the session then needs a reset).
    state: Vec<Option<DynTensor>>,
    /// The evaluated shape of every entry (for `reset`).
    shapes: Vec<Vec<usize>>,
    /// The symbol values given at creation.
    dims: Vec<(String, u64)>,
    /// Parallel to `analysis.state`: `filled` of each KV cache entry (0 for other entries).
    filled: Vec<usize>,
    /// Set after a `Backend`, `OutOfMemory` or `Internal` error in a call (§7.4).
    needs_reset: Option<ErrorKind>,
}

impl Session {
    /// Creates a session of `model` (runtime.md §7.1). `state_dims` gives a value for every
    /// symbol that appears in a state shape (after expanding repeats) and for no other.
    ///
    /// Every check runs before anything is allocated: the symbols (missing, extra, outside
    /// `min`/`max`: `InvalidInput`), every state shape evaluated with checked arithmetic (dims
    /// ≥ 1, the element count in `u64` and `usize`: `InvalidInput`), and every entry's byte size
    /// strictly below the device's largest buffer (`OutOfMemory`). Then each entry is allocated
    /// once, as zeros of its dtype; a failed allocation releases the others (`OutOfMemory`).
    pub fn new(model: Arc<Model>, state_dims: &[(&str, u64)]) -> Result<Session> {
        Self::with_limit(model, state_dims, None)
    }

    /// [`Session::new`], with the device's largest buffer replaced by `limit` in unit tests (the
    /// CPU has no limit).
    fn with_limit(
        model: Arc<Model>,
        state_dims: &[(&str, u64)],
        limit: Option<usize>,
    ) -> Result<Session> {
        let plan = model.plan();
        let analysis = plan.analysis();
        let session_error = |problem| RuntimeError::Session { problem };

        // 1. The symbols.
        let used: BTreeSet<String> = analysis
            .state
            .iter()
            .flat_map(|e| e.info.shape.iter().flat_map(|d| d.symbols()))
            .collect();
        let mut given: HashMap<&str, u64> = HashMap::with_capacity(state_dims.len());
        for &(symbol, value) in state_dims {
            if !used.contains(symbol) || given.insert(symbol, value).is_some() {
                return Err(session_error(SessionProblem::ExtraSymbol {
                    symbol: symbol.to_owned(),
                }));
            }
        }
        for symbol in &used {
            let Some(&value) = given.get(symbol.as_str()) else {
                return Err(session_error(SessionProblem::MissingSymbol {
                    symbol: symbol.clone(),
                }));
            };
            let info = analysis.symbols.iter().find(|s| &s.name == symbol);
            let (min, max) = info.map_or((1, None), |s| (s.min, s.max));
            let in_range =
                i64::try_from(value).is_ok_and(|v| v >= min && max.is_none_or(|m| v <= m));
            if !in_range {
                return Err(session_error(SessionProblem::SymbolRange {
                    symbol: symbol.clone(),
                    value,
                    min,
                    max,
                }));
            }
        }

        // 2. Every shape and size, before anything is allocated.
        let limit = match limit {
            Some(limit) => limit,
            None => kernel_access::max_buffer_bytes(plan.device()).map_err(|source| {
                RuntimeError::DeviceUnavailable {
                    device: plan.device().to_string(),
                    source,
                }
            })?,
        };
        let value_of = |s: &str| given.get(s).and_then(|&v| i64::try_from(v).ok());
        let mut shapes = Vec::with_capacity(analysis.state.len());
        for entry in &analysis.state {
            let shape_error = |reason: String| {
                session_error(SessionProblem::StateShape {
                    entry: entry.name.clone(),
                    reason,
                })
            };
            let mut shape = Vec::with_capacity(entry.info.shape.len());
            for dim in &entry.info.shape {
                let v = dim
                    .eval(&value_of)
                    .map_err(|e| shape_error(format!("dim `{dim}`: {e}")))?;
                let d = usize::try_from(v)
                    .ok()
                    .filter(|&d| d >= 1)
                    .ok_or_else(|| shape_error(format!("dim `{dim}` is {v}, below 1")))?;
                shape.push(d);
            }
            let numel = shape
                .iter()
                .try_fold(1u64, |acc, &d| acc.checked_mul(d as u64))
                .filter(|&n| usize::try_from(n).is_ok())
                .ok_or_else(|| shape_error(format!("shape {shape:?} has too many elements")))?;
            let dtype = to_backend_dtype(entry.info.dtype);
            let bytes = numel
                .checked_mul(dtype.size_bytes() as u64)
                .ok_or_else(|| shape_error(format!("shape {shape:?} is too large")))?;
            if bytes >= limit as u64 {
                return Err(session_error(SessionProblem::StateTooLarge {
                    entry: entry.name.clone(),
                    bytes,
                    limit,
                    device: plan.device().to_string(),
                }));
            }
            shapes.push(shape);
        }

        // 3. Allocate every entry once (zeros, its `init`).
        let mut session = Session {
            state: vec![None; shapes.len()],
            shapes,
            dims: state_dims.iter().map(|&(s, v)| (s.to_owned(), v)).collect(),
            filled: vec![0; analysis.state.len()],
            needs_reset: None,
            model,
        };
        session.allocate()?;
        tracing::debug!(
            entries = session.state.len(),
            device = %session.model.plan().device(),
            "created a session"
        );
        Ok(session)
    }

    /// Allocates every entry as zeros, dropping each old value first so the memory is reused.
    /// On a failure every entry is released (the session then needs a reset).
    fn allocate(&mut self) -> Result<()> {
        let plan = self.model.plan();
        let analysis = plan.analysis();
        for (k, entry) in analysis.state.iter().enumerate() {
            self.state[k] = None;
            let dtype = to_backend_dtype(entry.info.dtype);
            match zeros(&self.shapes[k], dtype, plan.device()) {
                Ok(t) => self.state[k] = Some(t),
                Err(source) => {
                    self.state.iter_mut().for_each(|v| *v = None);
                    let error = state_error(&entry.name, source);
                    self.needs_reset = Some(error.kind());
                    return Err(error);
                }
            }
        }
        Ok(())
    }

    /// The model.
    pub fn model(&self) -> &Arc<Model> {
        &self.model
    }

    /// The symbol values the session was created with.
    pub fn state_dims(&self) -> &[(String, u64)] {
        &self.dims
    }

    /// One call (runtime.md §7.2): the graph inputs by name and, optionally, the params
    /// (§3.2); never state values. Returns the graph outputs by output name, in declaration
    /// order. Sessions run in inference mode.
    ///
    /// When the call succeeds, every state entry with an update holds its new value and each KV
    /// cache's `filled` is `past + seq` of its node. When it fails or is cancelled, non-cache
    /// entries keep their values and each KV cache keeps positions `[0, past)`, with `filled` set
    /// to `past` if its node ran (§7.4). After a `Backend`, `OutOfMemory` or `Internal` error
    /// every later call fails until [`Session::reset`].
    pub fn run(
        &mut self,
        inputs: Vec<(String, DynTensor)>,
        params: Option<&Params>,
        options: &RunOptions<'_>,
    ) -> Result<Vec<(String, DynTensor)>> {
        self.run_with(inputs, params, RunMode::Inference, options)
    }

    /// [`Session::run`] with a mode: a training-mode call on a session is `InvalidInput`
    /// (§7.2, sessions are inference only in M3).
    pub fn run_with(
        &mut self,
        inputs: Vec<(String, DynTensor)>,
        params: Option<&Params>,
        mode: RunMode,
        options: &RunOptions<'_>,
    ) -> Result<Vec<(String, DynTensor)>> {
        if let Some(kind) = self.needs_reset {
            return Err(RuntimeError::Session {
                problem: SessionProblem::NeedsReset { kind },
            });
        }
        if mode.is_training() {
            return Err(RuntimeError::Session {
                problem: SessionProblem::TrainingMode,
            });
        }
        let model = Arc::clone(&self.model);
        let source = model.source(params);
        let mut written = vec![None; self.state.len()];
        let result = execute(
            model.plan(),
            source,
            mode,
            inputs,
            CallState::Session(SessionState {
                values: &mut self.state,
                filled: &self.filled,
                written: &mut written,
            }),
            options,
        );
        match result {
            Ok(out) => {
                for (k, w) in written.iter().enumerate() {
                    if let Some((_, end)) = w {
                        self.filled[k] = *end;
                    }
                }
                Ok(out.outputs)
            }
            Err(err) => {
                // §7.4: a cache whose node ran keeps `[0, past)`.
                for (k, w) in written.iter().enumerate() {
                    if let Some((past, _)) = w {
                        self.filled[k] = *past;
                    }
                }
                let lost = self.state.iter().any(Option::is_none);
                self.needs_reset = reset_after(err.kind(), lost);
                if self.needs_reset.is_some() {
                    tracing::warn!(error = %err, "the session needs a reset");
                }
                Err(err)
            }
        }
    }

    /// Whether the session needs a reset, and the kind of the error that caused it (§7.4).
    pub fn needs_reset(&self) -> Option<ErrorKind> {
        self.needs_reset
    }

    /// `filled` of every KV cache entry (runtime.md §7.3), by expanded entry name, in state
    /// order.
    pub fn filled(&self) -> Vec<(&str, usize)> {
        let plan = self.model.plan();
        plan.analysis()
            .state
            .iter()
            .zip(&plan.kv.entries)
            .zip(&self.filled)
            .filter(|((_, kv), _)| **kv)
            .map(|((e, _), &f)| (e.name.as_str(), f))
            .collect()
    }

    /// The smallest `filled` of the KV cache entries; `None` without KV caches.
    pub fn min_filled(&self) -> Option<usize> {
        self.filled().into_iter().map(|(_, f)| f).min()
    }

    /// The current value of state entry `name` (expanded name). `None` for an unknown name, or
    /// after a device error lost the value (the session needs a reset).
    pub fn state_entry(&self, name: &str) -> Option<&DynTensor> {
        let k = *self.model.plan().state_index.get(name)?;
        self.state.get(k)?.as_ref()
    }

    /// Fills every state entry with zeros again, sets every `filled` to 0 and clears the
    /// needs-a-reset mark (runtime.md §7.5). The zeros are written into each entry's own buffer
    /// (`DynTensor::fill_in_place`): no reallocation. Only an entry that a device error lost
    /// inside a failed node (§7.4) is allocated again.
    pub fn reset(&mut self) -> Result<()> {
        let plan = self.model.plan();
        for (k, entry) in plan.analysis().state.iter().enumerate() {
            let dtype = to_backend_dtype(entry.info.dtype);
            let zero = match dtype {
                DType::Bool => Scalar::Bool(false),
                d if d.is_float() => Scalar::Float(0.0),
                _ => Scalar::Int(0),
            };
            let value = match self.state[k].take() {
                Some(t) => t.fill_in_place(zero),
                None => zeros(&self.shapes[k], dtype, plan.device()),
            };
            match value {
                Ok(t) => self.state[k] = Some(t),
                Err(source) => {
                    let error = state_error(&entry.name, source);
                    self.needs_reset = Some(error.kind());
                    return Err(error);
                }
            }
        }
        self.filled.iter_mut().for_each(|f| *f = 0);
        self.needs_reset = None;
        Ok(())
    }

    /// Sets `filled = min(filled, n)` for every KV cache entry (runtime.md §7.5). Moves no data:
    /// positions from `n` on are never read before a later call writes them. A graph with state
    /// that isn't a KV cache can't be truncated (`UnsupportedOperation` naming the entry).
    pub fn truncate(&mut self, n: usize) -> Result<()> {
        let plan = self.model.plan();
        if let Some((entry, _)) = plan
            .analysis()
            .state
            .iter()
            .zip(&plan.kv.entries)
            .find(|(_, kv)| !**kv)
        {
            return Err(RuntimeError::Session {
                problem: SessionProblem::NotTruncatable {
                    entry: entry.name.clone(),
                },
            });
        }
        self.filled.iter_mut().for_each(|f| *f = (*f).min(n));
        Ok(())
    }
}

/// Whether a failed call leaves the session needing a reset (§7.4), and the kind it reports: after
/// a `Backend`, `OutOfMemory` or `Internal` error the device buffers can't be trusted; a cache
/// lost inside a failed node (only a device error or a bug can do that) must be reallocated too.
/// A state entry of zeros, allocated and checked (§7.1 step 3): the buffer check after the
/// allocation reports an out-of-memory CubeCL deferred (upstream register M3-4).
fn zeros(
    shape: &[usize],
    dtype: DType,
    device: DeviceId,
) -> std::result::Result<DynTensor, TensorError> {
    let t = DynTensor::zeros(shape, dtype, device)?;
    DynTensor::check_buffers(&[&t])?;
    Ok(t)
}

/// The error of a failed state allocation of `entry` (§7.1 step 3): `OutOfMemory`, except a
/// device error that the classification of §5 doesn't count as out of memory, or a device that
/// stopped responding (`Backend`).
fn state_error(entry: &str, source: TensorError) -> RuntimeError {
    let problem = match source {
        TensorError::Backend { message } => SessionProblem::StateDevice {
            entry: entry.to_owned(),
            reason: message,
        },
        // The buffer check ran past its deadline (placement.md §1): a device error, not memory.
        source @ (TensorError::DeviceNotResponding { .. } | TensorError::DeviceFailed { .. }) => {
            SessionProblem::StateDevice {
                entry: entry.to_owned(),
                reason: source.to_string(),
            }
        }
        other => SessionProblem::StateAllocation {
            entry: entry.to_owned(),
            reason: other.to_string(),
        },
    };
    RuntimeError::Session { problem }
}

fn reset_after(kind: ErrorKind, lost: bool) -> Option<ErrorKind> {
    match kind {
        ErrorKind::Backend | ErrorKind::OutOfMemory | ErrorKind::Internal => Some(kind),
        _ if lost => Some(ErrorKind::Internal),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use polypous_backend::device::DeviceId;
    use polypous_ir::Graph;

    use super::*;
    use crate::{Plan, PlanOptions};

    /// One f32 state entry `[n]`.
    fn model() -> Arc<Model> {
        let graph = Graph::from_json(
            br#"{
              "format": "polypous.graph", "format_version": 1, "opsets": { "core": 1 },
              "dims": { "n": {} },
              "inputs": [ { "name": "x", "dtype": "f32", "shape": ["n"] } ],
              "state": [ { "name": "s", "dtype": "f32", "shape": ["n"], "init": "zeros" } ],
              "outputs": [ { "name": "y", "value": "add" } ],
              "state_updates": { "s": "add" },
              "nodes": [ { "id": "add", "op": "core.add", "inputs": { "a": "s", "b": "x" } } ]
            }"#,
        )
        .expect("valid graph");
        let plan = Plan::new(&graph, PlanOptions::new(DeviceId::Cpu)).expect("plan");
        Arc::new(Model::without_weights(plan).expect("model"))
    }

    /// §7.1 step 2: an entry strictly below the device's largest buffer. 15 f32 values (60
    /// bytes) fit a limit of 61; 16 values (64 bytes) don't fit 64.
    #[test]
    fn state_entries_at_and_past_the_largest_buffer() {
        assert!(Session::with_limit(model(), &[("n", 15)], Some(61)).is_ok());
        assert!(Session::with_limit(model(), &[("n", 16)], Some(65)).is_ok());
        let err = Session::with_limit(model(), &[("n", 16)], Some(64)).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::OutOfMemory);
        assert!(
            matches!(
                &err,
                RuntimeError::Session {
                    problem: SessionProblem::StateTooLarge { entry, bytes: 64, limit: 64, .. }
                } if entry == "s"
            ),
            "{err:?}"
        );
    }

    /// §7.4: after a device error every call fails with `InvalidInput` naming the original kind,
    /// until `reset`.
    #[test]
    fn device_errors_need_a_reset() {
        for kind in [
            ErrorKind::Backend,
            ErrorKind::OutOfMemory,
            ErrorKind::Internal,
        ] {
            assert_eq!(reset_after(kind, false), Some(kind));
        }
        for kind in [
            ErrorKind::InvalidInput,
            ErrorKind::Cancelled,
            ErrorKind::UnsupportedOperation,
        ] {
            assert_eq!(reset_after(kind, false), None);
            assert_eq!(reset_after(kind, true), Some(ErrorKind::Internal));
        }
        let mut session = Session::new(model(), &[("n", 2)]).expect("session");
        session.needs_reset = Some(ErrorKind::Backend);
        let x = || {
            let bytes = [1.0f32, 2.0].iter().flat_map(|v| v.to_le_bytes()).collect();
            let data =
                polypous_backend::TensorData::new(polypous_backend::DType::F32, vec![2], bytes)
                    .expect("data");
            vec![(
                "x".to_owned(),
                DynTensor::from_data(&data, DeviceId::Cpu).expect("x"),
            )]
        };
        let err = session
            .run(x(), None, &RunOptions::default())
            .expect_err("needs a reset");
        assert_eq!(err.kind(), ErrorKind::InvalidInput);
        assert!(
            matches!(
                &err,
                RuntimeError::Session {
                    problem: SessionProblem::NeedsReset {
                        kind: ErrorKind::Backend
                    }
                }
            ),
            "{err:?}"
        );
        // A lost value (as after a failed node) is reallocated by `reset`.
        session.state[0] = None;
        session.reset().expect("reset");
        assert_eq!(session.needs_reset(), None);
        session
            .run(x(), None, &RunOptions::default())
            .expect("a call after the reset");
    }
}
