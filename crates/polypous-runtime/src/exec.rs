//! Running a plan (`docs/specs/runtime.md` §3, §4, §6): binding, the checks of params given by
//! the caller (§3.2) and of training mode (§3.1), then the nodes in plan order. In training mode
//! `nn.batch_norm` and `nn.dropout` run their training-mode computation, and the call returns the
//! new running statistics (§3.3).

use std::collections::HashMap;
use std::sync::Arc;

use polypous_backend::DType;
use polypous_backend::DynTensor;
use polypous_ir::names::expand_prefix;
use polypous_ir::{Bindings, BoundNode, ComputeDtype, NodeInfo, TensorDesc};
use polypous_polyp::weights::ResolvedWeightMap;
use polypous_quant::QTensor;

use crate::cancel::CancellationToken;
use crate::error::{ParamProblem, Result, RuntimeError, SessionProblem};
use crate::ops::{self, Arg, OpCtx, OpFailure, OpMode, ParamArg};
use crate::plan::{
    Block, KvRef, OpInput, OpStep, Operand, Plan, RepeatStep, Slot, StepKind, attention_cache,
};
use crate::weights::{self, LoadOptions, Loaded, ParamValue, WeightFile};
use polypous_backend::device::DeviceMemoryRelease;

/// A plan with its params loaded on the plan's device (runtime.md §2). Calls share the params
/// read-only; [`Model::run`] takes `&self`, and a `Model` is `Send + Sync`, so calls (and, in
/// M3, sessions) of one model can run on several threads.
#[derive(Debug)]
pub struct Model {
    plan: Plan,
    loaded: Loaded,
    /// Returns the device's unused pool memory to the driver once the params are freed
    /// (public-api.md §1.3, `Model::close`; #241). Declared last, so it is dropped after them.
    _release: DeviceMemoryRelease,
}

/// Params given to a call by the caller (runtime.md §3.2): param name → tensor, for every
/// declared param of the graph (unused ones included). The call reads them and never changes,
/// moves or copies them.
pub type Params = HashMap<String, DynTensor>;

/// The mode of a call (runtime.md §3.1, graph-ir.md §3.1.10).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum RunMode {
    /// The default, and M1's behavior.
    #[default]
    Inference,
    /// `nn.batch_norm` normalizes with the batch statistics and returns new running statistics;
    /// `nn.dropout` with `p > 0` drops elements with the masks of `seed` and `step`
    /// (graph-ir.md §3.1.12). Requires the compute dtype `f32` in M2.
    Training {
        /// Keys the dropout masks, with `step`.
        seed: u64,
        /// Keys the dropout masks, with `seed`.
        step: u64,
    },
}

impl RunMode {
    /// Whether this is training mode.
    pub fn is_training(self) -> bool {
        matches!(self, RunMode::Training { .. })
    }
}

/// Options of one call.
#[derive(Debug, Clone, Copy, Default)]
pub struct RunOptions<'a> {
    /// Checked before every node and every `repeat` iteration (runtime.md §4).
    pub cancel: Option<&'a CancellationToken>,
    /// Record the live values after every step ([`RunOutput::trace`], runtime.md §6).
    pub trace: bool,
}

/// The result of a call (runtime.md §3).
#[derive(Debug)]
pub struct RunOutput {
    /// Graph outputs by output name, in declaration order.
    pub outputs: Vec<(String, DynTensor)>,
    /// Every root-level state entry (expanded names, in `Analysis::state` order): its update, or
    /// the given value if it has none.
    pub state: Vec<(String, DynTensor)>,
    /// In training mode: the new running statistics of every `nn.batch_norm` node that ran
    /// (runtime.md §3.3), as (param name, tensor), in the order the nodes ran (iterations in
    /// order), each node's `running_mean` before its `running_var`. Each tensor has the compute
    /// dtype and the declared shape, lives on the plan's device and carries no autodiff context.
    /// Empty in inference mode.
    pub running_stats: Vec<(String, DynTensor)>,
    /// With [`RunOptions::trace`]: one entry per executed step.
    pub trace: Vec<TraceStep>,
}

impl RunOutput {
    /// The graph output `name`.
    pub fn output(&self, name: &str) -> Option<&DynTensor> {
        self.outputs.iter().find(|(n, _)| n == name).map(|(_, t)| t)
    }

    /// The returned state entry `name`.
    pub fn state_entry(&self, name: &str) -> Option<&DynTensor> {
        self.state.iter().find(|(n, _)| n == name).map(|(_, t)| t)
    }

    /// The new running statistic `name` (training mode, runtime.md §3.3).
    pub fn running_stat(&self, name: &str) -> Option<&DynTensor> {
        self.running_stats
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, t)| t)
    }
}

/// One executed step of a traced call (runtime.md §6).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TraceStep {
    /// The node path (`fc1`, `layers[3]/attn`, or `layers` after the whole repeat).
    pub node: String,
    /// The values alive after the step and its drops, sorted (body values as `layers/attn`).
    pub live: Vec<String>,
}

impl Model {
    /// Loads the params of `plan` from `weights` (runtime.md §2).
    ///
    /// Errors name the tensor: [`RuntimeError::Weight`] (missing, extra, wrong dtype or shape,
    /// too large for the device), [`RuntimeError::WeightFile`] (unreadable or malformed data),
    /// [`RuntimeError::WeightUpload`].
    pub fn load(plan: Plan, weights: &WeightFile) -> Result<Model> {
        Self::load_with(plan, weights, &mut LoadOptions::default())
    }

    /// [`Model::load`] with a progress callback and a cancellation token (runtime.md §2 step 8):
    /// [`RuntimeError::LoadCancelled`] if the token is set before a param.
    pub fn load_with(
        plan: Plan,
        weights: &WeightFile,
        options: &mut LoadOptions<'_>,
    ) -> Result<Model> {
        // Made first, so a failed load returns what it uploaded too.
        let release = DeviceMemoryRelease::new(plan.device());
        let loaded = weights::load_file(&plan, Some(weights), options)?;
        Ok(Model {
            plan,
            loaded,
            _release: release,
        })
    }

    /// Loads the params of `plan` from a resolved weight map (runtime.md §2, polyp-format.md
    /// §10.7): GGUF or safetensors files, quantized tensors kept quantized for the `weight` of
    /// `nn.linear` and `nn.embedding` and dequantized once for any other use, a host transform or
    /// a fallback type. Each file is opened once and read through its reader's memory map.
    ///
    /// Errors: as [`Model::load_with`], plus [`RuntimeError::GgufFile`] (formats.md §2.5),
    /// [`RuntimeError::WeightQuant`], [`RuntimeError::HostTransform`] and
    /// [`RuntimeError::FreqFactors`]. The map is untrusted: every entry is checked against the
    /// graph and its file's header before any data is read.
    pub fn from_weight_map(
        plan: Plan,
        map: &ResolvedWeightMap,
        options: &mut LoadOptions<'_>,
    ) -> Result<Model> {
        // Made first, so a failed load returns what it uploaded too.
        let release = DeviceMemoryRelease::new(plan.device());
        let loaded = weights::load_map(&plan, map, options)?;
        Ok(Model {
            plan,
            loaded,
            _release: release,
        })
    }

    /// A model of a graph that declares no params. Fails with a missing-weight error naming the
    /// first param otherwise.
    pub fn without_weights(plan: Plan) -> Result<Model> {
        // Made first, so a failed load returns what it uploaded too.
        let release = DeviceMemoryRelease::new(plan.device());
        let loaded = weights::load_file(&plan, None, &mut LoadOptions::default())?;
        Ok(Model {
            plan,
            loaded,
            _release: release,
        })
    }

    /// The plan.
    pub fn plan(&self) -> &Plan {
        &self.plan
    }

    /// The params of a call: the given ones, or the loaded weights.
    pub(crate) fn source<'a>(&'a self, params: Option<&'a Params>) -> Source<'a> {
        match params {
            Some(p) => Source::Given(p),
            None => Source::Loaded(&self.loaded.params),
        }
    }

    /// The loaded tensor of graph param `name`, in the compute dtype on the plan's device. `None`
    /// for a name the graph doesn't declare, for a declared param that no node uses (those are
    /// checked but not uploaded, runtime.md §2 step 1), and for a param kept quantized
    /// ([`Model::quantized_param`]). A `transformer.rope` `freq_factors` param is `f32`.
    pub fn param(&self, name: &str) -> Option<&DynTensor> {
        match self.loaded.params.get(name) {
            Some(ParamValue::Float(t)) => Some(t),
            _ => None,
        }
    }

    /// The quantized blocks of graph param `name`, if it was kept quantized (runtime.md §2 step
    /// 5): every use is the `weight` of `nn.linear` or `nn.embedding`.
    pub fn quantized_param(&self, name: &str) -> Option<&QTensor> {
        match self.loaded.params.get(name) {
            Some(ParamValue::Quant(q)) => Some(q),
            _ => None,
        }
    }

    /// The checked `f32` values of a `transformer.rope` `freq_factors` param (runtime.md §2 step
    /// 7), kept for the frequency tables.
    pub fn freq_factors(&self, name: &str) -> Option<&[f32]> {
        self.loaded.freq_factors.get(name).map(Vec::as_slice)
    }

    /// Runs the graph once (runtime.md §3): `inputs` are the graph inputs by name, `state` the
    /// values of every root-level state entry by (expanded) name.
    ///
    /// Errors: [`RuntimeError::Bind`] and [`RuntimeError::WrongDevice`] before anything runs;
    /// [`RuntimeError::Cancelled`]; [`RuntimeError::Node`] naming the node path. A failed call
    /// returns no partial outputs.
    pub fn run(
        &self,
        inputs: Vec<(String, DynTensor)>,
        state: Vec<(String, DynTensor)>,
        options: &RunOptions<'_>,
    ) -> Result<RunOutput> {
        execute(
            &self.plan,
            Source::Loaded(&self.loaded.params),
            RunMode::Inference,
            inputs,
            CallState::Given(state),
            options,
        )
    }

    /// Runs the graph once in `mode` (runtime.md §3, §3.1), with the loaded params or, if
    /// `params` is `Some`, with the params the caller gives (§3.2). [`Model::run`] is
    /// `run_with(inputs, state, None, RunMode::Inference, options)`.
    ///
    /// Errors, in this order (runtime.md §3): binding and devices as [`Model::run`]; then, for
    /// given params, [`RuntimeError::Param`]; then, in training mode,
    /// [`RuntimeError::TrainingDtype`], [`RuntimeError::SharedRunningStat`] and
    /// [`RuntimeError::BatchNormValues`] (§3.1); then the errors of running the nodes.
    pub fn run_with(
        &self,
        inputs: Vec<(String, DynTensor)>,
        state: Vec<(String, DynTensor)>,
        params: Option<&Params>,
        mode: RunMode,
        options: &RunOptions<'_>,
    ) -> Result<RunOutput> {
        let source = match params {
            Some(p) => Source::Given(p),
            None => Source::Loaded(&self.loaded.params),
        };
        execute(
            &self.plan,
            source,
            mode,
            inputs,
            CallState::Given(state),
            options,
        )
    }
}

impl Plan {
    /// Runs the plan once in `mode` on params the caller gives (runtime.md §3, §3.2), without a
    /// [`Model`]: this is how the trainer runs the graph on its param store. A graph without
    /// params takes an empty map. Errors as [`Model::run_with`].
    pub fn run(
        &self,
        inputs: Vec<(String, DynTensor)>,
        state: Vec<(String, DynTensor)>,
        params: &Params,
        mode: RunMode,
        options: &RunOptions<'_>,
    ) -> Result<RunOutput> {
        execute(
            self,
            Source::Given(params),
            mode,
            inputs,
            CallState::Given(state),
            options,
        )
    }
}

impl Plan {
    /// The checks of a training-mode call (`docs/specs/runtime.md` §3.1), on the shapes of one
    /// call, without tensors: `bindings` is what
    /// [`Analysis::bind`](polypous_ir::Analysis::bind) gives for the call's inputs and state
    /// (`plan.analysis().bind(…)`). In order:
    ///
    /// 1. the compute dtype is `f32` ([`RuntimeError::TrainingDtype`]);
    /// 2. every `nn.batch_norm` running statistic has exactly one use, params in declaration order
    ///    ([`RuntimeError::SharedRunningStat`]);
    /// 3. every `nn.batch_norm` has at least 2 values per channel, in plan order, a repeat's body
    ///    at iteration 0 (`r[0]/bn`; every iteration has the same shapes)
    ///    ([`RuntimeError::BatchNormValues`]).
    ///
    /// A training-mode [`Plan::run`] or [`Model::run_with`] makes exactly these checks, through
    /// this function, after binding, devices and given params. The trainer calls it before it
    /// uploads anything (training.md §2.10 step 6).
    ///
    /// # Errors
    /// The first failing check; [`RuntimeError::Internal`] if `bindings` doesn't fit the plan.
    pub fn check_training_mode(&self, bindings: &Bindings) -> Result<()> {
        if bindings.nodes.len() != self.analysis.nodes.len() {
            return Err(RuntimeError::internal(format!(
                "the bindings have {} root nodes, the plan {}",
                bindings.nodes.len(),
                self.analysis.nodes.len()
            )));
        }
        check_training(self, &bindings.nodes)
    }
}

/// Where a call's params come from.
#[derive(Clone, Copy)]
pub(crate) enum Source<'a> {
    /// The model's weights: checked when they were loaded; declared but unused params are absent.
    Loaded(&'a HashMap<String, ParamValue>),
    /// Given by the caller: checked by [`check_given_params`] before any node runs.
    Given(&'a Params),
}

/// The state of a call (runtime.md §3, §7): given by the caller, or a session's.
pub(crate) enum CallState<'s> {
    /// A stateless call: the state values by name, consumed (KV caches are written in place).
    Given(Vec<(String, DynTensor)>),
    /// A call on a session.
    Session(SessionState<'s>),
}

/// A session's state during a call.
pub(crate) struct SessionState<'s> {
    /// Parallel to `analysis.state`. Non-cache entries keep their value unless the call
    /// succeeds; KV cache entries are written in place by their nodes.
    pub values: &'s mut [Option<DynTensor>],
    /// Parallel to `analysis.state`: `filled` of each KV cache entry (§7.3).
    pub filled: &'s [usize],
    /// Parallel to `analysis.state`: set for each KV cache entry whose node ran, `(past, past +
    /// seq)`, also when the call fails later.
    pub written: &'s mut [Option<(usize, usize)>],
}

/// One call (runtime.md §3). A session call returns no state list (§7.2).
pub(crate) fn execute(
    plan: &Plan,
    source: Source<'_>,
    mode: RunMode,
    inputs: Vec<(String, DynTensor)>,
    state: CallState<'_>,
    options: &RunOptions<'_>,
) -> Result<RunOutput> {
    let analysis = &plan.analysis;
    let program = &plan.program;

    // Steps 1–4, on metadata only.
    let bindings = {
        let state_values: Vec<(&str, &DynTensor)> = match &state {
            CallState::Given(list) => list.iter().map(|(n, t)| (n.as_str(), t)).collect(),
            CallState::Session(s) => {
                if let Some((name, _)) = inputs
                    .iter()
                    .find(|(n, _)| plan.state_index.contains_key(n))
                {
                    return Err(RuntimeError::Session {
                        problem: SessionProblem::StateGiven {
                            entry: name.clone(),
                        },
                    });
                }
                let mut out = Vec::with_capacity(analysis.state.len());
                for (entry, value) in analysis.state.iter().zip(s.values.iter()) {
                    let t = value.as_ref().ok_or_else(|| {
                        RuntimeError::internal(format!(
                            "state entry `{}` of the session has no value",
                            entry.name
                        ))
                    })?;
                    out.push((entry.name.as_str(), t));
                }
                out
            }
        };
        check_call_metadata(plan, source, mode, &inputs, &state_values)?
    };

    let (mut owned, session) = match state {
        CallState::Given(list) => {
            let mut values: Vec<Option<DynTensor>> = vec![None; analysis.state.len()];
            for (name, t) in list {
                match plan.state_index.get(&name) {
                    Some(&i) => values[i] = Some(t),
                    None => {
                        return Err(RuntimeError::internal(format!(
                            "state entry `{name}` passed the binding but is unknown"
                        )));
                    }
                }
            }
            (Some(values), None)
        }
        CallState::Session(s) => (None, Some(s)),
    };
    let (values, filled, written_out): (&mut [Option<DynTensor>], _, _) = match session {
        Some(SessionState {
            values,
            filled,
            written,
        }) => (values, Some(filled), Some(written)),
        None => match owned.as_deref_mut() {
            Some(v) => (v, None, None),
            None => return Err(RuntimeError::internal("a call without state")),
        },
    };

    let mut env: Vec<Option<DynTensor>> = vec![None; program.slots.len()];
    let mut by_name: HashMap<String, DynTensor> = inputs.into_iter().collect();
    for (v, &slot) in analysis.inputs.iter().zip(&program.inputs) {
        env[slot] = by_name.remove(&v.name);
    }
    // Non-cache state values are read by clone, so a failed call leaves them unchanged; KV
    // cache entries are taken by their attention node (`Run::op`).
    for &(i, slot) in &program.root_state {
        if !plan.kv.reads.contains_key(&slot) {
            env[slot] = values.get(i).cloned().flatten();
        }
    }

    let state_len = analysis.state.len();
    let mut run = Run {
        plan,
        params: source,
        mode,
        env,
        state: values,
        state_out: vec![None; state_len],
        filled,
        written: vec![None; state_len],
        past_values: HashMap::new(),
        running_stats: Vec::new(),
        cancel: options.cancel,
        trace: options.trace.then(Vec::new),
        path: String::new(),
        params_prefix: String::new(),
        state_prefix: String::new(),
    };
    let result = (|| -> Result<Vec<(String, DynTensor)>> {
        // Step 5: the attention bounds of every `past` that is a graph input.
        run.check_past(&program.root, &analysis.nodes, &bindings.nodes)?;
        run.free(&program.root.frees_at_start);
        run.block(&program.root, &analysis.nodes, &bindings.nodes)?;
        for &(i, slot) in &program.state_updates {
            if !plan.kv.ports.contains(&slot) {
                run.state_out[i] = Some(run.read(slot, "root state update")?);
            }
        }
        let mut outputs = Vec::with_capacity(program.outputs.len());
        for (name, slot) in &program.outputs {
            outputs.push((name.clone(), run.read(*slot, name)?));
        }
        Ok(outputs)
    })();
    if let Some(out) = written_out {
        for (o, w) in out.iter_mut().zip(&run.written) {
            if w.is_some() {
                *o = *w;
            }
        }
    }
    let outputs = result?;
    // The call succeeded: every update takes effect.
    for (value, update) in run.state.iter_mut().zip(run.state_out.drain(..)) {
        if let Some(update) = update {
            *value = Some(update);
        }
    }
    let running_stats = std::mem::take(&mut run.running_stats);
    let trace = run.trace.take().unwrap_or_default();
    drop(run);
    let mut state = Vec::new();
    if let Some(values) = owned.as_mut() {
        state.reserve(state_len);
        for (entry, value) in analysis.state.iter().zip(values.iter_mut()) {
            let value = value.take().ok_or_else(|| {
                RuntimeError::internal(format!("state entry `{}` has no value", entry.name))
            })?;
            state.push((entry.name.clone(), value));
        }
    }
    Ok(RunOutput {
        outputs,
        state,
        running_stats,
        trace,
    })
}

/// Steps 1–4 of a call (runtime.md §3), on metadata (and the given `freq_factors` values):
/// binding, devices, given params, the mode's checks.
fn check_call_metadata(
    plan: &Plan,
    source: Source<'_>,
    mode: RunMode,
    inputs: &[(String, DynTensor)],
    state: &[(&str, &DynTensor)],
) -> Result<Bindings> {
    let analysis = &plan.analysis;
    // Binding (§3 step 1).
    let shapes: Vec<Vec<usize>> = inputs
        .iter()
        .map(|(_, t)| t.shape())
        .chain(state.iter().map(|(_, t)| t.shape()))
        .collect();
    let names = inputs
        .iter()
        .map(|(n, t)| (n.as_str(), t))
        .chain(state.iter().copied());
    let mut descs = Vec::with_capacity(shapes.len());
    for ((name, t), shape) in names.zip(&shapes) {
        let dtype = ops::from_backend_dtype(t.dtype()).ok_or_else(|| {
            RuntimeError::internal(format!(
                "value `{name}` has dtype {}, which the IR doesn't know",
                t.dtype()
            ))
        })?;
        descs.push((
            name,
            TensorDesc {
                dtype,
                shape: shape.as_slice(),
            },
        ));
    }
    let (input_descs, state_descs) = descs.split_at(inputs.len());
    let bindings = analysis.bind(input_descs, state_descs)?;
    drop(descs);

    // Devices (§3 step 2).
    let values = inputs
        .iter()
        .map(|(n, t)| ("input", n.as_str(), t))
        .chain(state.iter().map(|(n, t)| ("state entry", *n, *t)));
    for (kind, name, t) in values {
        if t.device() != plan.device {
            return Err(RuntimeError::WrongDevice {
                kind,
                name: name.to_owned(),
                expected: plan.device.to_string(),
                actual: t.device().to_string(),
            });
        }
    }

    // Params (§3 step 3, §3.2).
    if let Source::Given(p) = source {
        check_given_params(plan, p)?;
    }

    // Mode (§3 step 4, §3.1, §3.2).
    if mode.is_training() {
        plan.check_training_mode(&bindings)?;
    } else if let Some((node, op)) = &plan.first_inference_only {
        let given = match source {
            Source::Given(p) => p.values().any(DynTensor::is_tracked),
            Source::Loaded(_) => false,
        };
        let tracked = given
            || inputs.iter().any(|(_, t)| t.is_tracked())
            || state.iter().any(|(_, t)| t.is_tracked());
        if tracked {
            return Err(RuntimeError::InferenceOnly {
                node: node.clone(),
                op: (*op).to_owned(),
                cause: "a call with tensors tracked by autodiff",
            });
        }
    }
    Ok(bindings)
}

/// The checks of params given by the caller (runtime.md §3.2), on metadata only: first the names
/// (a missing param, in declaration order; then an extra name, the first in sorted order), then
/// each param in declaration order: dtype, shape, device.
fn check_given_params(plan: &Plan, given: &Params) -> Result<()> {
    let err = |name: &str, problem| RuntimeError::Param {
        name: name.to_owned(),
        problem,
    };
    for (name, _) in &plan.params {
        if !given.contains_key(name) {
            return Err(err(name, ParamProblem::Missing));
        }
    }
    if given.len() != plan.params.len() {
        let mut extra: Vec<&str> = given
            .keys()
            .map(String::as_str)
            .filter(|n| !plan.params.iter().any(|(d, _)| d == n))
            .collect();
        extra.sort_unstable();
        if let Some(name) = extra.first() {
            return Err(err(name, ParamProblem::Extra));
        }
    }
    let compute = plan.compute_dtype().dtype();
    let compute_backend = ops::to_backend_dtype(compute);
    for (name, declared) in &plan.params {
        let Some(t) = given.get(name) else {
            return Err(err(name, ParamProblem::Missing));
        };
        // A `freq_factors` param is read as `f32` values whatever the compute dtype (§3.2).
        let expected = if plan.freq_params.iter().any(|(p, _)| p == name) {
            DType::F32
        } else {
            compute_backend
        };
        if t.dtype() != expected {
            return Err(err(
                name,
                ParamProblem::Dtype {
                    expected: expected.to_string(),
                    actual: t.dtype().to_string(),
                },
            ));
        }
        let shape = t.shape();
        if shape != *declared {
            return Err(err(
                name,
                ParamProblem::Shape {
                    expected: declared.clone(),
                    actual: shape,
                },
            ));
        }
        if t.device() != plan.device {
            return Err(err(
                name,
                ParamProblem::Device {
                    expected: plan.device.to_string(),
                    actual: t.device().to_string(),
                },
            ));
        }
    }
    // The values of given `freq_factors`, read once and checked as at load (§3.2, §2 step 7).
    for (name, node) in &plan.freq_params {
        if let Some(t) = given.get(name) {
            t.read_freq_factors()
                .map_err(|source| RuntimeError::FreqFactors {
                    param: name.clone(),
                    node: node.clone(),
                    source: Box::new(source),
                })?;
        }
    }
    Ok(())
}

/// The checks of a training-mode call (runtime.md §3.1), in order: the compute dtype, one use per
/// running statistic (params in declaration order), at least 2 values per channel for every
/// `nn.batch_norm` (plan order).
fn check_training(plan: &Plan, bound: &[BoundNode]) -> Result<()> {
    let analysis = &plan.analysis;
    // Check 0: no inference-only op (M3).
    if let Some((node, op)) = &plan.first_inference_only {
        return Err(RuntimeError::InferenceOnly {
            node: node.clone(),
            op: (*op).to_owned(),
            cause: "a training-mode call",
        });
    }
    if plan.compute_dtype() != ComputeDtype::F32 {
        return Err(RuntimeError::TrainingDtype {
            dtype: plan.compute_dtype().dtype(),
        });
    }
    for p in &analysis.params {
        if p.running_stat && p.uses != 1 {
            let uses: Vec<String> = p.first_uses.iter().map(ToString::to_string).collect();
            let (Some(first), Some(second)) = (uses.first(), uses.get(1)) else {
                return Err(RuntimeError::internal(format!(
                    "running statistic `{}` has {} uses, but fewer are recorded",
                    p.name, p.uses
                )));
            };
            return Err(RuntimeError::SharedRunningStat {
                param: p.name.clone(),
                uses: p.uses,
                first: first.clone(),
                second: second.clone(),
            });
        }
    }
    check_values_per_channel(&plan.program.root, &analysis.nodes, bound, "")
}

/// §3.1 check 3, in plan order. Every iteration of a body has the same shapes, so the first
/// failing iteration is iteration 0.
fn check_values_per_channel(
    block: &Block,
    infos: &[NodeInfo],
    bound: &[BoundNode],
    path: &str,
) -> Result<()> {
    for step in &block.steps {
        match (&step.kind, infos.get(step.index), bound.get(step.index)) {
            (StepKind::Op(op), Some(NodeInfo::Op(_)), Some(BoundNode::Op(b)))
                if op.op.name == "nn.batch_norm" =>
            {
                // `out` has the shape of `x`, `[N, C, …]`.
                let shape = b.outputs.first().map(Vec::as_slice).unwrap_or_default();
                let total = shape.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d));
                let values = match (total, shape.get(1)) {
                    (Some(t), Some(&c)) if c > 0 => t / c,
                    _ => {
                        return Err(RuntimeError::internal(format!(
                            "node `{path}{}`: batch_norm has the bound shape {shape:?}",
                            step.id
                        )));
                    }
                };
                if values < 2 {
                    return Err(RuntimeError::BatchNormValues {
                        node: format!("{path}{}", step.id),
                        shape: shape.to_vec(),
                        values,
                    });
                }
            }
            (StepKind::Repeat(r), Some(NodeInfo::Repeat(info)), Some(BoundNode::Repeat(b)))
                if r.count > 0 =>
            {
                let inner = format!("{path}{}[0]/", step.id);
                check_values_per_channel(&r.body, &info.nodes, &b.nodes, &inner)?;
            }
            _ => {}
        }
    }
    Ok(())
}

/// The mutable state of one call.
struct Run<'a> {
    plan: &'a Plan,
    params: Source<'a>,
    mode: RunMode,
    env: Vec<Option<DynTensor>>,
    /// The call's state, parallel to `analysis.state` (a stateless call's given values, or a
    /// session's). KV cache entries are taken from here by their node and written back.
    state: &'a mut [Option<DynTensor>],
    /// Updates of non-cache entries, applied when the call succeeds.
    state_out: Vec<Option<DynTensor>>,
    /// A session's `filled` per entry (§7.3).
    filled: Option<&'a [usize]>,
    /// `(past, past + seq)` of every KV cache entry whose node ran.
    written: Vec<Option<(usize, usize)>>,
    /// `past` values read in this call, by slot (read once per call, §3 step 5).
    past_values: HashMap<Slot, i64>,
    running_stats: Vec<(String, DynTensor)>,
    cancel: Option<&'a CancellationToken>,
    trace: Option<Vec<TraceStep>>,
    /// Path of the current scope, `layers[3]/` (empty at the root).
    path: String,
    /// Expanded params and state prefixes of the current scope, outer first.
    params_prefix: String,
    state_prefix: String,
}

impl Run<'_> {
    fn node_path(&self, id: &str) -> String {
        format!("{}{id}", self.path)
    }

    fn check_cancel(&self, before: impl FnOnce() -> String) -> Result<()> {
        match self.cancel {
            Some(token) if token.is_cancelled() => {
                Err(RuntimeError::Cancelled { before: before() })
            }
            _ => Ok(()),
        }
    }

    /// A copy of the value in `slot` (cheap: tensors share their buffer).
    fn read(&self, slot: Slot, what: &str) -> Result<DynTensor> {
        self.env
            .get(slot)
            .and_then(Clone::clone)
            .ok_or_else(|| self.dropped(slot, what))
    }

    fn operand(&mut self, o: Operand, what: &str) -> Result<DynTensor> {
        if o.take {
            self.env
                .get_mut(o.slot)
                .and_then(Option::take)
                .ok_or_else(|| self.dropped(o.slot, what))
        } else {
            self.read(o.slot, what)
        }
    }

    fn dropped(&self, slot: Slot, what: &str) -> RuntimeError {
        let name = self
            .plan
            .program
            .slots
            .get(slot)
            .map_or("?", String::as_str);
        RuntimeError::internal(format!(
            "value `{name}` is not available for {what} in scope `{}`",
            self.path
        ))
    }

    fn free(&mut self, slots: &[Slot]) {
        for &s in slots {
            if let Some(v) = self.env.get_mut(s) {
                *v = None;
            }
        }
    }

    fn record(&mut self, node: String) {
        if let Some(trace) = &mut self.trace {
            let names = &self.plan.program.slots;
            let mut live: Vec<String> = self
                .env
                .iter()
                .enumerate()
                .filter(|(_, v)| v.is_some())
                .map(|(s, _)| names[s].clone())
                .collect();
            live.sort();
            trace.push(TraceStep { node, live });
        }
    }

    fn block(&mut self, block: &Block, infos: &[NodeInfo], bound: &[BoundNode]) -> Result<()> {
        for step in &block.steps {
            self.check_cancel(|| self.node_path(&step.id))?;
            let (info, bound) = match (infos.get(step.index), bound.get(step.index)) {
                (Some(i), Some(b)) => (i, b),
                _ => {
                    return Err(RuntimeError::internal(format!(
                        "node `{}` has no analysis or binding",
                        step.id
                    )));
                }
            };
            match (&step.kind, info, bound) {
                (StepKind::Op(op), NodeInfo::Op(info), BoundNode::Op(bound)) => {
                    self.op(&step.id, op, info, bound)?;
                }
                (StepKind::Repeat(r), NodeInfo::Repeat(info), BoundNode::Repeat(bound)) => {
                    self.repeat(&step.id, r, &info.nodes, &bound.nodes)?;
                }
                _ => {
                    return Err(RuntimeError::internal(format!(
                        "node `{}` doesn't match its analysis",
                        step.id
                    )));
                }
            }
            self.free(&step.frees);
            if self.trace.is_some() {
                let node = self.node_path(&step.id);
                self.record(node);
            }
        }
        Ok(())
    }

    fn op(
        &mut self,
        id: &str,
        step: &OpStep,
        info: &polypous_ir::OpInfo,
        bound: &polypous_ir::BoundOp,
    ) -> Result<()> {
        // A `transformer.attention` node with a KV cache: its `past` (read and checked before
        // anything is written, §3 step 5) and its cache entries.
        let cache = attention_cache(step);
        let mut kv_entries = [0usize; 2];
        let mut past = None;
        if let Some(cache) = cache {
            past = Some(self.checked_past(id, step, bound)?);
            for (k, (input, _)) in cache.iter().enumerate() {
                let Some(OpInput::One(o)) = step.inputs.get(*input) else {
                    return Err(RuntimeError::internal(format!(
                        "node `{}`: a KV cache input that isn't one value",
                        self.node_path(id)
                    )));
                };
                kv_entries[k] = self.kv_entry(o.slot)?;
            }
        }
        let mut inputs = Vec::with_capacity(step.inputs.len());
        for input in &step.inputs {
            inputs.push(match input {
                OpInput::Absent => None,
                OpInput::One(o) if self.plan.kv.reads.contains_key(&o.slot) => {
                    // The cache moves into the node: no other reference is kept, so the backend
                    // writes in place (runtime.md §7.2).
                    let k = self.kv_entry(o.slot)?;
                    let t = self
                        .state
                        .get_mut(k)
                        .and_then(Option::take)
                        .ok_or_else(|| {
                            RuntimeError::internal(format!(
                                "node `{}`: KV cache entry {k} has no value",
                                self.node_path(id)
                            ))
                        })?;
                    Some(Arg::One(Box::new(t)))
                }
                OpInput::One(o) => Some(Arg::One(Box::new(self.operand(*o, id)?))),
                OpInput::Many(list) => {
                    let mut ts = Vec::with_capacity(list.len());
                    for o in list {
                        ts.push(self.operand(*o, id)?);
                    }
                    Some(Arg::Many(ts))
                }
            });
        }
        let mut params = Vec::with_capacity(step.params.len());
        for name in &step.params {
            params.push(match name {
                None => None,
                Some(local) => {
                    let full = format!("{}{local}", self.params_prefix);
                    let t = match self.params {
                        Source::Loaded(p) => p.get(&full).map(|v| match v {
                            ParamValue::Float(t) => ParamArg::Float(t.clone()),
                            ParamValue::Quant(q) => ParamArg::Quant(Arc::clone(q)),
                        }),
                        Source::Given(p) => {
                            p.get(&full).map(|t| ParamArg::Float(Box::new(t.clone())))
                        }
                    };
                    let t = t.ok_or_else(|| {
                        RuntimeError::internal(format!(
                            "node `{}`: param `{full}` is not loaded",
                            self.node_path(id)
                        ))
                    })?;
                    Some(t)
                }
            });
        }
        let node_path = self.node_path(id);
        let op_mode = match self.mode {
            RunMode::Inference => OpMode::Inference,
            RunMode::Training { seed, step } => OpMode::Training {
                seed,
                step,
                node_path: &node_path,
            },
        };
        let mut running = None;
        let ctx = OpCtx {
            device: self.plan.device,
            compute: ops::to_backend_dtype(self.plan.compute_dtype().dtype()),
            mode: op_mode,
            past: past.map(|(p, _)| p as i64),
        };
        let outputs =
            ops::run_op(info, bound, inputs, params, ctx, &mut running).map_err(|failure| {
                match failure {
                    OpFailure::Tensor(source) => RuntimeError::Node {
                        node: self.node_path(id),
                        op: step.op.name.to_owned(),
                        source,
                    },
                    OpFailure::Quant(source) => RuntimeError::QuantNode {
                        node: self.node_path(id),
                        op: step.op.name.to_owned(),
                        source,
                    },
                    OpFailure::Internal(message) => {
                        RuntimeError::internal(format!("node `{}`: {message}", self.node_path(id)))
                    }
                }
            })?;
        if outputs.len() != step.outputs.len() {
            return Err(RuntimeError::internal(format!(
                "node `{}` returned {} outputs, expected {}",
                self.node_path(id),
                outputs.len(),
                step.outputs.len()
            )));
        }
        for (port, (slot, t)) in step.outputs.iter().zip(outputs).enumerate() {
            if self.plan.kv.ports.contains(slot) {
                // The cache port goes back into the call's state (ports 1 and 2: `k_cache`,
                // `v_cache`).
                let (Some(&k), Some(range)) = (kv_entries.get(port.wrapping_sub(1)), past) else {
                    return Err(RuntimeError::internal(format!(
                        "node `{}`: an unexpected KV cache port {port}",
                        self.node_path(id)
                    )));
                };
                self.state[k] = Some(t);
                self.written[k] = Some(range);
            } else {
                self.env[*slot] = Some(t);
            }
        }
        if let Some((mean, var)) = running {
            // `nn.batch_norm`'s params in catalog order: running_mean, running_var, …
            let name = |k: usize| -> Result<String> {
                match step.params.get(k) {
                    Some(Some(local)) => Ok(format!("{}{local}", self.params_prefix)),
                    _ => Err(RuntimeError::internal(format!(
                        "node `{}` returned running statistics but has no param {k}",
                        self.node_path(id)
                    ))),
                }
            };
            let (mean_name, var_name) = (name(0)?, name(1)?);
            self.running_stats.push((mean_name, mean));
            self.running_stats.push((var_name, var));
        }
        Ok(())
    }

    /// The expanded state entry a KV cache slot reads, in the current scope.
    fn kv_entry(&self, slot: Slot) -> Result<usize> {
        match self.plan.kv.reads.get(&slot) {
            Some(KvRef::Root(i)) => Ok(*i),
            Some(KvRef::Body(local)) => {
                let name = format!("{}{local}", self.state_prefix);
                self.plan.state_index.get(&name).copied().ok_or_else(|| {
                    RuntimeError::internal(format!("state entry `{name}` is unknown"))
                })
            }
            None => Err(RuntimeError::internal(format!(
                "slot {slot} is not a KV cache entry"
            ))),
        }
    }

    /// The `past` value of an attention step with a cache: read once per call (§3 step 5), from
    /// the value in `slot`.
    fn past_value(&mut self, id: &str, slot: Slot) -> Result<i64> {
        if let Some(&v) = self.past_values.get(&slot) {
            return Ok(v);
        }
        let t = self.read(slot, id)?;
        let v = t.read_past().map_err(|source| RuntimeError::Node {
            node: self.node_path(id),
            op: "transformer.attention".to_owned(),
            source,
        })?;
        self.past_values.insert(slot, v);
        Ok(v)
    }

    /// `past` of an attention step, checked against its `seq`, `max_ctx` and, on a session,
    /// `filled` of its cache entries (§3 step 5, §7.3). Returns `(past, past + seq)`.
    fn checked_past(
        &mut self,
        id: &str,
        step: &OpStep,
        bound: &polypous_ir::BoundOp,
    ) -> Result<(usize, usize)> {
        let Some(cache) = attention_cache(step) else {
            return Err(RuntimeError::internal("a past check without a cache"));
        };
        let past_slot = step
            .op
            .inputs
            .iter()
            .position(|i| i.name == "past")
            .and_then(|k| match step.inputs.get(k) {
                Some(OpInput::One(o)) => Some(o.slot),
                _ => None,
            })
            .ok_or_else(|| {
                RuntimeError::internal(format!(
                    "node `{}`: a KV cache without `past`",
                    self.node_path(id)
                ))
            })?;
        let past = self.past_value(id, past_slot)?;
        // `out` is [batch, n_heads, seq, v_dim]; the `k_cache` port has the cache's shape.
        let seq = bound.outputs.first().and_then(|s| s.get(2)).copied();
        let max_ctx = bound.outputs.get(1).and_then(|s| s.get(2)).copied();
        let (Some(seq), Some(max_ctx)) = (seq, max_ctx) else {
            return Err(RuntimeError::internal(format!(
                "node `{}`: no bound shapes for the attention ports",
                self.node_path(id)
            )));
        };
        let filled = match self.filled {
            Some(filled) => {
                let mut min = usize::MAX;
                for (input, _) in cache {
                    if let Some(OpInput::One(o)) = step.inputs.get(input) {
                        let k = self.kv_entry(o.slot)?;
                        min = min.min(filled.get(k).copied().unwrap_or(0));
                    }
                }
                Some(min)
            }
            None => None,
        };
        let fits = usize::try_from(past).ok().filter(|&p| {
            p.checked_add(seq).is_some_and(|end| end <= max_ctx) && filled.is_none_or(|f| p <= f)
        });
        match fits {
            Some(p) => Ok((p, p + seq)),
            None => Err(RuntimeError::PastOutOfRange {
                node: self.node_path(id),
                past,
                seq,
                max_ctx,
                filled,
            }),
        }
    }

    /// §3 step 5: every attention node with a cache whose `past` is a graph input, in plan order
    /// (iterations in order), before the first node runs.
    fn check_past(&mut self, block: &Block, infos: &[NodeInfo], bound: &[BoundNode]) -> Result<()> {
        for step in &block.steps {
            match (&step.kind, infos.get(step.index), bound.get(step.index)) {
                (StepKind::Op(op), _, Some(BoundNode::Op(b))) => {
                    let Some(k) = op.op.inputs.iter().position(|i| i.name == "past") else {
                        continue;
                    };
                    if attention_cache(op).is_none() {
                        continue;
                    }
                    let Some(OpInput::One(o)) = op.inputs.get(k) else {
                        continue;
                    };
                    if self.plan.program.inputs.contains(&o.slot) {
                        self.checked_past(&step.id, op, b)?;
                    }
                }
                (StepKind::Repeat(r), Some(NodeInfo::Repeat(info)), Some(BoundNode::Repeat(b))) => {
                    let (path, prefix) = (self.path.len(), self.state_prefix.len());
                    for i in 0..r.count {
                        self.path.truncate(path);
                        self.path.push_str(&format!("{}[{i}]/", step.id));
                        self.state_prefix.truncate(prefix);
                        self.state_prefix
                            .push_str(&expand_prefix(&r.state_prefix, i));
                        let result = self.check_past(&r.body, &info.nodes, &b.nodes);
                        if result.is_err() {
                            self.path.truncate(path);
                            self.state_prefix.truncate(prefix);
                            return result;
                        }
                    }
                    self.path.truncate(path);
                    self.state_prefix.truncate(prefix);
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn repeat(
        &mut self,
        id: &str,
        r: &RepeatStep,
        infos: &[NodeInfo],
        bound: &[BoundNode],
    ) -> Result<()> {
        let mut carry = self.repeat_init(id, r)?;
        let prefixes = (
            self.path.len(),
            self.params_prefix.len(),
            self.state_prefix.len(),
        );
        // Only `block` is called from the loop itself; the work before and after the body is in
        // `#[inline(never)]` methods. `block` → `repeat` → this closure → `block` recurses once
        // per nesting level (up to 8, graph-ir.md §4.3), and a debug build gives every temporary
        // its own stack slot: inline, they made this closure's frame about 20 KB with `vulkan`
        // (#114).
        let result = (|| -> Result<()> {
            for i in 0..r.count {
                self.repeat_enter(id, r, i, &mut carry, prefixes)?;
                self.block(&r.body, infos, bound)?;
                self.repeat_leave(r, &mut carry)?;
            }
            Ok(())
        })();
        let (path, params_prefix, state_prefix) = prefixes;
        self.path.truncate(path);
        self.params_prefix.truncate(params_prefix);
        self.state_prefix.truncate(state_prefix);
        result?;
        self.repeat_finish(r, carry);
        Ok(())
    }

    /// The initial carry values of a `repeat`.
    // #114: own frame, see `repeat`.
    #[inline(never)]
    fn repeat_init(&mut self, id: &str, r: &RepeatStep) -> Result<Vec<DynTensor>> {
        let mut carry: Vec<DynTensor> = Vec::with_capacity(r.carry.len());
        for c in &r.carry {
            carry.push(self.operand(c.init, id)?);
        }
        Ok(carry)
    }

    /// Starts iteration `i` of a `repeat`: node path and prefixes, carry and body state into
    /// their slots. `prefixes` are the lengths of the path and prefixes outside the `repeat`.
    // #114: own frame, see `repeat`.
    #[inline(never)]
    fn repeat_enter(
        &mut self,
        id: &str,
        r: &RepeatStep,
        i: u64,
        carry: &mut Vec<DynTensor>,
        (path, params_prefix, state_prefix): (usize, usize, usize),
    ) -> Result<()> {
        self.path.truncate(path);
        self.path.push_str(&format!("{id}[{i}]"));
        self.check_cancel(|| self.path.clone())?;
        self.path.push('/');
        self.params_prefix.truncate(params_prefix);
        self.params_prefix
            .push_str(&expand_prefix(&r.params_prefix, i));
        self.state_prefix.truncate(state_prefix);
        self.state_prefix
            .push_str(&expand_prefix(&r.state_prefix, i));

        for (c, value) in r.carry.iter().zip(carry.drain(..)) {
            self.env[c.slot] = Some(value);
        }
        for (local, slot) in &r.state {
            if self.plan.kv.reads.contains_key(slot) {
                // Taken by its attention node (`op`).
                continue;
            }
            let name = format!("{}{local}", self.state_prefix);
            let value = self
                .plan
                .state_index
                .get(&name)
                .and_then(|&k| self.state.get(k).cloned().flatten())
                .ok_or_else(|| {
                    RuntimeError::internal(format!("state entry `{name}` has no value"))
                })?;
            self.env[*slot] = Some(value);
        }
        self.free(&r.body.frees_at_start);
        Ok(())
    }

    /// Ends an iteration of a `repeat`: the carry out of the body, the state updates.
    // #114: own frame, see `repeat`.
    #[inline(never)]
    fn repeat_leave(&mut self, r: &RepeatStep, carry: &mut Vec<DynTensor>) -> Result<()> {
        for c in &r.carry {
            carry.push(self.read(c.carry_out, "carry_out")?);
        }
        for (local, slot) in &r.state_updates {
            if self.plan.kv.ports.contains(slot) {
                // Written back by its attention node (`op`).
                continue;
            }
            let name = format!("{}{local}", self.state_prefix);
            let value = self.read(*slot, "a state update")?;
            let k = *self.plan.state_index.get(&name).ok_or_else(|| {
                RuntimeError::internal(format!("state entry `{name}` is unknown"))
            })?;
            self.state_out[k] = Some(value);
        }
        // Every value the body owns, intermediates of nested bodies included, is dropped at the
        // end of the iteration.
        self.free(&r.body.owned);
        Ok(())
    }

    /// The final carry values of a `repeat`, into its output ports.
    // #114: own frame, see `repeat`.
    #[inline(never)]
    fn repeat_finish(&mut self, r: &RepeatStep, carry: Vec<DynTensor>) {
        for (c, value) in r.carry.iter().zip(carry) {
            self.env[c.port] = Some(value);
        }
    }
}
