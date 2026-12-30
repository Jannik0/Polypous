//! Errors of the runtime (`docs/specs/runtime.md` §5).

use polypous_backend::TensorError;
use polypous_formats::gguf;
use polypous_formats::safetensors::{Error as FormatError, ErrorKind as FormatErrorKind};
use polypous_ir::{BindError, Dtype, ValidationReport};
use polypous_quant::{Error as QuantError, QuantErrorKind};

/// The category of a [`RuntimeError`]: the `polypous::ErrorKind` it maps to at the facade
/// (`docs/specs/public-api.md` §2 rule 7, runtime.md §5).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ErrorKind {
    /// Inputs, state values or weights don't fit the graph, or an index is out of range.
    InvalidInput,
    /// The graph failed validation.
    InvalidGraph,
    /// The weight file uses a storage format this version doesn't support.
    UnsupportedModel,
    /// The device doesn't support a dtype or an operation of the graph.
    UnsupportedOperation,
    /// Reading the weight file failed.
    Io,
    /// A weight or an op's output doesn't fit in the device's largest buffer, or memory ran out
    /// (runtime.md §2 step 4, §5).
    OutOfMemory,
    /// The device can't be used.
    BackendUnavailable,
    /// The backend failed while running.
    Backend,
    /// The call was cancelled through its [`CancellationToken`](crate::CancellationToken).
    Cancelled,
    /// A broken invariant: a bug in Polypous.
    Internal,
}

/// What is wrong with a weight tensor (runtime.md §2). Always reported with the tensor's name in
/// [`RuntimeError::Weight`].
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum WeightProblem {
    /// The graph declares the param, the file has no tensor of that name.
    #[error("the graph declares this param, but the weight file has no tensor of that name")]
    Missing,
    /// The file has a tensor that the graph doesn't declare as a param.
    #[error("the weight file has this tensor, but the graph declares no param of that name")]
    Extra,
    /// The tensor is not a float tensor (`WeightDtype`, runtime.md §2 step 2).
    #[error("stored as {stored}, but params are float or quantized tensors")]
    NotFloat {
        /// The stored dtype, as the file names it.
        stored: String,
    },
    /// The tensor is a float or quantized tensor in a storage format this version can't load
    /// (`UnsupportedWeightDtype`, runtime.md §2 step 2).
    #[error(
        "stored as {stored}; this version loads params stored as F32, F16, BF16, a native quantized format (Q8_0, Q4_K, Q5_K, Q6_K) or a GGUF type with a dequantize-on-load fallback"
    )]
    UnsupportedStorage {
        /// The stored dtype, as the file names it.
        stored: String,
    },
    /// A quantized tensor whose row length (last dim) isn't a multiple of its format's block
    /// size (runtime.md §2 step 3).
    #[error(
        "stored as {format} with row length {row_len}, which is not a multiple of the block size {block_size}"
    )]
    RowLength {
        /// The format (`Q4_K`).
        format: String,
        /// The row length.
        row_len: usize,
        /// The format's block size.
        block_size: usize,
    },
    /// The weight map names a tensor that its file doesn't hold, or describes it differently
    /// from the file (storage dtype, a byte range outside the tensor's data): a malformed map.
    #[error("the weight map doesn't fit the file {file}: {reason}")]
    NotInFile {
        /// The file, as the map names it.
        file: String,
        /// What doesn't fit.
        reason: String,
    },
    /// The tensor (or one row chunk of a quantized tensor) is not strictly below the device's
    /// largest buffer (`WeightTooLarge`, runtime.md §2 step 4).
    #[error(
        "{what} of {bytes} bytes is not strictly below the largest buffer of device {device} ({limit} bytes)"
    )]
    TooLarge {
        /// `the tensor`, `one row`, `its f32 staging tensor`.
        what: &'static str,
        /// The size in bytes.
        bytes: u64,
        /// The device's largest buffer.
        limit: usize,
        /// The device, as its id text.
        device: String,
    },
    /// The stored shape differs from the declared one.
    #[error("stored with shape {stored:?}, but the graph declares {declared:?}")]
    Shape {
        /// The declared shape.
        declared: Vec<usize>,
        /// The stored shape.
        stored: Vec<usize>,
    },
    /// The tensor's size doesn't fit the address space, or its byte range doesn't match its
    /// shape and dtype.
    #[error("{reason}")]
    Size {
        /// What is wrong.
        reason: String,
    },
    /// No host memory for the tensor.
    #[error("could not allocate {bytes} bytes of host memory for it")]
    Allocation {
        /// The requested size.
        bytes: usize,
    },
}

/// What is wrong with a param given by the caller (runtime.md §3.2). Always reported with the
/// param's name in [`RuntimeError::Param`].
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum ParamProblem {
    /// The graph declares the param, the given params don't hold it.
    #[error("the graph declares this param, but the call's params don't hold it")]
    Missing,
    /// The given params hold a name that the graph doesn't declare.
    #[error("the call's params hold this name, but the graph declares no param of that name")]
    Extra,
    /// The tensor's dtype is not the compute dtype.
    #[error("has dtype {actual}, but params have the compute dtype {expected}")]
    Dtype {
        /// The compute dtype.
        expected: String,
        /// The given tensor's dtype.
        actual: String,
    },
    /// The tensor's shape differs from the declared one.
    #[error("has shape {actual:?}, but the graph declares {expected:?}")]
    Shape {
        /// The declared shape.
        expected: Vec<usize>,
        /// The given shape.
        actual: Vec<usize>,
    },
    /// The tensor lives on another device than the plan's.
    #[error("is on device {actual}, but the model runs on {expected}")]
    Device {
        /// The plan's device.
        expected: String,
        /// The tensor's device.
        actual: String,
    },
}

/// What is wrong with a session or a call on it (runtime.md §7). Always reported in
/// [`RuntimeError::Session`].
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum SessionProblem {
    /// A symbol of the state shapes has no value (§7.1).
    #[error("symbol `{symbol}` appears in a state shape, but the session gives it no value")]
    MissingSymbol {
        /// The symbol.
        symbol: String,
    },
    /// A value for a symbol that appears in no state shape (§7.1).
    #[error("symbol `{symbol}` appears in no state shape of the graph")]
    ExtraSymbol {
        /// The symbol.
        symbol: String,
    },
    /// A symbol's value is outside its `min`/`max` (§7.1).
    #[error("symbol `{symbol}` is {value}, outside its range {min}..={}", max.map_or("".into(), |m| m.to_string()))]
    SymbolRange {
        /// The symbol.
        symbol: String,
        /// The given value.
        value: u64,
        /// Its `min`.
        min: i64,
        /// Its `max`, if declared.
        max: Option<i64>,
    },
    /// A state entry's shape doesn't evaluate to dims ≥ 1 with an element count that fits (§7.1).
    #[error("state entry `{entry}`: {reason}")]
    StateShape {
        /// The expanded entry name.
        entry: String,
        /// What is wrong.
        reason: String,
    },
    /// A state entry is not strictly below the device's largest buffer (§7.1).
    #[error(
        "state entry `{entry}` of {bytes} bytes is not strictly below the largest buffer of device {device} ({limit} bytes)"
    )]
    StateTooLarge {
        /// The expanded entry name.
        entry: String,
        /// Its size in bytes.
        bytes: u64,
        /// The device's largest buffer.
        limit: usize,
        /// The device, as its id text.
        device: String,
    },
    /// Allocating a state entry failed (§7.1, §7.5).
    #[error("allocating state entry `{entry}` failed: {reason}")]
    StateAllocation {
        /// The expanded entry name.
        entry: String,
        /// The backend's error.
        reason: String,
    },
    /// The device failed while allocating a state entry, with an error that is not out of
    /// memory (§5, "Device out of memory"): `Backend`.
    #[error("the device failed while allocating state entry `{entry}`: {reason}")]
    StateDevice {
        /// The expanded entry name.
        entry: String,
        /// The backend's message.
        reason: String,
    },
    /// A call on a session gives a value for a state entry (§7.2).
    #[error("`{entry}` is a state entry: a call on a session gives the graph inputs only")]
    StateGiven {
        /// The entry name.
        entry: String,
    },
    /// A training-mode call on a session (§7.2): sessions are inference only in M3.
    #[error("a call on a session runs in inference mode")]
    TrainingMode,
    /// A call on a session after a device error, before `reset` (§7.4).
    #[error("the session needs a reset after an earlier {kind:?} error")]
    NeedsReset {
        /// The kind of the error that left the session's buffers untrusted.
        kind: ErrorKind,
    },
    /// `truncate` on a graph with state that isn't a KV cache (§7.5).
    #[error(
        "state entry `{entry}` is not a KV cache: its value has no prefix, so the session can't be truncated"
    )]
    NotTruncatable {
        /// The first such entry.
        entry: String,
    },
}

/// An error of the runtime (runtime.md §5). [`RuntimeError::kind`] gives its category.
///
/// Errors raised while running a node carry the node path (`layers[3]/attn`, runtime.md §5). The
/// sources of backend, binding and file errors are kept as values ([`std::error::Error::source`]).
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum RuntimeError {
    /// The graph failed validation.
    #[error("the graph is not valid:\n{0}")]
    InvalidGraph(ValidationReport),

    /// The device doesn't support a dtype of the graph (graph-ir.md §2.2). Nothing has run.
    #[error("{what} has dtype {dtype}, which device {device} doesn't support")]
    UnsupportedDtype {
        /// The value: `compute dtype`, `input \`x\``, `state entry \`k\``, or
        /// `node \`layers/attn\` (nn.linear) output \`out\``.
        what: String,
        /// The node path, if the value is a node output.
        node: Option<String>,
        /// The op of that node.
        op: Option<String>,
        /// The dtype.
        dtype: Dtype,
        /// The device, as its id text.
        device: String,
    },

    /// The device can't be used: its backend is not compiled in, or it doesn't exist.
    #[error("device {device} is not available")]
    DeviceUnavailable {
        /// The device, as its id text.
        device: String,
        /// The backend's error.
        #[source]
        source: TensorError,
    },

    /// The weight file can't be opened or read: I/O, a malformed or truncated file or index.
    #[error("cannot read the weight file: {source}")]
    WeightFile {
        /// The reader's error (it names the file, and the tensor where known).
        #[source]
        source: FormatError,
    },

    /// A weight tensor doesn't fit the graph (runtime.md §2).
    #[error("weight `{tensor}`: {problem}")]
    Weight {
        /// The tensor (param) name.
        tensor: String,
        /// What is wrong.
        problem: WeightProblem,
    },

    /// Uploading or casting a weight tensor failed.
    #[error("weight `{tensor}`: upload to the device failed: {source}")]
    WeightUpload {
        /// The tensor (param) name.
        tensor: String,
        /// The backend's error.
        #[source]
        source: TensorError,
    },

    /// A GGUF file of a weight map can't be opened or read (formats.md §2.5): its kind maps as
    /// [`gguf_error_kind`] says.
    #[error("cannot read the GGUF file: {source}")]
    GgufFile {
        /// The reader's error (it names the file, and the key or tensor where known).
        #[source]
        source: gguf::Error,
    },

    /// Building, dequantizing or uploading a quantized weight failed (quantization.md §3).
    #[error("weight `{tensor}`: {source}")]
    WeightQuant {
        /// The tensor (param) name.
        tensor: String,
        /// The quantization error.
        #[source]
        source: QuantError,
    },

    /// A host transform of the weight map failed on the tensor's values (polyp-format.md §10.4):
    /// the map doesn't fit the tensor.
    #[error("weight `{tensor}`: its host transform failed: {reason}")]
    HostTransform {
        /// The tensor (param) name.
        tensor: String,
        /// Why.
        reason: String,
    },

    /// A `transformer.rope` `freq_factors` param whose stored values are not all finite and
    /// `> 0` (runtime.md §2 step 7). Nothing of it was uploaded.
    #[error("weight `{param}` (freq_factors of node `{node}`): {source}")]
    FreqFactors {
        /// The param name.
        param: String,
        /// A node path using it.
        node: String,
        /// The backend's check (`InvalidValue` names the first bad index). Boxed to keep
        /// `RuntimeError` small.
        #[source]
        source: Box<TensorError>,
    },

    /// Loading the weights was cancelled before param `before` (runtime.md §2 step 8). Every
    /// tensor uploaded so far was freed.
    #[error("loading the weights was cancelled before param `{before}`")]
    LoadCancelled {
        /// The param that wasn't loaded.
        before: String,
    },

    /// The call's inputs or state values don't fit the graph (graph-ir.md §2.3.4).
    #[error("{0}")]
    Bind(#[from] BindError),

    /// An input or state value lives on another device than the plan's.
    #[error("{kind} `{name}` is on device {actual}, but the model runs on {expected}")]
    WrongDevice {
        /// `input` or `state entry`.
        kind: &'static str,
        /// Its name.
        name: String,
        /// The plan's device.
        expected: String,
        /// The value's device.
        actual: String,
    },

    /// A param given by the caller doesn't fit the graph (runtime.md §3.2). Nothing has run.
    #[error("param `{name}` {problem}")]
    Param {
        /// The param name.
        name: String,
        /// What is wrong.
        problem: ParamProblem,
    },

    /// A training-mode call on a plan whose compute dtype isn't `f32` (runtime.md §3.1 check 1).
    #[error(
        "training mode requires the compute dtype f32 in this version, but the model's compute dtype is {dtype}"
    )]
    TrainingDtype {
        /// The plan's compute dtype.
        dtype: Dtype,
    },

    /// A training-mode call on a graph where a `batch_norm` running statistic has more than one
    /// use (runtime.md §3.1 check 2).
    #[error(
        "training mode: running statistic `{param}` has {uses} uses, but needs exactly one: {first} and {second}"
    )]
    SharedRunningStat {
        /// The param name.
        param: String,
        /// Its number of uses after expanding repeats.
        uses: u64,
        /// One use: `node \`bn1\` (nn.batch_norm) as \`running_mean\``.
        first: String,
        /// Another use.
        second: String,
    },

    /// A training-mode `nn.batch_norm` with fewer than 2 values per channel (runtime.md §3.1
    /// check 3). Nothing has run.
    #[error(
        "node `{node}` (nn.batch_norm): training mode needs at least 2 values per channel, but `x` {shape:?} has {values}"
    )]
    BatchNormValues {
        /// The node path.
        node: String,
        /// The bound shape of `x`.
        shape: Vec<usize>,
        /// Values per channel.
        values: usize,
    },

    /// The call was cancelled before `before` ran (runtime.md §4).
    #[error("cancelled before node `{before}`")]
    Cancelled {
        /// The node path (for a repeat iteration: `layers[3]`) that didn't run.
        before: String,
    },

    /// An op failed while running a node.
    #[error("node `{node}` ({op}): {source}")]
    Node {
        /// The node path, `layers[3]/attn`.
        node: String,
        /// The op, `nn.linear`.
        op: String,
        /// The backend's error.
        #[source]
        source: TensorError,
    },

    /// A quantized op (`qmatvec`, `qmatmul`, `qget_rows`; quantization.md §4) failed while
    /// running an `nn.linear` or `nn.embedding` node with a quantized weight.
    #[error("node `{node}` ({op}): {source}")]
    QuantNode {
        /// The node path.
        node: String,
        /// The op, `nn.linear` or `nn.embedding`.
        op: String,
        /// The quantization error.
        #[source]
        source: QuantError,
    },

    /// An inference-only op (graph-ir.md §3.1.11) in a training-mode call (runtime.md §3.1
    /// check 0) or in a call with tracked tensors (§3.2). Nothing has run.
    #[error("node `{node}` ({op}) is inference only, but this is {cause}")]
    InferenceOnly {
        /// The first such node path in plan order.
        node: String,
        /// The op.
        op: String,
        /// `a training-mode call` or `a call with tensors tracked by autodiff`.
        cause: &'static str,
    },

    /// A `transformer.attention` `past` out of range (runtime.md §3 step 5, §7.3): negative,
    /// `past + seq > max_ctx`, or on a session `past > filled`. Nothing was written.
    #[error(
        "node `{node}` (transformer.attention): past {past} with seq {seq} doesn't fit the cache (max_ctx {max_ctx}{})",
        filled.map_or(String::new(), |f| format!(", filled {f}"))
    )]
    PastOutOfRange {
        /// The node path.
        node: String,
        /// The value of `past`.
        past: i64,
        /// The node's `seq`.
        seq: usize,
        /// The cache's `max_ctx`.
        max_ctx: usize,
        /// On a session: the smaller `filled` of the node's two cache entries.
        filled: Option<usize>,
    },

    /// A session problem (runtime.md §7).
    #[error("{problem}")]
    Session {
        /// What is wrong.
        problem: SessionProblem,
    },

    /// A broken invariant: a bug in Polypous, never caused by a graph, file or input alone.
    #[error("internal error: {message}")]
    Internal {
        /// What went wrong.
        message: String,
    },
}

impl RuntimeError {
    /// The error's category (runtime.md §5).
    pub fn kind(&self) -> ErrorKind {
        match self {
            RuntimeError::InvalidGraph(_) => ErrorKind::InvalidGraph,
            RuntimeError::UnsupportedDtype { .. } => ErrorKind::UnsupportedOperation,
            RuntimeError::DeviceUnavailable { .. } => ErrorKind::BackendUnavailable,
            RuntimeError::WeightFile { source } => match source.kind() {
                FormatErrorKind::Io(_) => ErrorKind::Io,
                _ => ErrorKind::InvalidInput,
            },
            RuntimeError::Weight { problem, .. } => match problem {
                WeightProblem::UnsupportedStorage { .. } => ErrorKind::UnsupportedModel,
                WeightProblem::TooLarge { .. } | WeightProblem::Allocation { .. } => {
                    ErrorKind::OutOfMemory
                }
                _ => ErrorKind::InvalidInput,
            },
            RuntimeError::WeightUpload { source, .. } => tensor_error_kind(source),
            RuntimeError::GgufFile { source } => gguf_error_kind(source),
            RuntimeError::WeightQuant { source, .. } | RuntimeError::QuantNode { source, .. } => {
                quant_error_kind(source)
            }
            RuntimeError::HostTransform { .. } => ErrorKind::InvalidInput,
            RuntimeError::FreqFactors { source, .. } => match source.as_ref() {
                TensorError::InvalidValue { .. } => ErrorKind::InvalidInput,
                other => tensor_error_kind(other),
            },
            RuntimeError::LoadCancelled { .. } => ErrorKind::Cancelled,
            RuntimeError::InferenceOnly { .. } => ErrorKind::UnsupportedOperation,
            RuntimeError::PastOutOfRange { .. } => ErrorKind::InvalidInput,
            RuntimeError::Session { problem } => match problem {
                SessionProblem::StateTooLarge { .. } | SessionProblem::StateAllocation { .. } => {
                    ErrorKind::OutOfMemory
                }
                SessionProblem::NotTruncatable { .. } => ErrorKind::UnsupportedOperation,
                SessionProblem::StateDevice { .. } => ErrorKind::Backend,
                _ => ErrorKind::InvalidInput,
            },
            RuntimeError::Bind(BindError::Unbound { .. }) => ErrorKind::Internal,
            RuntimeError::Bind(_)
            | RuntimeError::WrongDevice { .. }
            | RuntimeError::Param { .. }
            | RuntimeError::BatchNormValues { .. } => ErrorKind::InvalidInput,
            RuntimeError::TrainingDtype { .. } | RuntimeError::SharedRunningStat { .. } => {
                ErrorKind::UnsupportedOperation
            }
            RuntimeError::Cancelled { .. } => ErrorKind::Cancelled,
            RuntimeError::Node { source, .. } => tensor_error_kind(source),
            RuntimeError::Internal { .. } => ErrorKind::Internal,
        }
    }

    /// The node path, for errors raised by or before a node.
    pub fn node(&self) -> Option<&str> {
        match self {
            RuntimeError::UnsupportedDtype { node, .. } => node.as_deref(),
            RuntimeError::Cancelled { before } => Some(before),
            RuntimeError::Node { node, .. }
            | RuntimeError::InferenceOnly { node, .. }
            | RuntimeError::PastOutOfRange { node, .. }
            | RuntimeError::QuantNode { node, .. }
            | RuntimeError::FreqFactors { node, .. }
            | RuntimeError::BatchNormValues { node, .. } => Some(node),
            _ => None,
        }
    }

    pub(crate) fn internal(message: impl Into<String>) -> Self {
        RuntimeError::Internal {
            message: message.into(),
        }
    }
}

/// The kind of a GGUF reader error (formats.md §2.5, public-api.md §1.5's error table): `Io` is
/// `Io`; a file Polypous doesn't support rather than a broken one (`UnsupportedVersion`,
/// `BigEndian`, `UnknownGgmlType`, `SplitFile`) is `UnsupportedModel`; every other kind is
/// `InvalidInput`. The error keeps the file, key and tensor as context.
pub fn gguf_error_kind(err: &gguf::Error) -> ErrorKind {
    match err.kind() {
        gguf::ErrorKind::Io(_) => ErrorKind::Io,
        gguf::ErrorKind::UnsupportedVersion { .. }
        | gguf::ErrorKind::BigEndian { .. }
        | gguf::ErrorKind::UnknownGgmlType { .. }
        | gguf::ErrorKind::SplitFile { .. } => ErrorKind::UnsupportedModel,
        _ => ErrorKind::InvalidInput,
    }
}

/// The kind of a quantization error (quantization.md §3, "Errors"; runtime.md §5). The runtime's
/// own checks run first, so a shape, dtype or device mismatch here is a bug.
fn quant_error_kind(err: &QuantError) -> ErrorKind {
    match err.kind() {
        QuantErrorKind::InvalidShape
        | QuantErrorKind::LayoutMismatch
        | QuantErrorKind::SizeOverflow
        | QuantErrorKind::IndexOutOfRange => ErrorKind::InvalidInput,
        QuantErrorKind::RowTooLarge
        | QuantErrorKind::OutputTooLarge
        | QuantErrorKind::AllocationFailed => ErrorKind::OutOfMemory,
        QuantErrorKind::Backend => match err.backend_error() {
            Some(source) => tensor_error_kind(source),
            None => ErrorKind::Backend,
        },
        _ => ErrorKind::Internal,
    }
}

/// The kind of a backend error raised by a node (runtime.md §5). After binding, shape and dtype
/// errors can't happen; if one does, it is a bug.
fn tensor_error_kind(err: &TensorError) -> ErrorKind {
    match err {
        TensorError::IndexOutOfRange { .. } | TensorError::InvalidValue { .. } => {
            ErrorKind::InvalidInput
        }
        TensorError::UnsupportedDType { .. }
        | TensorError::UnsupportedOperation { .. }
        | TensorError::InferenceOnly { .. } => ErrorKind::UnsupportedOperation,
        TensorError::DeviceUnavailable { .. } => ErrorKind::BackendUnavailable,
        TensorError::Backend { .. }
        | TensorError::DeviceNotResponding { .. }
        | TensorError::DeviceFailed { .. } => ErrorKind::Backend,
        TensorError::OutOfMemory { .. } => ErrorKind::OutOfMemory,
        _ => ErrorKind::Internal,
    }
}

/// Result type of the runtime.
pub type Result<T, E = RuntimeError> = std::result::Result<T, E>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kinds() {
        let node = |source| RuntimeError::Node {
            node: "layers[1]/emb".into(),
            op: "nn.embedding".into(),
            source,
        };
        let oob = node(TensorError::IndexOutOfRange {
            op: "embedding",
            index: 9,
            size: 4,
        });
        assert_eq!(oob.kind(), ErrorKind::InvalidInput);
        assert_eq!(oob.node(), Some("layers[1]/emb"));
        assert!(oob.to_string().contains("layers[1]/emb"));
        assert!(std::error::Error::source(&oob).is_some());
        let shape = node(TensorError::UnsupportedRank { rank: 7 });
        assert_eq!(shape.kind(), ErrorKind::Internal);
        let missing = RuntimeError::Weight {
            tensor: "fc.weight".into(),
            problem: WeightProblem::Missing,
        };
        assert_eq!(missing.kind(), ErrorKind::InvalidInput);
        assert!(missing.to_string().contains("fc.weight"));
        let f64 = RuntimeError::Weight {
            tensor: "w".into(),
            problem: WeightProblem::UnsupportedStorage {
                stored: "F64".into(),
            },
        };
        assert_eq!(f64.kind(), ErrorKind::UnsupportedModel);
        let cancelled = RuntimeError::Cancelled {
            before: "layers[2]".into(),
        };
        assert_eq!(cancelled.kind(), ErrorKind::Cancelled);
    }

    /// The backend errors of the transformer ops (#146, from PR 178): `InvalidValue` (a position
    /// or `past` out of range, a bad `freq_factors` value) is `InvalidInput`, `InferenceOnly` (a
    /// tracked input) is `UnsupportedOperation`; both name the node.
    #[test]
    fn transformer_op_errors() {
        let node = |source| RuntimeError::Node {
            node: "layers[0]/attn".into(),
            op: "transformer.attention".into(),
            source,
        };
        let invalid = node(TensorError::InvalidValue {
            op: "attention",
            reason: "past 9 + seq 1 exceeds max_ctx 8".into(),
        });
        assert_eq!(invalid.kind(), ErrorKind::InvalidInput);
        assert_eq!(invalid.node(), Some("layers[0]/attn"));
        assert!(invalid.to_string().contains("layers[0]/attn"));
        let tracked = node(TensorError::InferenceOnly {
            op: "attention",
            input: "q",
        });
        assert_eq!(tracked.kind(), ErrorKind::UnsupportedOperation);
        assert_eq!(tracked.node(), Some("layers[0]/attn"));
    }

    /// Weight problems that are about memory are `OutOfMemory` (runtime.md §5).
    #[test]
    fn weight_memory_kinds() {
        let weight = |problem| RuntimeError::Weight {
            tensor: "w".into(),
            problem,
        };
        let large = weight(WeightProblem::TooLarge {
            what: "the tensor",
            bytes: 10,
            limit: 10,
            device: "vulkan:0".into(),
        });
        assert_eq!(large.kind(), ErrorKind::OutOfMemory);
        assert!(large.to_string().contains("vulkan:0"), "{large}");
        let alloc = weight(WeightProblem::Allocation { bytes: 1 << 40 });
        assert_eq!(alloc.kind(), ErrorKind::OutOfMemory);
        let rows = weight(WeightProblem::RowLength {
            format: "Q4_K".into(),
            row_len: 128,
            block_size: 256,
        });
        assert_eq!(rows.kind(), ErrorKind::InvalidInput);
        assert_eq!(
            RuntimeError::LoadCancelled { before: "w".into() }.kind(),
            ErrorKind::Cancelled
        );
    }
}
