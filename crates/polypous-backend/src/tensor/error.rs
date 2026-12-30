//! Errors of the `tensor` module.

use super::DType;
use crate::device::DeviceId;

/// Error from creating, converting or operating on a [`DynTensor`](super::DynTensor).
///
/// Every check runs before Burn is called, so bad input gives one of these errors instead of a
/// Burn panic.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum TensorError {
    /// The rank is outside the supported range 1–6 (`DynTensor::MAX_RANK`).
    #[error("tensor rank {rank} is not supported (supported ranks are 1 to 6)")]
    UnsupportedRank {
        /// The requested rank.
        rank: usize,
    },

    /// The operands of an operation have different dtypes.
    #[error("dtype mismatch in `{op}`: {lhs} and {rhs}")]
    DTypeMismatch {
        /// The operation.
        op: &'static str,
        /// Dtype of the first operand.
        lhs: DType,
        /// Dtype of the second operand.
        rhs: DType,
    },

    /// The shapes of the operands (or the requested shape) don't fit the operation.
    #[error("shape mismatch in `{op}`: {lhs:?} and {rhs:?}")]
    ShapeMismatch {
        /// The operation.
        op: &'static str,
        /// Shape of the first operand (for `reshape`: the tensor's shape).
        lhs: Vec<usize>,
        /// Shape of the second operand (for `reshape`: the requested shape).
        rhs: Vec<usize>,
    },

    /// The operation is not defined for this dtype (for example `matmul` on `bool`).
    #[error("`{op}` is not supported for dtype {dtype}")]
    UnsupportedOperation {
        /// The operation.
        op: &'static str,
        /// The dtype of the operand.
        dtype: DType,
    },

    /// The backend of the target device can't store or compute this dtype (for example `bf16`
    /// on wgpu/Vulkan).
    #[error("dtype {dtype} is not supported on device {device}")]
    UnsupportedDType {
        /// The dtype.
        dtype: DType,
        /// The device, as its [`DeviceId`] text (for example `vulkan:discrete_gpu:0`).
        device: String,
    },

    /// The device can't be used: its backend is not compiled in, or the backend has no such
    /// device (for example an index past the last GPU). Use an id from `list_devices()`.
    #[error("device {device} is not available: {reason}")]
    DeviceUnavailable {
        /// The requested device.
        device: DeviceId,
        /// Why it can't be used.
        reason: String,
    },

    /// The operands of an operation live on different devices. Move one with `to_device` first.
    #[error("tensors of `{op}` are on different devices: {lhs} and {rhs}")]
    DeviceMismatch {
        /// The operation.
        op: &'static str,
        /// Device of the first operand, as its [`DeviceId`] text.
        lhs: String,
        /// Device of the second operand, as its [`DeviceId`] text.
        rhs: String,
    },

    /// The `TensorData` is malformed: byte length doesn't match the shape and dtype, the element
    /// count overflows, or a `bool` byte is not `0` or `1`.
    #[error("invalid tensor data: {reason}")]
    InvalidData {
        /// What is wrong.
        reason: String,
    },

    /// A plain argument of an operation is invalid (for example a `clamp` bound that doesn't
    /// fit the tensor's dtype, or `min > max`).
    #[error("invalid argument to `{op}`: {reason}")]
    InvalidArgument {
        /// The operation.
        op: &'static str,
        /// What is wrong.
        reason: String,
    },

    /// An index tensor holds a value outside `0..size` (graph-ir.md §3.1.8): `core.gather`,
    /// `core.index_select`. Checked before the op runs; the op has not run.
    #[error("index {index} is out of range in `{op}`: valid indices are 0 to {size} (exclusive)")]
    IndexOutOfRange {
        /// The operation.
        op: &'static str,
        /// The offending index: the smallest one if any is negative, else the largest one.
        index: i64,
        /// The size of the indexed dim.
        size: usize,
    },

    /// An input's values are outside what the op accepts, checked on the host before the op
    /// runs; the op has not run and has written nothing (graph-ir.md §3.4: a `transformer.rope`
    /// position outside `[0, 2^31 − 1]` or a `freq_factors` value that isn't finite and `> 0`; a
    /// `transformer.attention` `past` that is negative or with `past + seq > max_ctx`). The
    /// runtime reports it as `InvalidInput` naming the node (graph-ir.md §4.4).
    #[error("invalid value in `{op}`: {reason}")]
    InvalidValue {
        /// The operation.
        op: &'static str,
        /// Which input, which element and why.
        reason: String,
    },

    /// An input of an inference-only op is tracked by autodiff (graph-ir.md §3.1.11,
    /// "Inference-only ops": the `transformer` ops have no gradient, and a gradient that silently
    /// stopped there would train wrong). The op has not run. The runtime refuses such calls
    /// before any node runs, as `UnsupportedOperation`.
    #[error(
        "`{op}` is inference only: input `{input}` is tracked by autodiff, and the op has no gradient"
    )]
    InferenceOnly {
        /// The operation.
        op: &'static str,
        /// The tracked input or param.
        input: &'static str,
    },

    /// The backend failed while running or reading back a tensor.
    #[error("backend error: {message}")]
    Backend {
        /// The backend's message.
        message: String,
    },

    /// A blocking wait on the device (a read, a sync, a buffer check, a memory cleanup) did not
    /// finish within its deadline (placement.md §1, "Devices that stop responding"): the device
    /// may have been lost. The device is not used again in this process; later uses of it fail
    /// with [`TensorError::DeviceUnavailable`].
    #[error("device {device} is not responding: {message}")]
    DeviceNotResponding {
        /// The device, as its [`DeviceId`] text.
        device: String,
        /// What did not finish, and in what time.
        message: String,
    },

    /// A blocking wait on the device panicked (placement.md §1, "Devices that stop responding"):
    /// CubeCL passes a panic of its device thread on to the caller, as on a lost device, where
    /// its read or sync fails inside an `expect`. The device is not used again in this process,
    /// as after [`TensorError::DeviceNotResponding`]. `message` keeps the panic's message, since a
    /// bug in Polypous's own job would end the same way.
    #[error("device {device} failed: {message}")]
    DeviceFailed {
        /// The device, as its [`DeviceId`] text.
        device: String,
        /// What panicked, with the panic's message.
        message: String,
    },

    /// The device had no memory for an allocation: a device error that the classification of
    /// runtime.md §5 ("Device out of memory") counts as out of memory, by CubeCL's error variant
    /// where the backend sees one, else by its message. CubeCL reports a failed allocation only at
    /// the next read or buffer check (upstream register M3-4), so this can come from an operation
    /// after the one that allocated; [`DynTensor::check_buffers`](super::DynTensor::check_buffers)
    /// asks right after an upload.
    #[error("out of memory on device {device}: {message}")]
    OutOfMemory {
        /// The device, as its [`DeviceId`] text.
        device: String,
        /// The backend's message.
        message: String,
    },
}

/// Result type of the `tensor` module.
pub type Result<T, E = TensorError> = std::result::Result<T, E>;
