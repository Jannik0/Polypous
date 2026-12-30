//! Device errors: which of them count as out of memory (runtime.md §5, "Device out of memory";
//! owner decision P3 of #239/#240), and the buffer check after an upload (runtime.md §2 step 9).
//!
//! **By variant where the backend sees one.** [`DynTensor::check_buffers`] gets CubeCL's
//! `ServerError` itself. It counts as out of memory if it is, or (through `Several`, `Unwritten`
//! and `StorageMappingFailed`) has as a root:
//! - `IoError::OutOfMemory` (the driver had no memory left: Vulkan's
//!   `VK_ERROR_OUT_OF_DEVICE_MEMORY` / `VK_ERROR_OUT_OF_HOST_MEMORY`, CUDA's
//!   `CUDA_ERROR_OUT_OF_MEMORY`),
//! - `IoError::BufferTooBig` (an allocation larger than any page the device holds; the runtime's
//!   size checks keep it from happening, runtime.md §2 step 4),
//! - `LaunchError::OutOfMemory`.
//!
//! **Otherwise by its message.** A read goes through Burn, which turns CubeCL's error into text
//! (`ExecutionError::WithContext { reason }`, Burn 0.22.1 `burn-cubecl` `backend.rs`). That text
//! counts as out of memory if it contains the message of one of the variants above, as CubeCL
//! 0.11.3 formats them: [`OUT_OF_MEMORY_MESSAGES`]. A CubeCL upgrade re-checks them
//! (`device_error_tests` pins the texts to the variants' `Display`).
//!
//! Every other device error stays [`TensorError::Backend`].

use crate::device::DeviceId;

use super::TensorError;

/// The parts of CubeCL 0.11.3's messages (`cubecl-runtime` `server/base.rs`) that mark an
/// out-of-memory error, for errors that reach Polypous only as text.
pub(crate) const OUT_OF_MEMORY_MESSAGES: [&str; 3] = [
    // `IoError::OutOfMemory`
    "out of device memory allocating",
    // `IoError::BufferTooBig`
    "can't allocate buffer of size",
    // `LaunchError::OutOfMemory`
    "An out-of-memory error happened during launch",
];

/// The parts of CubeCL 0.11.3's messages (`cubecl-wgpu` `compute/stream.rs`, the read's staging
/// buffer) that mark a read whose device-to-host copy itself failed: the device is gone (a lost
/// or destroyed wgpu device; #241). Such a read marks the device as failed
/// ([`from_read_message`]).
pub(crate) const LOST_DEVICE_MESSAGES: [&str; 2] = [
    "the staging buffer could not be mapped",
    "the staging buffer's map never completed",
];

/// The error of a failed read on `device` (`message`, the text Burn or CubeCL gives): a lost
/// device ([`LOST_DEVICE_MESSAGES`]) is [`TensorError::DeviceFailed`], and the device is marked
/// as failed for the rest of the process (placement.md §1, "Devices that stop responding"); else
/// as [`from_message`].
pub(crate) fn from_read_message(message: String, device: DeviceId) -> TensorError {
    if LOST_DEVICE_MESSAGES.iter().any(|m| message.contains(m)) {
        crate::device::wait::mark_failed(
            device,
            "a read failed: its staging buffer could not be mapped",
        );
        return TensorError::DeviceFailed {
            device: device.to_string(),
            message: format!(
                "a read failed, so the device may have been lost (a driver reset or a GPU fault); it is not used again in this process: {}",
                message.replace('\n', " | ")
            ),
        };
    }
    from_message(message, device)
}

/// Whether a device error's text marks it as out of memory ([`OUT_OF_MEMORY_MESSAGES`]).
pub(crate) fn is_out_of_memory_message(text: &str) -> bool {
    OUT_OF_MEMORY_MESSAGES.iter().any(|m| text.contains(m))
}

/// A device error that reached Polypous as `message`, on `device`: [`TensorError::OutOfMemory`]
/// if the message marks it so, else [`TensorError::Backend`].
pub(crate) fn from_message(message: String, device: DeviceId) -> TensorError {
    if is_out_of_memory_message(&message) {
        TensorError::OutOfMemory {
            device: device.to_string(),
            message,
        }
    } else {
        TensorError::Backend { message }
    }
}

/// Whether CubeCL's `err` is, or has as a root, one of the out-of-memory variants of the module
/// documentation.
#[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
pub(crate) fn is_out_of_memory(err: &cubecl::server::ServerError) -> bool {
    use cubecl::server::{IoError, LaunchError, ServerError};
    fn io(err: &IoError) -> bool {
        match err {
            IoError::OutOfMemory { .. } | IoError::BufferTooBig { .. } => true,
            IoError::StorageMappingFailed { source, .. } => io(source),
            _ => false,
        }
    }
    match err {
        ServerError::Io(e) => io(e),
        ServerError::Launch(LaunchError::OutOfMemory { .. }) => true,
        ServerError::Unwritten { root, .. } => is_out_of_memory(root),
        ServerError::Several { errors, .. } => errors.iter().any(is_out_of_memory),
        _ => false,
    }
}

/// CubeCL's `err` on `device`, classified by its variant.
#[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
pub(crate) fn from_server_error(
    err: &cubecl::server::ServerError,
    device: DeviceId,
) -> TensorError {
    let message = err.to_string();
    if is_out_of_memory(err) {
        TensorError::OutOfMemory {
            device: device.to_string(),
            message,
        }
    } else {
        TensorError::Backend { message }
    }
}

#[cfg(test)]
#[path = "device_error_tests.rs"]
mod tests;
