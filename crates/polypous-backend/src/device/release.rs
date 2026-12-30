//! Returning a device's free pool memory to the driver (public-api.md §1.3 and §1.5,
//! `Model::close`; training.md, `Trainer::close`; #241).
//!
//! CubeCL keeps the pages of its memory pools after the tensors in them are freed, until
//! `Client::memory_cleanup` (upstream register M3-16): on the reference machine `cuda:0` still
//! reserved 4,989,427,712 bytes after closing Llama-3-8B, and the Vulkan device of the same GPU
//! that loaded next over-committed the card and was lost (M3-15). [`release_device_memory`] asks
//! CubeCL to release every page nothing uses any more, on every stream of the device; pages that
//! hold live tensors (another model on the device, a session's caches) stay. The runtime's model
//! and the trainer hold a [`DeviceMemoryRelease`] as their last field, so the cleanup runs after
//! their tensors are freed: at `close`, or at the last drop, whichever frees them.

use std::time::Duration;

use super::info::DeviceId;
use super::wait;
use crate::tensor::TensorError;

/// Asks CubeCL to return `device`'s unused pool pages to the driver (`memory_cleanup` on every
/// stream, after the queued work), with the deadline of a blocking device wait ([`wait`]). Pages
/// that hold live tensors stay; CubeCL guarantees nothing more, so a caller that needs the number
/// measures it. Does nothing on the CPU, whose tensors live on the heap.
///
/// # Errors
/// [`TensorError::DeviceNotResponding`] past the deadline, [`TensorError::DeviceUnavailable`] if
/// the device stopped responding before (no wait then), [`TensorError::Backend`] if CubeCL refuses
/// (a stream records a graph).
pub fn release_device_memory(device: DeviceId) -> Result<(), TensorError> {
    wait::check_device_responding(device)?;
    #[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
    if device != DeviceId::Cpu {
        let client = crate::kernel_access::cube_client(device)?;
        return wait::wait(device, "a memory cleanup", move || {
            let _ = cubecl::future::block_on(client.sync());
            client.memory_cleanup()
        })?
        .map_err(|e| TensorError::Backend {
            message: format!("memory_cleanup on {device}: {e:?}"),
        });
    }
    // The test-only hang applies to the CPU too, so the deadline of a cleanup can be tested
    // there.
    wait::wait(device, "a memory cleanup", || ())
}

/// TEST ONLY (feature `test-fault-injection`): with this variable set to `1`, a
/// [`DeviceMemoryRelease`] skips the cleanup, as `close` did before #241, so the lost device can
/// be reproduced (`crates/polypous/tests/device_loss.rs`).
#[cfg(feature = "test-fault-injection")]
pub const SKIP_CLEANUP_VAR: &str = "POLYPOUS_TEST_SKIP_CLOSE_CLEANUP";

/// Calls [`release_device_memory`] on its device when dropped, with the deadline that was in
/// effect when it was made ([`wait::with_device_timeout`]), so a drop outside any call keeps the
/// deadline of the engine that loaded the model. A failure is logged, never raised (a drop can't
/// return one). A field of the runtime model and of the trainer, declared last so that it is
/// dropped after their tensors.
#[derive(Debug)]
pub struct DeviceMemoryRelease {
    device: DeviceId,
    timeout: Duration,
}

impl DeviceMemoryRelease {
    /// A release of `device`'s memory at drop.
    pub fn new(device: DeviceId) -> Self {
        DeviceMemoryRelease {
            device,
            timeout: wait::device_timeout(),
        }
    }

    /// The device it releases.
    pub fn device(&self) -> DeviceId {
        self.device
    }
}

impl Drop for DeviceMemoryRelease {
    fn drop(&mut self) {
        let device = self.device;
        if device == DeviceId::Cpu {
            return;
        }
        #[cfg(feature = "test-fault-injection")]
        if std::env::var(SKIP_CLEANUP_VAR).is_ok_and(|v| v == "1") {
            tracing::warn!(target: "polypous", %device, "memory cleanup skipped ({SKIP_CLEANUP_VAR}=1)");
            return;
        }
        // A device that stopped responding is not waited on again: nothing to release.
        if wait::not_responding(device).is_some() {
            return;
        }
        // A drop never unwinds: a panic here during another panic's unwinding aborts the
        // process (seen with a destroyed device, #241), so it is caught and logged.
        let released = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            wait::with_device_timeout(self.timeout, || release_device_memory(device))
        }));
        match released {
            Ok(Ok(())) => {
                tracing::debug!(target: "polypous", %device, "released the device's unused memory");
            }
            Ok(Err(err)) => {
                tracing::warn!(target: "polypous", %device, "could not release the device's unused memory: {err}");
            }
            Err(_) => {
                tracing::warn!(target: "polypous", %device, "releasing the device's unused memory panicked");
            }
        }
    }
}
