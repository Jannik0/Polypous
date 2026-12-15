//! **TEST ONLY** (feature `test-memory-queries`): what the runtime's in-place KV cache test needs
//! to observe (runtime.md §7.2: "the device's memory use doesn't grow per decode step, and the
//! cache buffer is the same"). Compiled only with the feature, which only dev-dependencies enable;
//! no Burn or CubeCL type appears in a signature (ADR-0007).

use crate::device::DeviceId;
use crate::tensor::{DynTensor, Result};

/// An opaque identity of the buffer that holds `tensor`'s data: equal for two tensors that share
/// one buffer at the same offset, different otherwise. On the CPU the address of the `flex`
/// bytes; on a CubeCL device the memory id and offset of its handle.
pub fn buffer_identity(tensor: &DynTensor) -> Result<String> {
    #[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
    if tensor.device() != DeviceId::Cpu {
        let parts = crate::kernel_access::cube_parts(tensor)?;
        return Ok(format!(
            "{:?}+{:?}",
            parts.handle.memory.descriptor().id,
            parts.handle.offset_start
        ));
    }
    crate::kernel_access::with_flex_bytes(tensor, |bytes| format!("{:p}", bytes.as_ptr()))
}

/// The bytes the device's memory pools have in use (every stream), after the queued work has
/// finished; `None` on the CPU, whose tensors live on the heap (a test counts heap bytes there).
pub fn memory_in_use(device: DeviceId) -> Result<Option<u64>> {
    #[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
    if device != DeviceId::Cpu {
        let client = crate::kernel_access::cube_client_for(device)?;
        let _ = cubecl::future::block_on(client.sync());
        let usage = client.memory_report(cubecl::MemoryScope::Device).usage();
        return Ok(Some(usage.bytes_in_use));
    }
    crate::tensor::resolve(device)?;
    Ok(None)
}
