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

/// The memory a CubeCL device has in use, after the queued work has finished, over every stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryInUse {
    /// The pools that hold tensors (dynamic, persistent and dedicated).
    pub pools: u64,
    /// The memories the runtime keeps beside them for itself (staging buffers for reads, the
    /// uniform buffers of kernel launches).
    pub auxiliary: u64,
}

/// The memory `device` has in use; `None` on the CPU, whose tensors live on the heap (a test
/// counts heap bytes there).
pub fn memory_in_use(device: DeviceId) -> Result<Option<MemoryInUse>> {
    #[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
    if device != DeviceId::Cpu {
        let client = crate::kernel_access::cube_client_for(device)?;
        let _ = cubecl::future::block_on(client.sync());
        let report = client.memory_report(cubecl::MemoryScope::Device);
        let mut out = MemoryInUse {
            pools: 0,
            auxiliary: 0,
        };
        for stream in &report.streams {
            out.pools += stream.pools.usage().bytes_in_use;
            for aux in &stream.auxiliary {
                out.auxiliary += aux.pools.usage().bytes_in_use;
            }
        }
        return Ok(Some(out));
    }
    crate::tensor::resolve(device)?;
    Ok(None)
}
