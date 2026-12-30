//! **TEST ONLY** (feature `test-memory-queries`): what the runtime's in-place KV cache test needs
//! to observe (runtime.md §7.2: "the device's memory use doesn't grow per decode step, and the
//! cache buffer is the same"), CubeCL's memory report pool by pool for the memory diagnostic
//! of the `llm` tests (testing-strategy.md §3.16, #239), and CubeCL's `memory_cleanup` for the
//! device-loss reproduction (#241 Part A). Compiled only with the feature, which only
//! dev-dependencies enable; no Burn or CubeCL type appears in a signature (ADR-0007).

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
        let client = crate::kernel_access::cube_client(device)?;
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

/// One memory pool of a CubeCL device's memory report (`MemoryScope::Device`), after the queued
/// work has finished.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PoolMemory {
    /// The stream whose memory holds the pool (CubeCL keeps pools per stream).
    pub stream: u64,
    /// `pools` for the memory that holds tensors, else the name CubeCL gives an auxiliary memory
    /// (staging buffers for reads, uniform buffers of launches).
    pub memory: String,
    /// `dynamic[i]` (in CubeCL's routing order), `persistent` or `dedicated`.
    pub pool: String,
    /// The pool's kind as CubeCL reports it: `sliced`, `adaptive`, `exclusive`, `direct` or
    /// `persistent`.
    pub kind: &'static str,
    /// The size of the pool's pages, where the kind has one: a sliced or adaptive pool's page
    /// size, an exclusive pool's largest allocation. `None` for `direct` and `persistent`, whose
    /// allocations are sized to each request.
    pub page_size: Option<u64>,
    /// The largest allocation a sliced pool accepts (`None` for the other kinds).
    pub max_slice: Option<u64>,
    /// Device allocations (pages) the pool holds.
    pub pages: u64,
    /// The most pages it held at once.
    pub pages_peak: u64,
    /// Bytes the pool holds from the driver.
    pub reserved: u64,
    /// Bytes of live allocations in it.
    pub in_use: u64,
    /// Padding of the live allocations (alignment).
    pub padding: u64,
    /// Live allocations.
    pub allocations: u64,
    /// The largest single allocation the pool ever served, in requested bytes.
    pub largest_alloc: u64,
}

/// [`memory_report`]'s result: every pool of every stream, the empty ones included.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct MemoryReport {
    /// The tensor pools (`memory == "pools"`) and the auxiliary memories' pools, stream by
    /// stream.
    pub pools: Vec<PoolMemory>,
}

impl MemoryReport {
    /// Reserved and in-use bytes over the tensor pools (`auxiliary: false`) or over the
    /// auxiliary memories (`true`).
    pub fn totals(&self, auxiliary: bool) -> (u64, u64) {
        self.pools
            .iter()
            .filter(|p| (p.memory != "pools") == auxiliary)
            .fold((0, 0), |(r, u), p| (r + p.reserved, u + p.in_use))
    }
}

/// CubeCL's memory report of `device` (`Client::memory_report(MemoryScope::Device)`) after the
/// queued work has finished, pool by pool; `None` on the CPU.
pub fn memory_report(device: DeviceId) -> Result<Option<MemoryReport>> {
    #[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
    if device != DeviceId::Cpu {
        let client = crate::kernel_access::cube_client(device)?;
        let _ = cubecl::future::block_on(client.sync());
        let report = client.memory_report(cubecl::MemoryScope::Device);
        let mut out = MemoryReport::default();
        for stream in &report.streams {
            let id = stream.stream.value;
            let mut add = |memory: &str, pools: &cubecl::MemoryPoolsReport| {
                let named = pools
                    .dynamic
                    .iter()
                    .enumerate()
                    .map(|(i, p)| (format!("dynamic[{i}]"), p))
                    .chain([
                        ("persistent".to_string(), &pools.persistent),
                        ("dedicated".to_string(), &pools.dedicated),
                    ]);
                for (pool, p) in named {
                    let (kind, page_size, max_slice) = match p.kind {
                        cubecl::MemoryPoolKind::Sliced {
                            page_size,
                            max_slice_size,
                        } => ("sliced", Some(page_size), Some(max_slice_size)),
                        cubecl::MemoryPoolKind::Adaptive { page_size, .. } => {
                            ("adaptive", Some(page_size), None)
                        }
                        cubecl::MemoryPoolKind::Exclusive { max_alloc_size } => {
                            ("exclusive", Some(max_alloc_size), None)
                        }
                        cubecl::MemoryPoolKind::Direct => ("direct", None, None),
                        cubecl::MemoryPoolKind::Persistent => ("persistent", None, None),
                    };
                    out.pools.push(PoolMemory {
                        stream: id,
                        memory: memory.to_string(),
                        pool,
                        kind,
                        page_size,
                        max_slice,
                        pages: p.pages,
                        pages_peak: p.pages_peak,
                        reserved: p.usage.bytes_reserved,
                        in_use: p.usage.bytes_in_use,
                        padding: p.usage.bytes_padding,
                        allocations: p.usage.number_allocs,
                        largest_alloc: p.largest_alloc,
                    });
                }
            };
            add("pools", &stream.pools);
            for aux in &stream.auxiliary {
                add(&aux.name, &aux.pools);
            }
        }
        return Ok(Some(out));
    }
    crate::tensor::resolve(device)?;
    Ok(None)
}

/// Asks CubeCL to release the memory `device`'s pools can release (`Client::memory_cleanup`, every
/// stream), after the queued work has finished: what `Model::close` does not do (#241). CubeCL
/// guarantees nothing is freed; a caller measures it with [`memory_report`]. Does nothing on the
/// CPU. For the device-loss reproduction (`llm_device_loss_in_one_process`) only.
pub fn memory_cleanup(device: DeviceId) -> Result<()> {
    #[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
    if device != DeviceId::Cpu {
        let client = crate::kernel_access::cube_client(device)?;
        let _ = cubecl::future::block_on(client.sync());
        return client
            .memory_cleanup()
            .map_err(|e| crate::tensor::TensorError::Backend {
                message: format!("memory_cleanup on {device}: {e:?}"),
            });
    }
    crate::tensor::resolve(device)?;
    Ok(())
}
