//! The kernel-access helper of ADR-0015 (decision 2): what `polypous-quant` needs to run its own
//! kernels on `DynTensor` buffers. **Not part of Polypous's documented API** (`#[doc(hidden)]` in
//! `lib.rs`); it exists for `polypous-quant`, the other crate ADR-0007 lets use Burn and CubeCL.
//!
//! - [`with_flex_bytes`]: the bytes of a contiguous tensor on the CPU (`flex`) backend, without a
//!   copy, for the CPU kernels (`docs/specs/quantization.md` §3, "The CPU device").
//! - [`cube_parts`] and [`from_cube_handle`] (with a GPU backend compiled in): the CubeCL client
//!   and buffer of a tensor on a CubeCL device, and a `DynTensor` built from a buffer a kernel
//!   wrote, for the GPU kernels (§5.1).
//! - [`max_buffer_bytes`]: the device's largest buffer `L` of the chunk rule (§3, ADR-0015
//!   decision 4).
//! - [`upload_words`]: the upload of a quantized tensor's `i32` words, in CubeCL's persistent pool
//!   on GPU devices (ADR-0015 decisions 1 and 5).
//! - [`upload_barrier`]: the upload barrier of upstream register M3-17, for uploads made with
//!   CubeCL directly.
//!
//! Only CubeCL types (`Client`, `Handle`, `cubecl::Device`) appear in these signatures, which
//! ADR-0007 allows for `polypous-quant`; no Burn type leaves this crate. This file is the upgrade
//! surface ADR-0015 names: after a Burn or CubeCL upgrade, the quant kernel tests re-check it on
//! every device. Promoted from the spike of #129.

use crate::device::DeviceId;
use crate::tensor::{DType, DynTensor, Result, TensorError, with_rank};

/// The CubeCL side of a tensor on a CubeCL device (CUDA, Vulkan, Metal).
#[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
pub struct CubeParts {
    /// The device's compute client: the same client, streams and memory pools Burn uses.
    pub client: cubecl::client::Client,
    /// The tensor's buffer. Cloning a handle shares the buffer.
    pub handle: cubecl::server::Handle,
    /// The CubeCL device.
    pub device: cubecl::Device,
    /// Shape, outermost first.
    pub shape: Vec<usize>,
    /// Strides in elements.
    pub strides: Vec<usize>,
}

#[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
impl CubeParts {
    /// Whether the tensor is laid out contiguously (row-major, no gaps).
    pub fn is_contiguous(&self) -> bool {
        let mut expected = 1usize;
        for (&dim, &stride) in self.shape.iter().zip(&self.strides).rev() {
            if dim != 1 && stride != expected {
                return false;
            }
            expected = expected.saturating_mul(dim);
        }
        true
    }
}

/// The CubeCL client, buffer handle and device of `tensor`, through Burn's documented extension
/// API (`Tensor::try_into_primitive::<Cube>()`). Fails for tensors on the CPU (`flex`) and for
/// float tensors tracked by autodiff.
#[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
pub fn cube_parts(tensor: &DynTensor) -> Result<CubeParts> {
    use crate::tensor::Ranked;
    use burn::backend::Cube;
    let primitive = with_rank!(tensor.inner_ref(), t => match t {
        Ranked::Float(t) => t.clone().try_into_primitive::<Cube>(),
        Ranked::Int(t) => t.clone().try_into_primitive::<Cube>(),
        Ranked::Bool(t) => t.clone().try_into_primitive::<Cube>(),
    });
    let primitive = primitive.map_err(|err| TensorError::Backend {
        message: format!("not a CubeCL tensor: {err:?}"),
    })?;
    // A storage-tiled buffer (laid out for one of cubek's matmuls) orders tiles, not rows: its
    // strides say nothing about where an element is. `flat_cube_parts` lays it out as rows.
    if primitive.meta.is_tiled() {
        return Err(TensorError::Backend {
            message: "the CubeCL tensor is storage-tiled".to_string(),
        });
    }
    Ok(CubeParts {
        client: primitive.client.clone(),
        handle: primitive.handle.clone(),
        device: primitive.device.clone(),
        shape: primitive.meta.shape().iter().copied().collect(),
        strides: primitive.meta.strides().iter().copied().collect(),
    })
}

/// [`cube_parts`] of `tensor`'s elements in row-major order as one contiguous rank-1 buffer, for a
/// kernel that reads its input by flat index (the activations and the bias of
/// `docs/specs/quantization.md` §5.1). Burn's reshape to rank 1 shares the buffer of a
/// contiguous tensor and copies a strided (sliced, transposed, expanded) or storage-tiled one
/// into a new contiguous buffer on the same device, in the same stream; nothing goes through the
/// host. The result's `shape` is `[numel]`, its `strides` `[1]`.
#[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
pub fn flat_cube_parts(tensor: &DynTensor) -> Result<CubeParts> {
    use crate::tensor::{Inner, Ranked};
    let numel = tensor
        .shape()
        .iter()
        .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
        .ok_or_else(|| TensorError::InvalidData {
            reason: format!("the element count of shape {:?} overflows", tensor.shape()),
        })?;
    let flat = with_rank!(tensor.inner_ref(), t => match t {
        Ranked::Float(t) => Ranked::<1>::Float(t.clone().reshape([numel])),
        Ranked::Int(t) => Ranked::<1>::Int(t.clone().reshape([numel])),
        Ranked::Bool(t) => Ranked::<1>::Bool(t.clone().reshape([numel])),
    });
    let flat = DynTensor::from_parts(Inner::R1(flat), tensor.dtype(), tensor.device());
    let parts = cube_parts(&flat)?;
    if !parts.is_contiguous() {
        return Err(TensorError::Backend {
            message: "a rank-1 reshape did not give a contiguous CubeCL buffer".to_string(),
        });
    }
    Ok(parts)
}

/// Wraps `handle`, a contiguous buffer of `shape` elements of `dtype` on `device`'s CubeCL
/// client, as a `DynTensor` (`CubeTensor::new_contiguous` + `Tensor::from_primitive::<Cube>()`).
/// The caller (a kernel launcher) guarantees that the buffer holds at least `shape.product()`
/// elements of `dtype`.
#[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
pub fn from_cube_handle(
    handle: cubecl::server::Handle,
    shape: &[usize],
    dtype: DType,
    device: DeviceId,
) -> Result<DynTensor> {
    use crate::tensor::{Inner, Kind, Ranked, dispatch_rank};
    use burn::backend::{BackendTypes, Cube};
    use burn::tensor::{Bool, Int, Tensor};
    // `burn_cubecl::tensor::CubeTensor`, named through the backend's associated type: Burn
    // re-exports the type itself only with its `wgpu` feature, not in a CUDA-only build (M3-6).
    type CubeTensor = <Cube as BackendTypes>::FloatTensorPrimitive;

    let burn_device = crate::tensor::resolve(device)?;
    let burn::backend::DispatchDevice::Cube(cube) = burn_device.as_dispatch().clone() else {
        return Err(TensorError::Backend {
            message: format!("{device} is not a CubeCL device"),
        });
    };
    let client = cube.client();
    let primitive = CubeTensor::new_contiguous(
        client,
        cube,
        burn::tensor::Shape::from(shape.to_vec()),
        handle,
        dtype.to_burn(),
    );
    let inner: Inner = dispatch_rank!(shape.len(), N => match dtype.kind() {
        Kind::Float => Ranked::<N>::Float(Tensor::<N>::from_primitive::<Cube>(primitive)),
        Kind::Int => Ranked::<N>::Int(Tensor::<N, Int>::from_primitive::<Cube>(primitive)),
        Kind::Bool => Ranked::<N>::Bool(Tensor::<N, Bool>::from_primitive::<Cube>(primitive)),
    });
    Ok(DynTensor::from_parts(inner, dtype, device))
}

/// The compute client of `device`, a CubeCL device, after the normal device resolution
/// (enumeration check, Vulkan open set). It is the client Burn's tensors on that device use:
/// CubeCL keeps one per device and process.
#[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
pub(crate) fn cube_client(device: DeviceId) -> Result<cubecl::client::Client> {
    let burn_device = crate::tensor::resolve(device)?;
    match burn_device.as_dispatch() {
        burn::backend::DispatchDevice::Cube(cube) => Ok(cube.client()),
        #[allow(unreachable_patterns)]
        _ => Err(TensorError::Backend {
            message: format!("{device} is not a CubeCL device"),
        }),
    }
}

/// Runs `f` on the bytes of `tensor`, a contiguous tensor on the CPU (`flex`) backend, without
/// copying them (ADR-0015 decision 2). The bytes are in host order (little-endian on every
/// supported target) and valid only during the call.
///
/// Fails for a tensor on another device, a float tensor tracked by autodiff, and a tensor whose
/// layout is not contiguous.
pub fn with_flex_bytes<R>(tensor: &DynTensor, f: impl FnOnce(&[u8]) -> R) -> Result<R> {
    #[cfg(not(feature = "cpu"))]
    {
        let _ = (tensor, f);
        Err(TensorError::Backend {
            message: "the CPU backend is not compiled in".to_string(),
        })
    }
    #[cfg(feature = "cpu")]
    {
        use crate::tensor::Ranked;
        use burn::backend::Flex;
        // `clone` shares the tensor's buffer (reference counted); nothing is copied.
        let primitive = with_rank!(tensor.inner_ref(), t => match t {
            Ranked::Float(t) => t.clone().try_into_primitive::<Flex>(),
            Ranked::Int(t) => t.clone().try_into_primitive::<Flex>(),
            Ranked::Bool(t) => t.clone().try_into_primitive::<Flex>(),
        });
        let primitive = primitive.map_err(|err| TensorError::Backend {
            message: format!("not a flex tensor: {err:?}"),
        })?;
        let width = tensor.dtype().size_bytes();
        let Some((start, end)) = primitive.layout().contiguous_offsets() else {
            return Err(TensorError::Backend {
                message: "the flex tensor is not contiguous".to_string(),
            });
        };
        let bytes = primitive.bytes();
        let range = start
            .checked_mul(width)
            .zip(end.checked_mul(width))
            .filter(|&(start, end)| start <= end && end <= bytes.len());
        let Some((start, end)) = range else {
            return Err(TensorError::Backend {
                message: "the flex tensor's layout lies outside its buffer".to_string(),
            });
        };
        Ok(f(&bytes[start..end]))
    }
}

/// The largest buffer, in bytes, that `device`'s CubeCL memory pools accept: CubeCL's
/// `max_page_size` **rounded down to the device's memory alignment** ([`largest_buffer`]) for a
/// CubeCL device, `usize::MAX` for `cpu` (no buffer limit). A buffer must be **strictly smaller**
/// than this (ADR-0015 decision 4; `docs/specs/quantization.md` §3, the chunk rule). Every size
/// check of `polypous-quant` and its chunk rule take the limit from here.
///
/// Why not `max_page_size` itself (M3-7): CubeCL 0.11.3 rounds every request *up* to the memory
/// alignment before it reserves it (`cubecl-server` `allocator.rs:101-102`, and `:60` for CUDA's
/// pitched layout), while its default pool rounds the page limit *down* to the alignment
/// (`dynamic/arena.rs:88-91`) and refuses a rounded request above that (`:107-113`,
/// `BufferTooBig`). Where `max_page_size` isn't a multiple of the alignment — the Iris Xe reports
/// `maxStorageBufferRange` = 1,073,741,820 with an alignment of 64 — a request between the
/// rounded-down limit and `max_page_size` passed a check against the raw value and then failed
/// inside CubeCL, only at the next read (`cubecl-runtime` `client.rs:803-816` discards the
/// allocation error until a sync). CubeCL's persistent pool has no cap of its own, so the
/// default pool's limit is the strictest.
pub fn max_buffer_bytes(device: DeviceId) -> Result<usize> {
    if device == DeviceId::Cpu {
        // Resolve anyway, so a CPU backend that isn't compiled in is reported.
        crate::tensor::resolve(device)?;
        return Ok(usize::MAX);
    }
    #[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
    {
        let client = cube_client(device)?;
        let memory = &client.properties().memory;
        largest_buffer(memory.max_page_size, memory.alignment).ok_or_else(|| TensorError::Backend {
            message: format!(
                "{device} reports no usable largest buffer (max_page_size {}, alignment {})",
                memory.max_page_size, memory.alignment
            ),
        })
    }
    #[cfg(not(any(feature = "cuda", feature = "vulkan", feature = "metal")))]
    {
        crate::tensor::resolve(device)?;
        Err(TensorError::DeviceUnavailable {
            device,
            reason: "no CubeCL backend is compiled in".to_string(),
        })
    }
}

/// The largest buffer CubeCL's pools accept on a device reporting `max_page_size` and memory
/// `alignment`: `max_page_size` rounded down to a multiple of `alignment` (an alignment of 0 is
/// taken as 1), saturated to `usize`. `None` if that is 0 (no buffer fits). See
/// [`max_buffer_bytes`] for why (M3-7).
pub fn largest_buffer(max_page_size: u64, alignment: u64) -> Option<usize> {
    let alignment = alignment.max(1);
    let aligned = max_page_size / alignment * alignment;
    (aligned > 0).then(|| usize::try_from(aligned).unwrap_or(usize::MAX))
}

/// Uploads `bytes` (a multiple of 4, at least 4) to `device` as a rank-1 `i32` `DynTensor` of
/// `bytes.len() / 4` words, taking ownership of the buffer: word `w` is bytes `4w … 4w + 3`,
/// little-endian (ADR-0015 decision 1; `docs/specs/quantization.md` §3, "Words"). On a CubeCL
/// device the buffer is allocated in CubeCL's persistent pool (decision 5); on `cpu` the bytes
/// move into a `flex` tensor.
///
/// The caller checks the size against [`max_buffer_bytes`] first: CubeCL reports a too-large
/// allocation only at the next read.
pub fn upload_words(mut bytes: Vec<u8>, device: DeviceId) -> Result<DynTensor> {
    use crate::tensor::{Inner, Ranked};
    use burn::tensor::{Int, Tensor};

    if bytes.is_empty() || !bytes.len().is_multiple_of(4) {
        return Err(TensorError::InvalidData {
            reason: format!(
                "{} bytes are not a positive whole number of i32 words",
                bytes.len()
            ),
        });
    }
    let words = bytes.len() / 4;
    #[cfg(feature = "test-fault-injection")]
    crate::tensor::memory_limit::charge(device, bytes.len())?;
    if cfg!(target_endian = "big") {
        for word in bytes.as_chunks_mut::<4>().0 {
            word.reverse();
        }
    }
    let burn_device = crate::tensor::resolve(device)?;
    crate::tensor::check_device_supports(DType::I32, &burn_device, device)?;
    let burn_dtype = DType::I32.to_burn();
    let burn_data = burn::tensor::TensorData::try_from_bytes_vec(bytes, vec![words], burn_dtype)
        .map_err(|err| TensorError::InvalidData {
            reason: err.to_string(),
        })?;
    let barrier_device = burn_device.clone();
    let create = move |data: burn::tensor::TensorData| -> Tensor<1, Int> {
        Tensor::from_data(data, (&burn_device, burn_dtype))
    };
    let tensor = upload_in_pool(device, burn_data, create)?;
    // M3-17, outside the persistent window (the barrier's scratch tensor doesn't belong there).
    crate::tensor::upload_barrier(&barrier_device, device);
    Ok(DynTensor::from_parts(
        Inner::R1(Ranked::Int(tensor)),
        DType::I32,
        device,
    ))
}

/// The upload barrier of upstream register M3-17 (`tensor/upload_order.rs`), for an upload made
/// with CubeCL directly (`Client::create_from_slice`) on the calling thread: call it after the
/// upload when the upload may be freed before a kernel reads it. On a Vulkan integrated GPU it
/// records one small kernel on the calling thread's stream; elsewhere it does nothing.
///
/// # Errors
/// [`TensorError::DeviceUnavailable`] if `device` can't be used.
pub fn upload_barrier(device: DeviceId) -> Result<()> {
    let burn_device = crate::tensor::resolve(device)?;
    crate::tensor::upload_barrier(&burn_device, device);
    Ok(())
}

/// Runs `create` on `data`: inside CubeCL's persistent allocation window on a CubeCL device, as
/// is on `cpu`.
fn upload_in_pool<T: Send>(
    device: DeviceId,
    data: burn::tensor::TensorData,
    create: impl FnOnce(burn::tensor::TensorData) -> T + Send,
) -> Result<T> {
    #[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
    if device != DeviceId::Cpu {
        let client = cube_client(device)?;
        return Ok(client.memory_persistent_allocation(data, create));
    }
    let _ = device;
    Ok(create(data))
}

#[cfg(test)]
#[path = "kernel_access_tests.rs"]
mod tests;
