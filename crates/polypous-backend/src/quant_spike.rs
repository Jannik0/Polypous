//! **Spike only (#129), behind the off-by-default `spike` feature.** Not part of Polypous's API;
//! removed or replaced by the production helper of ADR-0015 (accepted) when M3's kernels land.
//!
//! The helpers that let `polypous-quant` launch its own CubeCL kernels on `DynTensor` buffers
//! (question 1 of #129, option A of ADR-0015: GGUF blocks stored as an `i32` `DynTensor`):
//!
//! - [`cube_parts`]: the CubeCL client, buffer handle and device of a tensor on a CubeCL device,
//!   through Burn's documented extension API (`Tensor::try_into_primitive::<Cube>()`).
//! - [`from_cube_handle`]: wraps a buffer a kernel wrote into a `DynTensor`
//!   (`Tensor::from_primitive::<Cube>()`).
//! - [`with_flex_bytes`]: the bytes of a contiguous tensor on the CPU (`flex`) backend, without a
//!   copy.
//! - [`cube_client`]: the client of a device id (option B: raw CubeCL buffers).
//!
//! Only CubeCL types cross into `polypous-quant`, which ADR-0007 allows to use CubeCL; no Burn
//! type appears in these signatures.

use crate::device::DeviceId;
use crate::tensor::{DType, DynTensor, Result, TensorError, with_rank};

/// The CubeCL side of a tensor on a CubeCL device (CUDA, Vulkan, Metal).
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

impl CubeParts {
    /// Whether the tensor is laid out contiguously (row-major, no gaps).
    pub fn is_contiguous(&self) -> bool {
        let mut expected = 1;
        for (&dim, &stride) in self.shape.iter().zip(&self.strides).rev() {
            if dim != 1 && stride != expected {
                return false;
            }
            expected *= dim;
        }
        true
    }
}

/// The CubeCL client, handle and device of `tensor`. Fails for tensors on the CPU (`flex`) and
/// for float tensors tracked by autodiff.
pub fn cube_parts(tensor: &DynTensor) -> Result<CubeParts> {
    #[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
    {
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
        Ok(CubeParts {
            client: primitive.client.clone(),
            handle: primitive.handle.clone(),
            device: primitive.device.clone(),
            shape: primitive.meta.shape().iter().copied().collect(),
            strides: primitive.meta.strides().iter().copied().collect(),
        })
    }
    #[cfg(not(any(feature = "cuda", feature = "vulkan", feature = "metal")))]
    {
        let _ = with_rank!(tensor.inner_ref(), t => t.dims());
        Err(TensorError::Backend {
            message: "no CubeCL backend is compiled in".to_string(),
        })
    }
}

/// Wraps `handle`, a contiguous buffer of `shape` elements of `dtype` on `device`'s CubeCL
/// client, as a `DynTensor`. The caller (a kernel launcher) guarantees that the buffer holds at
/// least `shape.product()` elements of `dtype`.
pub fn from_cube_handle(
    handle: cubecl::server::Handle,
    shape: &[usize],
    dtype: DType,
    device: DeviceId,
) -> Result<DynTensor> {
    #[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
    {
        use crate::tensor::{Inner, Kind, Ranked, dispatch_rank};
        use burn::backend::{BackendTypes, Cube};
        use burn::tensor::{Bool, Int, Tensor};
        // `burn_cubecl::tensor::CubeTensor`, named through the backend's associated type: Burn
        // re-exports the type itself only with its `wgpu` feature, not in a CUDA-only build.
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
    #[cfg(not(any(feature = "cuda", feature = "vulkan", feature = "metal")))]
    {
        let _ = (handle, shape, dtype);
        Err(TensorError::DeviceUnavailable {
            device,
            reason: "no CubeCL backend is compiled in".to_string(),
        })
    }
}

/// The compute client of `device` (a CubeCL device), after the normal device resolution
/// (enumeration check, Vulkan open set). It is the client Burn's tensors on that device use:
/// CubeCL keeps one per device and process.
pub fn cube_client(device: DeviceId) -> Result<cubecl::client::Client> {
    let burn_device = crate::tensor::resolve(device)?;
    match burn_device.as_dispatch() {
        #[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
        burn::backend::DispatchDevice::Cube(cube) => Ok(cube.client()),
        #[allow(unreachable_patterns)]
        _ => Err(TensorError::Backend {
            message: format!("{device} is not a CubeCL device"),
        }),
    }
}

/// Runs `f` on the bytes of `tensor`, a contiguous tensor on the CPU (`flex`) backend, without
/// copying them. The bytes are in host order (little-endian on every supported target).
pub fn with_flex_bytes<R>(tensor: &DynTensor, f: impl FnOnce(&[u8]) -> R) -> Result<R> {
    #[cfg(not(feature = "cpu"))]
    {
        let _ = (tensor, f);
        Err(TensorError::Backend {
            message: "the CPU backend is not compiled in".to_string(),
        })
    }
    #[cfg(feature = "cpu")]
    flex_bytes(tensor, f)
}

#[cfg(feature = "cpu")]
fn flex_bytes<R>(tensor: &DynTensor, f: impl FnOnce(&[u8]) -> R) -> Result<R> {
    use crate::tensor::Ranked;
    use burn::backend::Flex;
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
        .filter(|&(_, end)| end <= bytes.len());
    let Some((start, end)) = range else {
        return Err(TensorError::Backend {
            message: "the flex tensor's layout lies outside its buffer".to_string(),
        });
    };
    Ok(f(&bytes[start..end]))
}

/// The CubeCL memory usage of `device` as `(bytes_in_use, bytes_padding, bytes_reserved)`, every
/// stream of the device together.
pub fn cube_memory(device: DeviceId) -> Result<(u64, u64, u64)> {
    let client = cube_client(device)?;
    let usage = client.memory_report(cubecl::MemoryScope::Device).usage();
    Ok((
        usage.bytes_in_use,
        usage.bytes_padding,
        usage.bytes_reserved,
    ))
}

#[cfg(test)]
#[path = "quant_spike_attention_tests.rs"]
mod attention_tests;

/// The devices the spike's experiments run on: `POLYPOUS_SPIKE_DEVICES` (a comma-separated list
/// of device ids, for example `cuda:0,vulkan:discrete_gpu:0`), or else the CPU and every listed
/// GPU device, without software rasterizers unless `POLYPOUS_TEST_SOFTWARE_VULKAN=1`.
pub fn spike_devices() -> Vec<DeviceId> {
    use crate::device::{EnumerateOptions, list_devices};
    if let Ok(list) = std::env::var("POLYPOUS_SPIKE_DEVICES") {
        return list
            .split(',')
            .filter(|part| !part.trim().is_empty())
            .filter_map(|part| match part.parse::<DeviceId>() {
                Ok(id) => Some(id),
                Err(err) => {
                    tracing::warn!("POLYPOUS_SPIKE_DEVICES: {err}");
                    None
                }
            })
            .collect();
    }
    let options = EnumerateOptions {
        software_rasterizers: std::env::var("POLYPOUS_TEST_SOFTWARE_VULKAN")
            .is_ok_and(|v| v == "1"),
    };
    list_devices()
        .into_iter()
        .filter(|&id| {
            let skip = options.skips(id);
            if skip {
                tracing::info!(
                    "skipping {id}: software rasterizer (POLYPOUS_TEST_SOFTWARE_VULKAN=1)"
                );
            }
            !skip
        })
        .collect()
}

/// Waits until every queued operation on `device` has finished (a no-op on the CPU, whose
/// backend runs eagerly).
pub fn sync_device(device: DeviceId) -> Result<()> {
    if device == DeviceId::Cpu {
        return Ok(());
    }
    let client = cube_client(device)?;
    cubecl::future::block_on(client.sync()).map_err(|err| TensorError::Backend {
        message: format!("sync failed: {err:?}"),
    })
}
