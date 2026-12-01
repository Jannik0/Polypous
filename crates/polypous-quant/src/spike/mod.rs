//! **Spike only (#129), behind the off-by-default `spike` feature.** Prototypes and measurements
//! for keeping GGUF blocks on a device and launching Polypous's own CubeCL kernels on them;
//! results and the proposal are in ADR-0015 (Proposed) and the spike PR. Removed or replaced by the
//! production code of M3.
//!
//! - [`reference`]: the scalar CPU references (`Q8_0`, f16 scales, a `Q4_K`-style expression).
//! - [`llama`]: the tensors of Llama-3-8B `Q4_K_M`, computed from the architecture.
//! - [`kernels`]: the CubeCL prototypes and probes.
//! - This module: block storage as an `i32` `DynTensor` (option A) and the CPU path.
//!
//! The experiments are `#[ignore = "spike"]` tests in `tests.rs`; each prints one
//! `SPIKE <question> <device> key=value …` line per result.

pub mod kernels;
pub mod llama;
pub mod reference;

use polypous_backend::device::DeviceId;
use polypous_backend::quant_spike::with_flex_bytes;
use polypous_backend::{DType, DynTensor, TensorData};

/// Uploads raw block bytes to `device` as an `i32` `DynTensor` of `ceil(len / 4)` words (option A
/// of ADR-0015). The bytes are copied unchanged; the last word is padded with zeros. The tensor's
/// buffer comes from the device's normal memory pool, through Burn's own upload.
pub fn upload_blocks(bytes: &[u8], device: DeviceId) -> Result<DynTensor, String> {
    if bytes.is_empty() {
        return Err("no block bytes".to_string());
    }
    let words = bytes.len().div_ceil(4);
    let mut padded = Vec::new();
    padded
        .try_reserve_exact(words * 4)
        .map_err(|err| format!("{} bytes: {err}", words * 4))?;
    padded.extend_from_slice(bytes);
    padded.resize(words * 4, 0);
    // i32 words in little-endian order: the bytes as they are.
    let data =
        TensorData::new(DType::I32, vec![words as u64], padded).map_err(|e| e.to_string())?;
    DynTensor::from_data(&data, device).map_err(|err| err.to_string())
}

/// Runs `f` on the first `len` block bytes of `blocks`, an `i32` tensor on the CPU (`flex`),
/// without copying them.
pub fn with_cpu_blocks<R>(
    blocks: &DynTensor,
    len: usize,
    f: impl FnOnce(&[u8]) -> R,
) -> Result<R, String> {
    if blocks.dtype() != DType::I32 {
        return Err(format!(
            "blocks must be an i32 tensor, got {}",
            blocks.dtype()
        ));
    }
    with_flex_bytes(blocks, |bytes| {
        bytes
            .get(..len)
            .map(f)
            .ok_or_else(|| format!("the tensor holds {} bytes, not {len}", bytes.len()))
    })
    .map_err(|err| err.to_string())?
}

#[cfg(test)]
mod tests;
