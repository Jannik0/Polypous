//! Reference tests of `transformer.rope` and `transformer.attention` (graph-ir.md §3.4) against
//! the fixtures of testing-strategy.md §3.11 in `fixtures/small/ops/` (op sidecar schema 3:
//! `output_tolerances`, `scale`). The harness is `tests/reference/common.rs`: it compares rope's
//! pass-through features exactly, the cache ports exactly, the rest with the sum-relative or
//! elementwise class, and requires the ops to refuse tracked inputs (inference only, §3.1.11).
//!
//! ```text
//! cargo test -p polypous-backend --test reference_transformer -- --nocapture             # CPU
//! POLYPOUS_TEST_SOFTWARE_VULKAN=1 cargo test -p polypous-backend --features vulkan \
//!     --test reference_transformer -- --include-ignored --nocapture                     # + lavapipe
//! ```

#![allow(clippy::unwrap_used, clippy::expect_used)] // Test code: a panic is a test failure.

#[path = "reference/common.rs"]
mod common;

#[path = "reference/run_transformer.rs"]
mod runner;

use runner::run;

macro_rules! reference_tests {
    ($($name:ident => $op:literal),* $(,)?) => {
        mod cpu {
            $(
                #[test]
                fn $name() {
                    super::common::run_cpu($op, super::run);
                }
            )*
        }

        /// Every GPU device of every compiled-in GPU backend; lavapipe only with
        /// `POLYPOUS_TEST_SOFTWARE_VULKAN=1`.
        #[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
        mod gpu {
            $(
                #[test]
                #[ignore = "gpu"]
                fn $name() {
                    super::common::run_gpu($op, super::run);
                }
            )*
        }
    };
}

reference_tests! {
    transformer_rope => "transformer.rope",
    transformer_attention => "transformer.attention",
}

// ---- The in-place cache write (graph-ir.md §2.5, §3.4.2) ----

use polypous_backend::device::DeviceId;
use polypous_backend::ops::{AttentionMask, AttentionOptions, KvCache};
use polypous_backend::{DType, DynTensor, TensorData};

fn upload(dtype: DType, shape: &[u64], device: DeviceId) -> DynTensor {
    let n: u64 = shape.iter().product();
    let values: Vec<f32> = (0..n).map(|i| (i % 13) as f32 / 13.0).collect();
    let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    DynTensor::from_data(
        &TensorData::new(DType::F32, shape.to_vec(), bytes).unwrap(),
        device,
    )
    .unwrap()
    .cast(dtype)
    .unwrap()
}

/// Writes 3 tokens into an f16 cache of 64 positions and returns the identity of the cache's
/// buffer before and after, as `identity` reports it.
fn cache_buffers(device: DeviceId, identity: fn(&DynTensor) -> String) -> (String, String) {
    let q = upload(DType::F32, &[1, 8, 3, 16], device);
    let k = upload(DType::F32, &[1, 2, 3, 16], device);
    let v = upload(DType::F32, &[1, 2, 3, 16], device);
    let k_cache = upload(DType::F16, &[1, 2, 64, 16], device);
    let v_cache = upload(DType::F16, &[1, 2, 64, 16], device);
    let before = identity(&k_cache);
    let options = AttentionOptions {
        mask: AttentionMask::Causal,
        scale: None,
        softcap: None,
    };
    let cache = KvCache {
        k_cache,
        v_cache,
        past: 10,
    };
    let out = q.attention(k, v, Some(cache), &options).unwrap();
    let (k_cache, _) = out.cache.unwrap();
    (before, identity(&k_cache))
}

/// The cache keeps its buffer: Burn's `slice_assign` writes into it when the op holds the only
/// reference (no copy of the cache per token, §3.4.2). CPU: the address of the `flex` bytes.
#[test]
fn cache_write_is_in_place_cpu() {
    fn address(t: &DynTensor) -> String {
        polypous_backend::kernel_access::with_flex_bytes(t, |b| format!("{:p}", b.as_ptr()))
            .unwrap()
    }
    let (before, after) = cache_buffers(DeviceId::Cpu, address);
    assert_eq!(before, after, "the cache was copied");
}

/// The same on every GPU device: the CubeCL memory id and offset of the cache's buffer.
#[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
#[test]
#[ignore = "gpu"]
fn cache_write_is_in_place_gpu() {
    fn buffer(t: &DynTensor) -> String {
        let parts = polypous_backend::kernel_access::cube_parts(t).unwrap();
        format!(
            "{:?} {:?}",
            parts.handle.memory.descriptor().id,
            parts.handle.offset_start
        )
    }
    for device in common::gpu_devices() {
        let (before, after) = cache_buffers(device, buffer);
        assert_eq!(before, after, "{device}: the cache was copied");
        eprintln!("IN_PLACE {device}: cache buffer {before} before and after the write");
    }
}
