//! A real CubeCL allocation error takes the out-of-memory path (runtime.md §2 step 9, §5 "Device
//! out of memory"; #240): an upload one page past the device's largest buffer, which the runtime's
//! size checks never let through (runtime.md §2 step 4), fails inside CubeCL's dynamic pool with
//! `IoError::BufferTooBig`. CubeCL defers it (M3-4): `DynTensor::from_data` returns a tensor, and
//! - `DynTensor::check_buffers` returns the `ServerError` (`Several` → `Unwritten` → `Io`), which
//!   the classification counts as out of memory by its variant;
//! - a read of a tensor computed from it returns the text Burn makes of the error, which the
//!   classification counts as out of memory by its message;
//! - the device is still usable afterwards.
//!
//! The driver's own out-of-memory (`IoError::OutOfMemory`) can't be forced here: lavapipe
//! allocates host memory, and the process is killed by the kernel (or, under `ulimit -v`, crashes)
//! before Vulkan reports `VK_ERROR_OUT_OF_DEVICE_MEMORY`. The test-only device memory limit
//! (`crates/polypous/tests/device_oom.rs`) gives that variant, and the 8B on the RTX 3060 gives
//! the real one (#239, Windows).
//!
//! The persistent pool (`kernel_access::upload_words`) accepts such an upload and its read panics
//! in a CubeCL thread (upstream register M3-12), so only the dynamic pool is tested here.
//!
//! The upload needs host memory of the device's largest buffer: devices whose largest buffer is
//! above 2 GiB (the RTX 3060 through Vulkan, about 5.9 GiB) are skipped.
//!
//! ```text
//! VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json POLYPOUS_TEST_SOFTWARE_VULKAN=1 \
//!   cargo test -p polypous-backend --features vulkan --test device_errors -- --include-ignored --nocapture
//! ```

#![allow(clippy::unwrap_used, clippy::expect_used)] // Test code: a panic is a test failure.

#[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
#[path = "reference/common.rs"]
mod common;

#[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
#[test]
#[ignore = "gpu"]
fn a_buffer_past_the_largest_is_out_of_memory_at_the_next_check_or_read() {
    use polypous_backend::{DType, DynTensor, TensorData, TensorError, kernel_access};
    for device in common::gpu_devices() {
        let limit = kernel_access::max_buffer_bytes(device).unwrap();
        if limit > 2 << 30 {
            eprintln!("SKIP device {device}: largest buffer {limit} B, above 2 GiB of host memory");
            continue;
        }
        let too_large = || {
            let n = limit / 4 + 1024;
            let data = TensorData::new(DType::F32, vec![n as u64], vec![0u8; n * 4]).unwrap();
            DynTensor::from_data(&data, device).expect("CubeCL defers the failure")
        };
        let is_oom = |e: &TensorError| match e {
            TensorError::OutOfMemory {
                device: d, message, ..
            } => *d == device.to_string() && message.contains("can't allocate buffer of size"),
            _ => false,
        };

        let t = too_large();
        let checked = DynTensor::check_buffers(&[&t]).unwrap_err();
        eprintln!("{device}: check_buffers: {checked}");
        assert!(is_oom(&checked), "{device}: {checked:?}");
        drop(t);

        let sum = too_large().sum(None, false).unwrap();
        let read = sum.to_data().unwrap_err();
        eprintln!("{device}: a read of a sum of it: {read}");
        assert!(is_oom(&read), "{device}: {read:?}");
        drop(sum);

        let small = TensorData::new(DType::F32, vec![4], 2f32.to_le_bytes().repeat(4)).unwrap();
        let t = DynTensor::from_data(&small, device).unwrap();
        DynTensor::check_buffers(&[&t]).unwrap();
        assert_eq!(t.to_data().unwrap(), small, "{device}: usable afterwards");
    }
}
