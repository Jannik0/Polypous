//! The upload barrier: every host upload to a Vulkan integrated GPU is followed by one kernel on
//! the same CubeCL stream, so that an upload freed before any kernel used it can't overwrite a
//! later upload into the same memory (upstream register M3-17, #260).
//!
//! # The race (CubeCL 0.11.3, `cubecl-wgpu`)
//!
//! On a Vulkan adapter of type `INTEGRATED_GPU`, CubeCL allocates every storage buffer in a
//! `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` memory type if the adapter has one, and keeps it
//! mapped (`backend/vulkan.rs`, `create_storage_buffer`, lines 247–302: `host_ptr`). An upload is a
//! `ScheduleTask::Write` (`compute/stream.rs`, `enqueue_task`, lines 308–333), which calls
//! `submit()` and then `write_mapped` (lines 732–763): a `memcpy` straight into the mapping when
//! `device.poll(PollType::Poll)` reports the queue idle, otherwise `write_to_buffer` (lines
//! 773–838), a `queue.write_buffer` that wgpu keeps as a *pending write* until the next
//! `queue.submit` (wgpu-core 30.0.1 `device/queue.rs`, lines 367–376: pending writes go ahead of
//! the next submitted command buffer, inserted at line 1691) or the next
//! `Queue::on_submitted_work_done` (line 1759, `flush_pending_writes`, which CubeCL's `sync` calls,
//! `compute/stream.rs` line 671). Two things make the copy unsafe:
//!
//! - `submit()` submits nothing while the stream has recorded no kernel (`submit_tasks`, lines
//!   869–873: `if self.tasks_count == 0 { return; }`), so a pending write stays pending;
//! - `poll` only reports on submitted work, so the queue looks idle while that write is pending.
//!
//! So: tensor A is uploaded while the GPU is busy (queued, pending); A is freed before anything
//! submits, and its pool slice is reused; tensor B is uploaded into it while the GPU is idle
//! (copied directly); the next submit then applies A's pending write on top of B. B silently holds
//! A's bytes. In the phase 1 reproduction of #260 a batch norm's `running_mean` held its
//! `running_var`, and a convolution's `weight` started with its `bias`.
//!
//! # Where an upload can be freed unused
//!
//! Through Polypous's API and the runtime, in many places: the facade's `Model::run` uploads every
//! call value before the runtime checks their names and shapes (a rejected call frees them all),
//! and before a later value's upload fails; a cancelled call frees its inputs before the first
//! node; an unused graph input is freed at the start of a run (`frees_at_start`) and a dead
//! constant right after its node, and the next node may upload host data (`core.constant`,
//! `core.arange`, an attention mask, top-k indices) before any kernel; a failed load frees the
//! param whose check failed. Fixing each place would leave every future `?` after an upload
//! exposed, so the guard sits in the upload path itself.
//!
//! # The workaround
//!
//! [`upload_barrier`] launches one fill kernel on a one-element tensor right after the upload, on
//! the calling thread's stream, while the uploaded tensor is still alive. CubeCL runs a stream's
//! tasks in the order they were registered (`cubecl-server` `stream/scheduler.rs`, `register`,
//! lines 282–294), and a launch counts as a recorded task (`compute/stream.rs`,
//! `register_pipeline`, line 1114: `tasks_count += 1`). So when the stream runs a later upload,
//! its `submit()` really submits (line 329), and wgpu applies every pending write, A's included,
//! before that upload's direct copy. The uploaded tensor can only be freed after the barrier was
//! registered, so no upload into its memory can come between them. The barrier's own
//! one-element output is freed at once; a kernel write is ordered by the queue, so reusing it is
//! safe.
//!
//! **Cost:** one small kernel per upload, and the next upload usually takes the queued path
//! (the GPU is still busy with the barrier). **Only on Vulkan `IntegratedGpu` adapters**, the only
//! devices on which CubeCL maps its buffers: not on discrete GPUs (their host-visible heap is the
//! BAR window, so CubeCL never takes that memory type there), not on CUDA, Metal (no mapped
//! storage without `vk_storage`, `compute/storage.rs` lines 182–199) or the CPU, and not on
//! lavapipe (a `Cpu` adapter). A Vulkan integrated GPU without such a memory type gets the
//! barrier too; it is harmless there.
//!
//! **TEST ONLY** (feature `test-fault-injection`): with `POLYPOUS_TEST_SKIP_UPLOAD_BARRIER=1` the
//! barrier is skipped, so the race can be reproduced on an affected device (the negative check of
//! #260's local verification); `upload_barrier_skipped` tells a test which mode it runs in.
//!
//! Recheck on every CubeCL upgrade: the barrier becomes unnecessary once `write_mapped` refuses
//! the direct copy while the queue has pending writes (the one-line guard that fixed the phase 1
//! reproduction).

use burn::tensor::{DType as BurnDType, Device, Int, Tensor};

use crate::device::{AdapterKind, DeviceId};

/// Whether uploads to `device` need [`upload_barrier`]: Vulkan integrated GPUs only.
pub(crate) fn needs_upload_barrier(device: DeviceId) -> bool {
    matches!(
        device,
        DeviceId::Vulkan {
            adapter: AdapterKind::IntegratedGpu,
            ..
        }
    )
}

/// Call right after a host upload to `device` (`id`), before the uploaded tensor can be dropped:
/// on a device that needs it ([`needs_upload_barrier`]) it records one kernel on the calling
/// thread's CubeCL stream (see the module documentation). Does nothing on other devices.
pub(crate) fn upload_barrier(device: &Device, id: DeviceId) {
    if needs_upload_barrier(id) && !skipped() {
        record_barrier(device);
    }
}

/// TEST ONLY (feature `test-fault-injection`): with this variable set to `1`, [`upload_barrier`]
/// does nothing, so the race of M3-17 can be reproduced.
#[cfg(feature = "test-fault-injection")]
pub const SKIP_BARRIER_VAR: &str = "POLYPOUS_TEST_SKIP_UPLOAD_BARRIER";

/// TEST ONLY (feature `test-fault-injection`): whether this process skips the upload barrier
/// ([`SKIP_BARRIER_VAR`] is `1`), so that a test can print which mode it ran in (the warning
/// below goes to `tracing`, which a test without a subscriber doesn't show).
#[cfg(feature = "test-fault-injection")]
pub fn upload_barrier_skipped() -> bool {
    skipped()
}

/// Whether [`SKIP_BARRIER_VAR`] is set (read once per process). Always `false` without the
/// test-only feature.
fn skipped() -> bool {
    #[cfg(feature = "test-fault-injection")]
    {
        static SKIPPED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *SKIPPED.get_or_init(|| {
            let skipped = std::env::var(SKIP_BARRIER_VAR).is_ok_and(|v| v == "1");
            if skipped {
                tracing::warn!(target: "polypous", "upload barrier skipped ({SKIP_BARRIER_VAR}=1)");
            }
            skipped
        })
    }
    #[cfg(not(feature = "test-fault-injection"))]
    {
        false
    }
}

/// The barrier itself: a fill of a one-element `i32` tensor (Burn 0.22.1's `int_zeros` on a
/// CubeCL device is `numeric::zeros`, an empty buffer and one `full_kernel` launch; no upload),
/// dropped at once. `i32` is stored on every GPU backend. Also used by the tests to run the
/// barrier on devices that don't need it.
pub(crate) fn record_barrier(device: &Device) {
    let _ = Tensor::<1, Int>::zeros([1], (device, BurnDType::I32));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_vulkan_integrated_gpus_need_the_barrier() {
        for index in 0..2 {
            assert!(needs_upload_barrier(DeviceId::Vulkan {
                adapter: AdapterKind::IntegratedGpu,
                index
            }));
        }
        for adapter in [
            AdapterKind::DiscreteGpu,
            AdapterKind::VirtualGpu,
            AdapterKind::Cpu,
            AdapterKind::Other,
        ] {
            assert!(!needs_upload_barrier(DeviceId::Vulkan {
                adapter,
                index: 0
            }));
        }
        assert!(!needs_upload_barrier(DeviceId::Metal {
            adapter: AdapterKind::IntegratedGpu,
            index: 0
        }));
        assert!(!needs_upload_barrier(DeviceId::Cuda { index: 0 }));
        assert!(!needs_upload_barrier(DeviceId::Cpu));
    }

    /// The barrier itself on every GPU device (the devices that don't need it included, so that
    /// lavapipe runs it): uploads freed unused, each followed by a barrier, then an upload that
    /// must read back as written. On a device without mapped buffers this can't show the race;
    /// it checks that the barrier leaves every value as it was.
    #[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
    #[test]
    #[ignore = "gpu"]
    fn the_barrier_keeps_uploads_intact_on_every_gpu() {
        use crate::device::{BackendKind, EnumerateOptions, list_devices};
        use crate::tensor::{DType, DynTensor, TensorData, resolve};

        let options = EnumerateOptions {
            software_rasterizers: std::env::var("POLYPOUS_TEST_SOFTWARE_VULKAN")
                .is_ok_and(|v| v == "1"),
        };
        let devices: Vec<DeviceId> = list_devices()
            .into_iter()
            .filter(|id| id.backend() != BackendKind::Cpu && !options.skips(*id))
            .collect();
        if devices.is_empty() {
            eprintln!("SKIP: no GPU device to test");
            return;
        }
        let data = |seed: u32| {
            let bytes = (0..256u32)
                .map(|i| (seed * 1000 + i) as f32)
                .flat_map(f32::to_le_bytes)
                .collect();
            TensorData::new(DType::F32, vec![256], bytes).expect("valid f32 data")
        };
        for device in devices {
            let burn_device = resolve(device).expect("a listed device");
            for round in 0..8 {
                let unused = DynTensor::from_data(&data(2 * round + 1), device).expect("upload");
                record_barrier(&burn_device);
                drop(unused);
                let expected = data(2 * round + 2);
                let kept = DynTensor::from_data(&expected, device).expect("upload");
                record_barrier(&burn_device);
                let read = kept.into_data().expect("read back");
                assert_eq!(read.bytes, expected.bytes, "{device}, round {round}");
            }
        }
    }
}
