//! Backend kinds, device discovery and probing (spec: `docs/specs/placement.md` §1; ADR-0003,
//! ADR-0011, ADR-0013).
//!
//! These are the in-process building blocks. The prober process (ADR-0013, issue #14) runs
//! [`list_devices`], [`describe_device`] and [`probe_device`] in a separate process and sends the
//! results as JSON lines; every type here is serde-serializable with stable `snake_case` names.
//! Calling the functions that open devices in the app process is only safe for tests and the
//! in-process fallback: a broken GPU driver can crash the process natively.
//!
//! - [`list_devices`]: device ids of every compiled-in backend, without opening devices. Each
//!   backend is enumerated once per process and the list is reused (placement.md §1, "When
//!   enumeration happens").
//! - [`describe_device`]: opens a device and reads name, memory, identity, capabilities.
//! - [`enumerate_devices`] / [`enumerate_devices_with`]: both, for all devices. Software
//!   rasterizers (lavapipe, …) are listed but not opened unless [`EnumerateOptions`] opts in.
//! - [`probe_device`]: initialize, allocate, run a tiny kernel, compare the result.
//! - [`select_primary_gpu`]: the priority rule of placement.md §1, on a device list.
//!
//! The first open of any Vulkan device in the process (a tensor, [`describe_device`],
//! [`probe_device`]) opens every Vulkan device of the open set first, once (placement.md §1,
//! "Remaining window"; `open_set.rs`). The probe session opens devices one at a time instead.
//!
//! None of these functions fails or panics: problems become a [`DeviceStatus::Unavailable`].
//! Calls that touch devices are serialized by a process-wide lock, so they may be called from any
//! thread.

mod discover;
mod info;
#[cfg(all(feature = "test-fault-injection", feature = "vulkan"))]
mod lose;
mod open_set;
mod probe;
mod release;
mod resolve;
mod select;
pub(crate) mod wait;

pub use discover::{
    EnumerateOptions, EnumerationError, describe_device, enumerate_devices, enumerate_devices_with,
    list_backend_devices, list_devices, skipped_device, unprobed_device,
};
pub(crate) use discover::{describe_device_alone, device_id_of, enumeration_details};
pub use info::{
    AdapterKind, BackendKind, Capabilities, DeviceId, DeviceInfo, DeviceKind, DeviceStatus,
    PhysicalIdentity, UnavailableReason,
};
#[cfg(all(feature = "test-fault-injection", feature = "vulkan"))]
pub use lose::{lose_device, open_losable_device};
pub use open_set::{VulkanOpenStep, note_probe_results, vulkan_open_step};
pub use probe::probe_device;
pub(crate) use probe::probe_device_alone;
#[cfg(feature = "test-fault-injection")]
pub use release::SKIP_CLEANUP_VAR;
pub use release::{DeviceMemoryRelease, release_device_memory};
pub(crate) use resolve::resolve_device;
pub use select::{group_physical_devices, probe_order, probe_rank, select_primary_gpu};
#[cfg(feature = "test-fault-injection")]
pub use wait::hang_waits;
pub use wait::{
    DEFAULT_DEVICE_TIMEOUT, DeviceTimeoutScope, check_device_responding, device_timeout,
    device_timeout_scope, longest_wait, with_device_timeout,
};
