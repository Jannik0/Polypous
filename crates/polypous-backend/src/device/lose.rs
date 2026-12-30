//! **TEST ONLY** (features `test-fault-injection` and `vulkan`): lose a Vulkan device on purpose,
//! with wgpu's `Device::destroy`, to reproduce #241 where no device can be lost (lavapipe).
//!
//! [`open_losable_device`] creates the device's wgpu setup itself (`cubecl_wgpu::init_setup`,
//! which also registers CubeCL's client for the device), before anything else opens it, and keeps
//! a clone of its `wgpu::Device`; [`lose_device`] destroys it. Everything that uses the device
//! afterwards goes through the same CubeCL client, as on a device the driver lost.

use std::collections::HashMap;
use std::sync::{Mutex, PoisonError};

use super::info::DeviceId;

static DEVICES: Mutex<Option<HashMap<DeviceId, cubecl::wgpu::wgpu::Device>>> = Mutex::new(None);

/// Opens the Vulkan device `id` with a wgpu setup made here, so [`lose_device`] can destroy it.
/// Must come before any other use of `id` in the process (CubeCL keeps the first client).
///
/// # Errors
/// If `id` is not a Vulkan device of the enumeration, or CubeCL refuses the setup (the device was
/// opened already).
pub fn open_losable_device(id: DeviceId) -> Result<(), String> {
    let burn = super::resolve::resolve_device_alone(id)?;
    let burn::backend::DispatchDevice::Cube(cube) = burn.as_dispatch() else {
        return Err(format!("{id} is not a CubeCL device"));
    };
    let cubecl::Device::Wgpu(wgpu_device) = cube.clone() else {
        return Err(format!("{id} is not a wgpu device"));
    };
    let setup = cubecl::wgpu::try_init_setup::<cubecl::wgpu::Vulkan>(
        &wgpu_device,
        cubecl::wgpu::RuntimeOptions::default(),
    )
    .map_err(|e| format!("{id}: {e:?}"))?;
    DEVICES
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .get_or_insert_with(HashMap::new)
        .insert(id, setup.device.clone());
    tracing::warn!(target: "polypous", device = %id, "opened as losable (test only)");
    Ok(())
}

/// Destroys the wgpu device of `id` that [`open_losable_device`] opened, as a driver that loses
/// it would.
///
/// # Errors
/// If `id` wasn't opened with [`open_losable_device`].
pub fn lose_device(id: DeviceId) -> Result<(), String> {
    let device = DEVICES
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .as_ref()
        .and_then(|m| m.get(&id).cloned())
        .ok_or_else(|| format!("{id} was not opened with open_losable_device"))?;
    tracing::warn!(target: "polypous", device = %id, "destroying the wgpu device (test only)");
    device.destroy();
    Ok(())
}
