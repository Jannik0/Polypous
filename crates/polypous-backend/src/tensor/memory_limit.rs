//! **TEST ONLY** (feature `test-fault-injection`, never in a release build): a device memory limit
//! that makes the backend's allocations fail as CubeCL's real out-of-memory does
//! (runtime.md §2 step 9, "Testing it"; owner decision P4 of #239/#240).
//!
//! The limit is `POLYPOUS_TEST_DEVICE_MEMORY_LIMIT_MIB` (whole MiB), read at the first allocation,
//! or what [`set_device_memory_limit`] last set. It is a **budget per device**: every allocation
//! through the backend's upload and fill entry points (`DynTensor::from_data`,
//! `kernel_access::upload_words`, `zeros`/`ones`/`full`) adds its bytes to the device's count,
//! and frees aren't subtracted (the CPU backend can't see them). An allocation that takes the
//! count past the limit fails:
//! - **on a CubeCL device as CubeCL fails**: the allocation itself succeeds, and the device keeps
//!   an `IoError::OutOfMemory` that the next [`DynTensor::check_buffers`] on that device returns
//!   as the `ServerError` CubeCL would give, and the next read returns as the text Burn makes of
//!   it, so both go through the classification of [`super::device_error`] (M3-4: CubeCL reports
//!   a failed allocation only at the next read). It is reported once.
//! - **on the CPU at once**: the upload returns [`TensorError::OutOfMemory`] with CubeCL's message
//!   (the CPU backend allocates on the host, where nothing is deferred).
//!
//! [`DynTensor::check_buffers`]: super::DynTensor::check_buffers

use std::collections::HashMap;
use std::sync::{Mutex, MutexGuard, PoisonError};

use crate::device::DeviceId;

use super::TensorError;

/// The variable that sets the limit, in MiB.
pub const LIMIT_VAR: &str = "POLYPOUS_TEST_DEVICE_MEMORY_LIMIT_MIB";

#[derive(Default)]
struct State {
    /// `None` until the variable was read or a limit was set.
    limit: Option<Option<u64>>,
    /// The bytes counted per device since the limit was set.
    charged: HashMap<DeviceId, u64>,
    /// The size of a failed allocation that a CubeCL device reports at its next check or read.
    pending: HashMap<DeviceId, u64>,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

fn state() -> MutexGuard<'static, Option<State>> {
    STATE.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Sets the limit in bytes (`None`: no limit), replacing the variable's, and starts every
/// device's count at zero. Pending failures are dropped.
pub fn set_device_memory_limit(bytes: Option<u64>) {
    *state() = Some(State {
        limit: Some(bytes),
        ..State::default()
    });
}

/// The limit of the variable: whole MiB, else none (an unparsable value is logged).
fn limit_from_env() -> Option<u64> {
    let value = std::env::var(LIMIT_VAR).ok()?;
    match value.trim().parse::<u64>() {
        Ok(mib) => Some(mib.saturating_mul(1 << 20)),
        Err(_) => {
            tracing::warn!(variable = LIMIT_VAR, %value, "not a whole number of MiB; no limit");
            None
        }
    }
}

/// CubeCL 0.11.3's message of a failed allocation of `size` bytes (`IoError::OutOfMemory`), with
/// the note that the limit caused it.
pub(crate) fn message(size: u64) -> String {
    format!("out of device memory allocating {size} bytes (the test-only limit {LIMIT_VAR})")
}

/// Counts an allocation of `bytes` on `device`. `Err` on the CPU past the limit; on a CubeCL
/// device past the limit the failure is kept for the next check or read.
pub(crate) fn charge(device: DeviceId, bytes: usize) -> Result<(), TensorError> {
    let mut guard = state();
    let state = guard.get_or_insert_with(State::default);
    let limit = *state.limit.get_or_insert_with(limit_from_env);
    let Some(limit) = limit else {
        return Ok(());
    };
    let bytes = bytes as u64;
    let count = state.charged.entry(device).or_insert(0);
    *count = count.saturating_add(bytes);
    if *count <= limit {
        return Ok(());
    }
    tracing::debug!(%device, bytes, limit, "the test-only device memory limit fails an allocation");
    if device == DeviceId::Cpu {
        return Err(TensorError::OutOfMemory {
            device: device.to_string(),
            message: message(bytes),
        });
    }
    state.pending.entry(device).or_insert(bytes);
    Ok(())
}

/// The size of the failed allocation `device` has to report, if any; reported once.
pub(crate) fn take_pending(device: DeviceId) -> Option<u64> {
    state().as_mut()?.pending.remove(&device)
}
