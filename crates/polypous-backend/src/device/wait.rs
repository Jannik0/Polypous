//! Deadlines on the backend's blocking device waits, and the devices that stopped responding
//! (placement.md §1, "Devices that stop responding"; runtime.md §5; #241).
//!
//! # Why a deadline
//!
//! A read, a sync or a buffer check blocks until the device has run the queued work. A lost
//! device can make that wait never end: CubeCL 0.11.3's wgpu runtime completes a read through a
//! poll thread (`cubecl-wgpu` `compute/poll.rs`) that dies when wgpu's `Device::poll` panics on
//! the lost device ("Parent device is lost", upstream register M3-15), and CubeCL has no public
//! lost-device query, so the read in progress waits forever. Every blocking wait of the backend
//! therefore goes through [`wait`], which gives up after the deadline.
//!
//! # How
//!
//! A read runs whole inside the job: Burn returns CubeCL's lazy `Bytes`, which copy the device
//! memory on first access, so the job materializes them (`tensor::host_data`) before it
//! returns.
//!
//! CubeCL offers async reads, but polling one on the calling thread with a deadline doesn't bound
//! the wait: the first poll hands the read to CubeCL's device thread and blocks until that thread
//! takes it (`submit_blocking`), and on CUDA, and in `memory_cleanup` on wgpu, the device thread
//! itself blocks in the driver. So the wait runs on a **waiter thread** and the caller waits for
//! its answer with a timeout. Waiter threads are pooled (one per wait running at the same time,
//! normally one per device in use) and live for the whole process; a wait costs a channel
//! hand-off to it and back (about 23 µs on a 4-vCPU cloud VM, #241). The waiter runs the job on the
//! caller's CubeCL stream (`StreamId::executes`), so the work and its ordering are what they would
//! be on the calling thread.
//!
//! When the deadline passes, the caller gets [`TensorError::DeviceNotResponding`] naming the
//! device; when the job panics (CubeCL passes its device thread's panics on to the caller, and
//! on a lost device its reads fail inside an `expect`), [`TensorError::DeviceFailed`] with the
//! panic's message. Either way the device is marked as not responding for the rest of the
//! process: every later
//! wait on it, and every later use of it ([`resolve_device`](super::resolve)), fails at once with
//! [`TensorError::DeviceUnavailable`] and never waits again. The abandoned wait stays blocked:
//! its waiter thread is leaked (it never returns to the pool unless the device answers after
//! all), and so is what the job holds (the tensor being read).
//!
//! On the CPU nothing is deferred (Burn's `flex` backend computes on the calling thread), so its
//! "waits" run inline and have no deadline, except under the test-only hang below.
//!
//! # The deadline's value
//!
//! [`DEFAULT_DEVICE_TIMEOUT`] (300 s), or what the innermost [`with_device_timeout`] on the
//! calling thread set: the facade sets its `EngineConfig::device_timeout_ms` around every call
//! that uses a device (public-api.md §1.2). The longest wait per device is kept
//! ([`longest_wait`]) and logged at `debug` whenever it grows, so a run shows the margin.
//!
//! # Testing it
//!
//! **TEST ONLY** (feature `test-fault-injection`): [`hang_waits`] makes the next waits on a
//! device never finish (the job is replaced by one that parks forever), so the deadline can be
//! checked on every OS without a lost device.

use std::cell::Cell;
use std::collections::HashMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use super::info::DeviceId;
use crate::tensor::TensorError;

/// The deadline of a blocking device wait when no [`with_device_timeout`] is in effect.
pub const DEFAULT_DEVICE_TIMEOUT: Duration = Duration::from_secs(300);

std::thread_local! {
    /// The deadline [`with_device_timeout`] set on this thread, innermost first.
    static TIMEOUT: Cell<Option<Duration>> = const { Cell::new(None) };
}

/// Runs `f` with `timeout` as the deadline of every blocking device wait on this thread (the
/// previous deadline is restored afterwards, also on unwind). Waits on other threads keep theirs.
pub fn with_device_timeout<T>(timeout: Duration, f: impl FnOnce() -> T) -> T {
    let _scope = device_timeout_scope(timeout);
    f()
}

/// Sets `timeout` as the deadline of every blocking device wait on this thread until the
/// returned scope is dropped, which restores the previous one ([`with_device_timeout`] as a
/// guard). The scope stays on its thread (it is not `Send`).
pub fn device_timeout_scope(timeout: Duration) -> DeviceTimeoutScope {
    DeviceTimeoutScope {
        previous: TIMEOUT.with(|t| t.replace(Some(timeout))),
        _thread: std::marker::PhantomData,
    }
}

/// [`device_timeout_scope`]'s guard.
#[must_use = "the deadline is restored when the scope is dropped"]
#[derive(Debug)]
pub struct DeviceTimeoutScope {
    previous: Option<Duration>,
    /// Not `Send`: the deadline is the thread's.
    _thread: std::marker::PhantomData<*const ()>,
}

impl Drop for DeviceTimeoutScope {
    fn drop(&mut self) {
        TIMEOUT.with(|t| t.set(self.previous));
    }
}

/// The deadline of a wait on this thread now.
pub fn device_timeout() -> Duration {
    TIMEOUT.with(Cell::get).unwrap_or(DEFAULT_DEVICE_TIMEOUT)
}

/// Process-wide facts about waits: which devices stopped responding, the longest waits.
#[derive(Default)]
struct State {
    /// Devices whose wait ran past its deadline, with the error's text.
    lost: Vec<(DeviceId, String)>,
    /// The longest wait that finished, per device.
    longest: HashMap<DeviceId, Duration>,
    /// TEST ONLY: per device, how many of the next waits pass first, and how many then hang.
    #[cfg(feature = "test-fault-injection")]
    hangs: HashMap<DeviceId, (u64, u64)>,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

fn with_state<T>(f: impl FnOnce(&mut State) -> T) -> T {
    let mut guard = STATE.lock().unwrap_or_else(PoisonError::into_inner);
    f(guard.get_or_insert_with(State::default))
}

/// Why `device` can't be used any more because a wait on it ran past its deadline, if it did.
pub(crate) fn not_responding(device: DeviceId) -> Option<String> {
    with_state(|s| {
        s.lost
            .iter()
            .find(|(id, _)| *id == device)
            .map(|(_, why)| why.clone())
    })
}

/// `Ok` unless a wait on `device` ran past its deadline earlier in this process; then
/// [`TensorError::DeviceUnavailable`] with the reason. Never waits.
pub fn check_device_responding(device: DeviceId) -> Result<(), TensorError> {
    match not_responding(device) {
        None => Ok(()),
        Some(why) => Err(refused(device, &why)),
    }
}

fn refused(device: DeviceId, why: &str) -> TensorError {
    TensorError::DeviceUnavailable {
        device,
        reason: format!(
            "it failed or stopped responding earlier in this process and is not used again ({why})"
        ),
    }
}

/// The longest blocking wait on `device` that finished in this process, if any.
pub fn longest_wait(device: DeviceId) -> Option<Duration> {
    with_state(|s| s.longest.get(&device).copied())
}

/// TEST ONLY: after the next `skip` waits on `device`, the `count` waits that follow never
/// finish, as on a lost device (`count` 0 stops it).
#[cfg(feature = "test-fault-injection")]
pub fn hang_waits(device: DeviceId, skip: u64, count: u64) {
    with_state(|s| {
        s.hangs.insert(device, (skip, count));
    });
}

/// Whether this wait on `device` is one of the hanging ones ([`hang_waits`]).
fn take_hang(device: DeviceId) -> bool {
    #[cfg(feature = "test-fault-injection")]
    {
        with_state(|s| match s.hangs.get_mut(&device) {
            Some((skip, _)) if *skip > 0 => {
                *skip -= 1;
                false
            }
            Some((_, n)) if *n > 0 => {
                *n -= 1;
                true
            }
            _ => false,
        })
    }
    #[cfg(not(feature = "test-fault-injection"))]
    {
        let _ = device;
        false
    }
}

/// A job for a waiter thread.
type Job = Box<dyn FnOnce() + Send + 'static>;

/// The idle waiter threads, each reached through its channel.
static IDLE: Mutex<Vec<mpsc::Sender<Job>>> = Mutex::new(Vec::new());

fn idle() -> MutexGuard<'static, Vec<mpsc::Sender<Job>>> {
    IDLE.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Hands `job` to an idle waiter thread, or to a new one.
fn dispatch(job: Job) -> Result<(), TensorError> {
    let mut job = job;
    // A waiter that ended (it can't, short of a process abort) gives its job back: try the next.
    loop {
        let next = idle().pop();
        let Some(sender) = next else { break };
        match sender.send(job) {
            Ok(()) => return Ok(()),
            Err(mpsc::SendError(back)) => job = back,
        }
    }
    let (sender, receiver) = mpsc::channel::<Job>();
    let own = sender.clone();
    std::thread::Builder::new()
        .name("polypous-device-wait".into())
        .spawn(move || {
            for job in receiver {
                job();
                // Back to the pool only once the job returned: an abandoned wait keeps its
                // thread.
                idle().push(own.clone());
            }
        })
        .map_err(|err| TensorError::Backend {
            message: format!("could not start a device wait thread: {err}"),
        })?;
    sender.send(job).map_err(|_| TensorError::Backend {
        message: "the device wait thread ended at once".into(),
    })
}

/// Runs `job`, a blocking wait on `device` (`what` names it in the error: "a read", "a buffer
/// check", …), with the deadline of [`device_timeout`]. See the module documentation.
///
/// # Errors
/// [`TensorError::DeviceUnavailable`] at once if a wait on `device` ran past its deadline or
/// panicked before; [`TensorError::DeviceNotResponding`] if this one runs past it;
/// [`TensorError::DeviceFailed`] if `job` panics on the waiter thread (the device is then marked
/// as after a timeout). On the CPU, where the job runs inline, a panic unwinds as before.
pub(crate) fn wait<T: Send + 'static>(
    device: DeviceId,
    what: &str,
    job: impl FnOnce() -> T + Send + 'static,
) -> Result<T, TensorError> {
    check_device_responding(device)?;
    let hang = take_hang(device);
    if device == DeviceId::Cpu && !hang {
        return Ok(job());
    }
    let timeout = device_timeout();
    let (sender, receiver) = mpsc::sync_channel(1);
    // CubeCL's stream of the calling thread, so the waiter's work goes where the caller's went.
    let stream = burn::tensor::StreamId::current();
    let run = move || {
        if hang {
            loop {
                std::thread::park();
            }
        }
        let _ = sender.send(catch_unwind(AssertUnwindSafe(move || stream.executes(job))));
    };
    let started = Instant::now();
    dispatch(Box::new(run))?;
    match receiver.recv_timeout(timeout) {
        Ok(Ok(value)) => {
            note_wait(device, started.elapsed(), timeout);
            Ok(value)
        }
        Ok(Err(panic)) => Err(failed(device, what, panic.as_ref())),
        Err(RecvTimeoutError::Timeout) => Err(give_up(device, what, timeout)),
        Err(RecvTimeoutError::Disconnected) => Err(TensorError::Backend {
            message: format!("{what} on device {device} ended without an answer"),
        }),
    }
}

/// Keeps and logs the longest wait of `device`.
fn note_wait(device: DeviceId, took: Duration, timeout: Duration) {
    let longer = with_state(|s| {
        let longest = s.longest.entry(device).or_default();
        let longer = took > *longest;
        if longer {
            *longest = took;
        }
        longer
    });
    if longer {
        tracing::debug!(
            target: "polypous",
            %device,
            wait_ms = took.as_secs_f64() * 1e3,
            deadline_s = timeout.as_secs_f64(),
            "longest device wait so far"
        );
    }
}

/// Marks `device` as not responding and returns the error of the wait that ran out.
fn give_up(device: DeviceId, what: &str, timeout: Duration) -> TensorError {
    let message = format!(
        "{what} did not finish within {} s, so the device may have been lost (a driver reset or \
         a GPU fault); it is not used again in this process",
        format_secs(timeout)
    );
    with_state(|s| {
        if !s.lost.iter().any(|(id, _)| *id == device) {
            s.lost.push((
                device,
                format!("{what} did not finish within {} s", format_secs(timeout)),
            ));
        }
    });
    tracing::error!(target: "polypous", %device, "{message}; the wait is left blocked in a background thread");
    TensorError::DeviceNotResponding {
        device: device.to_string(),
        message,
    }
}

/// Marks `device` as not usable for the rest of the process (`why` is kept for the refusals), as
/// after a timeout: a wait that panicked, or a read whose device copy failed
/// (`tensor::device_error::from_read_message`).
pub(crate) fn mark_failed(device: DeviceId, why: &str) {
    with_state(|s| {
        if !s.lost.iter().any(|(id, _)| *id == device) {
            s.lost.push((device, why.to_string()));
        }
    });
}

/// Marks `device` as failed after its wait `what` panicked (CubeCL resumes its device thread's
/// panics in the caller, as on a lost device) and returns the error, with the panic's message.
fn failed(device: DeviceId, what: &str, panic: &(dyn std::any::Any + Send)) -> TensorError {
    let text = panic
        .downcast_ref::<&str>()
        .map(|s| (*s).to_string())
        .or_else(|| panic.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "a panic without a message".to_string());
    let message = format!(
        "{what} panicked ({}), so the device may have been lost (a driver reset or a GPU fault); \
         it is not used again in this process",
        text.replace('\n', " | ")
    );
    mark_failed(device, &format!("{what} panicked"));
    tracing::error!(target: "polypous", %device, "{message}");
    TensorError::DeviceFailed {
        device: device.to_string(),
        message,
    }
}

/// `300`, `0.5`: seconds without trailing zeros.
fn format_secs(d: Duration) -> String {
    let ms = d.as_millis();
    if ms.is_multiple_of(1000) {
        format!("{}", ms / 1000)
    } else {
        format!("{}", d.as_secs_f64())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_scope_sets_and_restores_the_deadline() {
        assert_eq!(device_timeout(), DEFAULT_DEVICE_TIMEOUT);
        with_device_timeout(Duration::from_millis(5), || {
            assert_eq!(device_timeout(), Duration::from_millis(5));
            with_device_timeout(Duration::from_secs(1), || {
                assert_eq!(device_timeout(), Duration::from_secs(1));
            });
            assert_eq!(device_timeout(), Duration::from_millis(5));
        });
        let _ = catch_unwind(|| with_device_timeout(Duration::from_secs(2), || panic!("unwind")));
        assert_eq!(device_timeout(), DEFAULT_DEVICE_TIMEOUT);
    }

    #[test]
    fn seconds_are_formatted_without_trailing_zeros() {
        assert_eq!(format_secs(Duration::from_secs(300)), "300");
        assert_eq!(format_secs(Duration::from_millis(500)), "0.5");
    }

    #[test]
    fn a_wait_returns_its_value_and_a_panic_fails_the_device() {
        // An id no test opens: `wait` doesn't resolve it, it only runs the job on a waiter.
        let device = DeviceId::Cuda { index: 9_001 };
        assert_eq!(wait(device, "a read", || 7), Ok(7));
        assert!(longest_wait(device).is_some());
        let err = wait(device, "a read", || -> u8 { panic!("job panic") }).unwrap_err();
        let TensorError::DeviceFailed {
            device: named,
            message,
        } = &err
        else {
            panic!("{err:?}");
        };
        assert_eq!(named, "cuda:9001");
        assert!(message.contains("a read panicked (job panic)"), "{message}");
        // The device is refused from then on; another device's waiter still works.
        assert!(matches!(
            wait(device, "a read", || 8),
            Err(TensorError::DeviceUnavailable { .. })
        ));
        assert_eq!(wait(DeviceId::Cuda { index: 9_004 }, "a read", || 9), Ok(9));
    }

    /// #241's check of the deadline on every OS (the test-only hang stands for a lost device).
    #[cfg(feature = "test-fault-injection")]
    #[test]
    fn a_wait_past_its_deadline_fails_and_the_device_is_refused_after() {
        let device = DeviceId::Cuda { index: 9_002 };
        hang_waits(device, 1, 1);
        // The first wait passes.
        assert_eq!(wait(device, "a read", || 0), Ok(0));
        let started = Instant::now();
        let err = with_device_timeout(Duration::from_millis(200), || wait(device, "a read", || 1))
            .unwrap_err();
        let took = started.elapsed();
        assert!(took >= Duration::from_millis(200), "{took:?}");
        assert!(took < Duration::from_secs(20), "{took:?}");
        let TensorError::DeviceNotResponding {
            device: named,
            message,
        } = &err
        else {
            panic!("{err:?}");
        };
        assert_eq!(named, "cuda:9002");
        assert!(message.contains("did not finish within 0.2 s"), "{message}");
        assert!(message.contains("may have been lost"), "{message}");
        // Refused at once from then on, also with a long deadline: no new wait.
        let started = Instant::now();
        let again = wait(device, "a buffer check", || 2).unwrap_err();
        assert!(started.elapsed() < Duration::from_secs(5));
        assert!(
            matches!(&again, TensorError::DeviceUnavailable { device: d, reason }
                if *d == device && reason.contains("stopped responding")),
            "{again:?}"
        );
        assert!(check_device_responding(device).is_err());
        assert!(not_responding(DeviceId::Cuda { index: 9_003 }).is_none());
    }
}
