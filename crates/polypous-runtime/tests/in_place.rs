//! The in-place KV cache (runtime.md §7.2): a session's decode steps write into the same cache
//! buffers and allocate nothing that stays; `reset` (§7.5) writes zeros into the same buffers
//! without allocating. On the CPU the memory is the heap, counted by this binary's global
//! allocator; on a GPU it is the device's tensor pools, read through `polypous-backend`'s
//! test-only queries (feature `test-memory-queries`), which also give the buffer identity.
//!
//! What is checked: the cache buffers keep their identity throughout, the memory in use is
//! constant over decode steps that repeat one shape (a leak fails there) and across `reset`. What
//! is only reported: the memory over decode steps with a growing key length, where every step is
//! a new kernel shape. The backend keeps launch metadata per kernel shape (upstream register
//! M3-10): in the auxiliary memory on Vulkan, in the tensor pools on CUDA (80 bytes per new shape
//! on the reference machine), bounded by the number of distinct shapes (owner decision after
//! PR 221's Windows run).
//!
//! Its own test binary, and its tests hold a lock: the allocator counts every thread of the
//! process.
//!
//! ```text
//! cargo test -p polypous-runtime --test in_place -- --nocapture
//! cargo test -p polypous-runtime --features vulkan --test in_place -- --include-ignored --nocapture
//! ```

#![allow(clippy::unwrap_used, clippy::expect_used)] // Test code: a panic is a test failure.
#![allow(unsafe_code)] // The counting allocator (test only).

mod support;

use std::alloc::{GlobalAlloc, Layout, System};
use std::path::Path;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicI64, Ordering};

use polypous_backend::device::DeviceId;
use polypous_backend::test_queries::{buffer_identity, memory_in_use};
use polypous_ir::Graph;
use polypous_runtime::{Model, Plan, PlanOptions, RunOptions, Session, WeightFile};
use support::*;

/// Bytes allocated and not yet freed, over the whole process.
static LIVE: AtomicI64 = AtomicI64::new(0);

struct Counting;

// SAFETY: every method forwards to `System` with the same arguments and only adds bookkeeping.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: forwarded unchanged.
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            LIVE.fetch_add(layout.size() as i64, Ordering::Relaxed);
        }
        p
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: forwarded unchanged.
        unsafe { System.dealloc(ptr, layout) };
        LIVE.fetch_sub(layout.size() as i64, Ordering::Relaxed);
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: forwarded unchanged.
        let p = unsafe { System.alloc_zeroed(layout) };
        if !p.is_null() {
            LIVE.fetch_add(layout.size() as i64, Ordering::Relaxed);
        }
        p
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // SAFETY: forwarded unchanged.
        let p = unsafe { System.realloc(ptr, layout, new_size) };
        if !p.is_null() {
            LIVE.fetch_add(new_size as i64 - layout.size() as i64, Ordering::Relaxed);
        }
        p
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// Held by every test: a test on another thread would allocate while the CPU test counts.
static SERIAL: Mutex<()> = Mutex::new(());

const MAX_CTX: u64 = 64;
const DECODE_STEPS: usize = 24;
const WARM_UP: usize = 4;

/// The memory in use on `device`: its tensor pools on a GPU, the heap on the CPU; and on a GPU
/// the auxiliary memory (reported only).
fn in_use(device: DeviceId) -> (i64, Option<u64>) {
    match memory_in_use(device).unwrap() {
        Some(m) => (m.pools as i64, Some(m.auxiliary)),
        None => (LIVE.load(Ordering::Relaxed), None),
    }
}

/// Repeats of one decode step at a fixed position, after the growing steps: every repeat has the
/// same shapes, so memory a cache keeps per new kernel shape stays constant there, and a leak
/// doesn't.
const REPEATS: usize = 50;

/// `first`, `last`, the step count and the set of per-step differences of `sizes`, for a failure.
fn compact(sizes: &[i64]) -> String {
    let diffs: std::collections::BTreeSet<i64> = sizes.windows(2).map(|w| w[1] - w[0]).collect();
    format!(
        "{} → {} bytes over {} steps, per-step differences {diffs:?}",
        sizes.first().copied().unwrap_or(0),
        sizes.last().copied().unwrap_or(0),
        sizes.len()
    )
}

/// Runs the `decoder_layer` fixture (f32 KV cache, max_ctx 64) on `device` as a prefill, decode
/// steps with a growing key length, [`REPEATS`] decode steps at one fixed position, a reset and a
/// prefill after it. Checks that both caches keep their buffer throughout, that the memory in use
/// is constant over the repeats and across the reset, and that the reset gives zeros; the memory
/// over the growing steps is reported, not checked (module docs). Prints its `IN_PLACE`, `REPEAT`, `RESET` and `AUXILIARY` lines
/// and returns every failure (empty if it passed); it continues after a failed check.
fn decode(device: DeviceId) -> Vec<String> {
    let mut failures = Vec::new();
    let mut check = |ok: bool, message: String| {
        if !ok {
            failures.push(format!("{device}: {message}"));
        }
    };
    let dir =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/small/models/decoder_layer");
    let graph = Graph::from_json(&std::fs::read(dir.join("model.graph.json")).unwrap()).unwrap();
    let plan = Plan::new(&graph, PlanOptions::new(device)).unwrap();
    let weights = WeightFile::open(dir.join("model.safetensors")).unwrap();
    let model = Arc::new(Model::load(plan, &weights).unwrap());
    let mut session = Session::new(model, &[("batch", 1), ("max_ctx", MAX_CTX)]).unwrap();
    let identity = |s: &Session| {
        (
            buffer_identity(s.state_entry("k_cache").unwrap()).unwrap(),
            buffer_identity(s.state_entry("v_cache").unwrap()).unwrap(),
        )
    };
    let step = |s: &mut Session, seq: usize, past: i64, seed: u64| {
        let inputs = vec![
            (
                "x".to_owned(),
                f32_tensor(&[1, seq, 32], &values(seq * 32, seed), device),
            ),
            ("past".to_owned(), i64_tensor(&[1], &[past], device)),
        ];
        let out = s.run(inputs, None, &RunOptions::default()).unwrap();
        // Read the output, so the step's work has finished before memory is measured.
        let _ = read_f32(&out[0].1);
    };
    let first = identity(&session);
    step(&mut session, 5, 0, 1);
    check(
        identity(&session) == first,
        "the prefill copied a cache".into(),
    );

    // Growing key lengths.
    let mut warm = 0;
    // Allocated before measuring: their own growth would count on the CPU.
    let mut sizes = Vec::with_capacity(DECODE_STEPS);
    let mut auxiliary = Vec::with_capacity(DECODE_STEPS);
    let mut copied = None;
    for k in 0..DECODE_STEPS {
        step(&mut session, 1, 5 + k as i64, 100 + k as u64);
        if copied.is_none() && identity(&session) != first {
            copied = Some(k);
        }
        let (used, aux) = in_use(device);
        if let Some(aux) = aux {
            auxiliary.push(aux);
        }
        if k + 1 == WARM_UP {
            warm = used;
        }
        if k + 1 >= WARM_UP {
            sizes.push(used);
        }
    }
    if let Some(k) = copied {
        check(false, format!("decode step {k} copied a cache"));
    }
    check(
        session.min_filled() == Some(5 + DECODE_STEPS),
        format!(
            "filled is {:?} after the decode steps",
            session.min_filled()
        ),
    );
    let last = sizes.last().copied().unwrap_or(warm);
    eprintln!(
        "IN_PLACE {device}: memory in use {warm} bytes after {WARM_UP} decode steps, {last} after \
         {DECODE_STEPS}; k_cache buffer {} throughout{}",
        first.0,
        if copied.is_some() {
            " (NOT: copied)"
        } else {
            ""
        }
    );
    // Reported only: every growing step is a new kernel shape (module docs, M3-10).
    if sizes.iter().any(|&s| s != warm) {
        eprintln!(
            "GROWING {device}: memory in use over new kernel shapes: {} (per-shape backend cache, not checked)",
            compact(&sizes)
        );
    }
    if let (Some(a), Some(b)) = (auxiliary.first(), auxiliary.last()) {
        eprintln!(
            "AUXILIARY {device}: {a} bytes after the first decode step, {b} after the last \
             (launch metadata of new kernel shapes; not checked)"
        );
    }

    // The same shapes every step: one position, written again and again.
    let p = 5 + DECODE_STEPS;
    let mut repeat_sizes = Vec::with_capacity(REPEATS);
    let mut repeat_aux = Vec::with_capacity(REPEATS);
    for r in 0..REPEATS {
        session.truncate(p).unwrap();
        step(&mut session, 1, p as i64, 1000 + r as u64);
        let (used, aux) = in_use(device);
        repeat_sizes.push(used);
        if let Some(aux) = aux {
            repeat_aux.push(aux);
        }
    }
    check(
        identity(&session) == first,
        "a repeated step copied a cache".into(),
    );
    let aux_text = match (repeat_aux.first(), repeat_aux.last()) {
        (Some(a), Some(b)) => format!("{a} → {b}"),
        _ => "none (heap)".into(),
    };
    let what = if repeat_aux.is_empty() {
        "heap"
    } else {
        "tensor pools"
    };
    eprintln!(
        "REPEAT {device}: {what} {} bytes after the first repeat, {} after {REPEATS}; auxiliary {aux_text}",
        repeat_sizes[0],
        repeat_sizes[REPEATS - 1]
    );
    check(
        repeat_sizes.iter().all(|&s| s == repeat_sizes[0]),
        format!(
            "memory in use changed between repeats of one shape (a leak): {}",
            compact(&repeat_sizes)
        ),
    );

    // runtime.md §7.5: `reset` writes zeros into the same buffers, with no new allocation.
    let (before_reset, _) = in_use(device);
    session.reset().unwrap();
    let (after_reset, _) = in_use(device);
    check(
        identity(&session) == first,
        "reset reallocated a cache".into(),
    );
    check(
        after_reset == before_reset,
        format!("memory in use changed across reset: {before_reset} → {after_reset}"),
    );
    check(
        session.min_filled() == Some(0),
        format!("filled is {:?} after reset", session.min_filled()),
    );
    for name in ["k_cache", "v_cache"] {
        let zero = read_f32(session.state_entry(name).unwrap())
            .iter()
            .all(|&v| v == 0.0);
        check(zero, format!("{name} is not zero after reset"));
    }
    step(&mut session, 5, 0, 1);
    check(
        identity(&session) == first,
        "the prefill after reset copied a cache".into(),
    );
    eprintln!(
        "RESET {device}: memory in use {before_reset} bytes before reset, {after_reset} after"
    );
    failures
}

/// [`decode`] on `device`, with a panic (an unexpected error) counted as a failure.
fn decode_or_failure(device: DeviceId) -> Vec<String> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| decode(device)))
        .unwrap_or_else(|_| vec![format!("{device}: panicked (see the message above)")])
}

fn fail_if_any(failures: &[String]) {
    assert!(
        failures.is_empty(),
        "{} failure(s):\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn kv_cache_is_written_in_place_on_cpu() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    fail_if_any(&decode_or_failure(DeviceId::Cpu));
}

/// Every GPU device; the test fails at the end, listing every failing device.
#[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
#[test]
#[ignore = "gpu"]
fn kv_cache_is_written_in_place_on_gpus() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let failures: Vec<String> = gpu_devices()
        .into_iter()
        .flat_map(decode_or_failure)
        .collect();
    fail_if_any(&failures);
}
