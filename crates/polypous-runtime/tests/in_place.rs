//! The in-place KV cache (runtime.md §7.2): a session's decode steps write into the same cache
//! buffer, and the memory in use doesn't grow per step; `reset` (§7.5) writes zeros into the same
//! buffers without allocating. On the CPU the memory is the heap, counted
//! by this binary's global allocator; on a GPU it is the device's tensor pools, read through
//! `polypous-backend`'s test-only queries (feature `test-memory-queries`), which also give the
//! buffer identity. CubeCL's auxiliary memory (the uniform buffers of kernel launches) is
//! reported but not checked: it caches launch metadata per new kernel shape, and every decode step
//! has a new key length (it stays constant when a step repeats a shape).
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

/// Runs the `decoder_layer` fixture (f32 KV cache, max_ctx 64) as a prefill and decode steps on
/// `device`; checks after every decode step that both caches keep their buffer, and that the
/// memory in use after the warm-up steps doesn't change. Returns (memory after the warm-up, after
/// the last step, the cache buffer).
fn decode(device: DeviceId) -> (i64, i64, String) {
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
    assert_eq!(
        identity(&session),
        first,
        "{device}: the prefill copied a cache"
    );
    let mut warm = 0;
    // Allocated before measuring: its own growth would count on the CPU.
    let mut sizes = Vec::with_capacity(DECODE_STEPS);
    let mut auxiliary = Vec::with_capacity(DECODE_STEPS);
    for k in 0..DECODE_STEPS {
        step(&mut session, 1, 5 + k as i64, 100 + k as u64);
        assert_eq!(
            identity(&session),
            first,
            "{device}: decode step {k} copied a cache"
        );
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
    assert_eq!(session.min_filled(), Some(5 + DECODE_STEPS));
    assert!(
        sizes.iter().all(|&s| s == warm),
        "{device}: memory in use changed between decode steps: {sizes:?}"
    );
    // runtime.md §7.5: `reset` writes zeros into the same buffers, with no new allocation.
    let (before_reset, _) = in_use(device);
    session.reset().unwrap();
    let (after_reset, _) = in_use(device);
    assert_eq!(
        identity(&session),
        first,
        "{device}: reset reallocated a cache"
    );
    assert_eq!(
        after_reset, before_reset,
        "{device}: memory in use changed across reset"
    );
    assert_eq!(session.min_filled(), Some(0));
    for name in ["k_cache", "v_cache"] {
        assert!(
            read_f32(session.state_entry(name).unwrap())
                .iter()
                .all(|&v| v == 0.0),
            "{device}: {name} is not zero after reset"
        );
    }
    step(&mut session, 5, 0, 1);
    assert_eq!(
        identity(&session),
        first,
        "{device}: the prefill after reset copied a cache"
    );
    eprintln!(
        "RESET {device}: memory in use {before_reset} bytes before reset, {after_reset} after; same cache buffers"
    );
    if let (Some(a), Some(b)) = (auxiliary.first(), auxiliary.last()) {
        eprintln!(
            "AUXILIARY {device}: {a} bytes after the first decode step, {b} after the last \
             (launch metadata of new kernel shapes; not checked)"
        );
    }
    (warm, *sizes.last().unwrap(), first.0)
}

#[test]
fn kv_cache_is_written_in_place_on_cpu() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let (warm, last, buffer) = decode(DeviceId::Cpu);
    eprintln!(
        "IN_PLACE cpu: heap in use {warm} bytes after {WARM_UP} decode steps, {last} after {DECODE_STEPS}; \
         k_cache buffer {buffer} throughout"
    );
}

#[cfg(any(feature = "cuda", feature = "vulkan", feature = "metal"))]
#[test]
#[ignore = "gpu"]
fn kv_cache_is_written_in_place_on_gpus() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    for device in gpu_devices() {
        let (warm, last, buffer) = decode(device);
        eprintln!(
            "IN_PLACE {device}: tensor pools in use {warm} bytes after {WARM_UP} decode steps, {last} after \
             {DECODE_STEPS}; k_cache buffer {buffer} throughout"
        );
    }
}
