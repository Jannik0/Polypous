//! Sessions (`docs/specs/runtime.md` §7) and the call checks of M3 (§3 step 5, §3.1 check 0,
//! §3.2): creation and its checks at and past each limit, calls, `filled`, failed and cancelled
//! calls, reset, truncation and prefix reuse, concurrent sessions of one model, stateless calls
//! with KV caches, inference-only ops, and `freq_factors` loaded from a file or given.

#![allow(clippy::unwrap_used, clippy::expect_used)] // Test code: a panic is a test failure.

mod support;

use std::sync::Arc;

use polypous_backend::device::DeviceId;
use polypous_backend::{DType, DynTensor};
use polypous_formats::safetensors::Dtype as St;
use polypous_ir::ComputeDtype;
use polypous_runtime::{
    CancellationToken, ErrorKind, Model, ParamProblem, Params, Plan, PlanOptions, RunMode,
    RunOptions, RuntimeError, Session, SessionProblem,
};
use serde_json::{Value, json};
use support::*;

const CPU: DeviceId = DeviceId::Cpu;
const D: usize = 4;

/// `out = attention(q, k, v, k_cache, v_cache, past)` (2 query heads, 1 KV head, head_dim 4,
/// causal), then `sel = index_select(out, dim 2, idx)`: an out-of-range `idx` fails the call
/// after the attention node ran.
fn attention_doc() -> Value {
    json!({
        "format": "polypous.graph", "format_version": 1, "opsets": { "core": 1, "transformer": 1 },
        "dims": { "seq": { "max": 16 }, "max_ctx": { "min": 2, "max": 64 }, "n": { "max": 4 } },
        "inputs": [
            { "name": "q", "dtype": "f32", "shape": [1, 2, "seq", D] },
            { "name": "k", "dtype": "f32", "shape": [1, 1, "seq", D] },
            { "name": "v", "dtype": "f32", "shape": [1, 1, "seq", D] },
            { "name": "past", "dtype": "i64", "shape": [1] },
            { "name": "idx", "dtype": "i64", "shape": ["n"] }
        ],
        "state": [
            { "name": "k_cache", "dtype": "f32", "shape": [1, 1, "max_ctx", D], "init": "zeros" },
            { "name": "v_cache", "dtype": "f32", "shape": [1, 1, "max_ctx", D], "init": "zeros" }
        ],
        "outputs": [ { "name": "out", "value": "attn" }, { "name": "sel", "value": "sel" } ],
        "state_updates": { "k_cache": "attn:k_cache", "v_cache": "attn:v_cache" },
        "nodes": [
            { "id": "attn", "op": "transformer.attention",
              "inputs": { "q": "q", "k": "k", "v": "v", "k_cache": "k_cache", "v_cache": "v_cache", "past": "past" },
              "attrs": { "mask": "causal" } },
            { "id": "sel", "op": "core.index_select", "inputs": { "x": "attn", "index": "idx" }, "attrs": { "dim": 2 } }
        ]
    })
}

fn attention_model(device: DeviceId) -> Arc<Model> {
    let plan = Plan::new(&graph(&attention_doc()), PlanOptions::new(device)).unwrap();
    Arc::new(Model::without_weights(plan).unwrap())
}

/// The inputs of one call: `seq` tokens from `seed`, at `past`, selecting `idx`.
fn call(seq: usize, past: i64, seed: u64, idx: &[i64]) -> Vec<(String, DynTensor)> {
    vec![
        (
            "q".into(),
            f32_tensor(&[1, 2, seq, D], &values(2 * seq * D, seed), CPU),
        ),
        (
            "k".into(),
            f32_tensor(&[1, 1, seq, D], &values(seq * D, seed + 1), CPU),
        ),
        (
            "v".into(),
            f32_tensor(&[1, 1, seq, D], &values(seq * D, seed + 2), CPU),
        ),
        ("past".into(), i64_tensor(&[1], &[past], CPU)),
        ("idx".into(), i64_tensor(&[idx.len()], idx, CPU)),
    ]
}

fn run(session: &mut Session, inputs: Vec<(String, DynTensor)>) -> Result<Vec<f32>, RuntimeError> {
    session
        .run(inputs, None, &RunOptions::default())
        .map(|out| read_f32(&out[0].1))
}

fn session_error(err: &RuntimeError) -> &SessionProblem {
    match err {
        RuntimeError::Session { problem } => problem,
        other => panic!("expected a session error, got {other:?}"),
    }
}

// ---------------------------------------------------------------------------------------------
// §7.1 Creating a session.

#[test]
fn creation_checks_the_symbols() {
    let model = attention_model(CPU);
    // `max_ctx` is the only symbol of the state shapes.
    let err = Session::new(model.clone(), &[]).unwrap_err();
    assert_eq!(
        session_error(&err),
        &SessionProblem::MissingSymbol {
            symbol: "max_ctx".into()
        }
    );
    assert_eq!(err.kind(), ErrorKind::InvalidInput);
    // `seq` is a symbol of the graph, but of no state shape; `zzz` of nothing.
    for extra in ["seq", "zzz"] {
        let err = Session::new(model.clone(), &[("max_ctx", 8), (extra, 2)]).unwrap_err();
        assert_eq!(
            session_error(&err),
            &SessionProblem::ExtraSymbol {
                symbol: extra.into()
            }
        );
    }
    // Duplicates count as extra.
    let err = Session::new(model.clone(), &[("max_ctx", 8), ("max_ctx", 8)]).unwrap_err();
    assert!(matches!(
        session_error(&err),
        SessionProblem::ExtraSymbol { .. }
    ));
    // `min` 2 and `max` 64: at the limits and past them.
    for (value, ok) in [
        (1, false),
        (2, true),
        (64, true),
        (65, false),
        (u64::MAX, false),
    ] {
        let result = Session::new(model.clone(), &[("max_ctx", value)]);
        match (result, ok) {
            (Ok(s), true) => assert_eq!(s.filled(), vec![("k_cache", 0), ("v_cache", 0)]),
            (Err(err), false) => {
                assert!(
                    matches!(session_error(&err), SessionProblem::SymbolRange { value: v, .. } if *v == value),
                    "{err:?}"
                );
                assert_eq!(err.kind(), ErrorKind::InvalidInput);
            }
            (r, _) => panic!("max_ctx {value}: {r:?}"),
        }
    }
}

#[test]
fn creation_evaluates_every_shape_with_checked_arithmetic() {
    // A symbol without `max`: [n, n, n, n, n] overflows u64 at n = 2^13 (2^65 elements).
    let doc = json!({
        "format": "polypous.graph", "format_version": 1, "opsets": { "core": 1 },
        "dims": { "n": {} },
        "inputs": [ { "name": "x", "dtype": "f32", "shape": [1] } ],
        "state": [ { "name": "big", "dtype": "f32", "shape": ["n", "n", "n", "n", "n"], "init": "zeros" } ],
        "outputs": [ { "name": "y", "value": "x" } ],
        "nodes": []
    });
    let plan = Plan::new(&graph(&doc), PlanOptions::new(CPU)).unwrap();
    let model = Arc::new(Model::without_weights(plan).unwrap());
    let err = Session::new(model.clone(), &[("n", 1 << 13)]).unwrap_err();
    assert!(
        matches!(session_error(&err), SessionProblem::StateShape { entry, .. } if entry == "big"),
        "{err:?}"
    );
    assert_eq!(err.kind(), ErrorKind::InvalidInput);
    let s = Session::new(model, &[("n", 2)]).unwrap();
    assert_eq!(s.state_entry("big").unwrap().shape(), vec![2; 5]);
    // Not a KV cache: `filled` lists nothing.
    assert_eq!(s.min_filled(), None);
}

#[test]
fn state_starts_as_zeros() {
    let s = Session::new(attention_model(CPU), &[("max_ctx", 8)]).unwrap();
    let k = s.state_entry("k_cache").unwrap();
    assert_eq!(k.shape(), vec![1, 1, 8, D]);
    assert!(read_f32(k).iter().all(|&v| v == 0.0));
    assert!(s.state_entry("nope").is_none());
}

// ---------------------------------------------------------------------------------------------
// §7.2, §7.3 Calls and `filled`.

/// Prefill 3, chunk 2, decode 1: every `out` equals a stateless call on the whole prefix (the
/// rows of the new tokens), and `filled` follows.
#[test]
fn calls_keep_the_caches_and_match_one_long_call() {
    let model = attention_model(CPU);
    let mut session = Session::new(model.clone(), &[("max_ctx", 8)]).unwrap();
    let steps = [(3usize, 0i64, 10u64), (2, 3, 20), (1, 5, 30)];
    let mut outs = Vec::new();
    for &(seq, past, seed) in &steps {
        outs.push(run(&mut session, call(seq, past, seed, &[0])).unwrap());
        assert_eq!(session.min_filled(), Some(past as usize + seq));
    }
    // The same tokens in one stateless call with fresh caches.
    let cat = |k: usize, rows: usize| -> Vec<f32> {
        let mut out = Vec::new();
        for h in 0..rows {
            for &(seq, _, seed) in &steps {
                let v = values(rows * seq * D, seed + k as u64);
                out.extend_from_slice(&v[h * seq * D..(h + 1) * seq * D]);
            }
        }
        out
    };
    let total = 6;
    let zeros = || f32_tensor(&[1, 1, 8, D], &[0.0; 8 * D], CPU);
    let inputs = vec![
        ("q".into(), f32_tensor(&[1, 2, total, D], &cat(0, 2), CPU)),
        ("k".into(), f32_tensor(&[1, 1, total, D], &cat(1, 1), CPU)),
        ("v".into(), f32_tensor(&[1, 1, total, D], &cat(2, 1), CPU)),
        ("past".into(), i64_tensor(&[1], &[0], CPU)),
        ("idx".into(), i64_tensor(&[1], &[0], CPU)),
    ];
    let whole = model
        .run(
            inputs,
            vec![("k_cache".into(), zeros()), ("v_cache".into(), zeros())],
            &RunOptions::default(),
        )
        .unwrap();
    let whole_out = read_f32(whole.output("out").unwrap());
    // Head h, rows of each step.
    let mut start = 0;
    for (&(seq, _, _), out) in steps.iter().zip(&outs) {
        for h in 0..2 {
            let got = &out[h * seq * D..(h + 1) * seq * D];
            let want = &whole_out[(h * total + start) * D..(h * total + start + seq) * D];
            for (a, e) in got.iter().zip(want) {
                assert!((a - e).abs() <= 1e-6, "{got:?} vs {want:?}");
            }
        }
        start += seq;
    }
    // The stateless call returned its written caches in the state list.
    assert_eq!(whole.state.len(), 2);
    assert_eq!(whole.state[0].0, "k_cache");
}

#[test]
fn past_is_checked_against_max_ctx_and_filled() {
    let mut session = Session::new(attention_model(CPU), &[("max_ctx", 8)]).unwrap();
    run(&mut session, call(3, 0, 1, &[0])).unwrap();
    let past_err = |err: RuntimeError| match err {
        RuntimeError::PastOutOfRange {
            node,
            past,
            seq,
            max_ctx,
            filled,
        } => (node, past, seq, max_ctx, filled),
        other => panic!("expected PastOutOfRange, got {other:?}"),
    };
    // past ≤ filled: 3 is the limit, 4 is past it.
    assert_eq!(
        past_err(run(&mut session, call(1, 4, 2, &[0])).unwrap_err()),
        ("attn".into(), 4, 1, 8, Some(3))
    );
    // Negative.
    assert_eq!(
        past_err(run(&mut session, call(1, -1, 2, &[0])).unwrap_err()).1,
        -1
    );
    // past + seq ≤ max_ctx: 3 + 5 = 8 is the limit, 3 + 6 = 9 past it.
    let err = run(&mut session, call(6, 3, 2, &[0])).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::InvalidInput);
    assert_eq!(past_err(err), ("attn".into(), 3, 6, 8, Some(3)));
    // A failed check runs nothing: `filled` is unchanged, and the limit itself works.
    assert_eq!(session.min_filled(), Some(3));
    run(&mut session, call(5, 3, 2, &[0])).unwrap();
    assert_eq!(session.min_filled(), Some(8));
    // Rewriting from an earlier position makes later positions stale (§7.3).
    run(&mut session, call(1, 2, 3, &[0])).unwrap();
    assert_eq!(session.min_filled(), Some(3));
}

#[test]
fn session_calls_give_inputs_only() {
    let mut session = Session::new(attention_model(CPU), &[("max_ctx", 8)]).unwrap();
    let mut inputs = call(1, 0, 1, &[0]);
    inputs.push((
        "k_cache".into(),
        f32_tensor(&[1, 1, 8, D], &[0.0; 8 * D], CPU),
    ));
    let err = run(&mut session, inputs).unwrap_err();
    assert_eq!(
        session_error(&err),
        &SessionProblem::StateGiven {
            entry: "k_cache".into()
        }
    );
    let err = session
        .run_with(
            call(1, 0, 1, &[0]),
            None,
            RunMode::Training { seed: 0, step: 0 },
            &RunOptions::default(),
        )
        .unwrap_err();
    assert_eq!(session_error(&err), &SessionProblem::TrainingMode);
    assert_eq!(err.kind(), ErrorKind::InvalidInput);
}

#[test]
fn a_symbol_of_the_state_must_bind_to_the_sessions_value() {
    // `batch` is in the state shapes and in the input's: the call must use the session's value.
    let doc = json!({
        "format": "polypous.graph", "format_version": 1, "opsets": { "core": 1 },
        "dims": { "batch": { "max": 4 } },
        "inputs": [ { "name": "x", "dtype": "f32", "shape": ["batch", 2] } ],
        "state": [ { "name": "acc", "dtype": "f32", "shape": ["batch", 2], "init": "zeros" } ],
        "outputs": [ { "name": "y", "value": "add" } ],
        "state_updates": { "acc": "add" },
        "nodes": [ { "id": "add", "op": "core.add", "inputs": { "a": "acc", "b": "x" } } ]
    });
    let plan = Plan::new(&graph(&doc), PlanOptions::new(CPU)).unwrap();
    let mut s = Session::new(
        Arc::new(Model::without_weights(plan).unwrap()),
        &[("batch", 2)],
    )
    .unwrap();
    let x = |b: usize| vec![("x".to_owned(), f32_tensor(&[b, 2], &vec![1.0; 2 * b], CPU))];
    s.run(x(2), None, &RunOptions::default()).unwrap();
    let err = s.run(x(3), None, &RunOptions::default()).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::InvalidInput);
    assert!(err.to_string().contains("batch"), "{err}");
    // Not a KV cache: the update is a new tensor, swapped in on success.
    let out = s.run(x(2), None, &RunOptions::default()).unwrap();
    assert_eq!(read_f32(&out[0].1), vec![2.0; 4]);
    // A graph with state that isn't a KV cache can't be truncated (§7.5).
    let err = s.truncate(1).unwrap_err();
    assert_eq!(
        session_error(&err),
        &SessionProblem::NotTruncatable {
            entry: "acc".into()
        }
    );
    assert_eq!(err.kind(), ErrorKind::UnsupportedOperation);
}

// ---------------------------------------------------------------------------------------------
// §7.4 Failed and cancelled calls, §7.5 reset and truncation.

/// A call that fails after the attention node ran keeps the caches' `[0, past)` and sets
/// `filled` to `past`; retrying gives the results of an uninterrupted run.
#[test]
fn failed_calls_keep_the_prefix() {
    let model = attention_model(CPU);
    let mut a = Session::new(model.clone(), &[("max_ctx", 8)]).unwrap();
    let mut b = Session::new(model.clone(), &[("max_ctx", 8)]).unwrap();
    run(&mut a, call(3, 0, 1, &[0])).unwrap();
    run(&mut b, call(3, 0, 1, &[0])).unwrap();
    let k_before = read_f32(a.state_entry("k_cache").unwrap());

    // `idx` out of range: index_select fails after attention wrote positions 3..5.
    let err = run(&mut a, call(2, 3, 2, &[7])).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::InvalidInput);
    assert_eq!(err.node(), Some("sel"));
    assert_eq!(a.min_filled(), Some(3), "filled = past after the node ran");
    assert_eq!(a.needs_reset(), None);
    let k_after = read_f32(a.state_entry("k_cache").unwrap());
    assert_eq!(k_after[..3 * D], k_before[..3 * D], "[0, past) unchanged");

    // Cancelled before the first node: nothing ran, filled unchanged.
    let token = CancellationToken::new();
    token.cancel();
    let options = RunOptions {
        cancel: Some(&token),
        trace: false,
    };
    let err = a.run(call(2, 3, 2, &[0]), None, &options).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::Cancelled);
    assert_eq!(a.min_filled(), Some(3));

    // Retrying gives exactly the uninterrupted results.
    let ra = run(&mut a, call(2, 3, 2, &[0])).unwrap();
    let rb = run(&mut b, call(2, 3, 2, &[0])).unwrap();
    assert_eq!(ra, rb);
    assert_eq!(
        read_f32(a.state_entry("k_cache").unwrap()),
        read_f32(b.state_entry("k_cache").unwrap())
    );
}

#[test]
fn truncate_and_prefix_reuse() {
    let model = attention_model(CPU);
    let mut a = Session::new(model.clone(), &[("max_ctx", 8)]).unwrap();
    let mut b = Session::new(model, &[("max_ctx", 8)]).unwrap();
    run(&mut a, call(4, 0, 1, &[0])).unwrap();
    run(&mut a, call(2, 4, 50, &[0])).unwrap();
    assert_eq!(a.min_filled(), Some(6));
    // Keep the first 4 positions, continue with other tokens.
    a.truncate(4).unwrap();
    assert_eq!(a.min_filled(), Some(4));
    a.truncate(9).unwrap();
    assert_eq!(a.min_filled(), Some(4), "truncate never grows filled");
    let err = run(&mut a, call(1, 5, 2, &[0])).unwrap_err();
    assert!(
        matches!(
            err,
            RuntimeError::PastOutOfRange {
                filled: Some(4),
                ..
            }
        ),
        "{err:?}"
    );
    let ra = run(&mut a, call(2, 4, 60, &[0])).unwrap();
    run(&mut b, call(4, 0, 1, &[0])).unwrap();
    let rb = run(&mut b, call(2, 4, 60, &[0])).unwrap();
    assert_eq!(ra, rb, "prefix reuse gives the results of a fresh run");
}

#[test]
fn reset_fills_zeros_and_clears_filled() {
    let mut s = Session::new(attention_model(CPU), &[("max_ctx", 8)]).unwrap();
    run(&mut s, call(3, 0, 1, &[0])).unwrap();
    assert!(
        read_f32(s.state_entry("k_cache").unwrap())
            .iter()
            .any(|&v| v != 0.0)
    );
    s.reset().unwrap();
    assert_eq!(s.min_filled(), Some(0));
    assert!(
        read_f32(s.state_entry("k_cache").unwrap())
            .iter()
            .all(|&v| v == 0.0)
    );
    assert_eq!(s.needs_reset(), None);
    run(&mut s, call(3, 0, 1, &[0])).unwrap();
}

#[test]
fn sessions_of_one_model_run_concurrently() {
    let model = attention_model(CPU);
    let sequential: Vec<Vec<f32>> = (0..3)
        .map(|k| {
            let mut s = Session::new(model.clone(), &[("max_ctx", 8)]).unwrap();
            run(&mut s, call(2, 0, 100 + k, &[0])).unwrap();
            run(&mut s, call(1, 2, 200 + k, &[0])).unwrap()
        })
        .collect();
    let parallel: Vec<Vec<f32>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..3)
            .map(|k| {
                let model = model.clone();
                scope.spawn(move || {
                    let mut s = Session::new(model, &[("max_ctx", 8)]).unwrap();
                    run(&mut s, call(2, 0, 100 + k, &[0])).unwrap();
                    run(&mut s, call(1, 2, 200 + k, &[0])).unwrap()
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    assert_eq!(sequential, parallel);
}

#[test]
fn stateless_calls_consume_the_cache_and_keep_a_kept_clone() {
    let model = attention_model(CPU);
    let k_cache = f32_tensor(&[1, 1, 8, D], &[0.0; 8 * D], CPU);
    let kept = k_cache.clone();
    let out = model
        .run(
            call(2, 0, 1, &[0]),
            vec![
                ("k_cache".into(), k_cache),
                (
                    "v_cache".into(),
                    f32_tensor(&[1, 1, 8, D], &[0.0; 8 * D], CPU),
                ),
            ],
            &RunOptions::default(),
        )
        .unwrap();
    // The caller's clone is never changed (the backend copies before writing a shared buffer).
    assert!(read_f32(&kept).iter().all(|&v| v == 0.0));
    assert!(
        read_f32(out.state_entry("k_cache").unwrap())
            .iter()
            .any(|&v| v != 0.0)
    );
    // A stateless call checks `past + seq ≤ max_ctx` too, but has no `filled`.
    let err = model
        .run(
            call(3, 6, 1, &[0]),
            vec![
                (
                    "k_cache".into(),
                    f32_tensor(&[1, 1, 8, D], &[0.0; 8 * D], CPU),
                ),
                (
                    "v_cache".into(),
                    f32_tensor(&[1, 1, 8, D], &[0.0; 8 * D], CPU),
                ),
            ],
            &RunOptions::default(),
        )
        .unwrap_err();
    assert!(
        matches!(err, RuntimeError::PastOutOfRange { filled: None, .. }),
        "{err:?}"
    );
}

// ---------------------------------------------------------------------------------------------
// §3.1 check 0, §3.2: inference-only ops.

#[test]
fn inference_only_ops_refuse_training_mode_and_tracked_tensors() {
    let model = attention_model(CPU);
    let state = || {
        vec![
            (
                "k_cache".to_owned(),
                f32_tensor(&[1, 1, 8, D], &[0.0; 8 * D], CPU),
            ),
            (
                "v_cache".to_owned(),
                f32_tensor(&[1, 1, 8, D], &[0.0; 8 * D], CPU),
            ),
        ]
    };
    let err = model
        .run_with(
            call(1, 0, 1, &[0]),
            state(),
            None,
            RunMode::Training { seed: 1, step: 0 },
            &RunOptions::default(),
        )
        .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::UnsupportedOperation);
    assert_eq!(err.node(), Some("attn"));
    assert!(err.to_string().contains("training"), "{err}");

    let mut inputs = call(1, 0, 1, &[0]);
    inputs[0].1 = inputs[0].1.clone().require_grad().unwrap();
    let err = model
        .run(inputs, state(), &RunOptions::default())
        .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::UnsupportedOperation);
    assert!(matches!(err, RuntimeError::InferenceOnly { .. }), "{err:?}");
    // A tracked state value too.
    let mut st = state();
    st[1].1 = st[1].1.clone().require_grad().unwrap();
    let err = model
        .run(call(1, 0, 1, &[0]), st, &RunOptions::default())
        .unwrap_err();
    assert!(matches!(err, RuntimeError::InferenceOnly { .. }), "{err:?}");
}

#[test]
fn the_first_inference_only_node_is_named_with_its_repeat_path() {
    let doc = json!({
        "format": "polypous.graph", "format_version": 1,
        "opsets": { "core": 1, "transformer": 1 },
        "inputs": [
            { "name": "x", "dtype": "f32", "shape": [1, 1, 2, 4] },
            { "name": "positions", "dtype": "i64", "shape": [1, 2] }
        ],
        "outputs": [ { "name": "y", "value": "layers:h" } ],
        "nodes": [
            { "id": "layers", "op": "repeat", "count": 2, "carry": { "h": "x" },
              "body": {
                "nodes": [
                  { "id": "r", "op": "transformer.rope", "inputs": { "x": "h", "positions": "positions" },
                    "attrs": { "style": "rotate_half", "theta": 10000.0 } }
                ],
                "carry_out": { "h": "r" }
              } }
        ]
    });
    let plan = Plan::new(&graph(&doc), PlanOptions::new(CPU)).unwrap();
    let inputs = vec![
        (
            "x".to_owned(),
            f32_tensor(&[1, 1, 2, 4], &values(8, 1), CPU),
        ),
        ("positions".to_owned(), i64_tensor(&[1, 2], &[0, 1], CPU)),
    ];
    let err = plan
        .run(
            inputs,
            vec![],
            &Params::new(),
            RunMode::Training { seed: 0, step: 0 },
            &RunOptions::default(),
        )
        .unwrap_err();
    assert_eq!(err.node(), Some("layers[0]/r"));
}

// ---------------------------------------------------------------------------------------------
// runtime.md §2 step 7, §3.2: `freq_factors`.

fn rope_doc() -> Value {
    json!({
        "format": "polypous.graph", "format_version": 1, "opsets": { "transformer": 1 },
        "inputs": [
            { "name": "x", "dtype": "float", "shape": [1, 2, 3, 8] },
            { "name": "positions", "dtype": "i64", "shape": [1, 3] }
        ],
        "params": [ { "name": "rope_freqs", "dtype": "float", "shape": [4] } ],
        "outputs": [ { "name": "y", "value": "rope" } ],
        "nodes": [
            { "id": "rope", "op": "transformer.rope", "inputs": { "x": "x", "positions": "positions" },
              "params": { "freq_factors": "rope_freqs" }, "attrs": { "style": "rotate_half", "theta": 500000.0 } }
        ]
    })
}

fn rope_plan(compute: ComputeDtype) -> Plan {
    Plan::new(
        &graph(&rope_doc()),
        PlanOptions {
            device: CPU,
            compute_dtype: compute,
        },
    )
    .unwrap()
}

fn rope_inputs(dtype: DType) -> Vec<(String, DynTensor)> {
    vec![
        (
            "x".into(),
            f32_tensor(&[1, 2, 3, 8], &values(48, 7), CPU)
                .cast(dtype)
                .unwrap(),
        ),
        ("positions".into(), i64_tensor(&[1, 3], &[0, 5, 4000], CPU)),
    ]
}

/// Loaded from a file (stored as F16 here, read as f32 values before any cast) and given to the
/// call (as f32) give the same result, for an f32 and an f16 compute dtype.
#[test]
fn freq_factors_loaded_and_given_agree() {
    let factors = [1.0f32, 2.0, 8.0, 32.0];
    let f16: Vec<u8> = f32_tensor(&[4], &factors, CPU)
        .cast(DType::F16)
        .unwrap()
        .to_data()
        .unwrap()
        .bytes;
    for (compute, dtype) in [
        (ComputeDtype::F32, DType::F32),
        (ComputeDtype::F16, DType::F16),
    ] {
        let file = weight_file(&[("rope_freqs", St::F16, vec![4], f16.clone())]);
        let model = Model::load(rope_plan(compute), &file).unwrap();
        assert_eq!(model.freq_factors("rope_freqs"), Some(&factors[..]));
        // Uploaded as f32 whatever the compute dtype.
        assert_eq!(model.param("rope_freqs").unwrap().dtype(), DType::F32);
        let loaded = model
            .run(rope_inputs(dtype), vec![], &RunOptions::default())
            .unwrap();
        let given: Params = [("rope_freqs".to_owned(), f32_tensor(&[4], &factors, CPU))]
            .into_iter()
            .collect();
        let with_given = model
            .run_with(
                rope_inputs(dtype),
                vec![],
                Some(&given),
                RunMode::Inference,
                &RunOptions::default(),
            )
            .unwrap();
        assert_same(
            loaded.output("y").unwrap(),
            &with_given.output("y").unwrap().clone(),
            "rope with freq_factors",
        );
        // A given `freq_factors` in the compute dtype f16 is refused: it must be f32 (§3.2).
        if compute == ComputeDtype::F16 {
            let given: Params = [(
                "rope_freqs".to_owned(),
                f32_tensor(&[4], &factors, CPU).cast(DType::F16).unwrap(),
            )]
            .into_iter()
            .collect();
            let err = model
                .run_with(
                    rope_inputs(dtype),
                    vec![],
                    Some(&given),
                    RunMode::Inference,
                    &RunOptions::default(),
                )
                .unwrap_err();
            assert!(
                matches!(&err, RuntimeError::Param { problem: ParamProblem::Dtype { expected, .. }, .. } if expected == "f32"),
                "{err:?}"
            );
        }
    }
}

#[test]
fn bad_freq_factors_fail_at_load_and_at_the_call() {
    for bad in [0.0f32, -1.0, f32::NAN, f32::INFINITY] {
        let file = weight_file(&[(
            "rope_freqs",
            St::F32,
            vec![4],
            f32_bytes(&[1.0, 2.0, bad, 4.0]),
        )]);
        let err = Model::load(rope_plan(ComputeDtype::F32), &file).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidInput, "{bad}: {err}");
        assert_eq!(err.node(), Some("rope"));
        assert!(
            err.to_string().contains("rope_freqs") && err.to_string().contains('2'),
            "{err}"
        );

        let model = Model::load(
            rope_plan(ComputeDtype::F32),
            &weight_file(&[("rope_freqs", St::F32, vec![4], f32_bytes(&[1.0; 4]))]),
        )
        .unwrap();
        let given: Params = [(
            "rope_freqs".to_owned(),
            f32_tensor(&[4], &[1.0, 2.0, bad, 4.0], CPU),
        )]
        .into_iter()
        .collect();
        let err = model
            .run_with(
                rope_inputs(DType::F32),
                vec![],
                Some(&given),
                RunMode::Inference,
                &RunOptions::default(),
            )
            .unwrap_err();
        assert!(matches!(err, RuntimeError::FreqFactors { .. }), "{err:?}");
        assert_eq!(err.kind(), ErrorKind::InvalidInput);
    }
}

#[test]
fn rope_positions_are_checked_when_the_node_runs() {
    let model = Model::load(
        rope_plan(ComputeDtype::F32),
        &weight_file(&[("rope_freqs", St::F32, vec![4], f32_bytes(&[1.0; 4]))]),
    )
    .unwrap();
    for (p, ok) in [((1i64 << 31) - 1, true), (1 << 31, false), (-1, false)] {
        let mut inputs = rope_inputs(DType::F32);
        inputs[1].1 = i64_tensor(&[1, 3], &[0, 1, p], CPU);
        let result = model.run(inputs, vec![], &RunOptions::default());
        match (result, ok) {
            (Ok(_), true) => {}
            (Err(err), false) => {
                assert_eq!(err.kind(), ErrorKind::InvalidInput, "{p}: {err}");
                assert_eq!(err.node(), Some("rope"));
            }
            (r, _) => panic!("position {p}: {r:?}"),
        }
    }
}
