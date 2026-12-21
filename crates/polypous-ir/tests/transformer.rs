//! Validation of the `transformer` ops (`docs/specs/graph-ir.md` §3.4, §4.2): every error the spec
//! names for `transformer.rope` and `transformer.attention`, with the KV cache rules of §3.4.2
//! (`invalid_kv_cache`, `missing_input` for a partial cache) and the cache ports. The valid cases
//! of the fixtures are checked by `tests/catalog.rs`. Runtime checks (positions, `past`,
//! `freq_factors` values) are the backend's and the runtime's (testing-strategy.md §3.11).

#![allow(clippy::unwrap_used, clippy::expect_used)] // Test code: a panic is a test failure.

use polypous_ir::{ComputeDtype, Diagnostic, NodeInfo, ValidateOptions};
use serde_json::{Value, json};

const OPTIONS: ValidateOptions = ValidateOptions {
    compute_dtype: ComputeDtype::F32,
};

fn diagnostics(doc: &Value) -> Vec<Diagnostic> {
    polypous_ir::load(doc.to_string().as_bytes(), &OPTIONS)
        .report
        .diagnostics
}

/// Asserts that `doc` has an error `code` at `pointer` (and returns every diagnostic).
#[track_caller]
fn assert_error(doc: &Value, code: &str, pointer: &str) -> Vec<Diagnostic> {
    let diags = diagnostics(doc);
    assert!(
        diags
            .iter()
            .any(|d| d.code.as_str() == code && d.pointer == pointer),
        "expected {code} at {pointer}, got:\n{}\n{doc}",
        diags
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join("\n")
    );
    diags
}

#[track_caller]
fn assert_valid(doc: &Value) -> polypous_ir::Analysis {
    let outcome = polypous_ir::load(doc.to_string().as_bytes(), &OPTIONS);
    assert!(outcome.report.is_ok(), "{}\n{doc}", outcome.report);
    outcome.graph.unwrap().analyze(&OPTIONS).unwrap()
}

// ---- transformer.rope ----

fn rope(attrs: Value) -> Value {
    json!({
        "format": "polypous.graph", "format_version": 1, "opsets": { "transformer": 1 },
        "dims": { "batch": {}, "seq": {} },
        "inputs": [
            { "name": "x", "dtype": "f32", "shape": ["batch", 4, "seq", 16] },
            { "name": "positions", "dtype": "i64", "shape": ["batch", "seq"] }
        ],
        "outputs": [ { "name": "y", "value": "n" } ],
        "nodes": [ { "id": "n", "op": "transformer.rope",
                     "inputs": { "x": "x", "positions": "positions" }, "attrs": attrs } ]
    })
}

fn with_freq_factors(mut doc: Value, shape: Value) -> Value {
    doc["params"] = json!([{ "name": "ff", "dtype": "float", "shape": shape }]);
    doc["nodes"][0]["params"] = json!({ "freq_factors": "ff" });
    doc
}

#[test]
fn rope_valid() {
    let a = assert_valid(&rope(json!({ "style": "interleaved", "theta": 500000.0 })));
    assert_eq!(a.outputs[0].info.shape_string(), "[batch, 4, seq, 16]");
    assert_valid(&rope(
        json!({ "style": "rotate_half", "theta": 1e4, "rotary_dim": 2 }),
    ));
    assert_valid(&rope(
        json!({ "style": "rotate_half", "theta": 1e4, "scaling": "linear", "factor": 4 }),
    ));
    assert_valid(&rope(
        json!({ "style": "rotate_half", "theta": 5e5, "scaling": "ntk_by_parts", "factor": 8,
        "low_freq_factor": 1, "high_freq_factor": 4, "original_max_position": 8192 }),
    ));
    assert_valid(&with_freq_factors(
        rope(json!({ "style": "rotate_half", "theta": 5e5, "rotary_dim": 12 })),
        json!([6]),
    ));
    // `positions` [1, seq] broadcasts over the batch.
    let mut doc = rope(json!({ "style": "rotate_half", "theta": 1e4 }));
    doc["inputs"][1]["shape"] = json!([1, "seq"]);
    assert_valid(&doc);
}

#[test]
fn rope_attributes() {
    let attr = |name: &str| format!("/nodes/0/attrs/{name}");
    let base = json!({ "style": "rotate_half", "theta": 1e4 });
    let with = |extra: Value| {
        let mut a = base.clone();
        for (k, v) in extra.as_object().unwrap() {
            a[k] = v.clone();
        }
        rope(a)
    };
    assert_error(&rope(json!({ "theta": 1e4 })), "missing_attr", "/nodes/0");
    assert_error(
        &rope(json!({ "style": "rotate_half" })),
        "missing_attr",
        "/nodes/0",
    );
    assert_error(
        &with(json!({ "style": "neox" })),
        "invalid_attr",
        &attr("style"),
    );
    for theta in [json!(0), json!(-1.0), json!("inf"), json!("nan")] {
        assert_error(
            &with(json!({ "theta": theta })),
            "invalid_attr",
            &attr("theta"),
        );
    }
    // rotary_dim: even, 2…head_dim.
    for r in [0, 1, 3, 17, 18] {
        assert_error(
            &with(json!({ "rotary_dim": r })),
            "invalid_attr",
            &attr("rotary_dim"),
        );
    }
    // An odd head_dim without rotary_dim is a shape error; with an even rotary_dim it is valid.
    let mut odd = with(json!({}));
    odd["inputs"][0]["shape"] = json!(["batch", 4, "seq", 15]);
    assert_error(&odd, "shape_mismatch", "/nodes/0/inputs/x");
    odd["nodes"][0]["attrs"]["rotary_dim"] = json!(14);
    assert_valid(&odd);
    // head_dim must be a literal.
    let mut sym = with(json!({}));
    sym["dims"]["d"] = json!({});
    sym["inputs"][0]["shape"] = json!(["batch", 4, "seq", "d"]);
    assert_error(&sym, "shape_mismatch", "/nodes/0/inputs/x");
    // Scaling attributes: required, not allowed, out of range, not finite.
    assert_error(
        &with(json!({ "factor": 2 })),
        "invalid_attr",
        &attr("factor"),
    );
    assert_error(
        &with(json!({ "original_max_position": 64 })),
        "invalid_attr",
        &attr("original_max_position"),
    );
    assert_error(
        &with(json!({ "scaling": "linear" })),
        "missing_attr",
        "/nodes/0",
    );
    assert_error(
        &with(json!({ "scaling": "linear", "factor": 2, "low_freq_factor": 1 })),
        "invalid_attr",
        &attr("low_freq_factor"),
    );
    assert_error(
        &with(json!({ "scaling": "linear", "factor": "inf" })),
        "invalid_attr",
        &attr("factor"),
    );
    assert_error(
        &with(json!({ "scaling": "linear", "factor": 0 })),
        "invalid_attr",
        &attr("factor"),
    );
    let ntk = json!({ "scaling": "ntk_by_parts", "factor": 8, "low_freq_factor": 1,
                         "high_freq_factor": 4, "original_max_position": 8192 });
    assert_valid(&with(ntk.clone()));
    for missing in [
        "factor",
        "low_freq_factor",
        "high_freq_factor",
        "original_max_position",
    ] {
        let mut a = ntk.clone();
        a.as_object_mut().unwrap().remove(missing);
        let diags = assert_error(&with(a), "missing_attr", "/nodes/0");
        assert!(
            diags
                .iter()
                .any(|d| d.to_string().contains(&format!("`{missing}`"))),
            "{diags:?}"
        );
    }
    let mut a = ntk.clone();
    a["high_freq_factor"] = json!(1);
    assert_error(&with(a), "invalid_attr", &attr("high_freq_factor"));
    let mut a = ntk;
    a["original_max_position"] = json!(0);
    assert_error(&with(a), "invalid_attr", &attr("original_max_position"));
    assert_error(
        &with(json!({ "scaling": "yarn" })),
        "invalid_attr",
        &attr("scaling"),
    );
}

#[test]
fn rope_inputs() {
    let ok = json!({ "style": "rotate_half", "theta": 1e4 });
    let mut doc = rope(ok.clone());
    doc["inputs"][0]["shape"] = json!(["batch", "seq", 16]);
    assert_error(&doc, "rank_mismatch", "/nodes/0/inputs/x");
    let mut doc = rope(ok.clone());
    doc["inputs"][0]["dtype"] = json!("i32");
    assert_error(&doc, "unsupported_dtype", "/nodes/0/inputs/x");
    let mut doc = rope(ok.clone());
    doc["inputs"][1]["dtype"] = json!("f32");
    assert_error(&doc, "unsupported_dtype", "/nodes/0/inputs/positions");
    let mut doc = rope(ok.clone());
    doc["inputs"][1]["shape"] = json!(["seq"]);
    assert_error(&doc, "rank_mismatch", "/nodes/0/inputs/positions");
    let mut doc = rope(ok.clone());
    doc["inputs"][1]["shape"] = json!(["batch", 7]);
    assert_error(&doc, "shape_mismatch", "/nodes/0/inputs/positions");
    let mut doc = rope(ok.clone());
    doc["inputs"][1]["shape"] = json!([2, "seq"]);
    assert_error(&doc, "broadcast_mismatch", "/nodes/0/inputs/positions");
    let mut doc = rope(ok);
    doc["nodes"][0]["inputs"] = json!({ "x": "x" });
    assert_error(&doc, "missing_input", "/nodes/0");
}

#[test]
fn rope_freq_factors() {
    let none = json!({ "style": "rotate_half", "theta": 1e4 });
    // Wrong shape: shape_mismatch, also for another rank.
    for shape in [json!([4]), json!([16]), json!([2, 4])] {
        assert_error(
            &with_freq_factors(rope(none.clone()), shape),
            "shape_mismatch",
            "/nodes/0/params/freq_factors",
        );
    }
    // Only with scaling "none": invalid_attr on `scaling`.
    for scaling in [
        json!({ "style": "rotate_half", "theta": 1e4, "scaling": "linear", "factor": 2 }),
        json!({ "style": "rotate_half", "theta": 5e5, "scaling": "ntk_by_parts", "factor": 8,
                "low_freq_factor": 1, "high_freq_factor": 4, "original_max_position": 8192 }),
    ] {
        assert_error(
            &with_freq_factors(rope(scaling), json!([8])),
            "invalid_attr",
            "/nodes/0/attrs/scaling",
        );
    }
    // No fans: a fan-based init on it is invalid_init.
    let mut doc = with_freq_factors(rope(none), json!([8]));
    doc["params"][0]["init"] = json!({ "kind": "kaiming_uniform" });
    assert_error(&doc, "invalid_init", "/params/0/init");
}

// ---- transformer.attention ----

/// A one-node attention graph. With `cache`, `k_cache`/`v_cache` are root state entries updated
/// by the node's ports and `past` is a graph input.
fn attention(attrs: Value, cache: bool) -> Value {
    let mut doc = json!({
        "format": "polypous.graph", "format_version": 1, "opsets": { "transformer": 1 },
        "dims": { "batch": {}, "seq": {}, "max_ctx": {} },
        "inputs": [
            { "name": "q", "dtype": "f32", "shape": ["batch", 8, "seq", 16] },
            { "name": "k", "dtype": "f32", "shape": ["batch", 2, "seq", 16] },
            { "name": "v", "dtype": "f32", "shape": ["batch", 2, "seq", 8] }
        ],
        "outputs": [ { "name": "y", "value": "n" } ],
        "nodes": [ { "id": "n", "op": "transformer.attention",
                     "inputs": { "q": "q", "k": "k", "v": "v" }, "attrs": attrs } ]
    });
    if cache {
        doc["state"] = json!([
            { "name": "kc", "dtype": "f16", "shape": ["batch", 2, "max_ctx", 16] },
            { "name": "vc", "dtype": "bf16", "shape": ["batch", 2, "max_ctx", 8] }
        ]);
        doc["inputs"]
            .as_array_mut()
            .unwrap()
            .push(json!({ "name": "past", "dtype": "i32", "shape": [1] }));
        let inputs = &mut doc["nodes"][0]["inputs"];
        inputs["k_cache"] = json!("kc");
        inputs["v_cache"] = json!("vc");
        inputs["past"] = json!("past");
        doc["state_updates"] = json!({ "kc": "n:k_cache", "vc": "n:v_cache" });
    }
    doc
}

fn causal() -> Value {
    json!({ "mask": "causal" })
}

#[test]
fn attention_valid() {
    let a = assert_valid(&attention(causal(), false));
    assert_eq!(a.outputs[0].info.shape_string(), "[batch, 8, seq, 8]");
    let a = assert_valid(&attention(causal(), true));
    let NodeInfo::Op(info) = &a.nodes[0] else {
        panic!()
    };
    let ports: Vec<String> = info
        .outputs
        .iter()
        .map(|(p, v)| format!("{p} {} {}", v.dtype, v.shape_string()))
        .collect();
    assert_eq!(
        ports,
        [
            "out f32 [batch, 8, seq, 8]",
            "k_cache f16 [batch, 2, max_ctx, 16]",
            "v_cache bf16 [batch, 2, max_ctx, 8]"
        ]
    );
    assert_valid(&attention(
        json!({ "mask": "sliding", "window": 3, "scale": 0.125, "softcap": 50.0 }),
        true,
    ));
    // Cross-attention: `none` with kv_seq ≠ seq.
    let mut doc = attention(json!({ "mask": "none" }), false);
    doc["dims"]["kv"] = json!({});
    doc["inputs"][1]["shape"] = json!(["batch", 2, "kv", 16]);
    doc["inputs"][2]["shape"] = json!(["batch", 2, "kv", 8]);
    assert_valid(&doc);
    // MHA and MQA.
    for kv_heads in [8, 1] {
        let mut doc = attention(causal(), false);
        doc["inputs"][1]["shape"][1] = json!(kv_heads);
        doc["inputs"][2]["shape"][1] = json!(kv_heads);
        assert_valid(&doc);
    }
}

#[test]
fn attention_attributes() {
    let attr = |name: &str| format!("/nodes/0/attrs/{name}");
    assert_error(&attention(json!({}), false), "missing_attr", "/nodes/0");
    assert_error(
        &attention(json!({ "mask": "full" }), false),
        "invalid_attr",
        &attr("mask"),
    );
    assert_error(
        &attention(json!({ "mask": "sliding" }), false),
        "missing_attr",
        "/nodes/0",
    );
    assert_error(
        &attention(json!({ "mask": "causal", "window": 4 }), false),
        "invalid_attr",
        &attr("window"),
    );
    assert_error(
        &attention(json!({ "mask": "sliding", "window": 0 }), false),
        "invalid_attr",
        &attr("window"),
    );
    for bad in [json!(0), json!(-0.5), json!("inf"), json!("nan")] {
        for name in ["scale", "softcap"] {
            let mut a = causal();
            a[name] = bad.clone();
            assert_error(&attention(a, false), "invalid_attr", &attr(name));
        }
    }
}

#[test]
fn attention_shapes() {
    let set = |path: &[(usize, Value)], f: &dyn Fn(&mut Value)| {
        let mut doc = attention(causal(), false);
        for (i, shape) in path {
            doc["inputs"][*i]["shape"] = shape.clone();
        }
        f(&mut doc);
        doc
    };
    let none = |_: &mut Value| {};
    // Rank 4.
    let doc = set(&[(0, json!(["batch", 8, 16]))], &none);
    assert_error(&doc, "rank_mismatch", "/nodes/0/inputs/q");
    // n_kv_heads must divide n_heads.
    let doc = set(
        &[
            (1, json!(["batch", 3, "seq", 16])),
            (2, json!(["batch", 3, "seq", 8])),
        ],
        &none,
    );
    assert_error(&doc, "shape_mismatch", "/nodes/0/inputs/k");
    // Heads must be literals.
    let doc = set(&[(0, json!(["batch", "seq", "seq", 16]))], &none);
    assert_error(&doc, "shape_mismatch", "/nodes/0/inputs/q");
    // head_dim of k, v's heads, batch, kv_seq of v.
    let doc = set(&[(1, json!(["batch", 2, "seq", 8]))], &none);
    assert_error(&doc, "shape_mismatch", "/nodes/0/inputs/k");
    let doc = set(&[(2, json!(["batch", 4, "seq", 8]))], &none);
    assert_error(&doc, "shape_mismatch", "/nodes/0/inputs/v");
    let doc = set(&[(2, json!([1, 2, "seq", 8]))], &none);
    assert_error(&doc, "shape_mismatch", "/nodes/0/inputs/v");
    let doc = set(&[(2, json!(["batch", 2, 5, 8]))], &none);
    assert_error(&doc, "shape_mismatch", "/nodes/0/inputs/v");
    // Causal without the cache: kv_seq = seq.
    let doc = set(
        &[
            (1, json!(["batch", 2, 5, 16])),
            (2, json!(["batch", 2, 5, 8])),
        ],
        &none,
    );
    assert_error(&doc, "shape_mismatch", "/nodes/0/inputs/k");
    // Dtypes: k and v follow q; q is F.
    let mut doc = attention(causal(), false);
    doc["inputs"][1]["dtype"] = json!("f16");
    assert_error(&doc, "dtype_mismatch", "/nodes/0/inputs/k");
    let mut doc = attention(causal(), false);
    for i in 0..3 {
        doc["inputs"][i]["dtype"] = json!("i32");
    }
    assert_error(&doc, "unsupported_dtype", "/nodes/0/inputs/q");
}

#[test]
fn attention_cache_shapes() {
    // With the cache, kv_seq = seq also with `none`.
    let mut doc = attention(json!({ "mask": "none" }), true);
    doc["inputs"][1]["shape"] = json!(["batch", 2, 1, 16]);
    doc["inputs"][2]["shape"] = json!(["batch", 2, 1, 8]);
    assert_error(&doc, "shape_mismatch", "/nodes/0/inputs/k");
    // max_ctx equal between the caches; head_dim, v_dim, heads and batch of the caches.
    for (entry, shape, input) in [
        (1, json!(["batch", 2, 64, 8]), "v_cache"),
        (0, json!(["batch", 2, "max_ctx", 8]), "k_cache"),
        (1, json!(["batch", 2, "max_ctx", 16]), "v_cache"),
        (0, json!(["batch", 1, "max_ctx", 16]), "k_cache"),
        (1, json!([2, 2, "max_ctx", 8]), "v_cache"),
    ] {
        let mut doc = attention(causal(), true);
        doc["state"][entry]["shape"] = shape;
        assert_error(&doc, "shape_mismatch", &format!("/nodes/0/inputs/{input}"));
    }
    // past: I, [1].
    for shape in [json!([2]), json!([1, 1]), json!(["seq"])] {
        let mut doc = attention(causal(), true);
        doc["inputs"][3]["shape"] = shape;
        let diags = assert_error(&doc, "shape_mismatch", "/nodes/0/inputs/past");
        assert!(
            diags.iter().all(|d| d.code.as_str() != "rank_mismatch"),
            "{diags:?}"
        );
    }
    let mut doc = attention(causal(), true);
    doc["inputs"][3]["dtype"] = json!("f32");
    assert_error(&doc, "unsupported_dtype", "/nodes/0/inputs/past");
    // Cache dtypes are F, independent of q (f16 and bf16 above), but not integers.
    let mut doc = attention(causal(), true);
    doc["state"][0]["dtype"] = json!("i32");
    assert_error(&doc, "unsupported_dtype", "/nodes/0/inputs/k_cache");
}

#[test]
fn attention_partial_cache_is_missing_input() {
    // One or two of k_cache, v_cache, past: missing_input naming each absent one.
    for keep in [
        &["k_cache"][..],
        &["v_cache"],
        &["past"],
        &["k_cache", "v_cache"],
        &["k_cache", "past"],
        &["v_cache", "past"],
    ] {
        let mut doc = attention(causal(), true);
        for name in ["k_cache", "v_cache", "past"] {
            if !keep.contains(&name) {
                doc["nodes"][0]["inputs"]
                    .as_object_mut()
                    .unwrap()
                    .remove(name);
            }
        }
        let diags = diagnostics(&doc);
        for name in ["k_cache", "v_cache", "past"] {
            let missing = diags.iter().any(|d| {
                d.code.as_str() == "missing_input"
                    && d.item == Some(polypous_ir::Item::Input(name.into()))
            });
            assert_eq!(missing, !keep.contains(&name), "{keep:?} {name}: {diags:?}");
        }
    }
}

#[test]
fn kv_cache_entries() {
    let pointer = |port: &str| format!("/nodes/0/inputs/{port}");
    // A graph input instead of state.
    let mut doc = attention(causal(), true);
    doc["inputs"]
        .as_array_mut()
        .unwrap()
        .push(json!({ "name": "kin", "dtype": "f16", "shape": ["batch", 2, "max_ctx", 16] }));
    doc["nodes"][0]["inputs"]["k_cache"] = json!("kin");
    assert_error(&doc, "invalid_kv_cache", &pointer("k_cache"));
    // Both name the same entry.
    let mut doc = attention(causal(), true);
    doc["state"][1]["dtype"] = json!("f16");
    doc["state"][1]["shape"] = json!(["batch", 2, "max_ctx", 16]);
    doc["inputs"][2]["shape"] = json!(["batch", 2, "seq", 16]);
    doc["nodes"][0]["inputs"]["v_cache"] = json!("kc");
    assert_error(&doc, "invalid_kv_cache", &pointer("v_cache"));
    // Not updated, or updated by another value.
    let mut doc = attention(causal(), true);
    doc["state_updates"] = json!({ "vc": "n:v_cache" });
    assert_error(&doc, "invalid_kv_cache", &pointer("k_cache"));
    let mut doc = attention(causal(), true);
    doc["state_updates"] = json!({ "kc": "n:v_cache", "vc": "n:k_cache" });
    doc["state"][1]["dtype"] = json!("f16");
    assert_error(&doc, "invalid_kv_cache", &pointer("k_cache"));
    // The entry read by another node or output.
    let mut doc = attention(causal(), true);
    doc["outputs"]
        .as_array_mut()
        .unwrap()
        .push(json!({ "name": "old", "value": "kc" }));
    assert_error(&doc, "invalid_kv_cache", &pointer("k_cache"));
    let mut doc = attention(causal(), true);
    doc["nodes"].as_array_mut().unwrap().push(
        json!({ "id": "m", "op": "transformer.attention", "attrs": { "mask": "causal" },
                       "inputs": { "q": "q", "k": "k", "v": "v", "k_cache": "kc",
                                   "v_cache": "vc", "past": "past" } }),
    );
    assert_error(&doc, "invalid_kv_cache", &pointer("k_cache"));
    // The port used elsewhere.
    let mut doc = attention(causal(), true);
    doc["outputs"]
        .as_array_mut()
        .unwrap()
        .push(json!({ "name": "new", "value": "n:v_cache" }));
    assert_error(&doc, "invalid_kv_cache", &pointer("v_cache"));
    // A state entry of an enclosing scope, from inside a repeat body.
    let mut doc = attention(causal(), true);
    let node = doc["nodes"][0].take();
    doc["state_updates"] = json!({});
    doc["outputs"] = json!([{ "name": "y", "value": "r:h" }]);
    doc["nodes"] = json!([{ "id": "r", "op": "repeat", "count": 2, "carry": { "h": "q" },
        "body": { "nodes": [node], "carry_out": { "h": "q" },
                  "state_updates": { "kc": "n:k_cache", "vc": "n:v_cache" } } }]);
    // (The body's update of `kc` is also `unknown_reference`: a body updates its own entries.)
    assert_error(
        &doc,
        "invalid_kv_cache",
        "/nodes/0/body/nodes/0/inputs/k_cache",
    );
}

#[test]
fn kv_cache_in_a_repeat_body() {
    // The usual layout (§3.4.3): body state entries updated by the node's ports.
    let doc = json!({
        "format": "polypous.graph", "format_version": 1, "opsets": { "transformer": 1 },
        "dims": { "seq": {}, "max_ctx": {} },
        "inputs": [
            { "name": "x", "dtype": "f32", "shape": [1, 4, "seq", 8] },
            { "name": "past", "dtype": "i64", "shape": [1] }
        ],
        "outputs": [ { "name": "y", "value": "layers:h" } ],
        "nodes": [ { "id": "layers", "op": "repeat", "count": 2, "carry": { "h": "x" },
            "body": {
                "state_prefix": "layers.{i}.",
                "state": [
                    { "name": "k", "dtype": "f16", "shape": [1, 4, "max_ctx", 8] },
                    { "name": "v", "dtype": "f16", "shape": [1, 4, "max_ctx", 8] }
                ],
                "nodes": [ { "id": "attn", "op": "transformer.attention",
                    "inputs": { "q": "h", "k": "h", "v": "h", "k_cache": "k", "v_cache": "v",
                                "past": "past" },
                    "attrs": { "mask": "causal" } } ],
                "state_updates": { "k": "attn:k_cache", "v": "attn:v_cache" },
                "carry_out": { "h": "attn" }
            } } ]
    });
    assert_valid(&doc);
    // The body's entry read by a second node of the body.
    let mut bad = doc;
    bad["nodes"][0]["body"]["nodes"]
        .as_array_mut()
        .unwrap()
        .push(json!({ "id": "peek", "op": "core.neg", "inputs": { "x": "k" } }));
    bad["opsets"]["core"] = json!(1);
    assert_error(
        &bad,
        "invalid_kv_cache",
        "/nodes/0/body/nodes/0/inputs/k_cache",
    );
}
