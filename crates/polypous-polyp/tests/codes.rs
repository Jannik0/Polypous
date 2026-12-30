//! Every diagnostic code of polyp-format.md §3.4, each triggered by at least one test
//! (`every_code_has_a_test` keeps the list complete). Model checks use synthetic HF directories
//! and the small GGUF fixtures, so CI runs all of them.

#![allow(clippy::unwrap_used, clippy::expect_used)] // Test code: a panic is a test failure.

mod common;

use common::*;
use polypous_polyp::diag::{Code, ErrorClass, Severity};
use polypous_polyp::registry::{RegisterError, Registry};
use polypous_polyp::source::{ModelSource, SourceFormat};
use serde_json::{Value, json};

/// The codes this file triggers, by test.
const TESTED: &[&str] = &[
    "invalid_json",
    "document_too_large",
    "json_too_deep",
    "string_too_long",
    "too_many_items",
    "unsupported_format",
    "unknown_field",
    "missing_field",
    "invalid_value",
    "invalid_id",
    "reserved_id",
    "invalid_version",
    "invalid_version_req",
    "unsupported_polypous_version",
    "unsupported_opset",
    "expression_syntax",
    "template_syntax",
    "expression_too_complex",
    "unknown_name",
    "unknown_function",
    "type_mismatch",
    "invalid_arguments",
    "invalid_hyperparameter",
    "hyperparameter_cycle",
    "metadata_missing",
    "metadata_type",
    "evaluation_error",
    "check_failed",
    "unknown_graph",
    "invalid_when",
    "invalid_expand",
    "unmatched_rule",
    "ambiguous_param",
    "invalid_transform",
    "unmapped_param",
    "missing_source_rule",
    "missing_tensor",
    "weight_shape_mismatch",
    "unsupported_weight_dtype",
    "unknown_task",
    "unknown_component",
    "invalid_component",
    "pipeline_graph_mismatch",
    "unsupported_tokenizer",
    "chat_template_error",
    "no_matching_definition",
    "ambiguous_definition",
    "unknown_definition",
    "duplicate_definition",
    "unmapped_tensor",
    "dequantized_weight",
    "not_matched",
];

#[test]
fn every_code_has_a_test() {
    let all: Vec<&str> = Code::ALL.iter().map(|c| c.as_str()).collect();
    assert_eq!(all.len(), 52);
    for c in &all {
        assert!(TESTED.contains(c), "no test for {c}");
    }
    assert_eq!(TESTED.len(), all.len());
}

#[test]
fn the_minimal_definitions_are_valid() {
    assert_valid(&parse(&def()));
    assert_valid(&parse(&text_def()));
    let r = with_model(&def(), &tiny_hf("min-valid"));
    assert_valid(&r.diagnostics);
    assert_eq!(r.model.as_ref().map(|m| m.matched()), Some(true));
    let r = with_model(&text_def(), &tiny_lm("lm-valid"));
    assert_valid(&r.diagnostics);
}

#[test]
fn invalid_json() {
    let d = polypous_polyp::polyp::Polyp::parse(b"{").diagnostics;
    assert_code(&d, "invalid_json", "");
    let d = polypous_polyp::polyp::Polyp::parse(br#"{"format": "polypous.polyp", "format": "x"}"#)
        .diagnostics;
    assert_code(&d, "invalid_json", "/format");
    let d = polypous_polyp::polyp::Polyp::parse(b"[]").diagnostics;
    assert_code(&d, "invalid_json", "");
    let mut v = def();
    set(&mut v, "/name", json!(5));
    assert_code(&parse(&v), "invalid_json", "/name");
    // A duplicate key inside a graph template and inside `meta` too.
    // (serde_json writes keys sorted: the graph's `opsets` is followed by `outputs`.)
    let text = def().to_string().replace(
        r#""opsets":{"core":1,"nn":1},"outputs""#,
        r#""opsets":{"core":1,"core":1},"outputs""#,
    );
    assert!(text.contains(r#"{"core":1,"core":1}"#));
    assert_code(
        &polypous_polyp::polyp::Polyp::parse(text.as_bytes()).diagnostics,
        "invalid_json",
        "/graphs/g/opsets/core",
    );
}

#[test]
fn document_too_large() {
    let mut text = def().to_string();
    text.push_str(&" ".repeat(16 * 1024 * 1024));
    let d = polypous_polyp::polyp::Polyp::parse(text.as_bytes()).diagnostics;
    assert_code(&d, "document_too_large", "");
}

#[test]
fn json_too_deep() {
    let mut v = def();
    let mut deep = json!(0);
    for _ in 0..128 {
        deep = json!([deep]);
    }
    set(&mut v, "/meta", deep);
    assert_code(&parse(&v), "json_too_deep", "");
}

#[test]
fn string_too_long() {
    let mut v = def();
    set(&mut v, "/meta", json!("x".repeat(256 * 1024 + 1)));
    assert_code(&parse(&v), "string_too_long", "/meta");
    let mut v = def();
    set(
        &mut v,
        "/hyperparameters/hidden/from/hf",
        json!("x".repeat(4097)),
    );
    assert_code(
        &parse(&v),
        "string_too_long",
        "/hyperparameters/hidden/from/hf",
    );
}

#[test]
fn too_many_items() {
    let mut v = def();
    let alt = v["match"][0].clone();
    set(&mut v, "/match", json!(vec![alt; 65]));
    assert_code(&parse(&v), "too_many_items", "/match");
}

#[test]
fn unsupported_format() {
    let mut v = def();
    set(&mut v, "/format", json!("polypous.graph"));
    let d = parse(&v);
    assert_code(&d, "unsupported_format", "/format");
    // Nothing else is checked.
    assert_eq!(d.items.len(), 1);
    let mut v = def();
    set(&mut v, "/format_version", json!(2));
    assert_code(&parse(&v), "unsupported_format", "/format_version");
}

#[test]
fn unknown_field() {
    let mut v = def();
    set(&mut v, "/colour", json!("blue"));
    set(&mut v, "/hyperparameters/hidden/fromm", json!({}));
    let d = parse(&v);
    assert_code(&d, "unknown_field", "/colour");
    assert_code(&d, "unknown_field", "/hyperparameters/hidden/fromm");
}

#[test]
fn missing_field() {
    let mut v = def();
    remove(&mut v, "/name");
    assert_code(&parse(&v), "missing_field", "");
    // A graph that declares params needs a weight map.
    let mut v = def();
    remove(&mut v, "/weights/g");
    assert_code(&parse(&v), "missing_field", "/weights");
}

#[test]
fn invalid_value() {
    let mut v = def();
    set(&mut v, "/name", json!(""));
    assert_code(&parse(&v), "invalid_value", "/name");
    let mut v = def();
    set(&mut v, "/requires/opsets/core", json!(1.0));
    assert_code(&parse(&v), "invalid_value", "/requires/opsets/core");
    let mut v = def();
    set(&mut v, "/graphs/g/opsets/nn", json!(1));
    remove(&mut v, "/requires/opsets/nn");
    assert_code(&parse(&v), "invalid_value", "/graphs/g/opsets");
}

#[test]
fn invalid_id_and_reserved_id() {
    for bad in ["Test.min", "test", "test..x", "-a.b", "a.b c"] {
        let mut v = def();
        set(&mut v, "/id", json!(bad));
        assert_code(&parse(&v), "invalid_id", "/id");
    }
    // `polyp validate` accepts any id; registering a `polypous.` id without a built-in fails.
    let mut v = def();
    set(&mut v, "/id", json!("polypous.mine"));
    assert_valid(&parse(&v));
    let mut registry = Registry::new();
    match registry.register_json(&v.to_string()) {
        Err(RegisterError::Invalid { diagnostics, .. }) => {
            assert_code(&diagnostics, "reserved_id", "/id")
        }
        other => panic!("{other:?}"),
    }
    // With a built-in of that id, a newer version replaces it.
    let builtin = v.to_string();
    let mut registry = Registry::with_builtins(&[("mine.polyp", builtin.as_bytes())]).unwrap();
    set(&mut v, "/version", json!("1.1.0"));
    let r = registry.register_json(&v.to_string()).unwrap();
    assert_eq!(r.registered[0].replaced.as_deref(), Some("1.0.0"));
}

#[test]
fn versions() {
    let mut v = def();
    set(&mut v, "/version", json!("1.0"));
    assert_code(&parse(&v), "invalid_version", "/version");
    let mut v = def();
    set(&mut v, "/requires/polypous", json!("0.1.0"));
    assert_code(&parse(&v), "invalid_version_req", "/requires/polypous");
    let mut v = def();
    set(&mut v, "/requires/polypous", json!("^99.0.0"));
    let d = parse(&v);
    assert_code(&d, "unsupported_polypous_version", "/requires/polypous");
    assert_eq!(d.items[0].class, Some(ErrorClass::UnsupportedModel));
    // Pre-release builds count as their release.
    let mut v = def();
    set(&mut v, "/requires/polypous", json!("^1.2.0"));
    let o = polypous_polyp::polyp::Polyp::parse_for_version(v.to_string().as_bytes(), "1.2.0-rc.1");
    assert_valid(&o.diagnostics);
}

#[test]
fn unsupported_opset() {
    let mut v = def();
    set(&mut v, "/requires/opsets/core", json!(2));
    set(&mut v, "/requires/opsets/vision", json!(1));
    let d = parse(&v);
    assert_code(&d, "unsupported_opset", "/requires/opsets/core");
    assert_code(&d, "unsupported_opset", "/requires/opsets/vision");
}

#[test]
fn expression_errors() {
    let cases = [
        ("1 +", "expression_syntax"),
        ("unknown_thing", "unknown_name"),
        ("foo(1)", "unknown_function"),
        ("'a'", "type_mismatch"),
        ("min(1)", "invalid_arguments"),
        (
            &format!("{}1{}", "(".repeat(64), ")".repeat(64)),
            "expression_too_complex",
        ),
    ];
    for (expr, code) in cases {
        let mut v = def();
        set(
            &mut v,
            "/hyperparameters/x",
            json!({ "type": "int", "expr": expr }),
        );
        assert_code(&parse(&v), code, "/hyperparameters/x/expr");
    }
    // `i` is defined only in expanded params and weight rules.
    let mut v = def();
    set(&mut v, "/graphs/g/inputs/0/shape/1", json!("${i}"));
    assert_code(&parse(&v), "unknown_name", "/graphs/g/inputs/0/shape/1");
    // A float can't be interpolated.
    let mut v = def();
    set(
        &mut v,
        "/hyperparameters/f",
        json!({ "type": "float", "expr": "1.5" }),
    );
    set(&mut v, "/graphs/g/outputs/0/name", json!("y${f}"));
    assert_code(&parse(&v), "type_mismatch", "/graphs/g/outputs/0/name");
    // A `when` must be a bool.
    let mut v = def();
    set(&mut v, "/graphs/g/nodes/0/when", json!("hidden"));
    assert_code(&parse(&v), "type_mismatch", "/graphs/g/nodes/0/when");
}

#[test]
fn template_syntax() {
    for (bad, pointer) in [
        ("$hidden", "/hyperparameters/hidden/from/hf"),
        ("${hidden", "/hyperparameters/hidden/from/hf"),
        ("${}", "/hyperparameters/hidden/from/hf"),
    ] {
        let mut v = def();
        set(&mut v, pointer, json!(bad));
        assert_code(&parse(&v), "template_syntax", pointer);
    }
}

#[test]
fn invalid_hyperparameter() {
    for (name, entry) in [
        ("Bad", json!({ "type": "int", "expr": "1" })),
        ("min", json!({ "type": "int", "expr": "1" })),
        ("i", json!({ "type": "int", "expr": "1" })),
        (
            "both",
            json!({ "type": "int", "expr": "1", "from": { "hf": "x" } }),
        ),
        ("neither", json!({ "type": "int" })),
        (
            "default_only",
            json!({ "type": "int", "expr": "1", "default": 2 }),
        ),
        (
            "bad_default",
            json!({ "type": "int", "from": { "hf": "x" }, "default": 1.5 }),
        ),
    ] {
        let mut v = def();
        set(&mut v, &format!("/hyperparameters/{name}"), entry);
        assert_code(
            &parse(&v),
            "invalid_hyperparameter",
            &format!("/hyperparameters/{name}*"),
        );
    }
}

#[test]
fn hyperparameter_cycle() {
    let mut v = def();
    set(
        &mut v,
        "/hyperparameters/a",
        json!({ "type": "int", "expr": "b + 1" }),
    );
    set(
        &mut v,
        "/hyperparameters/b",
        json!({ "type": "int", "from": { "hf": "${c}.x" }, "default": 0 }),
    );
    set(
        &mut v,
        "/hyperparameters/c",
        json!({ "type": "string", "expr": "a == 1 ? 'x' : 'y'" }),
    );
    set(
        &mut v,
        "/hyperparameters/self",
        json!({ "type": "int", "from": { "hf": "x" }, "default": "${self}" }),
    );
    let d = parse(&v);
    let cycles: Vec<&str> = d
        .items
        .iter()
        .filter(|x| x.code == Code::HyperparameterCycle)
        .map(|x| x.message.as_str())
        .collect();
    assert_eq!(cycles.len(), 2, "{d}");
    assert!(
        cycles.iter().any(|m| m.contains("a → b → c → a")),
        "{cycles:?}"
    );
    assert!(
        cycles.iter().any(|m| m.contains("self → self")),
        "{cycles:?}"
    );
}

#[test]
fn metadata_missing_and_type() {
    // A missing key without a default.
    let mut v = def();
    set(
        &mut v,
        "/hyperparameters/extra",
        json!({ "type": "int", "from": { "hf": ["a.b", "c"] } }),
    );
    let r = with_model(&v, &tiny_hf("missing"));
    assert_code(
        &r.diagnostics,
        "metadata_missing",
        "/hyperparameters/extra/from",
    );
    assert!(
        r.diagnostics
            .items
            .iter()
            .any(|d| d.message.contains("`a.b`, `c`"))
    );
    // A missing config.json.
    let dir = temp_dir("no-config");
    let err = polypous_polyp::validate::validate(
        def().to_string().as_bytes(),
        &polypous_polyp::validate::ValidateOptions {
            weights: Some((dir, SourceFormat::Hf)),
            load: Default::default(),
        },
        None,
    )
    .unwrap();
    assert_code(&err.diagnostics, "metadata_missing", "");
    // A string where an int is expected; 4096.0 is not an int.
    for (value, ty) in [
        (json!("4"), "int"),
        (json!(4.0), "int"),
        (json!([1, "a"]), "int[]"),
        (json!(["a", 1]), "string[]"),
        (json!([1, 2]), "string[]"),
        (json!(["a"]), "int[]"),
        (json!({}), "float"),
    ] {
        let dir = hf_dir(
            "meta-type",
            json!({ "model_type": "tiny", "hidden_size": 4, "odd": value }),
            &[("w", zeros(&[4, 4]))],
            None,
        );
        let mut v = def();
        set(
            &mut v,
            "/hyperparameters/odd",
            json!({ "type": ty, "from": { "hf": "odd" } }),
        );
        assert_code(
            &with_model(&v, &dir).diagnostics,
            "metadata_type",
            "/hyperparameters/odd/from/hf",
        );
    }
    // GGUF types (§8.2): a FLOAT32 for an int, a UINT64 above i64, an array of strings.
    let src = gguf_fixture("all_value_types_v3");
    for (key, ty) in [
        ("test.float32", "int"),
        ("test.uint64", "int"),
        ("test.array.string", "int[]"),
        ("test.array.int32", "string[]"),
        ("test.string", "string[]"),
        ("test.bool", "int"),
    ] {
        let mut v = def();
        set(
            &mut v,
            "/match/0",
            json!({ "source": "gguf", "metadata": { "general.architecture": "test" } }),
        );
        set(
            &mut v,
            "/hyperparameters/hidden",
            json!({ "type": "int", "expr": "4" }),
        );
        set(
            &mut v,
            "/hyperparameters/odd",
            json!({ "type": ty, "from": { "gguf": key } }),
        );
        assert_code(
            &with_model(&v, &src).diagnostics,
            "metadata_type",
            "/hyperparameters/odd/from/gguf",
        );
    }
}

#[test]
fn gguf_values_convert() {
    // The table of §8.2 on every GGUF value type.
    let src = gguf_fixture("all_value_types_v3");
    let mut v = def();
    set(
        &mut v,
        "/match/0",
        json!({ "source": "gguf", "metadata": { "general.architecture": ["test"] } }),
    );
    set(
        &mut v,
        "/hyperparameters",
        json!({
            "hidden": { "type": "int", "expr": "4" },
            "u8": { "type": "int", "from": { "gguf": "test.uint8" } },
            "i64": { "type": "int", "from": { "gguf": "test.int64" } },
            "u64f": { "type": "float", "from": { "gguf": "test.uint64" } },
            "s": { "type": "string", "from": { "gguf": "test.string" } },
            "b": { "type": "bool", "from": { "gguf": "test.bool" } },
            "arr": { "type": "int[]", "from": { "gguf": "test.array.int32" } },
            "farr": { "type": "float[]", "from": { "gguf": "test.array.uint8" } },
            "sarr": { "type": "string[]", "from": { "gguf": "test.array.string" } },
            "absent": { "type": "int", "from": { "gguf": ["nope", "test.int16"] } }
        }),
    );
    // The graph doesn't matter here: drop the weights check by mapping nothing.
    let r = with_model(&v, &src);
    let hps: std::collections::HashMap<_, _> = r
        .model
        .as_ref()
        .map(|m| {
            m.check
                .hyperparameters
                .iter()
                .map(|(k, v)| (k.clone(), v.describe()))
                .collect()
        })
        .unwrap_or_default();
    assert_eq!(hps.get("u8").map(String::as_str), Some("255"));
    assert_eq!(
        hps.get("i64").map(String::as_str),
        Some("-9223372036854775808")
    );
    assert_eq!(
        hps.get("u64f").map(String::as_str),
        Some("1.8446744073709552e19")
    );
    assert_eq!(hps.get("b").map(String::as_str), Some("true"));
    assert_eq!(hps.get("absent").map(String::as_str), Some("-32768"));
    assert!(
        hps.get("sarr").is_some_and(|s| s.starts_with("['")),
        "{hps:?}"
    );
    assert!(
        hps.contains_key("arr") && hps.contains_key("farr") && hps.contains_key("s"),
        "{hps:?}"
    );
}

#[test]
fn evaluation_error_and_check_failed() {
    let mut v = def();
    set(
        &mut v,
        "/hyperparameters/z",
        json!({ "type": "int", "expr": "hidden // (hidden - 4)" }),
    );
    let r = with_model(&v, &tiny_hf("eval"));
    assert_code(
        &r.diagnostics,
        "evaluation_error",
        "/hyperparameters/z/expr",
    );
    assert!(
        r.diagnostics.items[0]
            .message
            .contains("division by zero (hidden - 4 = 0)"),
        "{}",
        r.diagnostics
    );
    // Every failing check is reported by validate.
    let mut v = def();
    set(
        &mut v,
        "/checks",
        json!([
            { "expr": "hidden > 8", "message": "hidden is ${hidden}" },
            { "expr": "hidden == 4", "message": "fine" },
            { "expr": "hidden % 3 == 0", "message": "${hidden} is not a multiple of 3" }
        ]),
    );
    let r = with_model(&v, &tiny_hf("checks"));
    let failed: Vec<_> = r
        .diagnostics
        .items
        .iter()
        .filter(|d| d.code == Code::CheckFailed)
        .collect();
    assert_eq!(failed.len(), 2);
    assert_eq!(failed[0].message, "hidden is 4");
    assert_eq!(failed[0].pointer, "/checks/0");
    assert_eq!(failed[1].message, "4 is not a multiple of 3");
}

#[test]
fn unknown_graph() {
    let mut v = def();
    set(&mut v, "/pipeline/graph", json!("nope"));
    assert_code(&parse(&v), "unknown_graph", "/pipeline/graph");
    let mut v = def();
    set(&mut v, "/weights/other", json!({ "rules": [] }));
    assert_code(&parse(&v), "unknown_graph", "/weights/other");
}

#[test]
fn invalid_when() {
    let mut v = def();
    set(&mut v, "/graphs/g/nodes/0/else", json!("x"));
    assert_code(&parse(&v), "invalid_when", "/graphs/g/nodes/0/else");
    // A removed node that is still referenced, without `else`.
    let mut v = def();
    set(&mut v, "/graphs/g/nodes/0/when", json!("hidden > 100"));
    let r = with_model(&v, &tiny_hf("when"));
    assert_code(&r.diagnostics, "invalid_when", "/graphs/g/outputs/0/value");
    // An `else` chain that is a cycle.
    let mut v = def();
    set(&mut v, "/graphs/g/nodes/0/when", json!("false"));
    set(&mut v, "/graphs/g/nodes/0/else", json!("fc2"));
    set(
        &mut v,
        "/graphs/g/nodes/1",
        json!({ "id": "fc2", "op": "nn.linear", "when": "false", "else": "fc",
        "inputs": { "x": "x" }, "params": { "weight": "fc.weight" } }),
    );
    let r = with_model(&v, &tiny_hf("when-cycle"));
    assert_code(&r.diagnostics, "invalid_when", "/graphs/g/outputs/0/value");
    // The `else` of a removed node gives the reference: valid.
    let mut v = def();
    set(
        &mut v,
        "/graphs/g/nodes/1",
        json!({ "id": "fc2", "op": "nn.linear", "when": "hidden > 100", "else": "fc",
        "inputs": { "x": "x" }, "params": { "weight": "fc.weight" } }),
    );
    set(&mut v, "/graphs/g/outputs/0/value", json!("fc2"));
    assert_valid(&with_model(&v, &tiny_hf("when-else")).diagnostics);
}

#[test]
fn invalid_expand() {
    let mut v = def();
    set(
        &mut v,
        "/graphs/g/params/1",
        json!({ "name": "p.weight", "dtype": "float", "shape": [4], "expand": 2 }),
    );
    assert_code(&parse(&v), "invalid_expand", "/graphs/g/params/1/name");
    let mut v = def();
    set(
        &mut v,
        "/graphs/g/params/1",
        json!({ "name": "p.{i}.weight", "dtype": "float", "shape": [4] }),
    );
    assert_code(&parse(&v), "invalid_expand", "/graphs/g/params/1/name");
    let mut v = def();
    set(
        &mut v,
        "/graphs/g/params/1",
        json!({ "name": "p.{i}.w", "dtype": "float", "shape": [4], "expand": 65537 }),
    );
    assert_code(&parse(&v), "invalid_expand", "/graphs/g/params/1/expand");
    let mut v = def();
    set(
        &mut v,
        "/graphs/g/params/1",
        json!({ "name": "p.{i}.w", "dtype": "float", "shape": [4], "expand": "${hidden - 5}" }),
    );
    let r = with_model(&v, &tiny_hf("expand"));
    assert_code(
        &r.diagnostics,
        "invalid_expand",
        "/graphs/g/params/1/expand",
    );
}

#[test]
fn graph_ir_codes_point_into_the_template() {
    // A shape the Graph IR rejects after instantiation: the pointer is the template's.
    let mut v = def();
    set(
        &mut v,
        "/graphs/g/params/0/shape",
        json!(["${hidden}", "${hidden + 1}"]),
    );
    let r = with_model(&v, &tiny_hf("ir"));
    let d = r
        .diagnostics
        .items
        .iter()
        .find(|d| matches!(d.code, Code::Graph(_)))
        .unwrap_or_else(|| panic!("{}", r.diagnostics));
    assert_eq!(d.graph.as_deref(), Some("g"));
    assert_eq!(d.class, Some(ErrorClass::UnsupportedModel));
    assert!(
        d.pointer.starts_with("/graphs/g/nodes/0") || d.pointer.starts_with("/graphs/g/params/0"),
        "{d}"
    );
    assert!(d.graph_pointer.is_some());
}

#[test]
fn rule_resolution_errors() {
    let mut v = def();
    set(
        &mut v,
        "/weights/g/rules/1",
        json!({ "param": "nope", "hf": "w" }),
    );
    assert_code(
        &with_model(&v, &tiny_hf("unmatched")).diagnostics,
        "unmatched_rule",
        "/weights/g/rules/1",
    );
    let mut v = def();
    set(
        &mut v,
        "/weights/g/rules/1",
        json!({ "param": "fc.weight", "hf": "w" }),
    );
    assert_code(
        &with_model(&v, &tiny_hf("ambiguous")).diagnostics,
        "ambiguous_param",
        "/weights/g/rules/1",
    );
    let mut v = def();
    set(&mut v, "/weights/g/rules", json!([]));
    let r = with_model(&v, &tiny_hf("unmapped-param"));
    assert_code(&r.diagnostics, "unmapped_param", "/weights/g");
    assert_eq!(r.diagnostics.items[0].tensor.as_deref(), Some("fc.weight"));
    let mut v = def();
    set(
        &mut v,
        "/weights/g/rules/0",
        json!({ "param": "fc.weight", "gguf": "w" }),
    );
    assert_code(
        &with_model(&v, &tiny_hf("source-rule")).diagnostics,
        "missing_source_rule",
        "/weights/g/rules/0",
    );
    let mut v = def();
    set(&mut v, "/weights/g/rules/0/hf", json!("nope"));
    assert_code(
        &with_model(&v, &tiny_hf("missing-tensor")).diagnostics,
        "missing_tensor",
        "/weights/g/rules/0/hf",
    );
    let mut v = def();
    set(&mut v, "/graphs/g/params/0/shape", json!(["${hidden}", 3]));
    set(&mut v, "/graphs/g/nodes/0/op", json!("core.neg"));
    set(&mut v, "/graphs/g/nodes/0/params", json!({}));
    remove(&mut v, "/graphs/g/nodes/0/params");
    let r = with_model(&v, &tiny_hf("shape"));
    assert_code(
        &r.diagnostics,
        "weight_shape_mismatch",
        "/weights/g/rules/0",
    );
}

#[test]
fn invalid_transform() {
    // Static: a split without sizes.
    let mut v = def();
    set(
        &mut v,
        "/weights/g/rules/0/hf_transform",
        json!([{ "kind": "split", "dim": 0, "sizes": [], "index": 0 }]),
    );
    assert_code(
        &parse(&v),
        "invalid_transform",
        "/weights/g/rules/0/hf_transform/0/sizes",
    );
    let mut v = def();
    set(
        &mut v,
        "/weights/g/rules/0/hf_transform",
        json!([{ "kind": "rotate" }]),
    );
    assert_code(
        &parse(&v),
        "invalid_transform",
        "/weights/g/rules/0/hf_transform/0/kind",
    );
    // At load: the sizes don't sum to the dim; class UnsupportedModel.
    let mut v = def();
    set(
        &mut v,
        "/weights/g/rules/0/hf_transform",
        json!([{ "kind": "split", "dim": 0, "sizes": [2, "${hidden}"], "index": 0 }]),
    );
    let r = with_model(&v, &tiny_hf("transform"));
    assert_code(
        &r.diagnostics,
        "invalid_transform",
        "/weights/g/rules/0/hf_transform/0",
    );
    assert_eq!(
        r.diagnostics.items[0].class,
        Some(ErrorClass::UnsupportedModel)
    );
    // A valid split and transpose: the views fold into the byte range, the rest is a host
    // transform.
    let dir = hf_dir(
        "split",
        json!({ "model_type": "tiny", "hidden_size": 4 }),
        &[("w", zeros(&[12, 4]))],
        None,
    );
    let mut v = def();
    set(
        &mut v,
        "/weights/g/rules/0/hf_transform",
        json!([
            { "kind": "split", "dim": 0, "sizes": [4, 4, 4], "index": 1 },
            { "kind": "transpose" },
            { "kind": "scale", "factor": "${1 / sqrt(hidden)}" }
        ]),
    );
    let r = with_model(&v, &dir);
    assert_valid(&r.diagnostics);
    let e = &r.model.unwrap().check.weight_maps[0].entries[0];
    assert_eq!(e.shape, vec![4, 4]);
    assert_eq!(e.byte_range.end - e.byte_range.start, 64);
    assert_eq!(e.host_transform.len(), 2);
}

#[test]
fn unsupported_weight_dtype_and_dequantized_weight() {
    let src = gguf_fixture("all_ggml_types");
    let mut v = def();
    set(
        &mut v,
        "/match/0",
        json!({ "source": "gguf", "tensors": ["t12_q4_k"] }),
    );
    set(
        &mut v,
        "/hyperparameters/hidden",
        json!({ "type": "int", "expr": "2" }),
    );
    set(&mut v, "/graphs/g/params/0/shape", json!([256, 2]));
    set(&mut v, "/graphs/g/inputs/0/shape/1", json!(2));
    set(
        &mut v,
        "/weights/g/rules/0",
        json!({ "param": "fc.weight", "gguf": "t12_q4_k", "gguf_transform": [{ "kind": "transpose" }] }),
    );
    let r = with_model(&v, &src);
    let warn = r
        .diagnostics
        .items
        .iter()
        .find(|d| d.code == Code::DequantizedWeight)
        .unwrap_or_else(|| panic!("{}", r.diagnostics));
    assert_eq!(warn.severity, Severity::Warning);
    assert_eq!(warn.tensor.as_deref(), Some("t12_q4_k"));
    // Every other tensor of the file is unmapped.
    assert!(
        r.diagnostics
            .items
            .iter()
            .any(|d| d.code == Code::UnmappedTensor)
    );
    for t in ["t09_q8_1", "t27_i64"] {
        let mut v2 = v.clone();
        set(
            &mut v2,
            "/weights/g/rules/0",
            json!({ "param": "fc.weight", "gguf": t }),
        );
        assert_code(
            &with_model(&v2, &src).diagnostics,
            "unsupported_weight_dtype",
            "/weights/g/rules/0/gguf",
        );
    }
}

#[test]
fn unmapped_tensor_and_not_matched() {
    let dir = hf_dir(
        "unmapped",
        json!({ "model_type": "other", "hidden_size": 4 }),
        &[
            ("w", zeros(&[4, 4])),
            ("extra", zeros(&[2])),
            ("rot.inv_freq", zeros(&[2])),
        ],
        None,
    );
    let mut v = def();
    set(&mut v, "/weights/g/ignore", json!({ "hf": ["*.inv_freq"] }));
    let r = with_model(&v, &dir);
    assert!(r.valid(), "{}", r.diagnostics);
    let warnings: Vec<_> = r
        .diagnostics
        .items
        .iter()
        .map(|d| (d.code, d.tensor.clone()))
        .collect();
    assert!(warnings.contains(&(Code::NotMatched, None)), "{warnings:?}");
    assert!(
        warnings.contains(&(Code::UnmappedTensor, Some("extra".into()))),
        "{warnings:?}"
    );
    assert_eq!(r.model.unwrap().check.tensors_unmapped, 1);
}

#[test]
fn pipeline_codes() {
    let mut v = def();
    set(&mut v, "/pipeline/task", json!("chat"));
    assert_code(&parse(&v), "unknown_task", "/pipeline/task");
    let mut v = text_def();
    set(
        &mut v,
        "/pipeline/components/detokenizer",
        json!({ "kind": "x" }),
    );
    set(&mut v, "/pipeline/components/sampler/kind", json!("magic"));
    let d = parse(&v);
    assert_code(&d, "unknown_component", "/pipeline/components/detokenizer");
    assert_code(&d, "unknown_component", "/pipeline/components/sampler/kind");
    let mut v = text_def();
    set(
        &mut v,
        "/pipeline/components/chat_template",
        json!({ "kind": "builtin", "name": "vicuna" }),
    );
    // No built-in chat templates (pipelines.md §2.4): `builtin` is no kind.
    assert_code(
        &parse(&v),
        "unknown_component",
        "/pipeline/components/chat_template/kind",
    );
    // A fallback written as an earlier built-in name, a wrong type, a missing or unknown field,
    // a template over 256 KiB.
    for (fallback, code, pointer) in [
        (
            json!("llama3"),
            "invalid_component",
            "/pipeline/components/chat_template/fallback",
        ),
        (
            json!(7),
            "invalid_component",
            "/pipeline/components/chat_template/fallback",
        ),
        (
            json!({}),
            "invalid_component",
            "/pipeline/components/chat_template/fallback",
        ),
        (
            json!({ "template": "x", "name": "y" }),
            "invalid_component",
            "/pipeline/components/chat_template/fallback/name",
        ),
        (
            json!({ "template": 1 }),
            "invalid_component",
            "/pipeline/components/chat_template/fallback/template",
        ),
        (
            json!({ "template": "x".repeat(256 * 1024 + 1) }),
            "string_too_long",
            "/pipeline/components/chat_template/fallback/template",
        ),
    ] {
        let mut v = text_def();
        set(
            &mut v,
            "/pipeline/components/chat_template/fallback",
            fallback,
        );
        assert_code(&parse(&v), code, pointer);
    }
    // Null, and a template at the limit taken verbatim (`${` is no template string there).
    for fallback in [
        json!(null),
        json!({ "template": "${x}" }),
        json!({ "template": "x".repeat(256 * 1024) }),
    ] {
        let mut v = text_def();
        set(
            &mut v,
            "/pipeline/components/chat_template/fallback",
            fallback,
        );
        assert_valid(&parse(&v));
    }
    let mut v = text_def();
    set(&mut v, "/pipeline/components/sampler/temperature", json!(1));
    assert_code(
        &parse(&v),
        "invalid_component",
        "/pipeline/components/sampler/temperature",
    );
    let mut v = text_def();
    remove(&mut v, "/pipeline/components/sampler");
    assert_code(&parse(&v), "missing_field", "/pipeline/components");
    let mut v = text_def();
    set(&mut v, "/pipeline/defaults/temperature", json!(1e-7));
    assert_code(
        &parse(&v),
        "invalid_value",
        "/pipeline/defaults/temperature",
    );
}

#[test]
fn pipeline_graph_mismatch() {
    let model = tiny_lm("contract");
    // The logits have fewer entries than the tokenizer's ids.
    let dir = hf_dir(
        "contract-vocab",
        json!({ "model_type": "tinylm" }),
        &[("embed", zeros(&[8, 8])), ("head", zeros(&[8, 8]))],
        Some(16),
    );
    let r = with_model(&text_def(), &dir);
    assert_code(
        &r.diagnostics,
        "pipeline_graph_mismatch",
        "/pipeline/io/logits",
    );
    // A KV cache in another dtype than the load's.
    let mut v = text_def();
    set(&mut v, "/graphs/decoder/state/0/dtype", json!("f32"));
    assert_code(
        &with_model(&v, &model).diagnostics,
        "pipeline_graph_mismatch",
        "/pipeline/io",
    );
    // A third input.
    let mut v = text_def();
    set(
        &mut v,
        "/graphs/decoder/inputs/2",
        json!({ "name": "extra", "dtype": "f32", "shape": [1] }),
    );
    assert_code(
        &with_model(&v, &model).diagnostics,
        "pipeline_graph_mismatch",
        "/pipeline/io",
    );
    // `context.dim` that no state shape uses.
    let mut v = text_def();
    set(&mut v, "/pipeline/context/dim", json!("seq"));
    assert_code(
        &with_model(&v, &model).diagnostics,
        "pipeline_graph_mismatch",
        "/pipeline/context/dim",
    );
    // The context default above the limit.
    let mut v = text_def();
    set(&mut v, "/pipeline/context/default", json!("${max_ctx + 1}"));
    assert_code(
        &with_model(&v, &model).diagnostics,
        "invalid_value",
        "/pipeline/context/default",
    );
}

#[test]
fn tokenizer_and_chat_template() {
    let model = tiny_lm("tok");
    let mut v = text_def();
    set(&mut v, "/pipeline/components/tokenizer/kind", json!("gguf"));
    assert_code(
        &with_model(&v, &model).diagnostics,
        "unsupported_tokenizer",
        "/pipeline/components/tokenizer",
    );
    // No tokenizer.json: @tokenizer.vocab_size and the tokenizer are missing.
    let dir = hf_dir(
        "no-tok",
        json!({ "model_type": "tinylm" }),
        &[("embed", zeros(&[16, 8])), ("head", zeros(&[16, 8]))],
        None,
    );
    assert!(has(
        &with_model(&text_def(), &dir).diagnostics,
        Code::MetadataMissing
    ));
    // A model chat template over 256 KiB.
    let model = tiny_lm("big-template");
    let cfg = json!({ "chat_template": "x".repeat(256 * 1024 + 1) });
    std::fs::write(model.join("tokenizer_config.json"), cfg.to_string()).unwrap();
    assert_code(
        &with_model(&text_def(), &model).diagnostics,
        "chat_template_error",
        "/pipeline/components/chat_template",
    );
}

#[test]
fn registry_codes() {
    let model = tiny_hf("registry");
    let source = ModelSource::open(&model, SourceFormat::Auto).unwrap();
    let mut registry = Registry::new();
    assert_eq!(
        registry.resolve(&source).unwrap_err().code,
        Code::NoMatchingDefinition
    );
    assert_eq!(
        registry.resolve_id("test.min").unwrap_err().code,
        Code::UnknownDefinition
    );
    registry.register_json(&def().to_string()).unwrap();
    let mut other = def();
    set(&mut other, "/id", json!("test.other"));
    registry.register_json(&other.to_string()).unwrap();
    assert_eq!(
        registry.resolve(&source).unwrap_err().code,
        Code::AmbiguousDefinition
    );
    // A higher score wins.
    set(&mut other, "/version", json!("1.1.0"));
    set(&mut other, "/match/0/tensors", json!(["w"]));
    registry.register_json(&other.to_string()).unwrap();
    let s = registry.resolve(&source).unwrap();
    assert_eq!((s.polyp.id(), s.score), ("test.other", Some(2)));
    // Two files of one call with the same id and version and different contents.
    let dir = temp_dir("dup");
    std::fs::write(dir.join("a.polyp"), def().to_string()).unwrap();
    let mut changed = def();
    set(&mut changed, "/name", json!("Changed"));
    std::fs::write(dir.join("b.polyp"), changed.to_string()).unwrap();
    match Registry::new().register_path(&dir) {
        Err(RegisterError::Invalid { diagnostics, .. }) => {
            assert_code(&diagnostics, "duplicate_definition", "/version");
        }
        other => panic!("{other:?}"),
    }
}

/// The token lists of the tokenizer component (§11.2; pipelines.md §2.3.6): accepted on `auto`
/// and `gguf`, `invalid_component` on `hf_json`, for an unknown FIM group, a non-array list, a
/// non-string text, or `strip_after_special` without `except`; null is off.
#[test]
fn tokenizer_token_list_codes() {
    let tp = "/pipeline/components/tokenizer";
    let lists = serde_json::json!({
        "eog_tokens": ["<|eot_id|>", "$x", "${y}"],
        "fim_tokens": {"pre": ["<|fim_prefix|>"], "pad": []},
        "strip_after_special": {"except": []}
    });
    for kind in ["auto", "gguf"] {
        let mut v = text_def();
        let mut c = lists.clone();
        c["kind"] = serde_json::json!(kind);
        set(&mut v, tp, c);
        assert_valid(&parse(&v));
    }
    let with = |field: &str, value: serde_json::Value| {
        let mut v = text_def();
        set(
            &mut v,
            tp,
            serde_json::json!({"kind": "auto", field: value}),
        );
        parse(&v)
    };
    assert_valid(&with("strip_after_special", serde_json::Value::Null));
    assert_code(
        &with("fim_tokens", serde_json::json!({"start": ["x"]})),
        "invalid_component",
        &format!("{tp}/fim_tokens/start"),
    );
    assert_code(
        &with("eog_tokens", serde_json::json!("<s>")),
        "invalid_component",
        &format!("{tp}/eog_tokens"),
    );
    assert_code(
        &with("eog_tokens", serde_json::json!([1])),
        "invalid_component",
        &format!("{tp}/eog_tokens/0"),
    );
    assert_code(
        &with("fim_tokens", serde_json::json!([])),
        "invalid_json",
        &format!("{tp}/fim_tokens"),
    );
    assert_code(
        &with("strip_after_special", serde_json::json!({})),
        "missing_field",
        &format!("{tp}/strip_after_special"),
    );
    assert_code(
        &with(
            "strip_after_special",
            serde_json::json!({"except": [], "x": 1}),
        ),
        "invalid_component",
        &format!("{tp}/strip_after_special/x"),
    );
    assert_code(
        &with("strip_after_special", serde_json::json!(true)),
        "invalid_component",
        &format!("{tp}/strip_after_special"),
    );
    for field in ["eog_tokens", "fim_tokens", "strip_after_special"] {
        let mut v = text_def();
        set(
            &mut v,
            tp,
            serde_json::json!({"kind": "hf_json", field: lists[field].clone()}),
        );
        assert_code(&parse(&v), "invalid_component", &format!("{tp}/{field}"));
    }
}

/// The BOS/EOS defaults and the pre-tokenizer patterns of the tokenizer component (§11.2;
/// pipelines.md §2.3.7, §2.3.8): bools or null, entries `{pattern, ignore_merges, add_bos?}` whose
/// patterns are compiled at validation; `invalid_component` for a wrong type, an unknown or
/// missing field, a pattern outside the language, and any of them on `hf_json`.
#[test]
fn tokenizer_defaults_and_pre_tokenizer_codes() {
    use serde_json::json;
    let tp = "/pipeline/components/tokenizer";
    let llama3 = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
    let fields = json!({
        "add_bos": true,
        "add_eos": null,
        "pre_tokenizers": {
            "llama-bpe": {"pattern": llama3, "ignore_merges": true},
            "qwen2": {"pattern": "\\p{N}|x$|\\$\\{y\\}", "ignore_merges": false, "add_bos": false},
            "x": {"pattern": "a", "ignore_merges": false, "add_bos": null}
        }
    });
    for kind in ["auto", "gguf"] {
        let mut v = text_def();
        let mut c = fields.clone();
        c["kind"] = json!(kind);
        set(&mut v, tp, c);
        assert_valid(&parse(&v));
    }
    let with = |field: &str, value: serde_json::Value| {
        let mut v = text_def();
        set(&mut v, tp, json!({"kind": "auto", field: value}));
        parse(&v)
    };
    for field in ["add_bos", "add_eos"] {
        for bad in [json!(1), json!("true"), json!([])] {
            assert_code(
                &with(field, bad),
                "invalid_component",
                &format!("{tp}/{field}"),
            );
        }
    }
    let pre = |entry: serde_json::Value| with("pre_tokenizers", json!({ "p": entry }));
    let ep = format!("{tp}/pre_tokenizers/p");
    for (entry, pointer) in [
        (json!("a"), ep.clone()),
        (json!({"ignore_merges": true}), ep.clone()),
        (json!({"pattern": "a"}), ep.clone()),
        (
            json!({"pattern": "a", "ignore_merges": true, "x": 1}),
            format!("{ep}/x"),
        ),
        (
            json!({"pattern": 1, "ignore_merges": true}),
            format!("{ep}/pattern"),
        ),
        (
            json!({"pattern": "a", "ignore_merges": "yes"}),
            format!("{ep}/ignore_merges"),
        ),
        (
            json!({"pattern": "a", "ignore_merges": true, "add_bos": 0}),
            format!("{ep}/add_bos"),
        ),
        (
            json!({"pattern": "", "ignore_merges": true}),
            format!("{ep}/pattern"),
        ),
        // Outside the language (pipelines.md §2.3.9): lookaround, a backreference, a word
        // boundary, an empty-matching alternative, the construct twice, a syntax error.
        (
            json!({"pattern": "a(?=b)", "ignore_merges": true}),
            format!("{ep}/pattern"),
        ),
        (
            json!({"pattern": "(a)\\1", "ignore_merges": true}),
            format!("{ep}/pattern"),
        ),
        (
            json!({"pattern": "\\bx", "ignore_merges": true}),
            format!("{ep}/pattern"),
        ),
        (
            json!({"pattern": "a|b*", "ignore_merges": true}),
            format!("{ep}/pattern"),
        ),
        (
            json!({"pattern": "\\s+(?!\\S)|a|\\s+(?!\\S)", "ignore_merges": true}),
            format!("{ep}/pattern"),
        ),
        (
            json!({"pattern": "[a", "ignore_merges": true}),
            format!("{ep}/pattern"),
        ),
    ] {
        assert_code(&pre(entry), "invalid_component", &pointer);
    }
    let d = pre(json!({"pattern": "a(?=b)", "ignore_merges": true}));
    assert!(
        d.to_string().contains("`p`") && d.to_string().contains("look-around"),
        "{d}"
    );
    assert_code(
        &with("pre_tokenizers", json!([])),
        "invalid_component",
        &format!("{tp}/pre_tokenizers"),
    );
    assert_code(
        &with(
            "pre_tokenizers",
            json!({"": {"pattern": "a", "ignore_merges": true}}),
        ),
        "invalid_component",
        &format!("{tp}/pre_tokenizers/"),
    );
    for field in ["add_bos", "add_eos", "pre_tokenizers"] {
        let mut v = text_def();
        set(
            &mut v,
            tp,
            json!({"kind": "hf_json", field: fields[field].clone()}),
        );
        assert_code(&parse(&v), "invalid_component", &format!("{tp}/{field}"));
    }
}

/// `string[]` in a definition (polyp-format.md §5.1, §8.1, #248): literal defaults (`[]`, an array
/// of strings within the limits), a whole-string expression gives a JSON array, interpolation is
/// `type_mismatch`, and a literal default of another type is `invalid_hyperparameter`.
#[test]
fn string_array_hyperparameters() {
    let with_lt = |default: Value| {
        let mut v = def();
        set(
            &mut v,
            "/hyperparameters/lt",
            json!({ "type": "string[]", "from": { "hf": "layer_types" }, "default": default }),
        );
        v
    };
    for ok in [
        json!([]),
        json!(["a", "b"]),
        json!(vec!["s".repeat(65_536)]),
    ] {
        assert_valid(&parse(&with_lt(ok)));
    }
    for (bad, why) in [
        (json!([1]), "an int element"),
        (json!(["a", null]), "a null element"),
        (json!("x"), "a string (a template of type string)"),
        (
            json!(vec!["s".repeat(65_537)]),
            "an element over 65,536 bytes",
        ),
        (json!(7), "an int"),
    ] {
        let d = parse(&with_lt(bad));
        assert!(d.has_errors(), "{why}");
        assert!(
            d.items
                .iter()
                .any(|x| x.pointer == "/hyperparameters/lt/default"),
            "{why}: {d}"
        );
    }
    // More than 1 MiB of string bytes in a literal: 17 strings of 65,536 bytes.
    let d = parse(&with_lt(json!(vec!["s".repeat(65_536); 17])));
    assert_code(&d, "invalid_hyperparameter", "/hyperparameters/lt/default");
    // A whole-string default of the same type is fine; a mismatched one isn't.
    let mut v = with_lt(json!([]));
    set(
        &mut v,
        "/hyperparameters/lt2",
        json!({ "type": "string[]", "from": { "hf": "x" }, "default": "${lt}" }),
    );
    set(
        &mut v,
        "/hyperparameters/n",
        json!({ "type": "int", "expr": "len(lt) + cycle_mismatch(lt2, 'a')" }),
    );
    assert_valid(&parse(&v));
    set(
        &mut v,
        "/hyperparameters/lt3",
        json!({ "type": "int[]", "from": { "hf": "x" }, "default": "${lt}" }),
    );
    assert_code(&parse(&v), "type_mismatch", "/hyperparameters/lt3/default");
    // Interpolating a string[] is type_mismatch; a whole-string one is a JSON array (checked by
    // the field it lands in: a `meta` value takes any JSON).
    let mut v = with_lt(json!([]));
    set(
        &mut v,
        "/checks",
        json!([{ "expr": "len(lt) == 0", "message": "lt is ${lt}" }]),
    );
    assert_code(&parse(&v), "type_mismatch", "/checks/0/message");
    // An expression of the wrong type for a string[] hyperparameter, and min/max/sum on one.
    for (e, code) in [
        ("len(lt)", "type_mismatch"),
        ("min(lt)", "invalid_arguments"),
        ("sum(lt)", "invalid_arguments"),
    ] {
        let mut v = with_lt(json!([]));
        set(
            &mut v,
            "/hyperparameters/x",
            json!({ "type": "string[]", "expr": e }),
        );
        assert_code(&parse(&v), code, "/hyperparameters/x/expr");
    }
}

/// A whole-string expression of type `string[]` becomes a JSON array of strings (§5.1).
#[test]
fn string_array_whole_string_is_a_json_array() {
    use polypous_polyp::expr::Val;
    use polypous_polyp::template::to_json;
    let v = Val::StrArr(vec!["a".into(), "b'c".into()].into());
    use polypous_ir::json::Value as J;
    assert_eq!(
        to_json(&v),
        J::Array(vec![J::String("a".into()), J::String("b'c".into())])
    );
}
