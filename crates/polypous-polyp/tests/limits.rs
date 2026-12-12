//! Every limit of polyp-format.md §3.3, each at the limit (accepted) and one past it (the limit's
//! code).

#![allow(clippy::unwrap_used, clippy::expect_used)] // Test code: a panic is a test failure.

mod common;

use common::*;
use serde_json::{Value, json};

/// JSON values of a document (scalars, arrays, objects; keys don't count).
fn count(v: &Value) -> usize {
    match v {
        Value::Array(a) => 1 + a.iter().map(count).sum::<usize>(),
        Value::Object(m) => 1 + m.values().map(count).sum::<usize>(),
        _ => 1,
    }
}

fn parse_text(text: &str) -> polypous_polyp::diag::Diagnostics {
    polypous_polyp::polyp::Polyp::parse(text.as_bytes()).diagnostics
}

#[test]
fn file_size() {
    let base = def().to_string();
    let limit = 16 * 1024 * 1024;
    let at = format!("{base}{}", " ".repeat(limit - base.len()));
    assert_valid(&parse_text(&at));
    let past = format!("{at} ");
    assert_code(&parse_text(&past), "document_too_large", "");
}

#[test]
fn json_values() {
    let mut v = def();
    set(&mut v, "/meta", json!([]));
    let base = count(&v);
    let zeros = 1_000_000 - base;
    set(&mut v, "/meta", Value::Array(vec![json!(0); zeros]));
    assert_eq!(count(&v), 1_000_000);
    assert_valid(&parse(&v));
    set(&mut v, "/meta", Value::Array(vec![json!(0); zeros + 1]));
    assert_code(&parse(&v), "document_too_large", "");
}

#[test]
fn nesting_depth() {
    // The root object is level 1, `meta`'s arrays levels 2 and up.
    let nest = |levels: usize| {
        let mut x = json!(0);
        for _ in 0..levels {
            x = json!([x]);
        }
        x
    };
    let mut v = def();
    set(&mut v, "/meta", nest(127));
    assert_valid(&parse(&v));
    set(&mut v, "/meta", nest(128));
    assert_code(&parse(&v), "json_too_deep", "");
}

#[test]
fn string_lengths() {
    let max = 256 * 1024;
    let mut v = def();
    set(&mut v, "/meta", json!({ "x".repeat(max): "y".repeat(max) }));
    assert_valid(&parse(&v));
    set(&mut v, "/meta", json!({ "x".repeat(max + 1): 1 }));
    assert_code(&parse(&v), "string_too_long", "*");
    set(&mut v, "/meta", json!("y".repeat(max + 1)));
    assert_code(&parse(&v), "string_too_long", "/meta");
    // Template strings: 4,096 bytes.
    let mut v = def();
    set(
        &mut v,
        "/hyperparameters/hidden/from/hf",
        json!(["k".repeat(4096), "hidden_size"]),
    );
    assert_valid(&parse(&v));
    set(
        &mut v,
        "/hyperparameters/hidden/from/hf",
        json!(["k".repeat(4097), "hidden_size"]),
    );
    assert_code(
        &parse(&v),
        "string_too_long",
        "/hyperparameters/hidden/from/hf/0",
    );
    // In a graph template too.
    let mut v = def();
    set(&mut v, "/graphs/g/outputs/0/name", json!("y".repeat(4097)));
    assert_code(&parse(&v), "string_too_long", "/graphs/g/outputs/0/name");
    // An inline chat template: 256 KiB.
    let mut v = text_def();
    set(
        &mut v,
        "/pipeline/components/chat_template",
        json!({ "kind": "inline", "template": "t".repeat(max) }),
    );
    assert_valid(&parse(&v));
    set(
        &mut v,
        "/pipeline/components/chat_template",
        json!({ "kind": "inline", "template": "t".repeat(max + 1) }),
    );
    assert_code(
        &parse(&v),
        "string_too_long",
        "/pipeline/components/chat_template/template",
    );
}

#[test]
fn match_alternatives_and_conditions() {
    let mut v = def();
    let alt = v["match"][0].clone();
    set(&mut v, "/match", json!(vec![alt.clone(); 64]));
    assert_valid(&parse(&v));
    set(&mut v, "/match", json!(vec![alt; 65]));
    assert_code(&parse(&v), "too_many_items", "/match");
    let conds = |n: usize| {
        let config: serde_json::Map<String, Value> =
            (0..n).map(|i| (format!("k{i}"), json!(1))).collect();
        json!([{ "source": "hf", "config": config }])
    };
    let mut v = def();
    set(&mut v, "/match", conds(64));
    assert_valid(&parse(&v));
    set(&mut v, "/match", conds(65));
    assert_code(&parse(&v), "too_many_items", "/match/0");
    // Allowed values per condition: 1–64.
    let mut v = def();
    set(
        &mut v,
        "/match/0/config/model_type",
        json!(vec!["tiny"; 64]),
    );
    assert_valid(&parse(&v));
    set(
        &mut v,
        "/match/0/config/model_type",
        json!(vec!["tiny"; 65]),
    );
    assert_code(&parse(&v), "too_many_items", "/match/0/config/model_type");
    set(&mut v, "/match/0/config/model_type", json!([]));
    assert_code(&parse(&v), "invalid_value", "/match/0/config/model_type");
}

#[test]
fn hyperparameters_and_checks() {
    let hps = |n: usize| {
        let mut m: serde_json::Map<String, Value> = (1..n)
            .map(|i| (format!("h{i}"), json!({ "type": "int", "expr": "1" })))
            .collect();
        m.insert(
            "hidden".into(),
            json!({ "type": "int", "from": { "hf": "hidden_size" } }),
        );
        Value::Object(m)
    };
    let mut v = def();
    set(&mut v, "/hyperparameters", hps(256));
    assert_valid(&parse(&v));
    set(&mut v, "/hyperparameters", hps(257));
    assert_code(&parse(&v), "too_many_items", "/hyperparameters");
    let check = json!({ "expr": "hidden > 0", "message": "m" });
    let mut v = def();
    set(&mut v, "/checks", json!(vec![check.clone(); 64]));
    assert_valid(&parse(&v));
    set(&mut v, "/checks", json!(vec![check; 65]));
    assert_code(&parse(&v), "too_many_items", "/checks");
}

#[test]
fn graphs() {
    let g = def()["graphs"]["g"].clone();
    let graphs = |n: usize| {
        let m: serde_json::Map<String, Value> = (0..n)
            .map(|i| {
                (
                    if i == 0 {
                        "g".to_string()
                    } else {
                        format!("g{i}")
                    },
                    g.clone(),
                )
            })
            .collect();
        Value::Object(m)
    };
    let weights = |n: usize| {
        let rule = json!({ "rules": [ { "param": "fc.weight", "hf": "w" } ] });
        let m: serde_json::Map<String, Value> = (0..n)
            .map(|i| {
                (
                    if i == 0 {
                        "g".to_string()
                    } else {
                        format!("g{i}")
                    },
                    rule.clone(),
                )
            })
            .collect();
        Value::Object(m)
    };
    let mut v = def();
    set(&mut v, "/graphs", graphs(16));
    set(&mut v, "/weights", weights(16));
    assert_valid(&parse(&v));
    set(&mut v, "/graphs", graphs(17));
    assert_code(&parse(&v), "too_many_items", "/graphs");
    set(&mut v, "/graphs", graphs(0));
    assert_code(&parse(&v), "too_many_items", "/graphs");
}

#[test]
fn template_params_and_expand() {
    let params = |n: usize| {
        let mut list = vec![
            json!({ "name": "fc.weight", "dtype": "float", "shape": ["${hidden}", "${hidden}"] }),
        ];
        list.extend(
            (1..n).map(|i| json!({ "name": format!("p{i}"), "dtype": "float", "shape": [1] })),
        );
        Value::Array(list)
    };
    let mut v = def();
    set(&mut v, "/graphs/g/params", params(4096));
    assert_valid(&parse(&v));
    set(&mut v, "/graphs/g/params", params(4097));
    assert_code(&parse(&v), "too_many_items", "/graphs/g/params");
    let mut v = def();
    set(
        &mut v,
        "/graphs/g/params/1",
        json!({ "name": "p.{i}", "dtype": "float", "shape": [1], "expand": 65536, "when": "i < 0" }),
    );
    assert_valid(&parse(&v));
    set(&mut v, "/graphs/g/params/1/expand", json!(65537));
    assert_code(&parse(&v), "invalid_expand", "/graphs/g/params/1/expand");
    set(&mut v, "/graphs/g/params/1/expand", json!(-1));
    assert_code(&parse(&v), "invalid_expand", "/graphs/g/params/1/expand");
}

#[test]
fn expanded_params_per_graph() {
    // 16 entries of 65,536 = 1,048,576 params: the count passes; `when` keeps none of them, so
    // nothing is allocated. One more is `too_many_items` before any param is created.
    let entry = |k: usize, n: u64| json!({ "name": format!("p{k}.{{i}}"), "dtype": "float", "shape": [1], "expand": n, "when": "i < 0" });
    let model = tiny_hf("expanded");
    let mut v = def();
    let mut list = vec![v["graphs"]["g"]["params"][0].clone()];
    // The first param is one of the 1,048,576.
    list.extend((0..15).map(|k| entry(k, 65_536)));
    list.push(entry(15, 65_535));
    set(&mut v, "/graphs/g/params", Value::Array(list.clone()));
    assert_valid(&with_model(&v, &model).diagnostics);
    list[16] = entry(15, 65_536);
    set(&mut v, "/graphs/g/params", Value::Array(list));
    assert_code(
        &with_model(&v, &model).diagnostics,
        "too_many_items",
        "/graphs/g/params",
    );
}

#[test]
fn instantiated_graph_limits_are_the_graph_irs() {
    // Long names: the instantiated document would pass the Graph IR's 64 MiB; it stops while
    // being built, with the Graph IR's code and the graph.
    let model = tiny_hf("ir-limits");
    let mut v = def();
    let long = "n".repeat(240);
    let list: Vec<Value> = std::iter::once(v["graphs"]["g"]["params"][0].clone())
        .chain((0..5).map(|k| json!({ "name": format!("{long}{k}.{{i}}"), "dtype": "float", "shape": [1], "expand": 65_536 })))
        .collect();
    set(&mut v, "/graphs/g/params", Value::Array(list));
    let r = with_model(&v, &model);
    let d = r
        .diagnostics
        .items
        .iter()
        .find(|d| d.code.as_str() == "document_too_large")
        .unwrap_or_else(|| panic!("{}", r.diagnostics));
    assert_eq!(d.graph.as_deref(), Some("g"));
    // A repeat count past the Graph IR's limit.
    let mut v = def();
    set(
        &mut v,
        "/graphs/g/nodes/1",
        json!({ "id": "r", "op": "repeat", "count": "${70000}", "carry": { "h": "fc" },
        "body": { "nodes": [ { "id": "n", "op": "core.neg", "inputs": { "x": "h" } } ], "carry_out": { "h": "n" } } }),
    );
    let r = with_model(&v, &model);
    assert_code(&r.diagnostics, "invalid_repeat", "/graphs/g/nodes/1*");
}

#[test]
fn weight_rules_transforms_and_ignore() {
    let rule = json!({ "param": "fc.weight", "hf": "w" });
    let other = |i: usize| json!({ "param": format!("x{i}"), "hf": "w", "when": "false" });
    let mut rules = vec![rule.clone()];
    rules.extend((1..4096).map(other));
    let mut v = def();
    set(&mut v, "/weights/g/rules", Value::Array(rules.clone()));
    assert_valid(&parse(&v));
    rules.push(other(4096));
    set(&mut v, "/weights/g/rules", Value::Array(rules));
    assert_code(&parse(&v), "too_many_items", "/weights/g/rules");
    let t = json!({ "kind": "scale", "factor": 1.0 });
    let mut v = def();
    set(
        &mut v,
        "/weights/g/rules/0/hf_transform",
        json!(vec![t.clone(); 16]),
    );
    assert_valid(&parse(&v));
    set(
        &mut v,
        "/weights/g/rules/0/hf_transform",
        json!(vec![t; 17]),
    );
    assert_code(
        &parse(&v),
        "too_many_items",
        "/weights/g/rules/0/hf_transform",
    );
    let mut v = def();
    set(
        &mut v,
        "/weights/g/ignore",
        json!({ "hf": vec!["a*"; 256] }),
    );
    assert_valid(&parse(&v));
    set(
        &mut v,
        "/weights/g/ignore",
        json!({ "hf": vec!["a*"; 257] }),
    );
    assert_code(&parse(&v), "too_many_items", "/weights/g/ignore/hf");
    // A pattern: 1–256 bytes, at most 8 `*`.
    set(
        &mut v,
        "/weights/g/ignore",
        json!({ "hf": ["*".repeat(8), "p".repeat(256)] }),
    );
    assert_valid(&parse(&v));
    set(
        &mut v,
        "/weights/g/ignore",
        json!({ "hf": ["*".repeat(9)] }),
    );
    assert_code(&parse(&v), "invalid_value", "/weights/g/ignore/hf/0");
    set(
        &mut v,
        "/weights/g/ignore",
        json!({ "hf": ["p".repeat(257)] }),
    );
    assert_code(&parse(&v), "invalid_value", "/weights/g/ignore/hf/0");
}

#[test]
fn expressions() {
    // 64 levels deep; 65 is too complex (§5.2). Length is bounded by the 4,096-byte string limit.
    let mut v = def();
    set(
        &mut v,
        "/hyperparameters/x",
        json!({ "type": "int", "expr": format!("{}1{}", "(".repeat(63), ")".repeat(63)) }),
    );
    assert_valid(&parse(&v));
    set(
        &mut v,
        "/hyperparameters/x/expr",
        json!(format!("{}1{}", "(".repeat(64), ")".repeat(64))),
    );
    assert_code(
        &parse(&v),
        "expression_too_complex",
        "/hyperparameters/x/expr",
    );
    set(
        &mut v,
        "/hyperparameters/x/expr",
        json!(format!("1{}", " ".repeat(4095))),
    );
    assert_valid(&parse(&v));
    set(
        &mut v,
        "/hyperparameters/x/expr",
        json!(format!("1{}", " ".repeat(4096))),
    );
    assert_code(&parse(&v), "string_too_long", "/hyperparameters/x/expr");
}

#[test]
fn string_values_and_arrays_from_the_model() {
    let half = "s".repeat(32_768);
    let dir = |name: &str, extra: Value| {
        let mut config = json!({ "model_type": "tiny", "hidden_size": 4 });
        for (k, val) in extra.as_object().unwrap() {
            config[k] = val.clone();
        }
        hf_dir(name, config, &[("w", zeros(&[4, 4]))], None)
    };
    let hps = json!({
        "hidden": { "type": "int", "from": { "hf": "hidden_size" } },
        "a": { "type": "string", "from": { "hf": "a" } },
        "b": { "type": "string", "from": { "hf": "b" } },
        "ab": { "type": "string", "expr": "a + b" },
        "arr": { "type": "int[]", "from": { "hf": "arr" } }
    });
    let mut v = def();
    set(&mut v, "/hyperparameters", hps);
    // 65,536 bytes and 65,536 elements: accepted.
    let ok = dir(
        "values-ok",
        json!({ "a": half, "b": half, "arr": vec![1; 65_536] }),
    );
    assert_valid(&with_model(&v, &ok).diagnostics);
    // One byte more from an expression: evaluation_error.
    let long = dir(
        "values-long",
        json!({ "a": half, "b": format!("{half}s"), "arr": [1] }),
    );
    assert_code(
        &with_model(&v, &long).diagnostics,
        "evaluation_error",
        "/hyperparameters/ab/expr",
    );
    // A string over 65,536 bytes or an array over 65,536 elements from the model: metadata_type.
    let big = dir(
        "values-big",
        json!({ "a": "s".repeat(65_537), "b": "", "arr": vec![1; 65_537] }),
    );
    let d = with_model(&v, &big).diagnostics;
    assert_code(&d, "metadata_type", "/hyperparameters/a/from/hf");
    assert_code(&d, "metadata_type", "/hyperparameters/arr/from/hf");
}

#[test]
fn pipeline_components() {
    let mut v = text_def();
    for i in 0..13 {
        set(
            &mut v,
            &format!("/pipeline/components/extra{i}"),
            json!({ "kind": "x" }),
        );
    }
    // 16 components: only the unknown roles are errors.
    let d = parse(&v);
    assert!(!d.has(polypous_polyp::diag::Code::TooManyItems), "{d}");
    assert_code(&d, "unknown_component", "/pipeline/components/extra0");
    set(
        &mut v,
        "/pipeline/components/extra13",
        json!({ "kind": "x" }),
    );
    assert_code(&parse(&v), "too_many_items", "/pipeline/components");
}

/// The token lists of the tokenizer component (§3.3, §11.2; pipelines.md §2.3.6): at most 64
/// texts per list, each 1–4,096 bytes.
#[test]
fn tokenizer_token_lists() {
    let tp = "/pipeline/components/tokenizer";
    let texts = |n: usize| Value::Array((0..n).map(|i| json!(format!("<t{i}>"))).collect());
    for (field, pointer) in [
        ("/eog_tokens", "/eog_tokens".to_string()),
        ("/fim_tokens", "/fim_tokens/sep".to_string()),
        (
            "/strip_after_special",
            "/strip_after_special/except".to_string(),
        ),
    ] {
        let wrap = |list: Value| match field {
            "/fim_tokens" => json!({"sep": list}),
            "/strip_after_special" => json!({"except": list}),
            _ => list,
        };
        let mut v = text_def();
        set(&mut v, &format!("{tp}{field}"), wrap(texts(64)));
        assert_valid(&parse(&v));
        set(&mut v, &format!("{tp}{field}"), wrap(texts(65)));
        assert_code(&parse(&v), "too_many_items", &format!("{tp}{pointer}"));
        // Text length: 4,096 bytes and one more (a multi-byte character included).
        let at = format!("{}€", "a".repeat(4096 - 3));
        set(&mut v, &format!("{tp}{field}"), wrap(json!([at])));
        assert_valid(&parse(&v));
        set(
            &mut v,
            &format!("{tp}{field}"),
            wrap(json!([format!("{at}a")])),
        );
        assert_code(&parse(&v), "string_too_long", &format!("{tp}{pointer}/0"));
        // An empty text can never match.
        set(&mut v, &format!("{tp}{field}"), wrap(json!(["<x>", ""])));
        assert_code(&parse(&v), "invalid_component", &format!("{tp}{pointer}/1"));
    }
}

/// The `pre_tokenizers` of the tokenizer component (§3.3; pipelines.md §2.3.8, §2.3.9): at most 64
/// entries, keys 1–256 bytes, patterns 1–4,096 bytes and within the compile limits (NFA ≤ 1 MiB,
/// nesting ≤ 64).
#[test]
fn tokenizer_pre_tokenizers() {
    let tp = "/pipeline/components/tokenizer/pre_tokenizers";
    let entry = |pattern: &str| json!({ "pattern": pattern, "ignore_merges": true });
    let entries = |n: usize| {
        let mut m = serde_json::Map::new();
        for i in 0..n {
            m.insert(format!("p{i}"), entry("a"));
        }
        Value::Object(m)
    };
    let mut v = text_def();
    set(&mut v, tp, entries(64));
    assert_valid(&parse(&v));
    set(&mut v, tp, entries(65));
    assert_code(&parse(&v), "too_many_items", tp);
    // Keys: 256 bytes and one more (a multi-byte character included).
    let key = format!("{}€", "k".repeat(256 - 3));
    set(&mut v, tp, json!({ key.clone(): entry("a") }));
    assert_valid(&parse(&v));
    let long = format!("{key}k");
    set(&mut v, tp, json!({ long.clone(): entry("a") }));
    assert_code(&parse(&v), "string_too_long", &format!("{tp}/{long}"));
    // Patterns: 4,096 bytes and one more.
    let at = format!("{}€", "a".repeat(4096 - 3));
    set(&mut v, tp, json!({ "p": entry(&at) }));
    assert_valid(&parse(&v));
    set(&mut v, tp, json!({ "p": entry(&format!("{at}a")) }));
    assert_code(&parse(&v), "string_too_long", &format!("{tp}/p/pattern"));
    // Nesting: 64 groups and one more.
    let nested = |n: usize| format!("{}a{}", "(".repeat(n), ")".repeat(n));
    set(&mut v, tp, json!({ "p": entry(&nested(64)) }));
    assert_valid(&parse(&v));
    set(&mut v, tp, json!({ "p": entry(&nested(65)) }));
    let d = parse(&v);
    assert_code(&d, "invalid_component", &format!("{tp}/p/pattern"));
    assert!(d.to_string().contains("nest"), "{d}");
    // The NFA size: a counted repetition far over 1 MiB, in a pattern of a few bytes.
    set(&mut v, tp, json!({ "p": entry(r"\w{1000}") }));
    let d = parse(&v);
    assert_code(&d, "invalid_component", &format!("{tp}/p/pattern"));
    assert!(d.to_string().contains("limits"), "{d}");
    set(&mut v, tp, json!({ "p": entry(r"\w{20}") }));
    assert_valid(&parse(&v));
}
