//! The request of text generation (`docs/specs/pipelines.md` §2.1): every validation rule at and
//! one past its limit, with the JSON pointer of the violation, and the sampler fields against
//! `fixtures/small/sampler/validation.json` (`docs/testing-strategy.md` §3.15).

#![allow(clippy::unwrap_used, clippy::expect_used)] // Test code: a panic is a test failure.

use std::path::Path;

use polypous_pipelines::request::{
    JsonNumber, JsonValue, MAX_KWARGS_DEPTH, MAX_KWARGS_JSON_BYTES, MAX_REQUEST_JSON_BYTES,
    MAX_TEXT_BYTES, Message, RESERVED_KWARGS, RenderedPrompt, TextInput, TextRequest,
};
use polypous_pipelines::{PipelineError, PipelineErrorKind};
use serde_json::json;

fn parse(v: &serde_json::Value) -> Result<TextRequest, PipelineError> {
    TextRequest::from_json(&v.to_string())
}

/// Fails with `InvalidInput` at `pointer`.
#[track_caller]
fn rejects(v: &serde_json::Value, pointer: &str) {
    let e = parse(v).expect_err(&format!("{v} is accepted"));
    assert_eq!(e.kind(), PipelineErrorKind::InvalidInput, "{e}");
    assert_eq!(e.pointer(), Some(pointer), "{e}");
}

#[track_caller]
fn rejects_text(text: &str, pointer: &str) {
    let e = TextRequest::from_json(text).expect_err("accepted");
    assert_eq!(e.kind(), PipelineErrorKind::InvalidInput, "{e}");
    assert_eq!(e.pointer(), Some(pointer), "{e}");
}

#[track_caller]
fn accepts(v: &serde_json::Value) -> TextRequest {
    parse(v).unwrap_or_else(|e| panic!("{v}: {e}"))
}

fn user(content: &str) -> serde_json::Value {
    json!({"messages": [{"role": "user", "content": content}]})
}

#[test]
fn sampler_validation_fixture() {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/small/sampler/validation.json");
    let text = std::fs::read_to_string(&path).unwrap();
    let fixture: serde_json::Value = serde_json::from_str(&text).unwrap();
    // The requests are taken as JSON text, as written in the file (`9.999999999999997e-07`,
    // `18446744073709551616`): re-serializing them could change a number.
    let raw: Vec<&str> = text
        .lines()
        .filter(|l| l.trim_start().starts_with("{\"name\""))
        .collect();
    let cases = fixture["cases"].as_array().unwrap();
    assert_eq!(raw.len(), cases.len());
    for (c, line) in cases.iter().zip(raw) {
        let name = c["name"].as_str().unwrap();
        let start = line.find("\"request\":").unwrap() + "\"request\":".len();
        let end = line.find(",\"expect\"").unwrap();
        let request = &line[start..end];
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(request).unwrap(),
            c["request"],
            "{name}"
        );
        let got = TextRequest::from_json(request);
        if c["expect"] == "ok" {
            assert!(got.is_ok(), "{name}: {got:?}");
        } else {
            let e = got.expect_err(name);
            assert_eq!(e.kind(), PipelineErrorKind::InvalidInput, "{name}");
            assert_eq!(e.pointer(), c["expect"]["pointer"].as_str(), "{name}: {e}");
        }
    }
    eprintln!("validation.json: {} cases", cases.len());
}

#[test]
fn temperature_message() {
    let e = parse(&json!({"prompt": "x", "temperature": 5e-7})).unwrap_err();
    assert!(
        e.message()
            .contains("temperature must be 0 (greedy) or at least 1e-6"),
        "{e}"
    );
}

#[test]
fn messages_or_prompt() {
    rejects(&json!({}), "");
    rejects(
        &json!({"prompt": "x", "messages": [{"role": "user", "content": "x"}]}),
        "",
    );
    rejects(&json!([]), "");
    rejects_text("{\"prompt\": \"x\"", "");
    rejects_text("{\"prompt\": \"x\"} x", "");
    rejects(&json!({"prompt": 1}), "/prompt");
    rejects(&json!({"messages": {}}), "/messages");
    let r = accepts(&json!({"prompt": ""}));
    assert_eq!(r.input, TextInput::Prompt(String::new()));
    for field in [
        "add_generation_prompt",
        "chat_template_kwargs",
        "parse_special_in_content",
    ] {
        let v = if field == "chat_template_kwargs" {
            json!({})
        } else {
            json!(false)
        };
        rejects(&json!({"prompt": "x", field: v}), &format!("/{field}"));
        let mut m = user("x");
        m[field] = v;
        accepts(&m);
    }
}

#[test]
fn unknown_and_duplicate_keys() {
    rejects(&json!({"prompt": "x", "temprature": 1}), "/temprature");
    rejects(
        &json!({"messages": [{"role": "user", "content": "x", "name": "a"}]}),
        "/messages/0/name",
    );
    rejects(&json!({"messages": [{"role": "user"}]}), "/messages/0");
    rejects(&json!({"messages": [{"content": "x"}]}), "/messages/0");
    rejects(&json!({"messages": ["x"]}), "/messages/0");
    rejects(
        &json!({"messages": [{"role": "user", "content": 1}]}),
        "/messages/0/content",
    );
    rejects_text(r#"{"prompt": "x", "prompt": "y"}"#, "/prompt");
    rejects_text(r#"{"prompt": "x", "seed": 1, "seed": 2}"#, "/seed");
    rejects_text(
        r#"{"messages": [{"role": "user", "role": "user", "content": "x"}]}"#,
        "/messages/0/role",
    );
    rejects_text(
        r#"{"messages": [{"role": "user", "content": "x"}], "chat_template_kwargs": {"a": 1, "a": 2}}"#,
        "/chat_template_kwargs/a",
    );
    rejects_text(
        r#"{"messages": [{"role": "user", "content": "x"}], "chat_template_kwargs": {"a": [{"b": 1, "b": 2}]}}"#,
        "/chat_template_kwargs/a/0/b",
    );
    // Pointer tokens are escaped (RFC 6901).
    rejects(&json!({"prompt": "x", "a/b~c": 1}), "/a~1b~0c");
}

#[test]
fn message_count() {
    rejects(&json!({"messages": []}), "/messages");
    let m = json!({"role": "user", "content": "x"});
    accepts(&json!({"messages": vec![m.clone(); 4096]}));
    rejects(&json!({"messages": vec![m; 4097]}), "/messages");
    let mut r = TextRequest::chat(vec![Message::user("x"); 4097]);
    assert_eq!(r.validate().unwrap_err().pointer(), Some("/messages"));
    r.input = TextInput::Messages(Vec::new());
    assert_eq!(r.validate().unwrap_err().pointer(), Some("/messages"));
}

#[test]
fn roles() {
    let role = |r: &str| json!({"messages": [{"role": "user", "content": "x"}, {"role": r, "content": "x"}]});
    for ok in ["a", "system", "tool_call", "a0_", &"a".repeat(32)] {
        accepts(&role(ok));
    }
    for bad in ["", &"a".repeat(33), "User", "1a", "_a", "a-b", "a b", "é"] {
        rejects(&role(bad), "/messages/1/role");
    }
}

#[test]
fn number_fields() {
    let p = |field: &str, v: serde_json::Value| json!({"prompt": "x", field: v});
    // max_tokens: 1–1,048,576 or null.
    rejects(&p("max_tokens", json!(0)), "/max_tokens");
    assert_eq!(
        accepts(&p("max_tokens", json!(1))).max_tokens,
        Some(Some(1))
    );
    accepts(&p("max_tokens", json!(1_048_576)));
    rejects(&p("max_tokens", json!(1_048_577)), "/max_tokens");
    rejects(&p("max_tokens", json!(1.0)), "/max_tokens");
    assert_eq!(
        accepts(&p("max_tokens", json!(null))).max_tokens,
        Some(None)
    );
    assert_eq!(accepts(&json!({"prompt": "x"})).max_tokens, None);
    // The count fields refuse floats with an integer value, and values past u32.
    for f in ["top_k", "repeat_last_n"] {
        rejects(&p(f, json!(40.0)), &format!("/{f}"));
        rejects(&p(f, json!(5_000_000_000u64)), &format!("/{f}"));
    }
    // Number fields: the f64 just past each bound.
    let up = |x: f64| f64::from_bits(x.to_bits() + 1);
    let down = |x: f64| f64::from_bits(x.to_bits() - 1);
    for (f, lo, hi, lo_open) in [
        ("top_p", 0.0, 1.0, false),
        ("min_p", 0.0, 1.0, false),
        ("repeat_penalty", 0.0, 100.0, true),
    ] {
        if lo_open {
            rejects(&p(f, json!(lo)), &format!("/{f}"));
            accepts(&p(f, json!(5e-324)));
        } else {
            accepts(&p(f, json!(lo)));
            rejects(&p(f, json!(-5e-324)), &format!("/{f}"));
        }
        accepts(&p(f, json!(hi)));
        rejects(&p(f, json!(up(hi))), &format!("/{f}"));
        accepts(&p(f, json!(down(hi))));
    }
    accepts(&p("temperature", json!(-0.0)));
    accepts(&p("temperature", json!(1e-6)));
    rejects(&p("temperature", json!(down(1e-6))), "/temperature");
    // A request built in Rust: NaN is out of every range.
    for set in [
        |r: &mut TextRequest| r.temperature = Some(f64::NAN),
        |r: &mut TextRequest| r.top_p = Some(f64::NAN),
        |r: &mut TextRequest| r.min_p = Some(f64::INFINITY),
        |r: &mut TextRequest| r.repeat_penalty = Some(f64::NAN),
        |r: &mut TextRequest| r.top_k = Some(1_048_577),
        |r: &mut TextRequest| r.repeat_last_n = Some(1_048_577),
        |r: &mut TextRequest| r.max_tokens = Some(Some(0)),
    ] {
        let mut r = TextRequest::prompt("x");
        set(&mut r);
        assert_eq!(
            r.validate().unwrap_err().kind(),
            PipelineErrorKind::InvalidInput
        );
    }
}

#[test]
fn stop_strings() {
    let stop = |v: serde_json::Value| json!({"prompt": "x", "stop": v});
    accepts(&stop(json!([])));
    accepts(&stop(json!(vec!["s"; 16])));
    rejects(&stop(json!(vec!["s"; 17])), "/stop");
    accepts(&stop(json!(["a".repeat(256)])));
    rejects(&stop(json!(["a", "a".repeat(257)])), "/stop/1");
    rejects(&stop(json!(["a", ""])), "/stop/1");
    rejects(&stop(json!(["a", 1])), "/stop/1");
    rejects(&stop(json!("a")), "/stop");
}

fn kwargs(v: serde_json::Value) -> serde_json::Value {
    json!({"messages": [{"role": "user", "content": "x"}], "chat_template_kwargs": v})
}

#[test]
fn kwargs_keys() {
    let keys =
        |n: usize| serde_json::Value::Object((0..n).map(|i| (format!("k{i}"), json!(i))).collect());
    accepts(&kwargs(keys(64)));
    rejects(&kwargs(keys(65)), "/chat_template_kwargs");
    for ok in ["a", "_", "A_1", "date_string", "tools"] {
        accepts(&kwargs(json!({ok: 1})));
    }
    for bad in ["", "1a", "a-b", "a b", "é", "a.b"] {
        rejects(
            &kwargs(json!({bad: 1})),
            &format!("/chat_template_kwargs/{bad}"),
        );
    }
    for reserved in RESERVED_KWARGS {
        rejects(
            &kwargs(json!({reserved: 1})),
            &format!("/chat_template_kwargs/{reserved}"),
        );
    }
    rejects(&kwargs(json!([])), "/chat_template_kwargs");
}

#[test]
fn kwargs_size() {
    // {"k":"…"}: 8 bytes around the string.
    let sized = |n: usize| kwargs(json!({"k": "a".repeat(n - 8)}));
    accepts(&sized(MAX_KWARGS_JSON_BYTES));
    rejects(&sized(MAX_KWARGS_JSON_BYTES + 1), "/chat_template_kwargs");
}

#[test]
fn kwargs_depth() {
    let nested = |levels: usize| {
        let mut v = JsonValue::Number(JsonNumber::UInt(1));
        for _ in 0..levels {
            v = JsonValue::Array(vec![v]);
        }
        let mut r = TextRequest::chat(vec![Message::user("x")]);
        r.chat_template_kwargs = Some(vec![("k".into(), v)]);
        r
    };
    assert!(nested(MAX_KWARGS_DEPTH - 1).validate().is_ok());
    let e = nested(MAX_KWARGS_DEPTH).validate().unwrap_err();
    assert_eq!(e.pointer(), Some("/chat_template_kwargs"));
    // Far deeper: refused by the iterative depth check before any recursive one.
    assert!(nested(5_000).validate().is_err());
    let mut r = TextRequest::chat(vec![Message::user("x")]);
    r.chat_template_kwargs = Some(vec![(
        "k".into(),
        JsonValue::Number(JsonNumber::Float(f64::NAN)),
    )]);
    assert_eq!(
        r.validate().unwrap_err().pointer(),
        Some("/chat_template_kwargs/k")
    );
}

#[test]
fn total_text() {
    accepts(&user(&"a".repeat(MAX_TEXT_BYTES)));
    rejects(
        &user(&"a".repeat(MAX_TEXT_BYTES + 1)),
        "/messages/0/content",
    );
    accepts(&json!({"prompt": "a".repeat(MAX_TEXT_BYTES)}));
    rejects(
        &json!({"prompt": "a".repeat(MAX_TEXT_BYTES + 1)}),
        "/prompt",
    );
    // Contents and stop strings count together: the stop string crosses the limit.
    rejects(
        &json!({"prompt": "a".repeat(MAX_TEXT_BYTES - 1), "stop": ["ab"]}),
        "/stop/0",
    );
    accepts(&json!({"prompt": "a".repeat(MAX_TEXT_BYTES - 2), "stop": ["ab"]}));
    // And the kwargs' JSON ({"k":1} is 7 bytes).
    let v = json!({"messages": [{"role": "user", "content": "a".repeat(MAX_TEXT_BYTES - 7)}], "chat_template_kwargs": {"k": 1}});
    accepts(&v);
    let v = json!({"messages": [{"role": "user", "content": "a".repeat(MAX_TEXT_BYTES - 6)}], "chat_template_kwargs": {"k": 1}});
    rejects(&v, "/chat_template_kwargs");
    // The JSON text itself.
    let big = format!("{{\"prompt\": \"{}\"}}", "a".repeat(MAX_REQUEST_JSON_BYTES));
    rejects_text(&big, "");
    // Escapes make the JSON text longer than the text: 4 MiB of `\u0001` escapes is accepted.
    let escaped = format!("{{\"prompt\": \"{}\"}}", "\\u0001".repeat(MAX_TEXT_BYTES));
    assert!(TextRequest::from_json(&escaped).is_ok());
}

#[test]
fn noncharacters_in_the_default_mode() {
    for c in ['\u{FDD0}', '\u{FDE5}', '\u{FDEF}'] {
        let content = format!("a{c}b");
        rejects(&user(&content), "/messages/0/content");
        let mut v = user(&content);
        v["parse_special_in_content"] = json!(true);
        accepts(&v);
        rejects(
            &kwargs(json!({"k": {"x": [1, content.clone()]}})),
            "/chat_template_kwargs/k/x/1",
        );
        rejects(
            &kwargs(json!({"k": {content.clone(): 1}})),
            &format!("/chat_template_kwargs/k/{content}"),
        );
        let mut v = kwargs(json!({"k": content.clone()}));
        v["parse_special_in_content"] = json!(true);
        accepts(&v);
    }
    // The neighbours are ordinary characters; a prompt may contain any of them.
    accepts(&user("\u{FDCF}\u{FDF0}\u{FFFE}"));
    accepts(&json!({"prompt": "\u{FDD0}"}));
}

#[test]
fn json_round_trip() {
    // As text: `json!` would sort the kwargs' keys.
    let v = r#"{"messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}],
        "max_tokens": null, "temperature": 0, "top_k": 40, "top_p": 0.95, "min_p": 0.05,
        "repeat_penalty": 1.1, "repeat_last_n": 64, "seed": 18446744073709551615, "stop": ["\n\n"],
        "add_generation_prompt": false,
        "chat_template_kwargs": {"z": 1, "a": [1.5, "x", null, true, {"b": -2}]},
        "parse_special_in_content": true}"#;
    let r = TextRequest::from_json(v).unwrap();
    assert_eq!(r.seed, Some(u64::MAX));
    let text = r.to_json();
    // Keys in the order of §2.1's table, kwargs in insertion order.
    assert!(text.starts_with("{\"messages\":"), "{text}");
    assert!(
        text.contains("\"chat_template_kwargs\":{\"z\":1,\"a\":[1.5,\"x\",null,true,{\"b\":-2}]}"),
        "{text}"
    );
    assert!(text.contains("\"max_tokens\":null"), "{text}");
    assert_eq!(TextRequest::from_json(&text).unwrap(), r);
    let back: TextRequest = serde_json::from_str(&text).unwrap();
    assert_eq!(back, r);
    let r = TextRequest::chat(vec![
        Message::system("s"),
        Message::user("u"),
        Message::assistant("a"),
    ]);
    assert_eq!(
        r.to_json(),
        r#"{"messages":[{"role":"system","content":"s"},{"role":"user","content":"u"},{"role":"assistant","content":"a"}]}"#
    );
    assert_eq!(TextRequest::prompt("p").to_json(), r#"{"prompt":"p"}"#);
    // serde's Deserialize checks too, duplicates included.
    assert!(serde_json::from_str::<TextRequest>(r#"{"prompt":"x","prompt":"y"}"#).is_err());
    let p = RenderedPrompt {
        text: None,
        tokens: vec![1, 2],
    };
    assert_eq!(p.to_json(), r#"{"text":null,"tokens":[1,2]}"#);
    assert_eq!(RenderedPrompt::from_json(&p.to_json()).unwrap(), p);
}
