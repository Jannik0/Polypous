//! The chat template (`docs/specs/pipelines.md` §2.4) and the prompt tokens (§2.2, §2.2.1), unit
//! tests: the environment (whitespace, undefined values, loop controls), the sandbox (no loader,
//! fuel, recursion, the output cap, no Python methods), `raise_exception`, `strftime_now`, `tojson`,
//! the variables, the error mapping of §2.8, loading a model's template with its fallback, the
//! hook's `invalid_component` and `chat_template_error`, and the content modes on synthetic
//! vocabularies (the placeholders, the noncharacter rule, BOS/EOS, empty prompts).

#![allow(clippy::unwrap_used, clippy::expect_used)] // Test code: a panic is a test failure.

mod common;

use common::{bpe, hf_default, hf_dir, hf_json, s, temp_dir};
use polypous_pipelines::chat::{
    self, ChatTemplate, ChatTemplateOrigin, MAX_CHAT_TEMPLATE_BYTES, MAX_OUTPUT_BYTES, RenderVars,
};
use polypous_pipelines::request::{JsonNumber, JsonValue, Message, TextRequest};
use polypous_pipelines::tokenizer::Fragment;
use polypous_pipelines::{PipelineError, PipelineErrorKind, PromptRenderer, TokenizerHook};
use polypous_polyp::diag::{Code, Diagnostics, Severity};
use polypous_polyp::model::{
    ChatTemplateComponent, ChatTemplateFallback, Components, SamplerComponent, TokenizerComponent,
};
use polypous_polyp::pipeline::ComponentHook;
use polypous_polyp::source::{ModelSource, SourceFormat};

fn render_with(
    template: &str,
    messages: &[Message],
    kwargs: &[(String, JsonValue)],
) -> Result<String, PipelineError> {
    ChatTemplate::compile(template)?.render(&RenderVars {
        messages,
        add_generation_prompt: true,
        bos_token: "<s>",
        eos_token: "</s>",
        kwargs,
    })
}

fn render(template: &str) -> Result<String, PipelineError> {
    render_with(template, &[Message::user("Hi")], &[])
}

#[track_caller]
fn template_error(r: Result<String, PipelineError>, needle: &str) {
    let e = r.expect_err("renders");
    assert_eq!(e.kind(), PipelineErrorKind::UnsupportedModel, "{e}");
    assert_eq!(e.code(), Some("chat_template_error"), "{e}");
    let d = e.details().unwrap_or_default();
    assert!(d.contains(needle), "{d:?} doesn't contain {needle:?}");
}

#[test]
fn transformers_environment() {
    // trim_blocks, lstrip_blocks, no trailing newline.
    assert_eq!(
        render("  {% if true %}\nx\n  {% endif %}\nend\n").unwrap(),
        "x\nend"
    );
    // Lenient undefined values: printing and testing them works.
    assert_eq!(
        render(
            "[{{ tools }}]{% if tools is defined %}t{% endif %}{% if not documents %}d{% endif %}"
        )
        .unwrap(),
        "[]d"
    );
    // Loop controls and macros.
    let msgs = [
        Message::user("a"),
        Message::assistant("b"),
        Message::user("c"),
    ];
    assert_eq!(
        render_with(
            "{% macro r(m) %}{{ m.role }}={{ m['content'] }}{% endmacro %}{% for m in messages %}{% if loop.index0 == 1 %}{% continue %}{% endif %}{% if loop.last %}{% break %}{% endif %}{{ r(m) }};{% endfor %}",
            &msgs,
            &[]
        )
        .unwrap(),
        "user=a;"
    );
    // The variables.
    let kw = vec![
        (
            "date_string".to_string(),
            JsonValue::String("26 Jul 2024".into()),
        ),
        ("n".to_string(), JsonValue::Number(JsonNumber::Float(1.0))),
    ];
    assert_eq!(
        render_with(
            "{{ bos_token }}|{{ eos_token }}|{% if add_generation_prompt %}gen{% endif %}|{{ date_string }}|{{ n }}|{{ messages | length }}",
            &msgs,
            &kw
        )
        .unwrap(),
        "<s>|</s>|gen|26 Jul 2024|1.0|3"
    );
}

/// Printed values are Python's `str()` (owner decision on #149): `True`, `False`, `None`, also inside
/// a concatenation, a list or `string`; undefined values print as "". `tojson` keeps JSON's.
#[test]
fn printed_values_as_python() {
    assert_eq!(
        render("{{ true }}|{{ false }}|{{ none }}").unwrap(),
        "True|False|None"
    );
    assert_eq!(
        render("{{ 'x' ~ true }}|{{ 'x' ~ none }}").unwrap(),
        "xTrue|xNone"
    );
    assert_eq!(render("{{ false | string }}").unwrap(), "False");
    assert_eq!(
        render("{{ [true, none, 'a'] }}|{{ {'a': false} }}").unwrap(),
        "[True, None, 'a']|{'a': False}"
    );
    assert_eq!(render("[{{ undefined_name }}]").unwrap(), "[]");
    assert_eq!(
        render("{{ [true, false, none] | tojson }}").unwrap(),
        "[true, false, null]"
    );
}

#[test]
fn sandbox() {
    // No template loader.
    for t in [
        "{% include 'other.jinja' %}",
        "{% import 'macros.jinja' as m %}",
        "{% from 'macros.jinja' import m %}",
        "{% extends 'base.jinja' %}",
    ] {
        template_error(render(t), "");
    }
    // Fuel.
    template_error(
        render("{% for i in range(10000) %}{% for j in range(10000) %}{% endfor %}{% endfor %}"),
        "fuel",
    );
    // Recursion.
    template_error(
        render("{% macro f(n) %}{{ f(n + 1) }}{% endmacro %}{{ f(0) }}"),
        "recursion",
    );
    // The output cap: 20,000 × 1,000 bytes; what fits is rendered.
    template_error(
        render("{% for i in range(20000) %}{{ 'x' * 1000 }}{% endfor %}"),
        &MAX_OUTPUT_BYTES.to_string(),
    );
    assert_eq!(
        render("{% for i in range(16000) %}{{ 'x' * 1000 }}{% endfor %}")
            .unwrap()
            .len(),
        16_000_000
    );
    // No Python-compatibility methods.
    template_error(render("{{ messages[0]['content'].strip() }}"), "strip");
    template_error(render("{{ messages[0].items() }}"), "items");
    // An unknown filter.
    template_error(render("{{ 'a' | nosuchfilter }}"), "nosuchfilter");
    // A template that doesn't compile.
    let e = ChatTemplate::compile("{% for %}").unwrap_err();
    assert_eq!(e.code(), Some("chat_template_error"));
    assert!(e.details().is_some());
    // The size limit.
    assert!(ChatTemplate::compile(&"a".repeat(MAX_CHAT_TEMPLATE_BYTES)).is_ok());
    let e = ChatTemplate::compile(&"a".repeat(MAX_CHAT_TEMPLATE_BYTES + 1)).unwrap_err();
    assert_eq!(e.code(), Some("chat_template_error"));
}

#[test]
fn raise_exception_is_invalid_input() {
    for t in [
        "{{ raise_exception('System role not supported') }}",
        "{% macro m() %}{{ raise_exception('System role not supported') }}{% endmacro %}{{ m() }}",
        "{% if true %}{% set x = raise_exception('System role not supported') %}{% endif %}",
    ] {
        let e = render(t).unwrap_err();
        assert_eq!(e.kind(), PipelineErrorKind::InvalidInput, "{t}");
        assert_eq!(e.details(), Some("System role not supported"), "{t}");
        assert_eq!(e.code(), None);
    }
}

#[test]
fn strftime_now_in_a_template() {
    let year = render("{{ strftime_now('%Y') }}").unwrap();
    assert_eq!(year.len(), 4);
    assert!(year.as_str() >= "2025", "{year}");
    let date = render("{{ strftime_now('%d %b %Y') }}").unwrap();
    assert!(date.ends_with(&year), "{date}");
    template_error(render("{{ strftime_now('%Z') }}"), "%Z");
}

/// Printed floats are Python's `str()` of a float, its `repr` (owner decision on PR 225): the
/// shortest round-trip digits, exponent form for a decimal exponent below −4 or from 16 on,
/// otherwise positional with a digit after the point; `inf`, `-inf`, `nan`. Integers unchanged.
/// In `{{ x }}`, `| string`, printed lists and dicts; `tojson` keeps JSON's forms.
#[test]
fn printed_floats_as_python() {
    for (expr, want) in [
        ("1.0", "1.0"),
        ("0.0", "0.0"),
        ("-0.0", "-0.0"),
        ("0.5", "0.5"),
        ("0.1", "0.1"),
        ("1e-4", "0.0001"),
        ("1e-5", "1e-05"),
        ("0.00015", "0.00015"),
        ("1.5e-5", "1.5e-05"),
        ("1e15", "1000000000000000.0"),
        ("1e16", "1e+16"),
        ("1.5e16", "1.5e+16"),
        ("1e20", "1e+20"),
        ("123.456", "123.456"),
        ("1/3", "0.3333333333333333"),
        ("2/2", "1.0"),
        ("1e308 * 10", "inf"),
        ("-1e308 * 10", "-inf"),
        ("1e308 * 10 - 1e308 * 10", "nan"),
        ("3", "3"),
        ("-7", "-7"),
        ("10000000000000000", "10000000000000000"),
    ] {
        assert_eq!(
            render(&format!("{{{{ {expr} }}}}")).unwrap(),
            want,
            "{{{{ {expr} }}}}"
        );
        assert_eq!(
            render(&format!("{{{{ ({expr}) | string }}}}")).unwrap(),
            want,
            "{expr} | string"
        );
    }
    assert_eq!(
        render("{{ [1e-5, 2.0, 3, 'a', none, true, [1e16]] }}").unwrap(),
        "[1e-05, 2.0, 3, 'a', None, True, [1e+16]]"
    );
    assert_eq!(
        render("{{ {'t': 0.8, 'n': {'p': 1e-5}} }}").unwrap(),
        "{'t': 0.8, 'n': {'p': 1e-05}}"
    );
    assert_eq!(render("{{ [] }}|{{ {} }}").unwrap(), "[]|{}");
    assert_eq!(render("{{ [1e-5] | string }}").unwrap(), "[1e-05]");
    assert_eq!(
        render("{{ 'a' | string }}|{{ 3 | string }}").unwrap(),
        "a|3"
    );
    // Floats from the kwargs.
    let kw = vec![("t".to_string(), JsonValue::Number(JsonNumber::Float(1e-5)))];
    assert_eq!(
        render_with("{{ t }}|{{ [t] }}", &[Message::user("x")], &kw).unwrap(),
        "1e-05|[1e-05]"
    );
    // `tojson` is unchanged: JSON's NaN and Infinity, Python's float repr otherwise.
    assert_eq!(
        render("{{ [1e-5, 1e16, 1.0, 1e308 * 10] | tojson }}").unwrap(),
        "[1e-05, 1e+16, 1.0, Infinity]"
    );
    // Not Python's: minijinja 3.1.0's `~` formats its operands itself (f64's `Display`, and
    // Rust's `Debug` for list items), without the environment's formatter. Pinned so a change
    // is noticed (pipelines.md §2.4, "Printed values").
    assert_eq!(render("{{ 'x' ~ 1e-5 }}").unwrap(), "x0.00001");
    assert_eq!(render("{{ 'x' ~ 2.0 }}").unwrap(), "x2.0");
    assert_eq!(render("{{ 'x' ~ [1e-5] }}").unwrap(), "x[1e-5]");
}

#[test]
fn tojson_as_transformers() {
    let msgs = [Message::user("é<b>&'\"\n")];
    assert_eq!(
        render_with("{{ messages | tojson }}", &msgs, &[]).unwrap(),
        r#"[{"role": "user", "content": "é<b>&'\"\n"}]"#
    );
    assert_eq!(
        render_with("{{ messages | tojson(indent=2) }}", &msgs, &[]).unwrap(),
        "[\n  {\n    \"role\": \"user\",\n    \"content\": \"é<b>&'\\\"\\n\"\n  }\n]"
    );
    assert_eq!(
        render_with("{{ messages | tojson(1) }}", &msgs, &[]).unwrap(),
        "[\n {\n  \"role\": \"user\",\n  \"content\": \"é<b>&'\\\"\\n\"\n }\n]"
    );
    assert_eq!(
        render("{{ {'a': [1, {'b': []}]} | tojson(indent='\\t') }}").unwrap(),
        "{\n\t\"a\": [\n\t\t1,\n\t\t{\n\t\t\t\"b\": []\n\t\t}\n\t]\n}"
    );
    // Insertion order (template literals and kwargs), Python's numbers, None, booleans.
    assert_eq!(
        render("{{ {'z': 1, 'a': 2.0, 'm': 1e-05, 'n': none, 't': true, 'e': {}} | tojson }}")
            .unwrap(),
        r#"{"z": 1, "a": 2.0, "m": 1e-05, "n": null, "t": true, "e": {}}"#
    );
    let kw = vec![(
        "tools".to_string(),
        JsonValue::Array(vec![JsonValue::Object(vec![
            ("name".into(), JsonValue::String("get_weather".into())),
            (
                "parameters".into(),
                JsonValue::Object(vec![
                    ("type".into(), JsonValue::String("object".into())),
                    ("required".into(), JsonValue::Array(vec![])),
                    ("x".into(), JsonValue::Number(JsonNumber::Int(-3))),
                ]),
            ),
        ])]),
    )];
    assert_eq!(
        render_with("{{ tools | tojson }}", &[Message::user("x")], &kw).unwrap(),
        r#"[{"name": "get_weather", "parameters": {"type": "object", "required": [], "x": -3}}]"#
    );
    // Non-string keys as json.dumps converts them; undefined is not serializable.
    assert_eq!(
        render("{{ {1: 'a', none: 'b', false: 'c'} | tojson }}").unwrap(),
        r#"{"1": "a", "null": "b", "false": "c"}"#
    );
    template_error(render("{{ nothing | tojson }}"), "not JSON serializable");
    template_error(render("{{ 1 | tojson(indent=[1]) }}"), "indent");
    template_error(render("{{ 1 | tojson(sort_keys=true) }}"), "sort_keys");
}

// ---- loading a model's template ----

fn gguf_source(meta: &common::Meta) -> ModelSource {
    let dir = temp_dir("chat");
    let path = dir.join("model.gguf");
    std::fs::write(&path, meta.bytes()).unwrap();
    ModelSource::open(&path, SourceFormat::Auto).unwrap()
}

fn from_model(fallback: Option<&str>) -> ChatTemplateComponent {
    ChatTemplateComponent::FromModel {
        fallback: fallback.map(|t| ChatTemplateFallback {
            template: t.to_string(),
        }),
    }
}

#[test]
fn load_model_template_and_fallback() {
    let with = |t: &str| gguf_source(&bpe().set("tokenizer.chat_template", s(t)));
    // The model's own template.
    let l = chat::load(&with("M{{ bos_token }}"), &from_model(Some("F"))).unwrap();
    let (t, origin) = l.template.unwrap();
    assert_eq!(origin, ChatTemplateOrigin::Model);
    assert!(l.warnings.is_empty());
    let vars = RenderVars {
        messages: &[],
        add_generation_prompt: false,
        bos_token: "B",
        eos_token: "",
        kwargs: &[],
    };
    assert_eq!(t.render(&vars).unwrap(), "MB");
    // It doesn't compile: the fallback, with two warnings.
    let l = chat::load(&with("{% for %}"), &from_model(Some("F"))).unwrap();
    assert_eq!(l.template.as_ref().unwrap().1, ChatTemplateOrigin::Fallback);
    let codes: Vec<_> = l.warnings.iter().map(|w| w.code).collect();
    assert_eq!(codes, ["chat_template_error", "chat_template_fallback"]);
    // None and no fallback: loads, with a warning.
    let l = chat::load(&gguf_source(&bpe()), &from_model(None)).unwrap();
    assert!(l.template.is_none());
    assert_eq!(l.warnings[0].code, "no_chat_template");
    let l = chat::load(&gguf_source(&bpe()), &from_model(Some("F"))).unwrap();
    assert_eq!(l.template.unwrap().1, ChatTemplateOrigin::Fallback);
    // Inline replaces the model's.
    let l = chat::load(
        &with("M"),
        &ChatTemplateComponent::Inline {
            template: "I".into(),
        },
    )
    .unwrap();
    assert_eq!(l.template.unwrap().1, ChatTemplateOrigin::Inline);
    // Too large, or not a string: chat_template_error.
    let e = chat::model_template_text(&with(&"a".repeat(MAX_CHAT_TEMPLATE_BYTES + 1))).unwrap_err();
    assert_eq!(e.code(), Some("chat_template_error"));
    let e = chat::model_template_text(&gguf_source(
        &bpe().set("tokenizer.chat_template", common::V::U32(1)),
    ))
    .unwrap_err();
    assert_eq!(e.code(), Some("chat_template_error"));
}

#[test]
fn hf_model_templates() {
    let tok = ("tokenizer.json", hf_json().to_string());
    let src = |files: &[(&str, String)]| {
        let mut all = vec![tok.clone()];
        all.extend_from_slice(files);
        let dir = hf_dir("chat-hf", &all);
        chat::hf_template_text(&dir)
    };
    assert_eq!(
        src(&[("tokenizer_config.json", r#"{"chat_template": "S"}"#.into())]).unwrap(),
        Some("S".into())
    );
    assert_eq!(
        src(&[(
            "tokenizer_config.json",
            r#"{"chat_template": [{"name": "tool_use", "template": "T"}, {"name": "default", "template": "D"}]}"#.into()
        )])
        .unwrap(),
        Some("D".into())
    );
    assert_eq!(
        src(&[(
            "tokenizer_config.json",
            r#"{"chat_template": [{"name": "tool_use", "template": "T"}]}"#.into()
        )])
        .unwrap(),
        None
    );
    // chat_template.jinja comes first.
    assert_eq!(
        src(&[
            ("tokenizer_config.json", r#"{"chat_template": "S"}"#.into()),
            ("chat_template.jinja", "J".into())
        ])
        .unwrap(),
        Some("J".into())
    );
    assert_eq!(src(&[]).unwrap(), None);
    let e = src(&[(
        "chat_template.jinja",
        "a".repeat(MAX_CHAT_TEMPLATE_BYTES + 1),
    )])
    .unwrap_err();
    assert_eq!(e.code(), Some("chat_template_error"));
}

// ---- the hook ----

fn components(chat_template: ChatTemplateComponent) -> Components {
    Components {
        tokenizer: TokenizerComponent::Auto(common::llama_lists()),
        chat_template,
        sampler: SamplerComponent::Standard {},
    }
}

#[test]
fn hook_compiles_definition_templates() {
    let check = |c: ChatTemplateComponent| {
        let mut out = Diagnostics::default();
        TokenizerHook.check_definition(&components(c), &mut out);
        out
    };
    assert!(check(from_model(None)).items.is_empty());
    assert!(check(from_model(Some("{{ bos_token }}"))).items.is_empty());
    let out = check(from_model(Some("{% if %}")));
    assert_eq!(out.items.len(), 1);
    assert_eq!(out.items[0].code, Code::InvalidComponent);
    assert_eq!(
        out.items[0].pointer,
        "/pipeline/components/chat_template/fallback/template"
    );
    let out = check(ChatTemplateComponent::Inline {
        template: "{{ x | }}".into(),
    });
    assert_eq!(out.items[0].code, Code::InvalidComponent);
    assert_eq!(
        out.items[0].pointer,
        "/pipeline/components/chat_template/template"
    );
    assert!(out.items[0].message.contains("doesn't compile"));
}

#[test]
fn hook_reports_the_models_template() {
    let check = |source: &ModelSource| {
        let mut out = Diagnostics::default();
        TokenizerHook.check_components(source, &components(from_model(Some("F"))), &mut out);
        out
    };
    let ok = gguf_source(&bpe().set("tokenizer.chat_template", s("{{ bos_token }}")));
    assert!(check(&ok).items.is_empty());
    let bad = gguf_source(&bpe().set("tokenizer.chat_template", s("{% for %}")));
    let out = check(&bad);
    assert_eq!(out.items.len(), 1, "{:?}", out.items);
    assert_eq!(out.items[0].code, Code::ChatTemplateError);
    assert_eq!(out.items[0].severity, Severity::Warning);
    let not_string = gguf_source(&bpe().set("tokenizer.chat_template", common::V::U32(1)));
    let out = check(&not_string);
    assert_eq!(out.items[0].code, Code::ChatTemplateError);
    assert!(out.has_errors());
}

/// `polyp validate` (polypous-polyp) runs the hook's definition checks without a model.
#[test]
fn validate_reports_invalid_component() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../polypous-polyp/tests/data/llama.polyp");
    let mut def: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    let opts = polypous_polyp::validate::ValidateOptions::default();
    let bytes = serde_json::to_vec(&def).unwrap();
    let report = polypous_polyp::validate::validate(&bytes, &opts, Some(&TokenizerHook)).unwrap();
    assert!(report.valid(), "{:?}", report.diagnostics.items);
    def["pipeline"]["components"]["chat_template"]["fallback"]["template"] =
        serde_json::json!("{% for m in messages %}");
    let bytes = serde_json::to_vec(&def).unwrap();
    let report = polypous_polyp::validate::validate(&bytes, &opts, Some(&TokenizerHook)).unwrap();
    assert!(!report.valid());
    let d = &report.diagnostics.items[0];
    assert_eq!(d.code, Code::InvalidComponent);
    assert_eq!(
        d.pointer,
        "/pipeline/components/chat_template/fallback/template"
    );
    // Without the hook, polypous-polyp alone can't compile it.
    let report = polypous_polyp::validate::validate(&bytes, &opts, None).unwrap();
    assert!(report.valid());
}

// ---- prompt tokens ----

/// `bpe()` with `llama.polyp`'s lists: `<|begin_of_text|>` (259, BOS, control), `<|end_of_text|>`
/// (260, EOS, control), `<|eot_id|>` (261, control by `eog_tokens`), `<tag>` (262, user-defined).
fn gguf_renderer(template: Option<&str>) -> PromptRenderer {
    PromptRenderer::new(
        bpe().build().unwrap(),
        template.map(|t| ChatTemplate::compile(t).unwrap()),
    )
}

const EOT: u32 = 261;
const TAG: u32 = 262;

fn chat(content: &str, parse_special: bool) -> TextRequest {
    let mut r = TextRequest::chat(vec![Message::user(content)]);
    if parse_special {
        r.parse_special_in_content = Some(true);
    }
    r
}

#[test]
fn content_modes_gguf() {
    let p = gguf_renderer(Some(
        "{{ bos_token }}{% for m in messages %}<|eot_id|>{{ m['content'] | trim }}{% endfor %}",
    ));
    let t = p.tokenizer().clone();
    let content = " a<|eot_id|>b<tag><|end_of_text|> ";
    // The opt-in: the text with the BOS text removed (the tokenizer adds BOS), parsed whole.
    let opt = p.render_prompt(&chat(content, true)).unwrap();
    assert_eq!(
        opt.text.as_deref(),
        Some("<|begin_of_text|><|eot_id|>a<|eot_id|>b<tag><|end_of_text|>")
    );
    assert_eq!(
        opt.tokens,
        t.encode("<|eot_id|>a<|eot_id|>b<tag><|end_of_text|>", true)
            .unwrap()
    );
    assert_eq!(opt.tokens.iter().filter(|&&i| i == EOT).count(), 2);
    // The default: the content's control-token texts are plain text; `<tag>` (user-defined) is
    // still matched.
    let plain = p.render_prompt(&chat(content, false)).unwrap();
    assert_eq!(plain.text, opt.text);
    assert_eq!(
        plain.tokens,
        t.encode_fragments(
            &[
                Fragment::Special(EOT),
                Fragment::plain("a<|eot_id|>b<tag><|end_of_text|>")
            ],
            true
        )
        .unwrap()
    );
    assert_eq!(plain.tokens.iter().filter(|&&i| i == EOT).count(), 1);
    assert!(plain.tokens.contains(&TAG));
    assert_eq!(plain.tokens[0], 259);
    assert!(!plain.tokens[1..].contains(&259) && !plain.tokens.contains(&260));
    // Without special-token text both modes agree.
    assert_eq!(
        p.render_prompt(&chat("ab <tag>", false)).unwrap(),
        p.render_prompt(&chat("ab <tag>", true)).unwrap()
    );
    // A BOS text at the start of a content stays text by default (no double BOS either way).
    let bos_first = gguf_renderer(Some(
        "{% for m in messages %}{{ m['content'] }}{% endfor %}",
    ));
    let r = bos_first
        .render_prompt(&chat("<|begin_of_text|>a", false))
        .unwrap();
    assert_eq!(r.tokens[0], 259);
    assert!(!r.tokens[1..].contains(&259));
    let r = bos_first
        .render_prompt(&chat("<|begin_of_text|>a", true))
        .unwrap();
    assert_eq!(r.tokens, t.encode("a", true).unwrap());
}

#[test]
fn content_modes_hf() {
    let t = polypous_pipelines::Tokenizer::from_hf_dir(&hf_default("prompt-hf")).unwrap();
    let p = PromptRenderer::new(
        t.clone(),
        Some(
            ChatTemplate::compile(
                "{{ bos_token }}{% for m in messages %}{{ m['content'] }}</s>{% endfor %}",
            )
            .unwrap(),
        ),
    );
    let opt = p.render_prompt(&chat("a<s>b<tag>", true)).unwrap();
    assert_eq!(opt.text.as_deref(), Some("<s>a<s>b<tag></s>"));
    // hf_json: encode(text, add_special = false).
    assert_eq!(opt.tokens, t.encode("<s>a<s>b<tag></s>", false).unwrap());
    assert_eq!(opt.tokens.iter().filter(|&&i| i == 259).count(), 2);
    let plain = p.render_prompt(&chat("a<s>b<tag>", false)).unwrap();
    assert_eq!(plain.tokens.iter().filter(|&&i| i == 259).count(), 1);
    assert!(
        plain.tokens.contains(&261),
        "<tag> isn't special: still matched"
    );
    assert_eq!(
        plain.tokens,
        t.encode_fragments(
            &[
                Fragment::Special(259),
                Fragment::plain("a<s>b<tag>"),
                Fragment::Special(260)
            ],
            false
        )
        .unwrap()
    );
}

#[test]
fn noncharacters_from_the_template() {
    for t in [
        "{{ messages[0]['content'] }}\u{FDD0}",
        "\u{FDEF}",
        "\u{FDD0}\u{FDE1}\u{FDD1}{{ messages[0]['content'] }}",
    ] {
        let p = gguf_renderer(Some(t));
        // Default mode: chat_template_error, also when the request's contents have no special text.
        let e = p.render_prompt(&chat("<|eot_id|>", false)).unwrap_err();
        assert_eq!(e.code(), Some("chat_template_error"), "{t:?}: {e}");
        let e = p.render_prompt(&chat("x", false)).unwrap_err();
        assert_eq!(e.code(), Some("chat_template_error"), "{t:?}");
        // The opt-in has no placeholders: the text is tokenized as it is.
        assert!(p.render_prompt(&chat("x", true)).is_ok(), "{t:?}");
    }
    // A well-formed placeholder of this request is one, wherever it comes from.
    let p = gguf_renderer(Some("\u{FDD0}\u{FDE0}\u{FDD1}{{ messages[0]['content'] }}"));
    assert_eq!(
        p.render_prompt(&chat("<|eot_id|>", false))
            .unwrap()
            .text
            .as_deref(),
        Some("<|eot_id|><|eot_id|>")
    );
    assert!(p.render_prompt(&chat("x", false)).is_err());
    // A template that writes a content twice repeats its placeholders: allowed.
    let p = gguf_renderer(Some(
        "{% for m in messages %}{{ m['content'] }}|{{ m['content'] }}{% endfor %}",
    ));
    let r = p.render_prompt(&chat("<|eot_id|>", false)).unwrap();
    assert_eq!(r.text.as_deref(), Some("<|eot_id|>|<|eot_id|>"));
    assert!(!r.tokens.contains(&EOT));
}

#[test]
fn errors_before_the_template_and_empty_prompts() {
    let p = gguf_renderer(None);
    // An invalid request comes first.
    let mut bad = chat("x", false);
    bad.temperature = Some(5e-7);
    assert_eq!(
        p.render_prompt(&bad).unwrap_err().pointer(),
        Some("/temperature")
    );
    // No chat template.
    let e = p.render_prompt(&chat("x", false)).unwrap_err();
    assert_eq!(e.kind(), PipelineErrorKind::UnsupportedOperation);
    assert!(e.message().contains("use `prompt`"));
    // `prompt` works: encode(prompt, add_special = true).
    let r = p
        .render_prompt(&TextRequest::prompt("<|eot_id|>ab"))
        .unwrap();
    assert_eq!(r.text, None);
    assert_eq!(
        r.tokens,
        p.tokenizer().encode("<|eot_id|>ab", true).unwrap()
    );
    // A prompt with no tokens: the hf tokenizer without a BOS post-processor.
    let mut j = hf_json();
    j["post_processor"] = serde_json::Value::Null;
    let dir = hf_dir("empty", &[("tokenizer.json", j.to_string())]);
    let t = polypous_pipelines::Tokenizer::from_hf_dir(&dir).unwrap();
    let p = PromptRenderer::new(
        t,
        Some(ChatTemplate::compile("{% if false %}x{% endif %}").unwrap()),
    );
    for r in [TextRequest::prompt(""), chat("x", false), chat("x", true)] {
        let e = p.render_prompt(&r).unwrap_err();
        assert_eq!(e.kind(), PipelineErrorKind::InvalidInput);
        assert!(e.details().unwrap().contains("0 prompt tokens"), "{e}");
    }
}
