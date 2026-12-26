//! Fuzz-style robustness tests of requests and chat templates (`docs/testing-strategy.md` §1,
//! "Fuzz / robustness"; AGENTS.md "No panics on untrusted input"): random and mutated request JSON
//! gives a request or `InvalidInput`, never a panic, and an accepted request survives
//! `to_json`/`from_json`; random templates compile or fail with `chat_template_error`, and render
//! (both content modes, through the prompt tokens) to a result or an error that is not `Internal`
//! (a panic inside minijinja would be); random logits and sampler parameters give an id below
//! `n_vocab` or the error of pipelines.md §2.5 step 1; random session options parse or fail with
//! `InvalidInput`.
//!
//! Deterministic (fixed seeds, own PRNG). The short loops run in CI; the long ones are `#[ignore]`:
//! `cargo test --release -p polypous-pipelines --test fuzz_chat -- --ignored`.

#![allow(clippy::unwrap_used, clippy::expect_used)] // Test code: a panic is a test failure.

mod common;

use polypous_pipelines::chat::ChatTemplate;
use polypous_pipelines::request::TextRequest;
use polypous_pipelines::{PipelineErrorKind, PromptRenderer};

/// SplitMix64.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }

    fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.below(items.len())]
    }

    fn text(&mut self) -> String {
        const PARTS: &[&str] = &[
            "a",
            " ",
            "\n",
            "<|eot_id|>",
            "<tag>",
            "<|begin_of_text|>",
            "<|end_of_text|>",
            "é",
            "😀",
            "\u{0}",
            "\u{FDD0}",
            "\u{FDE3}",
            "\u{FDD1}",
            "\u{FDEF}",
            "\\",
            "\"",
            "{{",
            "}}",
            "{%",
            "%}",
        ];
        let n = self.below(8);
        (0..n).map(|_| *self.pick(PARTS)).collect()
    }
}

fn json_string(s: &str) -> String {
    serde_json::to_string(s).unwrap()
}

/// A random JSON value, as text.
fn value(rng: &mut Rng, depth: usize) -> String {
    match rng.below(if depth > 3 { 7 } else { 9 }) {
        0 => "null".into(),
        1 => (*rng.pick(&["true", "false"])).into(),
        2 => (*rng.pick(&[
            "0",
            "1",
            "-1",
            "0.5",
            "1e-6",
            "9.999999999999997e-07",
            "100",
            "100.5",
            "1048576",
            "1048577",
            "18446744073709551615",
            "18446744073709551616",
            "1e400",
            "-0",
            "2.5",
        ]))
        .into(),
        3..=5 => json_string(&rng.text()),
        6 => {
            let role = rng.pick(&["user", "system", "assistant", "", "User", "a-b"]);
            format!(
                "{{\"role\":{},\"content\":{}}}",
                json_string(role),
                json_string(&rng.text())
            )
        }
        7 => {
            let n = rng.below(4);
            let items: Vec<String> = (0..n).map(|_| value(rng, depth + 1)).collect();
            format!("[{}]", items.join(","))
        }
        _ => {
            let n = rng.below(4);
            let items: Vec<String> = (0..n)
                .map(|_| {
                    let k = rng.pick(&["a", "a", "b", "messages", "1x", "_"]);
                    format!("{}:{}", json_string(k), value(rng, depth + 1))
                })
                .collect();
            format!("{{{}}}", items.join(","))
        }
    }
}

const FIELDS: &[&str] = &[
    "messages",
    "prompt",
    "max_tokens",
    "temperature",
    "top_k",
    "top_p",
    "min_p",
    "repeat_penalty",
    "repeat_last_n",
    "seed",
    "stop",
    "add_generation_prompt",
    "chat_template_kwargs",
    "parse_special_in_content",
    "unknown",
];

fn request(rng: &mut Rng) -> String {
    let n = rng.below(6);
    let mut members = Vec::new();
    if rng.below(4) != 0 {
        let msgs: Vec<String> = (0..1 + rng.below(3))
            .map(|_| {
                format!(
                    "{{\"role\":{},\"content\":{}}}",
                    json_string(rng.pick(&["user", "system", "assistant"])),
                    json_string(&rng.text())
                )
            })
            .collect();
        members.push(format!("\"messages\":[{}]", msgs.join(",")));
    }
    for _ in 0..n {
        let f = rng.pick(FIELDS);
        members.push(format!("{}:{}", json_string(f), value(rng, 0)));
    }
    let mut text = format!("{{{}}}", members.join(","));
    // Character mutations (the text stays UTF-8).
    if rng.below(4) == 0 {
        let mut chars: Vec<char> = text.chars().collect();
        for _ in 0..1 + rng.below(3) {
            let i = rng.below(chars.len());
            match rng.below(3) {
                0 => {
                    chars.remove(i);
                }
                1 => chars.insert(
                    i,
                    *rng.pick(&['{', '}', '"', ',', ':', '[', ']', '\\', '\u{FDD0}']),
                ),
                _ => chars.truncate(i),
            }
            if chars.is_empty() {
                break;
            }
        }
        text = chars.into_iter().collect();
    }
    text
}

fn fuzz_requests(iterations: usize, seed: u64) {
    let mut rng = Rng(seed);
    let mut accepted = 0;
    for i in 0..iterations {
        let text = request(&mut rng);
        match TextRequest::from_json(&text) {
            Ok(r) => {
                accepted += 1;
                let again = TextRequest::from_json(&r.to_json())
                    .unwrap_or_else(|e| panic!("#{i} {text}: to_json doesn't parse: {e}"));
                assert_eq!(again, r, "#{i} {text}");
            }
            Err(e) => {
                assert_eq!(
                    e.kind(),
                    PipelineErrorKind::InvalidInput,
                    "#{i} {text}: {e}"
                );
                assert!(e.pointer().is_some(), "#{i} {text}: {e}");
            }
        }
    }
    eprintln!("requests (seed {seed:#x}): {iterations} runs, {accepted} accepted");
    assert!(accepted > 0);
}

fn template(rng: &mut Rng) -> String {
    const PARTS: &[&str] = &[
        "{{ bos_token }}",
        "{{ eos_token }}",
        "{% for m in messages %}",
        "{% endfor %}",
        "{% if add_generation_prompt %}",
        "{% if m['role'] == 'system' %}",
        "{% else %}",
        "{% endif %}",
        "{{ m['content'] }}",
        "{{ m['content'] | trim }}",
        "{{ m.content | upper }}",
        "{{ messages | tojson }}",
        "{{ messages | tojson(indent=2) }}",
        "{{ raise_exception('no') }}",
        "{{ strftime_now('%d %B %Y') }}",
        "{{ strftime_now('%Q') }}",
        "{{ m['content'].strip() }}",
        "{{ 'x' * 100000 }}",
        "{% for i in range(1000) %}",
        "{% macro f(n) %}{{ f(n) }}{% endmacro %}{{ f(1) }}",
        "{% set ns = namespace(a=1) %}{{ ns.a }}",
        "{{ loop.index0 }}",
        "{% break %}",
        "{% include 'x' %}",
        "{{ undefined_var.attr }}",
        "<|eot_id|>",
        "\u{FDD0}",
        "\u{FDD0}\u{FDE0}\u{FDD1}",
        "text ",
        "\n",
        "{{",
        "}}",
        "{%",
        "%}",
        "{# c #}",
    ];
    let n = 1 + rng.below(10);
    (0..n).map(|_| *rng.pick(PARTS)).collect()
}

fn fuzz_templates(iterations: usize, seed: u64) {
    let mut rng = Rng(seed);
    let tokenizer = common::bpe().build().unwrap();
    let (mut compiled, mut rendered) = (0, 0);
    for i in 0..iterations {
        let text = template(&mut rng);
        let t = match ChatTemplate::compile(&text) {
            Ok(t) => t,
            Err(e) => {
                assert_eq!(e.code(), Some("chat_template_error"), "#{i} {text:?}: {e}");
                continue;
            }
        };
        compiled += 1;
        let p = PromptRenderer::new(tokenizer.clone(), Some(t));
        for parse in [false, true] {
            let mut messages = Vec::new();
            for _ in 0..1 + rng.below(3) {
                let role = *rng.pick(&["user", "system", "assistant"]);
                let mut content = rng.text();
                if !parse {
                    content.retain(|c| !('\u{FDD0}'..='\u{FDEF}').contains(&c));
                }
                messages.push(polypous_pipelines::Message::new(role, content));
            }
            let mut r = TextRequest::chat(messages);
            r.parse_special_in_content = Some(parse);
            match p.render_prompt(&r) {
                Ok(_) => rendered += 1,
                Err(e) => assert_ne!(e.kind(), PipelineErrorKind::Internal, "#{i} {text:?}: {e}"),
            }
        }
    }
    eprintln!(
        "templates (seed {seed:#x}): {iterations} runs, {compiled} compiled, {rendered} renders"
    );
    assert!(compiled > 0 && rendered > 0);
}

#[test]
fn requests_short() {
    fuzz_requests(5_000, 0x7E57_0149_0001);
}

#[test]
fn templates_short() {
    fuzz_templates(1_000, 0x7E57_0149_0002);
}

#[test]
#[ignore = "long fuzz run"]
fn long_fuzz_requests() {
    fuzz_requests(200_000, 0x10_0149_0001);
}

#[test]
#[ignore = "long fuzz run"]
fn long_fuzz_templates() {
    fuzz_templates(30_000, 0x10_0149_0002);
}

/// Random logits (NaN, `±∞`, `±0`, the `f32` limits, ties), session tokens (ids beyond the
/// vocabulary included) and parameters (inside and outside the request's ranges, which the
/// sampler doesn't check itself): a chosen id below `n_vocab`, or an error for exactly the
/// inputs §2.5 step 1 rejects. Never a panic.
fn fuzz_sampler(iterations: usize, seed: u64) {
    use polypous_pipelines::sampler::{SampleError, SamplerKind, SamplerParams, sample};
    let mut rng = Rng(seed);
    let specials = [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        0.0,
        -0.0,
        f32::MAX,
        f32::MIN,
        1.0,
        1.0,
        -1e-30,
    ];
    let numbers = [
        0.0,
        1e-6,
        1e-7,
        0.5,
        1.0,
        100.0,
        1e300,
        -1.0,
        f64::NAN,
        f64::INFINITY,
        f64::MIN_POSITIVE,
    ];
    let (mut chosen, mut errors) = (0, 0);
    for i in 0..iterations {
        let n = 1 + rng.below(40);
        let logits: Vec<f32> = (0..n + rng.below(3))
            .map(|_| match rng.below(4) {
                0 => *rng.pick(&specials),
                _ => (rng.below(2000) as f32 - 1000.0) / 7.0,
            })
            .collect();
        let tokens: Vec<u32> = (0..rng.below(20))
            .map(|_| rng.below(n + 5) as u32)
            .collect();
        let params = SamplerParams {
            temperature: *rng.pick(&numbers),
            top_k: rng.below(n + 3) as u32,
            top_p: *rng.pick(&numbers),
            min_p: *rng.pick(&numbers),
            repeat_penalty: *rng.pick(&numbers),
            repeat_last_n: rng.below(30) as u32,
        };
        let kind = *rng.pick(&[SamplerKind::Standard, SamplerKind::Greedy]);
        let considered = &logits[..n];
        let bad = considered.iter().any(|x| x.is_nan() || *x == f32::INFINITY)
            || considered.iter().all(|x| *x == f32::NEG_INFINITY);
        match sample(
            &logits,
            n as u32,
            &tokens,
            &params,
            kind,
            rng.next(),
            rng.next(),
        ) {
            Ok(id) => {
                assert!((id as usize) < n, "#{i}: {id} ≥ {n}");
                assert!(!bad, "#{i}: chose {id} from invalid logits {considered:?}");
                chosen += 1;
            }
            Err(e) => {
                assert!(bad, "#{i}: {e} for valid logits {considered:?}");
                assert!(!matches!(e, SampleError::TooFewLogits { .. }), "#{i}: {e}");
                errors += 1;
            }
        }
    }
    eprintln!("sampler (seed {seed:#x}): {iterations} runs, {chosen} chosen, {errors} errors");
    assert!(chosen > 0 && errors > 0);
}

/// Random and mutated `TextSessionOptions` JSON: options or `InvalidInput` at `""`, never a
/// panic; accepted options survive `to_json`/`from_json`.
fn fuzz_session_options(iterations: usize, seed: u64) {
    use polypous_pipelines::TextSessionOptions;
    let mut rng = Rng(seed);
    let keys = [
        "max_context",
        "context_overflow",
        "prefill_chunk",
        "x",
        "max_context",
    ];
    let values = [
        "null",
        "0",
        "1",
        "512",
        "-1",
        "1.5",
        "512.0",
        "1e3",
        "18446744073709551616",
        "\"error\"",
        "\"truncate_oldest\"",
        "\"drop\"",
        "true",
        "[]",
        "{}",
        "\"512\"",
    ];
    let mut ok = 0;
    for i in 0..iterations {
        let mut text = String::from("{");
        for k in 0..rng.below(4) {
            if k > 0 {
                text.push(',');
            }
            text.push_str(&format!("\"{}\": {}", rng.pick(&keys), rng.pick(&values)));
        }
        text.push('}');
        if rng.below(10) == 0 {
            let cut = rng.below(text.len());
            text.truncate(cut);
        }
        match TextSessionOptions::from_json(&text) {
            Ok(o) => {
                assert_eq!(TextSessionOptions::from_json(&o.to_json()).as_ref(), Ok(&o));
                ok += 1;
            }
            Err(e) => {
                assert_eq!(e.kind(), PipelineErrorKind::InvalidInput, "#{i} {text}");
                assert_eq!(e.pointer(), Some(""), "#{i} {text}");
            }
        }
    }
    eprintln!("session options (seed {seed:#x}): {iterations} runs, {ok} accepted");
    assert!(ok > 0);
}

#[test]
fn sampler_short() {
    fuzz_sampler(20_000, 0x7E57_0149_0003);
}

#[test]
fn session_options_short() {
    fuzz_session_options(5_000, 0x7E57_0149_0004);
}

#[test]
#[ignore = "long fuzz run"]
fn long_fuzz_sampler() {
    fuzz_sampler(2_000_000, 0x10_0149_0003);
}
