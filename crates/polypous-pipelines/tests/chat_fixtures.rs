//! Reference tests of the chat templates and prompt tokens against the T7 fixtures
//! (`docs/testing-strategy.md` §3.14, `docs/specs/pipelines.md` §2.9):
//!
//! - every case of `<family>/chat_{hf,gguf}.json`: the model's template, rendered with the file's
//!   `bos_token` and `eos_token`, gives `text` (transformers' `apply_chat_template`), or fails with
//!   `InvalidInput` and `message` as its details in both content modes; the prompt tokens with
//!   `parse_special_in_content: true` equal `parse_special.ids` (llama.cpp, Python `tokenizers`),
//!   with the default `plain.ids` or `InvalidInput`;
//! - all cases of `fallbacks.json`: each definition's fallback text (from
//!   `tests/data/chat_fallbacks.json`) renders the model template's `text` or raises its `error`;
//!   and every definition that exists has the chat-template component of the test data.
//!
//! The vocabularies are fetched with `fetch_fixtures.py`; a test whose vocabulary is missing skips
//! with the command that fetches it. The fallback tests need no vocabulary.

#![allow(clippy::unwrap_used, clippy::expect_used)] // Test code: a panic is a test failure.

use std::path::{Path, PathBuf};

use polypous_formats::gguf::{GgufFile, MetadataValue};
use polypous_pipelines::chat::{ChatTemplate, RenderVars};
use polypous_pipelines::request::{Message, TextRequest};
use polypous_pipelines::{PipelineErrorKind, PromptRenderer, Tokenizer};
use polypous_polyp::model::{ChatTemplateComponent, ChatTemplateFallback};
use polypous_polyp::polyp::{Polyp, parse_tokenizer_component};
use serde_json::Value;

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn read_json(path: &Path) -> Value {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn entry_path(name: &str) -> PathBuf {
    let manifest = read_json(&repo().join("fixtures/manifest.json"));
    let e = manifest["entries"]
        .as_array()
        .expect("entries")
        .iter()
        .find(|e| e["name"] == name)
        .unwrap_or_else(|| panic!("no manifest entry {name}"))
        .clone();
    repo()
        .join("fixtures/cache")
        .join(e["path"].as_str().expect("path"))
}

fn skip(paths: &[PathBuf], entries: &[String], gated: bool) -> bool {
    if paths.iter().all(|p| p.exists()) {
        return false;
    }
    eprintln!(
        "SKIPPED: {} not fetched (python tools/reference/fetch_fixtures.py {}{})",
        paths[0].display(),
        entries
            .iter()
            .map(|e| format!("'{e}'"))
            .collect::<Vec<_>>()
            .join(" "),
        if gated { "; gated: needs HF_TOKEN" } else { "" }
    );
    true
}

/// The tokenizer of `family`'s `source`, built as `tokenizer_fixtures.rs` builds it (the
/// definition's tokenizer component from `tokenizer_components.json`), and the model template.
fn build(family: &str, source: &str) -> Option<(Tokenizer, String)> {
    let dir = repo().join("fixtures/small/tokenizer").join(family);
    let tok = read_json(&dir.join(format!("{source}.json")));
    let chat = read_json(&dir.join(format!("chat_{source}.json")));
    let voc = &tok["vocabulary"];
    match source {
        "gguf" => {
            let entry = voc["entry"].as_str().expect("entry").to_string();
            assert_eq!(chat["template"]["entry"], entry.as_str());
            let path = entry_path(&entry);
            if skip(std::slice::from_ref(&path), &[entry], false) {
                return None;
            }
            let file = GgufFile::open(&path).expect("GGUF opens");
            let c = read_json(
                &Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/tokenizer_components.json"),
            );
            let fam = &c["families"][family];
            let def = fam
                .as_str()
                .or_else(|| fam["gguf"].as_str())
                .expect("definition");
            let component = parse_tokenizer_component(
                &serde_json::to_vec(&c["definitions"][def]).expect("JSON"),
            )
            .expect("component");
            let t = Tokenizer::from_gguf_with_lists(&file, component.token_lists())
                .expect("tokenizer builds");
            let key = chat["template"]["key"].as_str().expect("key");
            let Some(MetadataValue::String(template)) = file.get(key) else {
                panic!("{family}: no {key}");
            };
            Some((t, template.to_string()))
        }
        "hf" => {
            let entries: Vec<String> = voc["entries"]
                .as_array()
                .expect("entries")
                .iter()
                .map(|e| e.as_str().expect("entry").to_string())
                .collect();
            let paths: Vec<PathBuf> = entries.iter().map(|e| entry_path(e)).collect();
            if skip(&paths, &entries, voc["gated"].as_bool().unwrap_or(false)) {
                return None;
            }
            let dir = paths[0].parent().expect("dir");
            let t = Tokenizer::from_hf_dir(dir).expect("tokenizer builds");
            let config = read_json(&dir.join("tokenizer_config.json"));
            let key = chat["template"]["key"].as_str().expect("key");
            let template = config[key].as_str().expect("template").to_string();
            Some((t, template))
        }
        other => panic!("unknown source {other}"),
    }
}

fn messages(v: &Value) -> Vec<Message> {
    v.as_array()
        .expect("messages")
        .iter()
        .map(|m| Message::new(m["role"].as_str().unwrap(), m["content"].as_str().unwrap()))
        .collect()
}

fn ids(v: &Value) -> Vec<u32> {
    v.as_array()
        .expect("ids")
        .iter()
        .map(|x| u32::try_from(x.as_u64().expect("id")).expect("u32"))
        .collect()
}

fn token_text(v: &Value) -> Option<String> {
    v.get("text").and_then(Value::as_str).map(str::to_string)
}

fn check(family: &str, source: &str) {
    let path = repo()
        .join("fixtures/small/tokenizer")
        .join(family)
        .join(format!("chat_{source}.json"));
    let fixture = read_json(&path);
    let Some((tokenizer, template_text)) = build(family, source) else {
        return;
    };
    // The template's variables are the tokenizer's BOS and EOS texts, as the fixture gives them.
    assert_eq!(
        tokenizer.bos().map(|t| t.text.clone()),
        token_text(&fixture["bos_token"]),
        "{family}/{source}: bos_token"
    );
    assert_eq!(
        tokenizer.eos().map(|t| t.text.clone()),
        token_text(&fixture["eos_token"]),
        "{family}/{source}: eos_token"
    );
    let template = ChatTemplate::compile(&template_text).expect("the model's template compiles");
    let renderer = PromptRenderer::new(tokenizer, Some(template));
    let cases = fixture["cases"].as_array().expect("cases");
    let mut failures = Vec::new();
    for c in cases {
        let name = c["name"].as_str().expect("name");
        let mut request = TextRequest::chat(messages(&c["messages"]));
        request.add_generation_prompt = Some(c["add_generation_prompt"].as_bool().expect("bool"));
        let mut opt_in = request.clone();
        opt_in.parse_special_in_content = Some(true);
        if let Some(err) = c.get("error") {
            let want = err["message"].as_str().expect("message");
            for (mode, r) in [("opt-in", &opt_in), ("default", &request)] {
                match renderer.render_prompt(r) {
                    Err(e)
                        if e.kind() == PipelineErrorKind::InvalidInput
                            && e.details() == Some(want) => {}
                    other => failures.push(format!(
                        "{name} ({mode}): expected InvalidInput {want:?}, got {other:?}"
                    )),
                }
            }
            continue;
        }
        let want_text = c["text"].as_str().expect("text");
        match renderer.render_prompt(&opt_in) {
            Ok(p) => {
                if p.text.as_deref() != Some(want_text) {
                    failures.push(format!("{name}: text {:?}, expected {want_text:?}", p.text));
                }
                let want = ids(&c["parse_special"]["ids"]);
                if p.tokens != want {
                    failures.push(format!(
                        "{name}: parse_special ids {:?}, expected {want:?}",
                        p.tokens
                    ));
                }
            }
            Err(e) => failures.push(format!("{name} (opt-in): {e}")),
        }
        let plain = &c["plain"];
        match (renderer.render_prompt(&request), plain.get("error")) {
            (Ok(p), None) => {
                if p.text.as_deref() != Some(want_text) {
                    failures.push(format!("{name} (default): text {:?}", p.text));
                }
                let want = ids(&plain["ids"]);
                if p.tokens != want {
                    failures.push(format!(
                        "{name}: plain ids {:?}, expected {want:?}",
                        p.tokens
                    ));
                }
            }
            (Err(e), Some(_)) if e.kind() == PipelineErrorKind::InvalidInput => {
                assert!(
                    e.pointer().is_some_and(|p| p.starts_with("/messages/")),
                    "{name}: {e}"
                );
            }
            (got, want) => {
                failures.push(format!("{name} (default): got {got:?}, expected {want:?}"))
            }
        }
    }
    eprintln!(
        "{family}/{source}: {} cases, {} failures",
        cases.len(),
        failures.len()
    );
    assert!(
        failures.is_empty(),
        "{family}/{source}:\n{}",
        failures.join("\n")
    );
}

macro_rules! chat_tests {
    ($($name:ident: $family:literal, $source:literal;)*) => {
        $(
            #[test]
            fn $name() {
                check($family, $source);
            }
        )*
    };
}

chat_tests! {
    llama3_gguf: "llama3", "gguf";
    llama3_hf: "llama3", "hf";
    mistral_v03_gguf: "mistral_v03", "gguf";
    mistral_v03_hf: "mistral_v03", "hf";
    phi3_gguf: "phi3", "gguf";
    phi3_hf: "phi3", "hf";
    qwen25_gguf: "qwen25", "gguf";
    qwen25_hf: "qwen25", "hf";
    gemma2_gguf: "gemma2", "gguf";
    gemma2_hf: "gemma2", "hf";
}

/// `tests/data/chat_fallbacks.json`: each definition's chat-template component.
fn fallback_components() -> Value {
    read_json(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/chat_fallbacks.json"))
}

fn component(entry: &Value) -> ChatTemplateComponent {
    assert_eq!(entry["kind"], "from_model");
    ChatTemplateComponent::FromModel {
        fallback: Some(ChatTemplateFallback {
            template: entry["fallback"]["template"]
                .as_str()
                .expect("template")
                .to_string(),
        }),
    }
}

/// All cases of `fallbacks.json`: the fallback renders the model template's text or error.
#[test]
fn fallbacks_render_like_the_model_templates() {
    let dir = repo().join("fixtures/small/tokenizer");
    let fixture = read_json(&dir.join("fallbacks.json"));
    let defs = fallback_components();
    let cases = fixture["cases"].as_array().expect("cases");
    assert_eq!(cases.len(), 52, "fallbacks.json has 52 cases");
    let mut failures = Vec::new();
    for c in cases {
        let def = c["definition"].as_str().expect("definition");
        let name = c["name"].as_str().expect("name");
        let chat = read_json(
            &dir.join(c["family"].as_str().expect("family"))
                .join(format!(
                    "chat_{}.json",
                    c["source"].as_str().expect("source")
                )),
        );
        let ChatTemplateComponent::FromModel {
            fallback: Some(fallback),
        } = component(&defs["definitions"][def])
        else {
            panic!("{def}: no fallback");
        };
        let template = ChatTemplate::compile(&fallback.template).expect("the fallback compiles");
        let bos = token_text(&chat["bos_token"]).unwrap_or_default();
        let eos = token_text(&chat["eos_token"]).unwrap_or_default();
        let msgs = messages(&c["messages"]);
        let got = template.render(&RenderVars {
            messages: &msgs,
            add_generation_prompt: c["add_generation_prompt"].as_bool().expect("bool"),
            bos_token: &bos,
            eos_token: &eos,
            kwargs: &[],
        });
        match (&got, c.get("text"), c.get("error")) {
            (Ok(t), Some(want), None) if want.as_str() == Some(t.as_str()) => {}
            (Err(e), None, Some(err))
                if e.kind() == PipelineErrorKind::InvalidInput
                    && e.details() == err["message"].as_str() => {}
            _ => failures.push(format!("{def} {name}: got {got:?}, expected {c}")),
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Every definition of `polyps/` has the chat-template component of the test data, so the tested fallbacks can't
/// drift from the definitions (testing-strategy.md §3.14).
#[test]
fn definitions_match_the_fallback_test_data() {
    let defs = fallback_components();
    let files: Vec<PathBuf> = std::fs::read_dir(repo().join("polyps"))
        .expect("polyps/")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "polyp"))
        .collect();
    let mut names: Vec<&str> = files
        .iter()
        .filter_map(|p| p.file_name().and_then(|n| n.to_str()))
        .collect();
    names.sort_unstable();
    assert_eq!(
        names,
        [
            "gemma2.polyp",
            "llama.polyp",
            "mistral.polyp",
            "phi3.polyp",
            "qwen2.polyp"
        ]
    );
    for path in &files {
        let name = path.file_name().and_then(|n| n.to_str()).expect("name");
        let outcome = Polyp::parse(&std::fs::read(path).expect("read"));
        let polyp = outcome
            .polyp
            .unwrap_or_else(|| panic!("{name}: {:?}", outcome.diagnostics.items));
        let got = &polyp
            .definition()
            .pipeline
            .components
            .as_ref()
            .expect("components")
            .chat_template;
        let entry = &defs["definitions"][name];
        assert!(!entry.is_null(), "{name} is not in chat_fallbacks.json");
        assert_eq!(got, &component(entry), "{name}: differs from the test data");
        eprintln!("{}: chat template equals the test data", path.display());
    }
    // Every definition of the test data has fallback cases.
    let fixture = read_json(&repo().join("fixtures/small/tokenizer/fallbacks.json"));
    for (def, _) in defs["definitions"].as_object().expect("definitions") {
        assert!(
            fixture["cases"]
                .as_array()
                .expect("cases")
                .iter()
                .any(|c| c["definition"] == def.as_str()),
            "{def} has no fallback cases"
        );
    }
}
