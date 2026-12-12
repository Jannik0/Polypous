//! The component hook (`polyp-format.md` §12 step 6): building the tokenizer of a definition for
//! a model source, and the `unsupported_tokenizer` diagnostic when it can't be built.

#![allow(clippy::unwrap_used, clippy::expect_used)] // Test code: a panic is a test failure.

mod common;

use common::{bpe, strs, temp_dir};
use polypous_pipelines::TokenizerHook;
use polypous_polyp::diag::{Code, Diagnostics};
use polypous_polyp::model::{
    ChatTemplateComponent, Components, SamplerComponent, TokenLists, TokenizerComponent,
};
use polypous_polyp::pipeline::ComponentHook;
use polypous_polyp::source::{ModelSource, SourceFormat};

fn components(tokenizer: TokenizerComponent) -> Components {
    Components {
        tokenizer,
        chat_template: ChatTemplateComponent::FromModel { fallback: None },
        sampler: SamplerComponent::Standard {},
    }
}

fn check(meta: &common::Meta, tokenizer: TokenizerComponent) -> Diagnostics {
    let dir = temp_dir("hook");
    let path = dir.join("vocab.gguf");
    std::fs::write(&path, meta.bytes()).unwrap();
    let source = ModelSource::open(&path, SourceFormat::Auto).unwrap();
    let mut out = Diagnostics::default();
    TokenizerHook.check_components(&source, &components(tokenizer), &mut out);
    out
}

#[test]
fn builds_the_tokenizer_of_a_gguf_source() {
    for kind in [
        TokenizerComponent::Auto(common::llama_lists()),
        TokenizerComponent::Gguf(common::llama_defaults()),
    ] {
        let out = check(&bpe(), kind);
        assert!(out.items.is_empty(), "{:?}", out.items);
    }
}

#[test]
fn reports_unsupported_tokenizer() {
    let out = check(
        &bpe().set("tokenizer.ggml.merges", strs(&["x y"])),
        TokenizerComponent::Auto(common::llama_defaults()),
    );
    assert_eq!(out.items.len(), 1);
    let d = &out.items[0];
    assert_eq!(d.code, Code::UnsupportedTokenizer);
    assert_eq!(d.pointer, "/pipeline/components/tokenizer");
    assert!(d.message.contains("can't be built"), "{}", d.message);
    let out = check(&bpe(), TokenizerComponent::HfJson {});
    assert_eq!(out.items[0].code, Code::UnsupportedTokenizer);
    assert!(out.items[0].message.contains("doesn't fit"));
    // Without the definition's data (§2.3.7, §2.3.8): no `pre_tokenizers` entry for the file.
    let out = check(&bpe(), TokenizerComponent::Auto(TokenLists::default()));
    assert_eq!(out.items[0].code, Code::UnsupportedTokenizer);
    assert!(
        out.items[0].message.contains("`llama-bpe`"),
        "{}",
        out.items[0].message
    );
}
