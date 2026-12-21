//! Behavior of the tokenizers on small synthetic vocabularies (`docs/specs/pipelines.md` §2.3):
//! the prepend logic, byte fallback and unknown tokens, the strip after special tokens,
//! special-token splitting with parsing on and off, the EOG set, pieces, the leading-space strip
//! and the incremental detokenizer, and the `unsupported_tokenizer` cases.

#![allow(clippy::unwrap_used, clippy::expect_used)] // Test code: a panic is a test failure.

mod common;

use common::{V, bpe, hf_default, hf_dir, hf_json, s, spm, spm_id, strs};
use polypous_pipelines::tokenizer::{Fragment, Tokenizer, TokenizerError, TokenizerKind};
use polypous_polyp::model::{FimTokens, StripAfterSpecial, TokenLists};

fn unsupported(r: Result<Tokenizer, TokenizerError>) -> String {
    match r {
        Err(TokenizerError::Unsupported(m)) => m,
        Err(e) => panic!("expected Unsupported, got {e:?}"),
        Ok(t) => panic!("expected Unsupported, got {t:?}"),
    }
}

// ---------------------------------------------------------------------------------------------
// gguf SentencePiece-style BPE (`llama`)

#[test]
fn sentencepiece_prepend_and_merges() {
    let t = spm().build().unwrap();
    assert_eq!(t.kind(), TokenizerKind::Gguf);
    let (sp, ab, sp_ab, user) = (spm_id("▁"), spm_id("ab"), spm_id("▁ab"), spm_id("<|user|>"));
    assert_eq!(t.encode("ab", false).unwrap(), [sp_ab]);
    assert_eq!(t.encode("ab", true).unwrap(), [1, sp_ab]);
    assert_eq!(t.encode("", true).unwrap(), [1]);
    assert!(t.encode("", false).unwrap().is_empty());
    // A leading space is kept as its own `▁` (prepend scheme not `first`).
    assert_eq!(t.encode(" ab", false).unwrap(), [sp, sp_ab]);
    // After a special token, the raw fragment is prepended again.
    assert_eq!(t.encode("<|user|>ab", false).unwrap(), [user, sp_ab]);
    assert_eq!(
        t.encode("ab<|user|>ab", false).unwrap(),
        [sp_ab, user, sp_ab]
    );

    let first = spm()
        .set("tokenizer.ggml.metaspace.prepend_scheme", s("first"))
        .build()
        .unwrap();
    assert_eq!(first.encode(" ab", false).unwrap(), [sp_ab]);
    assert_eq!(first.encode("<|user|>ab", false).unwrap(), [user, ab]);
    let always = spm()
        .set("tokenizer.ggml.metaspace.prepend_scheme", s("always"))
        .build()
        .unwrap();
    assert_eq!(always.encode(" ab", false).unwrap(), [sp, sp_ab]);

    let no_prefix = spm()
        .set("tokenizer.ggml.add_space_prefix", V::Bool(false))
        .build()
        .unwrap();
    assert_eq!(no_prefix.encode("ab", false).unwrap(), [ab]);
    assert_eq!(no_prefix.encode("<|user|>ab", false).unwrap(), [user, ab]);
    assert_eq!(no_prefix.strip_leading_spaces(), 0);
    assert_eq!(t.strip_leading_spaces(), 1);
}

#[test]
fn sentencepiece_byte_fallback_and_unknown() {
    let t = spm().build().unwrap();
    let sp = spm_id("▁");
    assert_eq!(t.encode("\n", false).unwrap(), [sp, spm_id("<0x0A>")]);
    assert_eq!(
        t.encode("€", false).unwrap(),
        [sp, spm_id("<0xE2>"), spm_id("<0x82>"), spm_id("<0xAC>")]
    );
    // No token and no byte tokens: the unknown token, consecutive ones fused.
    assert_eq!(t.encode("xyz", false).unwrap(), [sp, 0]);
    assert_eq!(t.encode("xaz", false).unwrap(), [sp, 0, spm_id("a"), 0]);
    // The unknown id defaults to 0; an out-of-range one is ignored with a warning.
    let t = spm()
        .set("tokenizer.ggml.unknown_token_id", V::U32(99))
        .build()
        .unwrap();
    assert_eq!(t.encode("x", false).unwrap(), [sp, 0]);
    assert!(
        t.warnings()
            .iter()
            .any(|w| w.message.contains("unknown_token_id"))
    );
}

#[test]
fn special_tokens_parsing_on_and_off() {
    let t = spm().build().unwrap();
    let (user, tag, sp) = (spm_id("<|user|>"), spm_id("<tag>"), spm_id("▁"));
    assert_eq!(
        t.split_special("x<tag>y<|user|>").unwrap(),
        [
            Fragment::text("x"),
            Fragment::Special(tag),
            Fragment::text("y"),
            Fragment::Special(user)
        ]
    );
    // Parsing off: control tokens are text (here: unknown characters); user-defined tokens are
    // still matched, as llama.cpp's parse_special = false.
    assert_eq!(
        t.encode_fragments(&[Fragment::plain("<tag><|user|>")], false)
            .unwrap(),
        [tag, sp, 0]
    );
    assert_eq!(
        t.encode_fragments(&[Fragment::text("<tag><|user|>")], false)
            .unwrap(),
        [tag, user]
    );
    // Fragments carry the prepend state: a special fragment re-enables it.
    assert_eq!(
        t.encode_fragments(
            &[
                Fragment::Special(user),
                Fragment::plain("ab"),
                Fragment::text("ab")
            ],
            true
        )
        .unwrap(),
        [1, user, spm_id("▁ab"), spm_id("ab")]
    );
    // An id ≥ n_vocab is an error, not a panic.
    assert!(matches!(
        t.encode_fragments(&[Fragment::Special(1000)], false),
        Err(TokenizerError::Internal(_))
    ));
}

#[test]
fn longest_special_first_and_ties_by_id() {
    // `<a>` and `<a>b` overlap: the longer one wins where it matches.
    let m = spm();
    let Some((_, V::Strs(mut toks))) =
        m.0.iter()
            .find(|(k, _)| k == "tokenizer.ggml.tokens")
            .cloned()
    else {
        unreachable!()
    };
    toks.extend([
        "<a>".to_string(),
        "<a>b".to_string(),
        "xy".to_string(),
        "yz".to_string(),
    ]);
    let n = toks.len();
    let mut types: Vec<i32> = (0..n).map(|_| 1).collect();
    types[0] = 2;
    for i in [1, 2, 15] {
        types[i] = 3;
    }
    for i in [16, 17, n - 4, n - 3, n - 2, n - 1] {
        types[i] = 4;
    }
    types[3..7].fill(6);
    let t = m
        .set("tokenizer.ggml.tokens", V::Strs(toks))
        .set("tokenizer.ggml.token_type", V::I32s(types))
        .set("tokenizer.ggml.scores", V::F32s(vec![0.0; n]))
        .build()
        .unwrap();
    let (a, ab, xy, yz) = (n as u32 - 4, n as u32 - 3, n as u32 - 2, n as u32 - 1);
    let ids = |frags: Vec<Fragment<'_>>| -> Vec<u32> {
        frags
            .into_iter()
            .filter_map(|f| match f {
                Fragment::Special(id) => Some(id),
                Fragment::Text { .. } => None,
            })
            .collect()
    };
    assert_eq!(ids(t.split_special("<a>b<a>").unwrap()), [ab, a]);
    // Equal lengths: the smaller id splits first, so `xy` takes "xyz" before `yz` can.
    assert_eq!(ids(t.split_special("xyz").unwrap()), [xy]);
    assert_eq!(ids(t.split_special("yzxy").unwrap()), [yz, xy]);
}

#[test]
fn strip_after_special_with_except() {
    let user = spm_id("<|user|>");
    let mut lists = common::llama_lists();
    lists.strip_after_special = common::phi3_strip();
    // `general.name` plays no part any more: the definition's list turns the strip on.
    let strip = spm().build_with(&lists).unwrap();
    assert_eq!(
        strip.encode("<|user|> \t\n\r ab", false).unwrap(),
        [user, spm_id("▁ab")]
    );
    // <s> is in `except`.
    assert_eq!(
        strip.encode("<s> ab", false).unwrap(),
        [1, spm_id("▁"), spm_id("▁ab")]
    );
    // Only ASCII whitespace; a no-break space stays (and is an unknown character here).
    assert_eq!(
        strip.encode("<|user|>\u{a0}", false).unwrap(),
        [user, spm_id("▁"), 0]
    );
    // A user-defined token strips too; an empty `except` strips after every special token; a
    // text in `except` that isn't a token is ignored.
    let tag = spm_id("<tag>");
    assert_eq!(
        strip.encode("<tag> ab", false).unwrap(),
        [tag, spm_id("▁ab")]
    );
    lists.strip_after_special = Some(StripAfterSpecial {
        except: vec!["<nope>".into()],
    });
    let all = spm().build_with(&lists).unwrap();
    assert_eq!(all.encode("<s> ab", false).unwrap(), [1, spm_id("▁ab")]);
    // Off without the field, whatever `general.name` says.
    let named = spm()
        .set("general.name", s("Phi-3-mini-4k-instruct"))
        .build()
        .unwrap();
    assert_eq!(
        named.encode("<|user|> ab", false).unwrap(),
        [user, spm_id("▁"), spm_id("▁ab")]
    );
}

#[test]
fn sentencepiece_eog_pieces_and_decoding() {
    let t = spm().build().unwrap();
    // eos (2), and by name `</s>` (2) and `<|end|>` (user-defined, so it becomes control-like).
    let end = spm_id("<|end|>");
    assert_eq!(t.eog(), [2, end]);
    assert!(t.is_eog(end) && t.is_control(end) && !t.is_control(spm_id("<tag>")));
    assert_eq!(t.piece(end), Some(&b""[..]));
    assert_eq!(t.piece(spm_id("<tag>")), Some(&b"<tag>"[..]));
    assert_eq!(t.piece(spm_id("▁ab")), Some(&b" ab"[..]));
    assert_eq!(t.piece(spm_id("<0x0A>")), Some(&b"\n"[..]));
    assert_eq!(t.piece(1000), None);
    assert_eq!(t.bos().unwrap().text, "<s>");
    assert_eq!(t.eos().unwrap().id, 2);
    assert!(t.adds_bos() && !t.adds_eos());
    // One leading space is stripped from the first id's piece only (llama.cpp streaming pieces):
    // a first control token (empty piece) means nothing is stripped.
    assert_eq!(t.decode(&t.encode("ab ab", false).unwrap()), "ab ab");
    assert_eq!(t.decode(&t.encode("ab ab", true).unwrap()), " ab ab");
    assert_eq!(t.decode(&[spm_id("▁"), spm_id("▁ab")]), " ab");
    assert_eq!(t.decode(&[spm_id("ab")]), "ab");
    // The prepend scheme `first` strips too, even without add_space_prefix.
    let first = spm()
        .set("tokenizer.ggml.add_space_prefix", V::Bool(false))
        .set("tokenizer.ggml.metaspace.prepend_scheme", s("first"))
        .build()
        .unwrap();
    assert_eq!(first.decode(&[spm_id("▁ab")]), "ab");
    // With `first`, every piece up to and including the first id that isn't control-like is
    // stripped (llama.cpp's remove_first_space): a leading control token doesn't end it, and
    // later pieces keep their space.
    assert_eq!(first.decode(&[1, spm_id("▁ab"), spm_id("▁ab")]), "ab ab");
    let both = spm()
        .set("tokenizer.ggml.metaspace.prepend_scheme", s("first"))
        .build()
        .unwrap();
    assert_eq!(both.decode(&[1, spm_id("▁ab")]), "ab");
    assert_eq!(both.decode(&[spm_id("▁"), spm_id("▁ab")]), " ab");
    let mut d = first.detokenizer();
    assert_eq!(d.push(2), "");
    assert_eq!(d.push(spm_id("▁ab")), "ab");
    assert_eq!(d.push(spm_id("▁ab")), " ab");
    let neither = spm()
        .set("tokenizer.ggml.add_space_prefix", V::Bool(false))
        .build()
        .unwrap();
    assert_eq!(neither.decode(&[spm_id("▁ab")]), " ab");
    // EOS added when asked.
    let t = spm()
        .set("tokenizer.ggml.add_eos_token", V::Bool(true))
        .set("tokenizer.ggml.add_bos_token", V::Bool(false))
        .build()
        .unwrap();
    assert_eq!(t.encode("ab", true).unwrap(), [spm_id("▁ab"), 2]);
}

#[test]
fn detokenizer_holds_back_incomplete_utf8() {
    let t = spm().build().unwrap();
    let (e2, x82, xac, sp) = (
        spm_id("<0xE2>"),
        spm_id("<0x82>"),
        spm_id("<0xAC>"),
        spm_id("▁"),
    );
    let mut d = t.detokenizer();
    assert_eq!(d.push(spm_id("a")), "a");
    assert_eq!(d.push(e2), "");
    assert!(d.has_pending());
    assert_eq!(d.push(x82), "");
    assert_eq!(d.push(xac), "€");
    assert!(!d.has_pending());
    // An invalid sequence is replaced at once; an incomplete one at the end by finish().
    assert_eq!(d.push(x82), "\u{FFFD}");
    assert_eq!(d.push(e2), "");
    assert_eq!(d.push(sp), "\u{FFFD} ");
    assert_eq!(d.push(e2), "");
    assert_eq!(d.push(x82), "");
    assert_eq!(d.finish(), "\u{FFFD}");
    assert_eq!(d.finish(), "");
    assert_eq!(d.bytes(), b"a\xE2\x82\xAC\x82\xE2 \xE2\x82");
    // The whole-reply decoding agrees.
    let ids = [spm_id("a"), e2, x82, xac, x82, e2, sp, e2, x82];
    assert_eq!(t.decode(&ids), "a€\u{FFFD}\u{FFFD} \u{FFFD}");
    // The leading-space strip applies to the first id's piece only; an id ≥ n_vocab adds
    // nothing.
    let mut d = t.detokenizer();
    assert_eq!(d.push(spm_id("▁ab")), "ab");
    assert_eq!(d.push(5000), "");
    assert_eq!(d.push(spm_id("▁ab")), " ab");
    let mut d = t.detokenizer();
    assert_eq!(d.push(1), "");
    assert_eq!(d.push(spm_id("▁ab")), " ab");
}

// ---------------------------------------------------------------------------------------------
// gguf byte-level BPE (`gpt2`)

#[test]
fn byte_level_bpe_pre_tokenizer_merges_and_specials() {
    let t = bpe().build().unwrap();
    assert_eq!(t.n_vocab(), 263);
    assert_eq!(t.encode(" ab", false).unwrap(), [258]);
    assert_eq!(t.encode("ab", true).unwrap(), [259, 257]);
    assert_eq!(t.encode("ab ab", false).unwrap(), [257, 258]);
    assert_eq!(t.encode("a<|eot_id|> a", false).unwrap(), [97, 261, 256]);
    assert_eq!(t.encode("<tag>\n", false).unwrap(), [262, 10]);
    // EOG: eos and the names; `<|eot_id|>` (a normal token) becomes control-like.
    assert_eq!(t.eog(), [260, 261]);
    assert_eq!(t.piece(261), Some(&b""[..]));
    assert_eq!(t.piece(262), Some(&b"<tag>"[..]));
    assert_eq!(t.piece(258), Some(&b" ab"[..]));
    assert_eq!(t.piece(10), Some(&b"\n"[..]));
    assert_eq!(t.decode(&[258, 261, 256]), " ab a");
    assert_eq!(t.strip_leading_spaces(), 0);
    // Parsing off leaves `<tag>` (user-defined) matched, `<|eot_id|>` becomes text.
    let plain = t
        .encode_fragments(&[Fragment::plain("<tag><|eot_id|>")], false)
        .unwrap();
    assert_eq!(plain[0], 262);
    assert!(!plain.contains(&261));
    // qwen2 (`qwen2.polyp`'s entry and `add_bos: false`): no BOS; digits not grouped.
    let qwen2 = TokenLists {
        add_bos: Some(false),
        add_eos: Some(false),
        pre_tokenizers: common::qwen2_pre(),
        ..TokenLists::default()
    };
    let q = bpe()
        .set("tokenizer.ggml.pre", s("qwen2"))
        .build_with(&qwen2)
        .unwrap();
    assert!(!q.adds_bos());
    assert_eq!(q.encode("ab", true).unwrap(), [257]);
    assert_eq!(q.encode("123", false).unwrap(), [49, 50, 51]);
    // Any integer type for ids.
    let t = bpe()
        .set("tokenizer.ggml.bos_token_id", V::I64(259))
        .set("tokenizer.ggml.eos_token_id", V::U8(200))
        .build()
        .unwrap();
    assert_eq!(t.eos().unwrap().id, 200);
}

#[test]
fn gguf_unsupported_cases() {
    let m = unsupported(bpe().set("tokenizer.ggml.model", s("bert")).build());
    assert!(m.contains("`bert`"), "{m}");
    assert!(unsupported(bpe().remove("tokenizer.ggml.model").build()).contains("no tokenizer"));
    assert!(unsupported(bpe().remove("tokenizer.ggml.pre").build()).contains("doesn't guess"));
    assert!(unsupported(bpe().set("tokenizer.ggml.pre", s("gpt-4o")).build()).contains("`gpt-4o`"));
    assert!(unsupported(bpe().remove("tokenizer.ggml.merges").build()).contains("merges"));
    assert!(unsupported(spm().remove("tokenizer.ggml.scores").build()).contains("scores"));
    assert!(
        unsupported(bpe().set("tokenizer.ggml.merges", strs(&["ab"])).build()).contains("no space")
    );
    assert!(
        unsupported(bpe().set("tokenizer.ggml.merges", strs(&["x y"])).build())
            .contains("can't be built")
    );
    assert!(
        unsupported(bpe().set("tokenizer.ggml.merges", strs(&[" a b"])).build())
            .contains("can't be built")
    );
    assert!(
        unsupported(bpe().set("tokenizer.ggml.model", V::U32(1)).build()).contains("not a string")
    );
    assert!(
        unsupported(
            bpe()
                .set("tokenizer.ggml.tokens", strs::<&str>(&[]))
                .build()
        )
        .contains("entries")
    );
    assert!(
        unsupported(bpe().set("tokenizer.ggml.tokens", V::I32s(vec![1])).build())
            .contains("array of")
    );
    assert!(
        unsupported(
            bpe()
                .set("tokenizer.ggml.token_type", V::I32s(vec![1; 5]))
                .build()
        )
        .contains("entries")
    );
    assert!(
        unsupported(
            bpe()
                .set("tokenizer.ggml.token_type", V::F32s(vec![1.0; 263]))
                .build()
        )
        .contains("array of")
    );
    assert!(
        unsupported(
            spm()
                .set("tokenizer.ggml.scores", V::F32s(vec![0.0; 3]))
                .build()
        )
        .contains("entries")
    );
    assert!(
        unsupported(bpe().set("tokenizer.ggml.bos_token_id", s("1")).build())
            .contains("not an integer")
    );
    assert!(
        unsupported(bpe().set("tokenizer.ggml.add_bos_token", V::U8(1)).build())
            .contains("not a bool")
    );
    // Adds BOS without a (valid) BOS id.
    assert!(unsupported(bpe().remove("tokenizer.ggml.bos_token_id").build()).contains("BOS"));
    assert!(
        unsupported(bpe().set("tokenizer.ggml.bos_token_id", V::I32(-1)).build()).contains("BOS")
    );
    assert!(
        unsupported(
            spm()
                .set("tokenizer.ggml.add_eos_token", V::Bool(true))
                .remove("tokenizer.ggml.eos_token_id")
                .build()
        )
        .contains("EOS")
    );
    // INT32 scores are accepted; types outside 1–6 are "undefined" (not special, no merges).
    let n = 18;
    let t = spm()
        .set(
            "tokenizer.ggml.scores",
            V::I32s((0..n).map(|i| -i).collect()),
        )
        .build()
        .unwrap();
    assert_eq!(t.encode("ab", false).unwrap().len(), 1);
    // Without token types, every token is normal: nothing is special.
    let t = bpe().remove("tokenizer.ggml.token_type").build().unwrap();
    assert_eq!(t.split_special("<tag>").unwrap(), [Fragment::text("<tag>")]);
    assert_eq!(t.eog(), [260, 261]);
}

#[test]
fn empty_eog_set_is_a_warning() {
    let t = spm()
        .remove("tokenizer.ggml.eos_token_id")
        .set(
            "tokenizer.ggml.tokens",
            strs(&[
                "<unk>", "<s>", "<x>", "<0x0A>", "<0xE2>", "<0x82>", "<0xAC>", "▁", "a", "b", "c",
                "▁a", "ab", "▁ab", "bc", "<|user|>", "<tag>", "<y>",
            ]),
        )
        .build()
        .unwrap();
    assert!(t.eog().is_empty());
    assert!(
        t.warnings()
            .iter()
            .any(|w| w.message.contains("no end-of-generation"))
    );
    let t = spm()
        .set("tokenizer.ggml.eot_token_id", V::U32(5000))
        .set("tokenizer.ggml.eom_token_id", V::U32(16))
        .build()
        .unwrap();
    assert_eq!(t.eog(), [2, 16, spm_id("<|end|>")]);
    assert!(
        t.warnings()
            .iter()
            .any(|w| w.message.contains("eot_token_id"))
    );
}

// ---------------------------------------------------------------------------------------------
// hf_json

#[test]
fn hf_json_encode_specials_and_fragments() {
    let t = Tokenizer::from_hf_dir(&hf_default("hf-basic")).unwrap();
    assert_eq!(t.kind(), TokenizerKind::HfJson);
    assert_eq!(t.n_vocab(), 262);
    assert_eq!(t.encode("a ab", false).unwrap(), [97, 258]);
    assert_eq!(t.encode("a ab", true).unwrap(), [259, 97, 258]);
    assert!(t.adds_bos() && !t.adds_eos());
    assert_eq!(t.bos().unwrap().id, 259);
    assert_eq!(t.eos().unwrap().text, "</s>");
    assert_eq!(t.eog(), [260]);
    assert_eq!(
        t.split_special("x<s>y</s><tag>").unwrap(),
        [
            Fragment::text("x"),
            Fragment::Special(259),
            Fragment::text("y"),
            Fragment::Special(260),
            Fragment::text("<tag>"),
        ]
    );
    // Parsing off: `<s>` is text, the non-special `<tag>` still matched.
    assert_eq!(
        t.encode_fragments(&[Fragment::plain("<s><tag>")], false)
            .unwrap(),
        [60, 115, 62, 261]
    );
    assert_eq!(
        t.encode_fragments(&[Fragment::Special(260), Fragment::text(" ab")], true)
            .unwrap(),
        [259, 260, 258]
    );
    // Pieces: special added tokens empty, non-special added tokens their text.
    assert_eq!(t.piece(259), Some(&b""[..]));
    assert_eq!(t.piece(261), Some(&b"<tag>"[..]));
    assert_eq!(t.decode(&[259, 97, 258, 261]), "a ab<tag>");
}

#[test]
fn hf_json_eog_from_generation_and_model_config() {
    let dir = hf_dir(
        "hf-eog",
        &[
            ("tokenizer.json", hf_json().to_string()),
            (
                "tokenizer_config.json",
                r#"{"eos_token": "</s>", "bos_token": null}"#.into(),
            ),
            (
                "generation_config.json",
                r#"{"eos_token_id": [260, 5]}"#.into(),
            ),
            ("config.json", r#"{"eos_token_id": 7, "x": [1, 2]}"#.into()),
        ],
    );
    let t = Tokenizer::from_hf_dir(&dir).unwrap();
    assert_eq!(t.eog(), [5, 7, 260]);
    assert!(t.bos().is_none());
    // The post-processor adds `<s>`, but it isn't the configured BOS (there is none).
    assert!(!t.adds_bos());
    // Without tokenizer_config.json: no BOS/EOS, an empty EOG set with a warning.
    let dir = hf_dir("hf-bare", &[("tokenizer.json", hf_json().to_string())]);
    let t = Tokenizer::from_hf_dir(&dir).unwrap();
    assert!(t.bos().is_none() && t.eos().is_none() && t.eog().is_empty());
    assert!(
        t.warnings()
            .iter()
            .any(|w| w.message.contains("no end-of-generation"))
    );
    // Out-of-range and negative ids are dropped with a warning.
    let dir = hf_dir(
        "hf-eog-range",
        &[
            ("tokenizer.json", hf_json().to_string()),
            (
                "generation_config.json",
                r#"{"eos_token_id": [-1, 262, 3]}"#.into(),
            ),
        ],
    );
    let t = Tokenizer::from_hf_dir(&dir).unwrap();
    assert_eq!(t.eog(), [3]);
    assert_eq!(t.warnings().len(), 2);
}

#[test]
fn hf_json_byte_fallback_decoder_and_strip() {
    // A SentencePiece-style tokenizer.json: Metaspace(first), byte fallback, the Llama 2
    // decoder with Strip(" ", 1, 0).
    let vocab = serde_json::json!({"<unk>": 0, "<s>": 1, "</s>": 2, "<0x0A>": 3, "▁": 4, "a": 5, "b": 6, "▁a": 7, "ab": 8, "▁ab": 9});
    let j = serde_json::json!({
        "version": "1.0", "truncation": null, "padding": null,
        "added_tokens": [
            {"id": 0, "content": "<unk>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 1, "content": "<s>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 2, "content": "</s>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
        ],
        "normalizer": null,
        "pre_tokenizer": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "first", "split": false},
        "post_processor": null,
        "decoder": {"type": "Sequence", "decoders": [
            {"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
            {"type": "ByteFallback"}, {"type": "Fuse"},
            {"type": "Strip", "content": " ", "start": 1, "stop": 0}
        ]},
        "model": {"type": "BPE", "dropout": null, "unk_token": "<unk>", "continuing_subword_prefix": null,
            "end_of_word_suffix": null, "fuse_unk": true, "byte_fallback": true, "ignore_merges": false,
            "vocab": vocab, "merges": ["a b", "▁ ab", "▁ a"]}
    });
    let dir = hf_dir("hf-spm", &[("tokenizer.json", j.to_string())]);
    let t = Tokenizer::from_hf_dir(&dir).unwrap();
    assert_eq!(t.strip_leading_spaces(), 1);
    assert_eq!(t.encode("ab", false).unwrap(), [9]);
    assert_eq!(t.encode("ab\n", false).unwrap(), [9, 3]);
    // `first`: only the start of the text gets `▁`; after a special token, nothing.
    assert_eq!(t.encode("ab</s>ab", false).unwrap(), [9, 2, 8]);
    let frags = t.split_special("ab</s>ab").unwrap();
    assert_eq!(t.encode_fragments(&frags, false).unwrap(), [9, 2, 8]);
    assert_eq!(t.piece(3), Some(&b"\n"[..]));
    assert_eq!(t.piece(9), Some(&b" ab"[..]));
    assert_eq!(t.decode(&[9, 2, 9]), "ab ab");
}

#[test]
fn hf_json_unsupported_cases() {
    let with = |name: &str, f: &dyn Fn(&mut serde_json::Value)| {
        let mut j = hf_json();
        f(&mut j);
        Tokenizer::from_hf_dir(&hf_dir(name, &[("tokenizer.json", j.to_string())]))
    };
    assert!(
        unsupported(with("hf-wp", &|j| j["decoder"] =
            serde_json::json!({"type": "WordPiece"})))
        .contains("decoder")
    );
    assert!(
        unsupported(with("hf-nodec", &|j| j["decoder"] = serde_json::Value::Null))
            .contains("decoder")
    );
    assert!(unsupported(with("hf-strip", &|j| j["decoder"] = serde_json::json!({"type": "Sequence", "decoders": [
        {"type": "Replace", "pattern": {"String": "▁"}, "content": " "}, {"type": "ByteFallback"}, {"type": "Fuse"},
        {"type": "Strip", "content": " ", "start": 1, "stop": 1}]})))
    .contains("decoder"));
    assert!(
        unsupported(with("hf-wl", &|j| j["model"]["type"] =
            serde_json::json!("WordLevel")))
        .contains("not BPE")
    );
    assert!(
        unsupported(with("hf-bad-merge", &|j| j["model"]["merges"] =
            serde_json::json!([["x", "y"]])))
        .contains("can't be loaded")
    );
    assert!(
        unsupported(Tokenizer::from_hf_dir(&hf_dir("hf-none", &[]))).contains("no tokenizer.json")
    );
    // An unknown token outside the vocabulary; a post-processor that adds an id ≥ n_vocab.
    assert!(
        unsupported(with("hf-unk", &|j| j["model"]["unk_token"] =
            serde_json::json!("<nope>")))
        .contains("unknown token")
    );
    assert!(
        unsupported(with("hf-post", &|j| {
            j["post_processor"]["special_tokens"]["<s>"]["ids"] = serde_json::json!([5000]);
        }))
        .contains("adds the id 5000")
    );
    // An added token whose id isn't where `tokenizers` puts it (after the vocabulary, or the
    // vocabulary's id for a text it has).
    assert!(
        unsupported(with("hf-gap", &|j| j["added_tokens"][2]["id"] =
            serde_json::json!(300)))
        .contains("not where")
    );
    assert!(
        unsupported(with("hf-clash", &|j| {
            j["added_tokens"][2]["content"] = serde_json::json!("ab");
        }))
        .contains("not where")
    );
    assert!(
        unsupported(Tokenizer::from_hf_dir(&hf_dir(
            "hf-dup",
            &[(
                "tokenizer.json",
                r#"{"model": {"type": "BPE"}, "model": {}}"#.into()
            )]
        )))
        .contains("duplicate key")
    );
    assert!(
        unsupported(Tokenizer::from_hf_dir(&hf_dir(
            "hf-notjson",
            &[("tokenizer.json", "[]".into())]
        )))
        .contains("not a JSON object")
    );
    let cfg = |name: &str, text: &str| {
        Tokenizer::from_hf_dir(&hf_dir(
            name,
            &[
                ("tokenizer.json", hf_json().to_string()),
                ("tokenizer_config.json", text.to_string()),
            ],
        ))
    };
    assert!(unsupported(cfg("hf-cfg1", r#"{"bos_token": "<nope>"}"#)).contains("not a token"));
    assert!(unsupported(cfg("hf-cfg2", r#"{"bos_token": 5}"#)).contains("bos_token"));
    assert!(unsupported(cfg("hf-cfg3", r#"{"eos_token": {"x": 1}}"#)).contains("content"));
    assert!(unsupported(cfg("hf-cfg4", r#"{"a": 1, "a": 2}"#)).contains("duplicate"));
    let gen_cfg = Tokenizer::from_hf_dir(&hf_dir(
        "hf-gen",
        &[
            ("tokenizer.json", hf_json().to_string()),
            ("generation_config.json", r#"{"eos_token_id": "2"}"#.into()),
        ],
    ));
    assert!(unsupported(gen_cfg).contains("eos_token_id"));
}

#[test]
fn hf_json_truncation_and_padding_are_ignored() {
    let mut j = hf_json();
    j["truncation"] = serde_json::json!({"direction": "Right", "max_length": 2, "strategy": "LongestFirst", "stride": 0});
    j["padding"] = serde_json::json!({"strategy": {"Fixed": 8}, "direction": "Right", "pad_to_multiple_of": null, "pad_id": 0, "pad_type_id": 0, "pad_token": "Ā"});
    let t =
        Tokenizer::from_hf_dir(&hf_dir("hf-trunc", &[("tokenizer.json", j.to_string())])).unwrap();
    assert_eq!(t.encode("a a a a", true).unwrap().len(), 5);
}

#[test]
fn tokenizer_is_send_sync_and_clone() {
    fn check<T: Send + Sync + Clone>() {}
    check::<Tokenizer>();
    let t = spm().build().unwrap();
    let t2 = t.clone();
    let h = std::thread::spawn(move || t2.encode("ab ab", false).unwrap());
    assert_eq!(h.join().unwrap(), t.encode("ab ab", false).unwrap());
}

#[test]
fn fim_pad_repo_and_file_separator_join_the_eog_set() {
    let base = bpe();
    let Some((_, V::Strs(mut toks))) = base
        .0
        .iter()
        .find(|(k, _)| k == "tokenizer.ggml.tokens")
        .cloned()
    else {
        unreachable!()
    };
    toks.extend(
        ["<|fim_pad|>", "<PAD>", "<|repo_name|>", "<|file_sep|>"]
            .iter()
            .map(|t| t.to_string()),
    );
    let mut types = vec![1; 256];
    types.extend([1, 1, 1, 3, 3, 1, 4, 4, 4, 4, 4]);
    let m = base
        .set("tokenizer.ggml.tokens", V::Strs(toks))
        .set("tokenizer.ggml.token_type", V::I32s(types));
    // By name: the first name of llama.cpp's list that is a token.
    let t = m.build().unwrap();
    assert_eq!(t.eog(), [260, 261, 263, 265, 266]);
    assert!(t.is_control(263) && !t.is_control(264));
    // A name-detected EOG token of normal type is forced to control (`<|eot_id|>`, 261).
    assert!(t.is_control(261));
    assert_eq!(t.piece(263), Some(&b""[..]));
    // The metadata key wins; an out-of-range key falls back to the names, with a warning.
    let t = m
        .clone()
        .set("tokenizer.ggml.fim_pad_token_id", V::U32(264))
        .build()
        .unwrap();
    assert_eq!(t.eog(), [260, 261, 264, 265, 266]);
    // Ids given by a key keep the file's type: `<PAD>` (user-defined) is EOG, not control-like,
    // and the name-detected `<|fim_pad|>` keeps its user-defined type.
    assert!(!t.is_control(264) && !t.is_control(263));
    assert_eq!(t.piece(264), Some(&b"<PAD>"[..]));
    let t = m
        .set("tokenizer.ggml.fim_sep_token_id", V::U32(9999))
        .build()
        .unwrap();
    assert_eq!(t.eog(), [260, 261, 263, 265, 266]);
    assert!(
        t.warnings()
            .iter()
            .any(|w| w.message.contains("fim_sep_token_id"))
    );
}

#[test]
fn key_given_ids_keep_their_type_and_fim_prefix_tokens_become_control() {
    // `eos_token_id` naming a normal token: EOG, but not control-like (no forced type).
    let t = bpe()
        .set("tokenizer.ggml.eos_token_id", V::U32(97))
        .build()
        .unwrap();
    assert!(t.is_eog(97) && !t.is_control(97));
    assert_eq!(t.piece(97), Some(&b"a"[..]));
    assert_eq!(t.encode("a", false).unwrap(), [97]);
    // FIM prefix/suffix/middle tokens detected by name: control, not EOG; with a key (the
    // deprecated one wins), the name-detected token keeps its type.
    let base = bpe();
    let Some((_, V::Strs(mut toks))) = base
        .0
        .iter()
        .find(|(k, _)| k == "tokenizer.ggml.tokens")
        .cloned()
    else {
        unreachable!()
    };
    toks.extend(
        ["<|fim_prefix|>", "<PRE>", "<|fim_middle|>"]
            .iter()
            .map(|t| t.to_string()),
    );
    let mut types = vec![1; 256];
    types.extend([1, 1, 1, 3, 3, 1, 4, 4, 4, 1]);
    let m = base
        .set("tokenizer.ggml.tokens", V::Strs(toks))
        .set("tokenizer.ggml.token_type", V::I32s(types));
    let t = m.build().unwrap();
    assert!(t.is_control(263) && !t.is_control(264) && t.is_control(265));
    assert!(!t.is_eog(263) && !t.is_eog(265));
    assert_eq!(t.piece(263), Some(&b""[..]));
    // `<|fim_middle|>` (normal type) is now special: split out of raw text.
    assert_eq!(t.encode("a<|fim_middle|>", false).unwrap(), [97, 265]);
    let t = m
        .clone()
        .set("tokenizer.ggml.fim_pre_token_id", V::U32(97))
        .build()
        .unwrap();
    assert!(!t.is_control(263) && !t.is_control(97));
    let t = m
        .set("tokenizer.ggml.fim_pre_token_id", V::U32(9999))
        .set("tokenizer.ggml.prefix_token_id", V::U32(264))
        .build()
        .unwrap();
    assert!(!t.is_control(263) && !t.is_control(264));
}

#[test]
fn unused_and_undefined_type_tokens_have_empty_pieces() {
    let mut types: Vec<i32> = vec![2, 3, 3, 6, 6, 6, 6, 1, 1, 1, 1, 1, 1, 1, 1, 3, 4, 4];
    types[8] = 5; // `a`: unused
    types[9] = 9; // `b`: undefined
    let t = spm()
        .set("tokenizer.ggml.token_type", V::I32s(types))
        .build()
        .unwrap();
    assert_eq!(t.piece(spm_id("a")), Some(&b""[..]));
    assert_eq!(t.piece(spm_id("b")), Some(&b""[..]));
    assert!(!t.is_control(spm_id("a")) && !t.is_control(spm_id("b")));
    assert_eq!(t.piece(spm_id("c")), Some(&b"c"[..]));
}

#[test]
fn token_lists_from_the_definition() {
    // Without lists, only the metadata: eos (2) is EOG, `<|end|>` stays user-defined.
    let bare = spm().build_bare().unwrap();
    let end = spm_id("<|end|>");
    assert_eq!(bare.eog(), [2]);
    assert!(!bare.is_control(end));
    assert_eq!(bare.piece(end), Some(&b"<|end|>"[..]));
    // A listed text joins the EOG set and becomes control; a text that isn't a token is
    // ignored without a warning; duplicates have no effect.
    let lists = TokenLists {
        eog_tokens: vec!["<|end|>".into(), "<nope>".into(), "<|end|>".into()],
        ..common::llama_defaults()
    };
    let t = spm().build_with(&lists).unwrap();
    assert_eq!(t.eog(), [2, end]);
    assert!(t.is_control(end) && t.piece(end) == Some(&b""[..]));
    assert!(t.warnings().is_empty(), "{:?}", t.warnings());
    // A text of a normal token: EOG and forced control, so it is split out of raw text.
    let lists = TokenLists {
        eog_tokens: vec!["ab".into()],
        ..common::llama_defaults()
    };
    let t = spm().build_with(&lists).unwrap();
    let ab = spm_id("ab");
    assert!(t.is_eog(ab) && t.is_control(ab));
    assert_eq!(t.encode("xab", false).unwrap(), [spm_id("▁"), 0, ab]);
    // FIM: the first listed text that is a token, in list order; only when the key is absent.
    let lists = TokenLists {
        fim_tokens: FimTokens {
            pad: vec!["<nope>".into(), "<tag>".into(), "<|end|>".into()],
            mid: vec!["bc".into()],
            ..FimTokens::default()
        },
        ..common::llama_defaults()
    };
    let t = spm().build_with(&lists).unwrap();
    let (tag, bc) = (spm_id("<tag>"), spm_id("bc"));
    assert_eq!(t.eog(), [2, tag]);
    assert!(t.is_control(tag) && !t.is_control(end));
    assert!(t.is_control(bc) && !t.is_eog(bc));
    let t = spm()
        .set("tokenizer.ggml.fim_pad_token_id", V::U32(end))
        .set("tokenizer.ggml.fim_mid_token_id", V::U32(spm_id("c")))
        .build_with(&lists)
        .unwrap();
    // The keys win and keep the file type: `<|end|>` stays user-defined, `<tag>` isn't touched.
    assert_eq!(t.eog(), [2, end]);
    assert!(!t.is_control(end) && !t.is_control(tag) && !t.is_control(bc));
    assert!(!t.is_control(spm_id("c")));
}

// ---------------------------------------------------------------------------------------------
// The definition's BOS/EOS defaults and pre-tokenizer patterns (§2.3.7, §2.3.8), the hf_json
// components (§2.3.2) and the splitter's errors (§2.3.9).

/// `llama.polyp`'s defaults with other `add_bos`/`add_eos` and an entry `add_bos`.
fn defaults(add_bos: Option<bool>, add_eos: Option<bool>, entry_bos: Option<bool>) -> TokenLists {
    let mut l = common::llama_defaults();
    l.add_bos = add_bos;
    l.add_eos = add_eos;
    for e in l.pre_tokenizers.values_mut() {
        e.add_bos = entry_bos;
    }
    l
}

#[test]
fn bos_and_eos_come_from_the_file_then_the_definition() {
    // The metadata key first, whatever the definition says.
    let t = spm()
        .set("tokenizer.ggml.add_bos_token", V::Bool(false))
        .set("tokenizer.ggml.add_eos_token", V::Bool(true))
        .build_with(&defaults(Some(true), Some(false), None))
        .unwrap();
    assert!(!t.adds_bos() && t.adds_eos());
    // No key: the component's field.
    for (bos, eos) in [(true, false), (false, true)] {
        let t = spm()
            .build_with(&defaults(Some(bos), Some(eos), None))
            .unwrap();
        assert_eq!((t.adds_bos(), t.adds_eos()), (bos, eos));
    }
    // Byte-level BPE: the `pre_tokenizers` entry's `add_bos` before the component's;
    // SentencePiece-style BPE ignores it.
    let t = bpe()
        .build_with(&defaults(Some(true), Some(false), Some(false)))
        .unwrap();
    assert!(!t.adds_bos());
    let t = bpe()
        .build_with(&defaults(Some(false), Some(false), Some(true)))
        .unwrap();
    assert!(t.adds_bos());
    let t = bpe()
        .build_with(&defaults(None, Some(false), Some(true)))
        .unwrap();
    assert!(t.adds_bos());
    let t = spm()
        .build_with(&defaults(Some(false), Some(false), Some(true)))
        .unwrap();
    assert!(!t.adds_bos());
    // Neither the key nor the field: unsupported, naming both.
    let m = unsupported(spm().build_with(&defaults(None, Some(false), None)));
    assert!(
        m.contains("tokenizer.ggml.add_bos_token") && m.contains("add_bos"),
        "{m}"
    );
    let m = unsupported(spm().build_with(&defaults(Some(true), None, None)));
    assert!(
        m.contains("tokenizer.ggml.add_eos_token") && m.contains("add_eos"),
        "{m}"
    );
    let m = unsupported(bpe().build_with(&defaults(None, Some(false), None)));
    assert!(m.contains("add_bos"), "{m}");
    // A key that isn't a bool doesn't fall back to the field.
    let m = unsupported(
        spm()
            .set("tokenizer.ggml.add_bos_token", V::U8(1))
            .build_with(&defaults(Some(true), Some(false), None)),
    );
    assert!(m.contains("not a bool"), "{m}");
    // No definition at all: a file without the keys can't be used.
    assert!(unsupported(spm().build_without_definition()).contains("add_bos"));
    let t = spm()
        .set("tokenizer.ggml.add_bos_token", V::Bool(true))
        .set("tokenizer.ggml.add_eos_token", V::Bool(false))
        .build_without_definition()
        .unwrap();
    assert!(t.adds_bos());
}

#[test]
fn byte_level_bpe_pattern_and_ignore_merges_come_from_the_entry() {
    // Without an entry for the file's `pre` (or without any): unsupported, naming it.
    let m = unsupported(bpe().build_with(&TokenLists {
        add_bos: Some(true),
        add_eos: Some(false),
        ..TokenLists::default()
    }));
    assert!(
        m.contains("`llama-bpe`") && m.contains("it has none"),
        "{m}"
    );
    let m = unsupported(
        bpe()
            .set("tokenizer.ggml.pre", s("qwen2"))
            .build_with(&common::llama_defaults()),
    );
    assert!(m.contains("`qwen2`") && m.contains("llama-bpe"), "{m}");
    // Any `pre` name works with an entry: the pattern splits, every match a piece of its own.
    let mut lists = common::llama_defaults();
    lists.pre_tokenizers = std::collections::BTreeMap::from([(
        "custom".to_string(),
        polypous_polyp::model::PreTokenizerEntry {
            // One piece per character: "ab" is never merged across pieces.
            pattern: ".".into(),
            ignore_merges: false,
            add_bos: Some(false),
        },
    )]);
    let t = bpe()
        .set("tokenizer.ggml.pre", s("custom"))
        .build_with(&lists)
        .unwrap();
    assert_eq!(t.encode("ab", true).unwrap(), [97, 98]);
    // `ignore_merges`: a pre-token that is a token is that token (`ab` = 257 either way here,
    // `Ġab` = 258 directly).
    let mut im = common::llama_defaults();
    for e in im.pre_tokenizers.values_mut() {
        e.ignore_merges = false;
    }
    let t = bpe().build_with(&im).unwrap();
    assert_eq!(t.encode(" ab", false).unwrap(), [258]);
    // A pattern outside the language is unsupported (a definition's is checked at validation
    // too, polyp-format.md §3.3).
    let mut bad = common::llama_defaults();
    for e in bad.pre_tokenizers.values_mut() {
        e.pattern = "a(?=b)".into();
    }
    let m = unsupported(bpe().build_with(&bad));
    assert!(m.contains("llama-bpe") && m.contains("look-around"), "{m}");
}

#[test]
fn the_scan_budget_is_an_unsupported_model_error() {
    // The `regex` crate's quadratic example (§2.3.9) as a definition's pattern: the encode stops
    // with an error naming the pattern and its source, never with wrong ids.
    let mut lists = common::llama_defaults();
    for e in lists.pre_tokenizers.values_mut() {
        e.pattern = ".*[^A-Z]|[A-Z]".into();
    }
    let t = bpe().build_with(&lists).unwrap();
    assert_eq!(t.encode("AB", false).unwrap(), [65, 66]);
    let text = "A".repeat(1 << 20);
    match t.encode(&text, false) {
        Err(TokenizerError::Unsupported(m)) => {
            assert!(m.contains(".*[^A-Z]|[A-Z]"), "{m}");
            assert!(m.contains("`pre_tokenizers` entry `llama-bpe`"), "{m}");
            assert!(m.contains("scan budget"), "{m}");
        }
        other => panic!("expected the budget error, got {other:?}"),
    }
    // The fragment path shares one budget for the encode.
    match t.encode_fragments(&[Fragment::text(text.as_str())], false) {
        Err(TokenizerError::Unsupported(m)) => assert!(m.contains("scan budget"), "{m}"),
        other => panic!("expected the budget error, got {other:?}"),
    }
    // The same from tokenizer.json.
    let mut j = hf_json();
    j["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] = ".*[^A-Z]|[A-Z]".into();
    let t =
        Tokenizer::from_hf_dir(&hf_dir("hf-budget", &[("tokenizer.json", j.to_string())])).unwrap();
    match t.encode(&text, false) {
        Err(TokenizerError::Unsupported(m)) => {
            assert!(
                m.contains("tokenizer.json") && m.contains("scan budget"),
                "{m}"
            );
        }
        other => panic!("expected the budget error, got {other:?}"),
    }
}

#[test]
fn hf_json_accepts_only_the_listed_components() {
    let with = |name: &str, pre: serde_json::Value, normalizer: serde_json::Value| {
        let mut j = hf_json();
        j["pre_tokenizer"] = pre;
        j["normalizer"] = normalizer;
        Tokenizer::from_hf_dir(&hf_dir(name, &[("tokenizer.json", j.to_string())]))
    };
    let split = |pattern: serde_json::Value, behavior: &str, invert: bool| serde_json::json!({"type": "Split", "pattern": pattern, "behavior": behavior, "invert": invert});
    let null = serde_json::Value::Null;
    // Accepted: none, a String split with any behavior, Metaspace, ByteLevel without its regex,
    // a regex split in the language, Isolated; a String Replace normalizer.
    for (name, pre) in [
        ("hf-ok-none", null.clone()),
        (
            "hf-ok-str",
            split(
                serde_json::json!({"String": " "}),
                "MergedWithPrevious",
                true,
            ),
        ),
        (
            "hf-ok-meta",
            serde_json::json!({"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": false}),
        ),
        (
            "hf-ok-bl",
            serde_json::json!({"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false}),
        ),
        (
            "hf-ok-re",
            split(
                serde_json::json!({"Regex": common::LLAMA3}),
                "Isolated",
                false,
            ),
        ),
    ] {
        with(
            name,
            pre,
            serde_json::json!({"type": "Replace", "pattern": {"String": "x"}, "content": "y"}),
        )
        .unwrap_or_else(|e| panic!("{name}: {e}"));
    }
    // Refused, naming the component and the pattern.
    let cases = [
        (
            split(serde_json::json!({"Regex": "\\p{L}+"}), "Removed", false),
            null.clone(),
            "Isolated",
        ),
        (
            split(serde_json::json!({"Regex": "\\p{L}+"}), "Isolated", true),
            null.clone(),
            "invert",
        ),
        (
            split(serde_json::json!({"Regex": "a(?=b)"}), "Isolated", false),
            null.clone(),
            "look-around",
        ),
        (
            split(serde_json::json!({"Regex": "\\bx"}), "Isolated", false),
            null.clone(),
            "word-boundary",
        ),
        (
            serde_json::json!({"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true}),
            null.clone(),
            "use_regex",
        ),
        (
            serde_json::json!({"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true}),
            null.clone(),
            "use_regex",
        ),
        (
            serde_json::json!({"type": "Whitespace"}),
            null.clone(),
            "`Whitespace`",
        ),
        (
            serde_json::json!({"type": "Sequence", "pretokenizers": [{"type": "Digits", "individual_digits": true}]}),
            null.clone(),
            "`Digits`",
        ),
        (
            null.clone(),
            serde_json::json!({"type": "Sequence", "normalizers": [{"type": "NFC"}, {"type": "Replace", "pattern": {"Regex": "a+"}, "content": "b"}]}),
            "Replace",
        ),
    ];
    for (i, (pre, normalizer, what)) in cases.into_iter().enumerate() {
        let m = unsupported(with(&format!("hf-bad-{i}"), pre, normalizer));
        assert!(m.contains(what), "{what}: {m}");
    }
}

#[test]
fn long_white_space_gives_three_pieces() {
    // pipelines.md §2.9: 1,000,000 spaces then `x yz` split into [0, 999999), [999999, 1000001),
    // [1000001, 1000004) with M3's patterns; `tokenizers` gives one piece today (M3-9). With a
    // merge `Ġ Ġ`, the split shows in the ids: 999,999 spaces are 499,999 `ĠĠ` and one `Ġ`, then
    // ` x` is `Ġ`, `x` and ` yz` is `Ġ`, `y`, `z`. One piece of all the text would give 500,000
    // `ĠĠ` and then `x`.
    let text = format!("{}x yz", " ".repeat(1_000_000));
    let g = common::byte_char(b' ').to_string();
    let gg = format!("{g}{g}");
    let space = u32::from(b' ');
    let (x, y, z) = (u32::from(b'x'), u32::from(b'y'), u32::from(b'z'));
    let mut want = vec![0u32; 499_999];
    want.extend([space, space, x, space, y, z]);
    // gguf byte-level BPE (`gpt2`) with llama.polyp's pattern: `ĠĠ` is id 263.
    let common::V::Strs(mut toks) = bpe()
        .0
        .iter()
        .find(|(k, _)| k == "tokenizer.ggml.tokens")
        .unwrap()
        .1
        .clone()
    else {
        unreachable!()
    };
    toks.push(gg.clone());
    let n = toks.len();
    let meta = bpe()
        .set("tokenizer.ggml.tokens", common::V::Strs(toks))
        .set(
            "tokenizer.ggml.token_type",
            common::V::I32s(
                (0..n)
                    .map(|i| match i {
                        259 | 260 => 3,
                        262 => 4,
                        _ => 1,
                    })
                    .collect(),
            ),
        )
        .set(
            "tokenizer.ggml.merges",
            strs(&["Ġ a", "a b", "Ġa b", "Ġ Ġ"]),
        );
    let gg_id = (n - 1) as u32;
    for w in want.iter_mut().take(499_999) {
        *w = gg_id;
    }
    let t = meta.build().unwrap();
    let start = std::time::Instant::now();
    let got = t.encode(&text, false).unwrap();
    eprintln!(
        "long white space: gguf (llama.polyp's pattern) {} ids in {:?}",
        got.len(),
        start.elapsed()
    );
    assert_eq!(got.len(), want.len());
    assert_eq!(got, want);
    // hf_json with the Llama 3 split and the same vocabulary and merges.
    let mut j = hf_json();
    j["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] = common::LLAMA3.into();
    // `ĠĠ` right after the 259 tokens of the vocabulary, without added tokens.
    j["model"]["vocab"][gg.as_str()] = serde_json::json!(259);
    j["added_tokens"] = serde_json::json!([]);
    j["post_processor"] = serde_json::Value::Null;
    j["model"]["merges"]
        .as_array_mut()
        .unwrap()
        .push(serde_json::json!([g, g]));
    let h = Tokenizer::from_hf_dir(&hf_dir("hf-long-ws", &[("tokenizer.json", j.to_string())]))
        .unwrap();
    for w in want.iter_mut().take(499_999) {
        *w = 259;
    }
    let start = std::time::Instant::now();
    let got = h.encode(&text, false).unwrap();
    eprintln!(
        "long white space: hf_json (Llama 3 split) {} ids in {:?}",
        got.len(),
        start.elapsed()
    );
    assert_eq!(got, want);
}
