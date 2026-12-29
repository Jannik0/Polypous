//! Reference tests of the tokenizers against the T7 fixtures (`docs/testing-strategy.md` §3.14,
//! `docs/specs/pipelines.md` §2.9): for every corpus case, `encode(text, false)` and
//! `encode(text, true)` equal llama.cpp's (`gguf`) or Python `tokenizers`' (`hf`) ids exactly, the
//! reply text equals transformers' `decode(skip_special_tokens=True)`, and `n_vocab`, BOS, EOS,
//! whether they are added and (`gguf`) the EOG set equal the file's. Also: `encode_fragments` of
//! `split_special` gives the same ids as `encode` (the fragment path #149 uses).
//!
//! The vocabularies are fetched with `fetch_fixtures.py`; a test whose vocabulary is missing skips
//! with the command that fetches it.
//!
//! The long cases (`long_cases`, testing-strategy.md §3.14: the text as a construction, the ids
//! run-length encoded) are checked the same way, with the decoded text as its length and end.

#![allow(clippy::unwrap_used, clippy::expect_used)] // Test code: a panic is a test failure.

use std::path::{Path, PathBuf};

use polypous_formats::gguf::GgufFile;
use polypous_pipelines::tokenizer::{Fragment, Tokenizer};
use polypous_polyp::model::TokenizerComponent;
use polypous_polyp::polyp::{Polyp, parse_tokenizer_component};
use serde_json::Value;

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn read_json(path: &Path) -> Value {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// The cache path of a manifest entry.
fn entry_path(name: &str) -> PathBuf {
    let manifest = read_json(&repo().join("fixtures/manifest.json"));
    let entries = manifest["entries"].as_array().expect("entries");
    let e = entries
        .iter()
        .find(|e| e["name"] == name)
        .unwrap_or_else(|| panic!("no manifest entry {name}"));
    repo()
        .join("fixtures/cache")
        .join(e["path"].as_str().expect("path"))
}

fn fetch_hint(entries: &[String]) -> String {
    format!(
        "python tools/reference/fetch_fixtures.py {}",
        entries
            .iter()
            .map(|e| format!("'{e}'"))
            .collect::<Vec<_>>()
            .join(" ")
    )
}

/// `tests/data/tokenizer_components.json`: each definition's tokenizer component and the
/// definition of each fixture family (testing-strategy.md §3.14).
fn components() -> Value {
    read_json(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/tokenizer_components.json"))
}

/// The definition that loads `family`'s `source` (`gguf`, `hf`): the family's entry, a file
/// name or `{"gguf": file name, "hf": file name}` (testing-strategy.md §3.14).
fn definition_for(c: &Value, family: &str, source: &str) -> String {
    let entry = &c["families"][family];
    entry
        .as_str()
        .or_else(|| entry[source].as_str())
        .unwrap_or_else(|| panic!("no definition for the family {family} ({source})"))
        .to_string()
}

/// The tokenizer component of the definition that loads `family`'s `source`, parsed as a
/// `.polyp`'s is.
fn component_for(family: &str, source: &str) -> TokenizerComponent {
    let c = components();
    let def = definition_for(&c, family, source);
    let entry = &c["definitions"][def.as_str()];
    assert!(
        !entry.is_null(),
        "{def} is not a definition of the test data"
    );
    let json = serde_json::to_vec(entry).expect("JSON");
    parse_tokenizer_component(&json).unwrap_or_else(|d| panic!("{def}: {d:?}"))
}

/// Builds the fixture's tokenizer, or `None` (after printing the fetch command) if a vocabulary
/// file is missing.
fn build(fixture: &Value) -> Option<Tokenizer> {
    let voc = &fixture["vocabulary"];
    match fixture["source"].as_str() {
        Some("gguf") => {
            let entry = voc["entry"].as_str().expect("entry").to_string();
            let path = entry_path(&entry);
            if !path.exists() {
                eprintln!(
                    "SKIPPED: {} not fetched ({})",
                    path.display(),
                    fetch_hint(&[entry])
                );
                return None;
            }
            let file = GgufFile::open(&path).expect("GGUF opens");
            let family = fixture["family"].as_str().expect("family");
            let component = component_for(family, "gguf");
            let start = std::time::Instant::now();
            let t = Tokenizer::from_gguf_with_lists(&file, component.token_lists())
                .expect("tokenizer builds");
            eprintln!("built {} in {:?}", path.display(), start.elapsed());
            Some(t)
        }
        Some("hf") => {
            let entries: Vec<String> = voc["entries"]
                .as_array()
                .expect("entries")
                .iter()
                .map(|e| e.as_str().expect("entry").to_string())
                .collect();
            let paths: Vec<PathBuf> = entries.iter().map(|e| entry_path(e)).collect();
            if paths.iter().any(|p| !p.exists()) {
                let gated = voc["gated"].as_bool().unwrap_or(false);
                eprintln!(
                    "SKIPPED: {} not fetched ({}{})",
                    paths[0].parent().unwrap_or(Path::new("")).display(),
                    fetch_hint(&entries),
                    if gated { "; gated: needs HF_TOKEN" } else { "" }
                );
                return None;
            }
            let dir = paths[0].parent().expect("dir");
            let start = std::time::Instant::now();
            let t = Tokenizer::from_hf_dir(dir).expect("tokenizer builds");
            eprintln!("built {} in {:?}", dir.display(), start.elapsed());
            Some(t)
        }
        other => panic!("unknown source {other:?}"),
    }
}

fn ids(v: &Value) -> Vec<u32> {
    v.as_array()
        .expect("ids")
        .iter()
        .map(|x| x.as_u64().expect("id") as u32)
        .collect()
}

fn special(v: &Value) -> Option<(u32, String)> {
    if v.is_null() {
        return None;
    }
    Some((
        v["id"].as_u64().expect("id") as u32,
        v["text"].as_str().expect("text").to_string(),
    ))
}

fn check(family: &str, source: &str) {
    let dir = repo().join("fixtures/small/tokenizer");
    let fixture = read_json(&dir.join(family).join(format!("{source}.json")));
    let corpus = read_json(&dir.join("corpus.json"));
    let Some(tok) = build(&fixture) else {
        return;
    };
    let mut failures = Vec::new();
    let mut fail = |m: String| {
        if failures.len() < 40 {
            eprintln!("MISMATCH {family}/{source}: {m}");
        }
        failures.push(m);
    };
    if tok.n_vocab() as u64 != fixture["n_vocab"].as_u64().expect("n_vocab") {
        fail(format!(
            "n_vocab {} vs {}",
            tok.n_vocab(),
            fixture["n_vocab"]
        ));
    }
    let bos = tok.bos().map(|t| (t.id, t.text.clone()));
    let eos = tok.eos().map(|t| (t.id, t.text.clone()));
    if bos != special(&fixture["bos"]) {
        fail(format!("bos {bos:?} vs {}", fixture["bos"]));
    }
    if eos != special(&fixture["eos"]) {
        fail(format!("eos {eos:?} vs {}", fixture["eos"]));
    }
    if Some(tok.adds_bos()) != fixture["add_bos"].as_bool() {
        fail(format!(
            "add_bos {} vs {}",
            tok.adds_bos(),
            fixture["add_bos"]
        ));
    }
    if Some(tok.adds_eos()) != fixture["add_eos"].as_bool() {
        fail(format!(
            "add_eos {} vs {}",
            tok.adds_eos(),
            fixture["add_eos"]
        ));
    }
    if source == "gguf" && tok.eog() != ids(&fixture["eog"]).as_slice() {
        fail(format!("eog {:?} vs {}", tok.eog(), fixture["eog"]));
    }
    let texts = corpus["cases"].as_array().expect("cases");
    let cases = fixture["cases"].as_array().expect("cases");
    assert_eq!(texts.len(), cases.len(), "one case per corpus case");
    let (mut matched, mut decoded_matched, mut n_decoded) = (0, 0, 0);
    for (c, t) in cases.iter().zip(texts) {
        let name = c["case"].as_str().expect("case");
        assert_eq!(name, t["name"].as_str().expect("name"));
        let text = t["text"].as_str().expect("text");
        let mut ok = true;
        for (add, key) in [(false, "ids"), (true, "ids_add_special")] {
            let want = ids(&c[key]);
            match tok.encode(text, add) {
                Ok(got) if got == want => {}
                Ok(got) => {
                    ok = false;
                    fail(format!("{name} {key}: got {got:?}, want {want:?}"));
                }
                Err(e) => {
                    ok = false;
                    fail(format!("{name} {key}: error {e}"));
                }
            }
            let frags = tok.split_special(text).expect("split");
            match tok.encode_fragments(&frags, add) {
                Ok(got) if got == want => {}
                Ok(got) => {
                    ok = false;
                    fail(format!(
                        "{name} {key} via fragments: got {got:?}, want {want:?}"
                    ));
                }
                Err(e) => {
                    ok = false;
                    fail(format!("{name} {key} via fragments: error {e}"));
                }
            }
            // With special parsing off on raw fragments that contain no special token, nothing
            // changes either.
            let plain: Vec<Fragment<'_>> = frags
                .iter()
                .map(|f| match f {
                    Fragment::Text { text, .. } => Fragment::plain(text.clone()),
                    s => s.clone(),
                })
                .collect();
            match tok.encode_fragments(&plain, add) {
                Ok(got) if got == want => {}
                Ok(got) => {
                    ok = false;
                    fail(format!(
                        "{name} {key} via plain fragments: got {got:?}, want {want:?}"
                    ));
                }
                Err(e) => {
                    ok = false;
                    fail(format!("{name} {key} via plain fragments: error {e}"));
                }
            }
        }
        if ok {
            matched += 1;
        }
        if let Some(want) = c.get("decoded").and_then(Value::as_str) {
            n_decoded += 1;
            let ids = ids(&c["ids"]);
            let got = tok.decode(&ids);
            // The incremental path gives the same text.
            let mut d = tok.detokenizer();
            let mut inc = String::new();
            for &id in &ids {
                inc.push_str(d.push(id));
            }
            inc.push_str(&d.finish());
            if got != want {
                fail(format!("{name} decoded: got {got:?}, want {want:?}"));
            } else if inc != got {
                fail(format!(
                    "{name} incremental decode: got {inc:?}, want {got:?}"
                ));
            } else {
                decoded_matched += 1;
            }
        }
    }
    eprintln!(
        "{family}/{source}: {matched}/{} cases with identical ids (encode, both add_special; fragments), {decoded_matched}/{n_decoded} decoded texts identical",
        cases.len()
    );
    check_long_cases(family, source, &tok, &fixture, &corpus, &mut fail);
    assert!(failures.is_empty(), "{} mismatches", failures.len());
}

/// The most characters a long case's construction may give (testing-strategy.md §3.14).
const MAX_LONG_CASE_CHARS: u64 = 4 << 20;

/// A long case's text from its construction (testing-strategy.md §3.14): `repeat` `count` times,
/// then `suffix`.
fn long_case_text(construction: &Value) -> String {
    let repeat = construction["repeat"].as_str().expect("repeat");
    let count = construction["count"].as_u64().expect("count");
    let suffix = construction["suffix"].as_str().expect("suffix");
    let chars = (repeat.chars().count() as u64)
        .checked_mul(count)
        .and_then(|n| n.checked_add(suffix.chars().count() as u64))
        .expect("the construction's length fits");
    assert!(
        chars <= MAX_LONG_CASE_CHARS,
        "a long case of {chars} characters"
    );
    let mut text = repeat.repeat(count as usize);
    text.push_str(suffix);
    text
}

/// Run-length encoded ids (`[[id, count], …]`, each run maximal) expanded.
fn run_length_ids(v: &Value) -> Vec<u32> {
    let runs = v.as_array().expect("runs");
    let mut out = Vec::new();
    let mut prev = None;
    for r in runs {
        let [id, count] = r.as_array().expect("a run").as_slice() else {
            panic!("a run is [id, count]: {r}");
        };
        let id = id.as_u64().expect("id") as u32;
        let count = count.as_u64().expect("count") as usize;
        assert!(count >= 1 && prev != Some(id), "runs are maximal: {v}");
        prev = Some(id);
        out.extend(std::iter::repeat_n(id, count));
    }
    out
}

/// The long cases (testing-strategy.md §3.14, pipelines.md §2.9): each text built from its
/// construction; `encode` with and without `add_special` and the fragment paths against the
/// run-length encoded ids, and the decoded text against `{length, end}` (its length in Unicode
/// scalar values and its last 16 of them).
fn check_long_cases(
    family: &str,
    source: &str,
    tok: &Tokenizer,
    fixture: &Value,
    corpus: &Value,
    fail: &mut impl FnMut(String),
) {
    let texts = corpus["long_cases"].as_array().expect("long_cases");
    let cases = fixture["long_cases"].as_array().expect("long_cases");
    assert_eq!(
        texts.len(),
        cases.len(),
        "one long case per corpus long case"
    );
    for (c, t) in cases.iter().zip(texts) {
        let name = c["case"].as_str().expect("case");
        assert_eq!(name, t["name"].as_str().expect("name"));
        let text = long_case_text(&t["construction"]);
        let mut ok = true;
        let start = std::time::Instant::now();
        let _ = polypous_pipelines::tokenizer::take_split_bytes_examined();
        let mut examined = None;
        for (add, key) in [(false, "ids"), (true, "ids_add_special")] {
            let want = run_length_ids(&c[key]);
            let frags = tok.split_special(&text).expect("split");
            let plain: Vec<Fragment<'_>> = frags
                .iter()
                .map(|f| match f {
                    Fragment::Text { text, .. } => Fragment::plain(text.clone()),
                    s => s.clone(),
                })
                .collect();
            let first = tok.encode(&text, add);
            if examined.is_none() {
                // The bytes one encode examined (the first; the others are the same).
                examined = Some(polypous_pipelines::tokenizer::take_split_bytes_examined());
            }
            for (path, got) in [
                ("encode", first),
                ("fragments", tok.encode_fragments(&frags, add)),
                ("plain fragments", tok.encode_fragments(&plain, add)),
            ] {
                match got {
                    Ok(got) if got == want => {}
                    Ok(got) => {
                        ok = false;
                        let at = got.iter().zip(&want).position(|(a, b)| a != b);
                        fail(format!(
                            "{name} {key} ({path}): {} ids, want {}; first difference at {at:?}",
                            got.len(),
                            want.len()
                        ));
                    }
                    Err(e) => {
                        ok = false;
                        fail(format!("{name} {key} ({path}): error {e}"));
                    }
                }
            }
        }
        let encoded = start.elapsed();
        let mut decoded = "no decoded text in the fixture".to_string();
        if let Some(want) = c.get("decoded").filter(|d| !d.is_null()) {
            let got = tok.decode(&run_length_ids(&c["ids"]));
            let length = got.chars().count() as u64;
            let chars: Vec<char> = got.chars().collect();
            let end: String = chars[chars.len().saturating_sub(16)..].iter().collect();
            let want_length = want["length"].as_u64().expect("length");
            let want_end = want["end"].as_str().expect("end");
            if length != want_length || end != want_end {
                ok = false;
                fail(format!(
                    "{name} decoded: length {length}, end {end:?}; want {want_length}, {want_end:?}"
                ));
            } else {
                decoded = "decoded text identical (length and end)".to_string();
            }
        }
        let examined = examined.unwrap_or(0);
        eprintln!(
            "{family}/{source}: long case {name} {}: {} bytes; 6 encodes (both add_special, encode and fragment paths) in {encoded:?}; {decoded}; split pattern bytes examined by one encode: {examined} ({:.2} × the text)",
            if ok { "identical" } else { "DIFFERS" },
            text.len(),
            examined as f64 / text.len() as f64
        );
    }
}

macro_rules! fixture_tests {
    ($($name:ident: $family:literal, $source:literal;)*) => {
        $(
            #[test]
            fn $name() {
                check($family, $source);
            }
        )*
    };
}

fixture_tests! {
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
    tiny_gguf: "tiny", "gguf";
    tiny_hf: "tiny", "hf";
    llamacpp_llama_bpe_gguf: "llamacpp_llama_bpe", "gguf";
    llamacpp_qwen2_gguf: "llamacpp_qwen2", "gguf";
    llamacpp_llama_spm_gguf: "llamacpp_llama_spm", "gguf";
    llamacpp_phi_3_gguf: "llamacpp_phi_3", "gguf";
}

/// Every definition of `polyps/` has the tokenizer component the test data gives it, so the lists the fixtures
/// test can't drift from the definitions (testing-strategy.md §3.14). Every fixture family has a
/// definition in the test data.
#[test]
fn definitions_match_the_test_data() {
    let c = components();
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
        let bytes = std::fs::read(path).expect("read");
        let outcome = Polyp::parse(&bytes);
        let polyp = outcome
            .polyp
            .unwrap_or_else(|| panic!("{name}: {:?}", outcome.diagnostics.items));
        let got = &polyp
            .definition()
            .pipeline
            .components
            .as_ref()
            .unwrap_or_else(|| panic!("{name} has no components"))
            .tokenizer;
        let entry = &c["definitions"][name];
        assert!(
            !entry.is_null(),
            "{name} is not in tokenizer_components.json"
        );
        let want = parse_tokenizer_component(&serde_json::to_vec(entry).expect("JSON"))
            .unwrap_or_else(|d| panic!("{name}: {d:?}"));
        assert_eq!(
            got, &want,
            "{name}: its tokenizer component differs from the test data"
        );
        eprintln!(
            "{}: tokenizer component equals the test data",
            path.display()
        );
    }
    let dir = repo().join("fixtures/small/tokenizer");
    for e in std::fs::read_dir(&dir).expect("fixtures") {
        let p = e.expect("entry").path();
        let family = p.file_name().and_then(|n| n.to_str()).expect("family");
        for source in ["gguf", "hf"] {
            if p.join(format!("{source}.json")).exists() {
                let _ = component_for(family, source);
            }
        }
    }
    // Mistral v0.3's sources load through different definitions (polyp-format.md §9.6).
    assert_eq!(definition_for(&c, "mistral_v03", "gguf"), "llama.polyp");
    assert_eq!(definition_for(&c, "mistral_v03", "hf"), "mistral.polyp");
}
