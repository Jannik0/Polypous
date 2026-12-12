//! Reference tests of the bounded splitter (`docs/specs/pipelines.md` §2.9, "Split patterns"):
//! its pieces equal fancy-regex 0.17.0's (`tokenizers`' engine) for M3's patterns with the
//! construct, and `regex-automata`'s meta regex for patterns without it, on the tokenizer corpus
//! (testing-strategy.md §3.14) and on seeded random strings; the scan budget's measurements; the
//! long-whitespace expectation.
//!
//! A unit test module (the splitter is crate-internal). The numbers (bytes examined per byte of
//! text, times) are printed; `cargo test --release -p polypous-pipelines -- --nocapture split`
//! gives the ones the PR reports.

#![allow(clippy::unwrap_used, clippy::expect_used)] // Test code: a panic is a test failure.

use std::time::{Duration, Instant};

use polypous_polyp::split_pattern::SplitPattern;

use super::{Splitter, budget_for, take_examined, with_budget};

const LLAMA3: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const QWEN2: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
/// `tokenizers`' GPT-2 `ByteLevel` pattern.
const GPT2: &str = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";
const CONSTRUCT_PATTERNS: [(&str, &str); 3] = [
    ("Llama 3", LLAMA3),
    ("Qwen2.5", QWEN2),
    ("GPT-2 ByteLevel", GPT2),
];

/// Seeded random strings per pattern (§2.9: at least 20,000).
const RANDOM_STRINGS: usize = 20_000;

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
        (self.next() % n as u64) as usize
    }

    /// Up to 40 characters from ASCII and Unicode white space, letters with and without accents,
    /// digits of several scripts, apostrophes, `s` and punctuation (§2.9).
    fn string(&mut self) -> String {
        const CHARS: &[char] = &[
            ' ', ' ', ' ', '\t', '\n', '\r', '\u{b}', '\u{c}', '\u{a0}', '\u{3000}', '\u{2028}',
            '\u{2009}', '\u{85}', 'a', 'b', 'Z', 's', 'S', 't', 'T', 'l', 'L', 'é', 'Ä', 'ß', 'ж',
            'λ', '中', '1', '7', '0', '٣', '४', '７', '\'', '\'', '’', '.', ',', '!', '-', '?',
            '😀', '_', '\u{301}', '\u{0}',
        ];
        let n = self.below(41);
        (0..n).map(|_| CHARS[self.below(CHARS.len())]).collect()
    }
}

fn splitter(pattern: &str) -> Splitter {
    Splitter::new(
        &SplitPattern::compile(pattern).expect("compiles"),
        "a test".into(),
    )
    .expect("builds")
}

/// The pieces of `Isolated` splitting from a list of match ranges.
fn isolated(text: &str, matches: impl IntoIterator<Item = (usize, usize)>) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut prev = 0;
    for (s, e) in matches {
        if s > prev {
            out.push((prev, s));
        }
        out.push((s, e));
        prev = e;
    }
    if prev < text.len() {
        out.push((prev, text.len()));
    }
    out
}

/// The splitter's pieces and the bytes it examined.
fn ours(s: &Splitter, text: &str) -> (Vec<(usize, usize)>, u64) {
    take_examined();
    let pieces = with_budget(text.len(), || s.split(text)).expect("splits");
    (
        pieces.into_iter().map(|(a, b, _)| (a, b)).collect(),
        take_examined(),
    )
}

fn corpus() -> Vec<String> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/small/tokenizer/corpus.json");
    let text = std::fs::read_to_string(&path).expect("the corpus");
    let v: serde_json::Value = serde_json::from_str(&text).expect("JSON");
    v["cases"]
        .as_array()
        .expect("cases")
        .iter()
        .map(|c| c["text"].as_str().expect("text").to_string())
        .collect()
}

/// Bytes examined per byte of text: the largest ratio and the total.
#[derive(Default)]
struct Ratio {
    max: f64,
    examined: u64,
    bytes: u64,
}

impl Ratio {
    fn add(&mut self, examined: u64, len: usize) {
        if len > 0 {
            self.max = self.max.max(examined as f64 / len as f64);
        }
        self.examined += examined;
        self.bytes += len as u64;
    }

    fn total(&self) -> f64 {
        self.examined as f64 / self.bytes.max(1) as f64
    }
}

#[test]
fn construct_patterns_equal_fancy_regex() {
    let corpus = corpus();
    assert_eq!(corpus.len(), 105);
    for (name, pattern) in CONSTRUCT_PATTERNS {
        let s = splitter(pattern);
        let reference = fancy_regex::Regex::new(pattern).expect("fancy-regex compiles");
        let mut rng = Rng(0x5eed_5917_0000_0001);
        let (mut corpus_ratio, mut random_ratio) = (Ratio::default(), Ratio::default());
        let (mut compared, mut reference_errors) = (0, 0);
        let start = Instant::now();
        let texts = corpus
            .iter()
            .cloned()
            .map(|t| (true, t))
            .chain((0..RANDOM_STRINGS).map(|_| (false, rng.string())));
        for (from_corpus, text) in texts {
            let want: Result<Vec<(usize, usize)>, _> = reference
                .find_iter(&text)
                .map(|m| m.map(|m| (m.start(), m.end())))
                .collect();
            let Ok(want) = want else {
                // Only where fancy-regex reports no error (§2.9).
                reference_errors += 1;
                continue;
            };
            let (got, examined) = ours(&s, &text);
            assert_eq!(got, isolated(&text, want), "{name} on {text:?}");
            compared += 1;
            if from_corpus {
                corpus_ratio.add(examined, text.len());
            } else {
                random_ratio.add(examined, text.len());
            }
        }
        eprintln!(
            "{name}: pieces equal fancy-regex's on {compared} texts (105 corpus cases, {RANDOM_STRINGS} random strings; {reference_errors} reference errors) in {:?}; bytes examined per byte: corpus at most {:.2} (total {:.2}), random at most {:.2} (total {:.2})",
            start.elapsed(),
            corpus_ratio.max,
            corpus_ratio.total(),
            random_ratio.max,
            random_ratio.total()
        );
        assert_eq!(reference_errors, 0);
    }
}

#[test]
fn ordinary_patterns_equal_the_meta_regex() {
    let without = |p: &str| p.replace(r"|\s+(?!\S)", "");
    let patterns = [
        without(LLAMA3),
        without(QWEN2),
        without(GPT2),
        // Case-insensitive groups, Unicode classes, counted repetitions, anchors, nested groups.
        r"(?i:ab|s+t)|\p{Greek}+|\p{N}{2,4}|^\s+|\s+$|((a|b)(c|s))+|[^\s\p{L}]+|\S".to_string(),
        r"(?m)^[\p{L}']+$|(?i:é+|ß)|\p{Han}|(?:\d|\p{Nd}){1,3}|[\s&&[^\n]]+|\n|.".to_string(),
        r"\A\s+|\s\z|(?s:.)".to_string(),
        r"(?U)\w+|\W+?".to_string(),
    ];
    let corpus = corpus();
    for pattern in &patterns {
        let s = splitter(pattern);
        let reference = regex_automata::meta::Regex::new(pattern).expect("compiles");
        let mut rng = Rng(0x5eed_5917_0000_0002);
        let mut ratio = Ratio::default();
        let texts = corpus
            .iter()
            .cloned()
            .chain((0..RANDOM_STRINGS).map(|_| rng.string()));
        let mut n = 0;
        for text in texts {
            let want = reference
                .find_iter(text.as_bytes())
                .map(|m| (m.start(), m.end()));
            let (got, examined) = ours(&s, &text);
            assert_eq!(got, isolated(&text, want), "{pattern} on {text:?}");
            ratio.add(examined, text.len());
            n += 1;
        }
        eprintln!(
            "{pattern}: pieces equal the meta regex's on {n} texts; bytes examined per byte at most {:.2} (total {:.2})",
            ratio.max,
            ratio.total()
        );
    }
}

/// §2.3.9's adversarial inputs, 4 MiB each.
fn long_inputs() -> Vec<(&'static str, String)> {
    let mib4 = 4 << 20;
    let fill = |unit: &str| unit.repeat(mib4 / unit.len());
    vec![
        ("spaces", fill(" ")),
        ("\" \\n\\t\" runs", fill(" \n\t")),
        ("\"a \"", fill("a ")),
        ("\"  a\"", fill("  a")),
        ("digits", fill("0123456789")),
        ("punctuation", fill(".,;!?-")),
        ("U+3000", fill("\u{3000}")),
        ("\"é \"", fill("é ")),
    ]
}

#[test]
fn m3_patterns_stay_below_ten_times_the_text() {
    let inputs = long_inputs();
    for (name, pattern) in CONSTRUCT_PATTERNS {
        let s = splitter(pattern);
        let mut worst = (0.0f64, Duration::ZERO);
        for (what, text) in &inputs {
            let start = Instant::now();
            let (pieces, examined) = ours(&s, text);
            let elapsed = start.elapsed();
            let ratio = examined as f64 / text.len() as f64;
            assert!(
                ratio < 10.0,
                "{name} on 4 MiB of {what}: {ratio:.2} × the text"
            );
            assert!(examined <= budget_for(text.len()));
            assert_eq!(pieces.last().map(|p| p.1), Some(text.len()));
            eprintln!(
                "{name} on 4 MiB of {what}: {ratio:.2} bytes examined per byte, {} pieces, {elapsed:?}",
                pieces.len()
            );
            worst = (worst.0.max(ratio), worst.1.max(elapsed));
        }
        eprintln!(
            "{name}: at most {:.2} × the text on 4 MiB inputs, at most {:?}",
            worst.0, worst.1
        );
    }
}

#[test]
fn the_quadratic_example_stops_at_the_budget() {
    let s = splitter(r".*[^A-Z]|[A-Z]");
    let text = "A".repeat(1 << 20);
    take_examined();
    let start = Instant::now();
    let r = with_budget(text.len(), || s.split(&text));
    let elapsed = start.elapsed();
    let examined = take_examined();
    assert!(matches!(r, Err(super::SplitError::Budget { .. })), "{r:?}");
    assert!(examined <= budget_for(text.len()));
    eprintln!(
        ".*[^A-Z]|[A-Z] on 1 MiB of A: stopped at the budget after {examined} bytes examined ({:.1} × the text) in {elapsed:?}",
        examined as f64 / text.len() as f64
    );
}

#[test]
fn long_white_space_splits_into_three_pieces() {
    let text = format!("{}x yz", " ".repeat(1_000_000));
    for (name, pattern) in CONSTRUCT_PATTERNS {
        let s = splitter(pattern);
        let start = Instant::now();
        let (pieces, examined) = ours(&s, &text);
        let elapsed = start.elapsed();
        assert_eq!(
            pieces,
            vec![(0, 999_999), (999_999, 1_000_001), (1_000_001, 1_000_004)],
            "{name}"
        );
        eprintln!(
            "{name}: 1,000,000 spaces then `x yz`: 3 pieces, {:.2} bytes examined per byte, {elapsed:?}",
            examined as f64 / text.len() as f64
        );
    }
}
