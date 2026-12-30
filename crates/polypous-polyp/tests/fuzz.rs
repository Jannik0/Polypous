//! Fuzz-style robustness tests (docs/testing-strategy.md §1, "Fuzz / robustness"): malformed
//! `.polyp` files and expressions must give diagnostics, never a panic, a hang or an unbounded
//! allocation (polyp-format.md §3.3, §5.7, §14).
//!
//! Deterministic (fixed seeds, own PRNG). The short loops run in CI; the long ones are
//! `#[ignore]`: `cargo test --release -p polypous-polyp --test fuzz -- --ignored`.

#![allow(clippy::unwrap_used, clippy::expect_used)] // Test code: a panic is a test failure.

mod common;

use std::sync::Arc;

use common::*;
use polypous_polyp::expr::{self, AtName, Env, ExprError, ModelQuery, Scope, Type, Val};
use polypous_polyp::polyp::{CheckOptions, Mode, Polyp};
use polypous_polyp::source::{ModelSource, SourceFormat};
use serde_json::{Value, json};

const SEED_BYTES: u64 = 0x5eed_0f00_d5ee_d001;
const SEED_TREE: u64 = 0x5eed_7a3e_0000_0002;
const SEED_EXPR: u64 = 0x5eed_e4b1_0000_0003;
const SEED_PATTERN: u64 = 0x5eed_5917_0000_0004;

/// SplitMix64.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }

    fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.below(items.len())]
    }
}

fn seeds() -> Vec<String> {
    let mut seeds = vec![def().to_string(), text_def().to_string()];
    for (_, bytes) in polypous_polyp::builtins::BUILTINS {
        seeds.push(String::from_utf8(bytes.to_vec()).unwrap());
    }
    seeds
}

const FRAGMENTS: &[&str] = &[
    "${",
    "}",
    "$",
    "$$",
    "{i}",
    "${i}",
    "${hidden}",
    "${@load.index_dtype}",
    "\"",
    "\\",
    ",",
    ":",
    "[",
    "]",
    "{",
    "null",
    "true",
    "-1",
    "1e400",
    "99999999999999999999",
    "0.5",
    "\"_comment\"",
    "${1/0}",
    "${hidden // 0}",
    "${'x' * 2}",
    "${min()}",
    "${tensor_dim('w', 9)}",
    "${2 ** 63}",
    "when",
    "else",
    "expand",
    "${n_layers}",
    "\\s+(?!\\S)",
    "(?!",
    "|",
    "(?i)",
    "[^\\p{L}",
    "string[]",
    "\"type\": \"string[]\"",
    "${cycle_mismatch(layer_types, 'a', 'b')}",
    "${layer_types}",
    "${layer_types[0]}",
    "${len(layer_types)}",
];

fn mutate_bytes(rng: &mut Rng, text: &str) -> Vec<u8> {
    let mut b = text.as_bytes().to_vec();
    for _ in 0..1 + rng.below(4) {
        if b.is_empty() {
            break;
        }
        let at = rng.below(b.len());
        match rng.below(5) {
            0 => b[at] = rng.next() as u8,
            1 => {
                b.remove(at);
            }
            2 => {
                let frag = rng.pick(FRAGMENTS).as_bytes().to_vec();
                b.splice(at..at, frag);
            }
            3 => b.truncate(at),
            _ => {
                let len = rng.below(16).min(b.len() - at);
                let chunk = b[at..at + len].to_vec();
                let to = rng.below(b.len());
                b.splice(to..to, chunk);
            }
        }
    }
    b
}

fn random_value(rng: &mut Rng, depth: usize) -> Value {
    match rng.below(if depth > 3 { 6 } else { 9 }) {
        0 => Value::Null,
        1 => json!(rng.below(2) == 0),
        2 => json!(rng.next() as i64 >> rng.below(64)),
        3 => json!((rng.next() as f64) / 1e10 - 1e8),
        4 | 5 => json!(rng.pick(FRAGMENTS).to_string() + rng.pick(FRAGMENTS)),
        6 => Value::Array(
            (0..rng.below(4))
                .map(|_| random_value(rng, depth + 1))
                .collect(),
        ),
        7 => {
            let keys = [
                "when",
                "else",
                "expand",
                "name",
                "id",
                "op",
                "inputs",
                "params",
                "shape",
                "kind",
                "_comment",
                "meta",
                "pre_tokenizers",
                "pattern",
                "ignore_merges",
                "add_bos",
                "add_eos",
                "template",
            ];
            Value::Object(
                (0..rng.below(4))
                    .map(|_| (rng.pick(&keys).to_string(), random_value(rng, depth + 1)))
                    .collect(),
            )
        }
        _ => json!(format!(
            "${{{}}}",
            rng.pick(&[
                "hidden",
                "hidden * 2",
                "i",
                "source()",
                "@tokenizer.vocab_size",
                "x[0]"
            ])
        )),
    }
}

/// Every pointer of a value.
fn pointers(v: &Value, base: String, out: &mut Vec<String>) {
    out.push(base.clone());
    match v {
        Value::Array(a) => a
            .iter()
            .enumerate()
            .for_each(|(i, x)| pointers(x, format!("{base}/{i}"), out)),
        Value::Object(m) => m.iter().for_each(|(k, x)| {
            pointers(
                x,
                format!("{base}/{}", k.replace('~', "~0").replace('/', "~1")),
                out,
            )
        }),
        _ => {}
    }
}

fn mutate_tree(rng: &mut Rng, v: &Value) -> Value {
    let mut v = v.clone();
    for _ in 0..1 + rng.below(3) {
        let mut ps = Vec::new();
        pointers(&v, String::new(), &mut ps);
        let p = rng.pick(&ps).clone();
        if p.is_empty() {
            continue;
        }
        if rng.below(4) == 0 {
            if let Some((parent, last)) = p.rsplit_once('/') {
                match v.pointer_mut(parent) {
                    Some(Value::Object(m)) => {
                        m.remove(&last.replace("~1", "/").replace("~0", "~"));
                    }
                    Some(Value::Array(a)) => {
                        if let Ok(i) = last.parse::<usize>()
                            && i < a.len()
                        {
                            a.remove(i);
                        }
                    }
                    _ => {}
                }
            }
        } else if let Some(slot) = v.pointer_mut(&p) {
            *slot = random_value(rng, 0);
        }
    }
    v
}

/// Validates statically and, if valid, against the tiny model; must not panic.
fn exercise(bytes: &[u8], source: &ModelSource) {
    let outcome = Polyp::parse(bytes);
    if let Some(p) = outcome.polyp {
        let load = Default::default();
        let _ = p.check_model(
            source,
            &CheckOptions {
                load: &load,
                mode: Mode::Validate,
                components: None,
                on_stage: None,
            },
        );
        let _ = p.check_model(
            source,
            &CheckOptions {
                load: &load,
                mode: Mode::Load,
                components: None,
                on_stage: None,
            },
        );
    }
}

fn byte_fuzz(iterations: usize) {
    let source = ModelSource::open(&tiny_hf("fuzz-bytes"), SourceFormat::Auto).unwrap();
    let mut rng = Rng(SEED_BYTES);
    let seeds = seeds();
    // Every prefix of the minimal definition.
    let first = seeds[0].as_bytes();
    for n in 0..first.len() {
        exercise(&first[..n], &source);
    }
    for _ in 0..iterations {
        let seed = rng.pick(&seeds).clone();
        exercise(&mutate_bytes(&mut rng, &seed), &source);
    }
}

fn tree_fuzz(iterations: usize) {
    let tiny = ModelSource::open(&tiny_hf("fuzz-tree"), SourceFormat::Auto).unwrap();
    let lm = ModelSource::open(&tiny_lm("fuzz-tree-lm"), SourceFormat::Auto).unwrap();
    let mut rng = Rng(SEED_TREE);
    let values = [def(), text_def()];
    for k in 0..iterations {
        let v = mutate_tree(&mut rng, &values[k % 2]);
        exercise(
            v.to_string().as_bytes(),
            if k % 2 == 0 { &tiny } else { &lm },
        );
    }
}

struct FuzzModel;

impl ModelQuery for FuzzModel {
    fn source(&self) -> &'static str {
        "hf"
    }
    fn has_meta(&self, key: &str) -> bool {
        key.len().is_multiple_of(2)
    }
    fn has_tensor(&self, name: &str) -> bool {
        name == "w"
    }
    fn tensor_shape(&self, name: &str) -> Option<Vec<u64>> {
        (name == "w").then(|| vec![4, u64::MAX])
    }
}

struct FuzzEnv;

impl Env for FuzzEnv {
    fn name(&self, name: &str) -> Option<Val> {
        Some(match name {
            "a" => Val::Int(i64::MAX),
            "b" => Val::Int(-3),
            "f" => Val::Float(1e308),
            "s" => Val::Str(Arc::from("x".repeat(40_000))),
            "arr" => Val::IntArr(Arc::from(vec![i64::MAX; 65_536])),
            "farr" => Val::FloatArr(Arc::from(vec![f64::MAX; 65_536])),
            // The largest string[]: 65,536 elements, 1 MiB of string bytes.
            "sarr" => {
                static SARR: std::sync::OnceLock<Arc<[Arc<str>]>> = std::sync::OnceLock::new();
                Val::StrArr(
                    SARR.get_or_init(|| (0..65_536).map(|_| Arc::from("x".repeat(16))).collect())
                        .clone(),
                )
            }
            "t" => Val::Bool(true),
            "i" => Val::Int(7),
            _ => return None,
        })
    }
    fn at(&self, name: AtName) -> Result<Val, ExprError> {
        Ok(match name {
            AtName::TokenizerVocabSize => Val::Int(5),
            _ => Val::Str(Arc::from("i64")),
        })
    }
    fn model(&self) -> Option<&dyn ModelQuery> {
        Some(&FuzzModel)
    }
}

const EXPR_TOKENS: &[&str] = &[
    "a",
    "b",
    "f",
    "s",
    "arr",
    "farr",
    "sarr",
    "t",
    "i",
    "nope",
    "@load.index_dtype",
    "@tokenizer.vocab_size",
    "@x.y",
    "0",
    "1",
    "9223372036854775807",
    "2.5",
    "1e308",
    "'q'",
    "'a\\'b'",
    "true",
    "false",
    "(",
    ")",
    "[",
    "]",
    ",",
    "+",
    "-",
    "*",
    "/",
    "//",
    "%",
    "**",
    "==",
    "!=",
    "<",
    "<=",
    ">",
    ">=",
    "&&",
    "||",
    "!",
    "?",
    ":",
    "min(",
    "max(",
    "sum(",
    "len(",
    "abs(",
    "floor(",
    "ceil(",
    "round(",
    "int(",
    "float(",
    "sqrt(",
    "source(",
    "has_meta(",
    "has_tensor(",
    "tensor_dim(",
    "cycle_mismatch(",
    "'w'",
    "'xxxxxxxxxxxxxxxx'",
    " ",
    "\t",
    "$",
    "\u{1}",
    "é",
];

/// A syntactically valid expression of random shape (types are random, so many don't check).
fn gen_expr(rng: &mut Rng, depth: usize, budget: &mut usize) -> String {
    let leaf = |rng: &mut Rng| -> String {
        rng.pick(&[
            "a",
            "b",
            "f",
            "s",
            "arr",
            "farr",
            "sarr",
            "t",
            "i",
            "0",
            "1",
            "-1",
            "2.5",
            "1e308",
            "'q'",
            "'xxxxxxxxxxxxxxxx'",
            "true",
            "9223372036854775807",
            "@load.index_dtype",
            "@tokenizer.vocab_size",
            "source()",
        ])
        .to_string()
    };
    if depth > 70 || *budget == 0 || rng.below(3) == 0 {
        return leaf(rng);
    }
    *budget -= 1;
    match rng.below(7) {
        0 | 1 => {
            let op = rng.pick(&[
                "+", "-", "*", "/", "//", "%", "**", "==", "!=", "<", ">=", "&&", "||",
            ]);
            format!(
                "{} {op} {}",
                gen_expr(rng, depth + 1, budget),
                gen_expr(rng, depth + 1, budget)
            )
        }
        2 => format!("({})", gen_expr(rng, depth + 1, budget)),
        3 => format!(
            "{}{}",
            rng.pick(&["-", "!"]),
            gen_expr(rng, depth + 1, budget)
        ),
        4 => format!(
            "{} ? {} : {}",
            gen_expr(rng, depth + 1, budget),
            gen_expr(rng, depth + 1, budget),
            gen_expr(rng, depth + 1, budget)
        ),
        5 => format!(
            "{}[{}]",
            rng.pick(&["arr", "farr", "sarr", "a"]),
            gen_expr(rng, depth + 1, budget)
        ),
        _ => {
            let f = rng.pick(&[
                "min",
                "max",
                "sum",
                "len",
                "abs",
                "floor",
                "ceil",
                "round",
                "int",
                "float",
                "sqrt",
                "has_meta",
                "has_tensor",
                "tensor_dim",
                "cycle_mismatch",
                "nope",
            ]);
            // `cycle_mismatch` takes up to 17 arguments; also try 18 (one too many).
            let n = if *f == "cycle_mismatch" {
                rng.below(19)
            } else {
                rng.below(4)
            };
            let args: Vec<String> = (0..n).map(|_| gen_expr(rng, depth + 1, budget)).collect();
            format!("{f}({})", args.join(", "))
        }
    }
}

fn expr_fuzz(iterations: usize) {
    let mut rng = Rng(SEED_EXPR);
    let types = |n: &str| FuzzEnv.name(n).map(|v| v.ty());
    let scope = Scope {
        names: &types,
        has_i: true,
    };
    let mut parsed = 0usize;
    for k in 0..iterations {
        let src: String = if k % 5 == 4 {
            (0..rng.below(64))
                .map(|_| char::from(rng.next() as u8 % 128))
                .collect()
        } else if k % 2 == 0 {
            // Mostly small trees, sometimes long chains past the depth limit.
            let mut budget = if rng.below(10) == 0 { 90 } else { 12 };
            gen_expr(&mut rng, 0, &mut budget)
        } else {
            (0..1 + rng.below(24))
                .map(|_| *rng.pick(EXPR_TOKENS))
                .collect::<Vec<_>>()
                .join(if rng.below(2) == 0 { "" } else { " " })
        };
        let Ok(e) = expr::parse(&src) else { continue };
        parsed += 1;
        let checked = expr::check(&e, &src, &scope);
        // Evaluate also what didn't type-check: the evaluator must stay total.
        let r = expr::eval(&e, &src, &FuzzEnv);
        if let (Ok(t), Ok(v)) = (&checked, &r) {
            // A checked expression's value has its type (int converts to float in a conditional).
            assert!(
                v.ty() == *t || (*t == Type::Float && v.ty() == Type::Int),
                "{src}: {t} vs {v:?}"
            );
        }
    }
    assert!(
        parsed > iterations / 20,
        "the generator should produce parseable expressions ({parsed})"
    );
}

/// Pieces of split patterns (pipelines.md §2.3.9): the construct, lookaround, flags, classes,
/// repetitions, anchors, word boundaries, escapes and unbalanced brackets.
const PATTERN_PIECES: &[&str] = &[
    r"\s+(?!\S)",
    r"\s+",
    r"\s*[\r\n]+",
    r"(?i:'s|'t)",
    r"[^\r\n\p{L}\p{N}]?\p{L}+",
    r"\p{N}{1,3}",
    r" ?[^\s\p{L}\p{N}]+",
    "|",
    "(",
    ")",
    "(?:",
    "(?!",
    "(?=",
    "(?<=",
    "(?i)",
    "(?-u)",
    "(?x)",
    "[",
    "]",
    "[^",
    "\\",
    r"\b",
    r"\B",
    r"\1",
    "^",
    "$",
    "*",
    "+",
    "?",
    "{2,}",
    "{100}",
    "a",
    ".",
    r"\x{FF}",
    r"\p{Greek}",
    "#",
    " ",
    "é",
];

/// Random split patterns, alone and as a `pre_tokenizers` entry of a definition: a compile result
/// or a diagnostic, never a panic; whatever compiles has its parts around at most one construct.
fn pattern_fuzz(iterations: usize) {
    use polypous_polyp::split_pattern::{SplitPart, SplitPattern};
    let mut rng = Rng(SEED_PATTERN);
    let mut compiled = 0;
    for _ in 0..iterations {
        let pattern: String = (0..1 + rng.below(8))
            .map(|_| *rng.pick(PATTERN_PIECES))
            .collect();
        if let Ok(p) = SplitPattern::compile(&pattern) {
            compiled += 1;
            let runs = p
                .parts()
                .iter()
                .filter(|x| matches!(x, SplitPart::WhiteSpaceRun))
                .count();
            assert!(runs <= 1 && p.parts().len() <= 3, "{pattern}");
        }
        if rng.below(8) == 0 {
            let mut v = text_def();
            set(
                &mut v,
                "/pipeline/components/tokenizer",
                json!({"kind": "auto", "add_bos": true, "pre_tokenizers": {
                    "p": {"pattern": pattern, "ignore_merges": rng.below(2) == 0}
                }}),
            );
            let _ = Polyp::parse(v.to_string().as_bytes());
        }
    }
    assert!(
        compiled > iterations / 20,
        "the generator should produce valid patterns ({compiled})"
    );
}

#[test]
fn random_split_patterns_never_panic() {
    pattern_fuzz(5_000);
}

#[test]
fn malformed_files_never_panic() {
    byte_fuzz(3_000);
}

#[test]
fn mutated_definitions_never_panic() {
    tree_fuzz(2_000);
}

#[test]
fn random_expressions_never_panic() {
    expr_fuzz(50_000);
}

#[test]
#[ignore = "long fuzz run"]
fn long_fuzz() {
    byte_fuzz(200_000);
    tree_fuzz(100_000);
    expr_fuzz(2_000_000);
    pattern_fuzz(200_000);
}
