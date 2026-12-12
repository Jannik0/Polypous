//! Split patterns (`docs/specs/pipelines.md` §2.3.9): the language of the pre-tokenizer patterns
//! of a definition (§2.3.8) and of `tokenizer.json`'s `Split` pre-tokenizers (§2.3.2), and their
//! compile limits.
//!
//! [`SplitPattern::compile`] checks a pattern against the language and compiles each of its parts
//! into a forward and a reverse Thompson NFA of `regex-automata` within the limits. Definition
//! validation calls it for every `pre_tokenizers` pattern (polyp-format.md §3.3, §11.2), and
//! `polypous-pipelines` builds its lazy DFAs and runs its bounded search on the result, so the
//! language and the limits are defined once.
//!
//! **The language.** A pattern is a list of top-level alternatives. Each is either the construct
//! `\s+(?!\S)` (exactly these nine characters, at most once) or an ordinary alternative in the
//! syntax of the `regex` crate (`regex-syntax` 0.8, Unicode mode) without word-boundary assertions
//! that can't match the empty string. The consecutive ordinary alternatives before the construct
//! form one part, the construct a second and those after it a third.
//!
//! **How the top level is found.** `regex-syntax` can't parse `(?!`, so the construct's text is
//! replaced by `\s+(?:\S)` (same length, so byte offsets stay) and the result is parsed into an
//! AST: its top-level alternation gives the alternatives with their exact byte spans. Only an
//! occurrence whose span is exactly one top-level alternative is the construct; any other
//! occurrence (inside a class, a group, after an escaped backslash) is parsed as it is written,
//! and its `(?!` is a syntax error unless it is literal text (a class).
//!
//! **Choices of this implementation (not in the spec, owner-confirm in the PR):** a flag directive
//! outside a group (`(?i)` at the top level of an alternative) before the construct is rejected,
//! because a backtracking engine applies it to every later alternative, the construct included,
//! and the parts are compiled separately. A part that can match the empty string is reported as a
//! whole (the minimum length of the part is the minimum over its alternatives, so the check is
//! exact, but the message names the part, not the alternative).

use regex_automata::nfa::thompson::{self, NFA};
use regex_syntax::ast::{self, Ast};

/// The construct (§2.3.9): a run of white space that leaves its last character to the following
/// text unless the run reaches the end of the text.
pub const CONSTRUCT: &str = r"\s+(?!\S)";
/// What the construct is replaced by for parsing: the same length, valid `regex-syntax`.
const PLACEHOLDER: &str = r"\s+(?:\S)";
/// The largest Thompson NFA of a part, forward or reverse (`nfa_size_limit`), in bytes.
pub const MAX_NFA_BYTES: usize = 1 << 20;
/// The deepest syntax nesting of a pattern.
pub const MAX_NESTING: u32 = 64;
/// The cache of each lazy DFA, in bytes: cleared when full, never given up (§2.3.9).
pub const DFA_CACHE_BYTES: usize = 2 << 20;

/// Why a pattern is not a split pattern: the reason, without the pattern (callers name it).
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{0}")]
pub struct SplitPatternError(pub String);

/// A part of a compiled [`SplitPattern`].
#[derive(Debug, Clone)]
pub enum SplitPart {
    /// Consecutive ordinary alternatives, searched as one regex (the `regex` crate's
    /// leftmost-first semantics).
    Regex {
        /// The part's text: the pattern's bytes from its first alternative to its last.
        source: String,
        /// The forward NFA (for the end of the leftmost-first match).
        forward: NFA,
        /// The reverse NFA (for the start of the match, from its end).
        reverse: NFA,
    },
    /// The construct `\s+(?!\S)`.
    WhiteSpaceRun,
}

/// A pattern in the language of §2.3.9, compiled into its parts.
#[derive(Debug, Clone)]
pub struct SplitPattern {
    pattern: String,
    parts: Vec<SplitPart>,
}

fn err(m: impl Into<String>) -> SplitPatternError {
    SplitPatternError(m.into())
}

/// `regex-syntax`'s AST error without its multi-line rendering of the pattern.
fn ast_error(e: &ast::Error) -> SplitPatternError {
    err(format!("{} (at byte {})", e.kind(), e.span().start.offset))
}

/// The pattern with the construct's text replaced at `at`, parsed; the byte span of every
/// top-level alternative.
fn top_level(pattern: &str, at: &[usize]) -> Result<Vec<(usize, usize, bool)>, SplitPatternError> {
    let mut text = pattern.to_string();
    for &i in at {
        text.replace_range(i..i + CONSTRUCT.len(), PLACEHOLDER);
    }
    let parsed = ast::parse::ParserBuilder::new()
        .nest_limit(MAX_NESTING)
        .build()
        .parse(&text)
        .map_err(|e| ast_error(&e))?;
    let branches: Vec<&Ast> = match &parsed {
        Ast::Alternation(a) => a.asts.iter().collect(),
        other => vec![other],
    };
    Ok(branches
        .into_iter()
        .map(|b| {
            let s = b.span();
            // A flag directive outside a group at the top level of this alternative.
            let flags = match b {
                Ast::Flags(_) => true,
                Ast::Concat(c) => c.asts.iter().any(|a| matches!(a, Ast::Flags(_))),
                _ => false,
            };
            (s.start.offset, s.end.offset, flags)
        })
        .collect())
}

impl SplitPattern {
    /// Checks `pattern` against the language of §2.3.9 and compiles its parts within the limits
    /// (NFAs of at most [`MAX_NFA_BYTES`], nesting at most [`MAX_NESTING`]).
    ///
    /// # Errors
    ///
    /// [`SplitPatternError`] with the reason: a syntax error (lookaround and backreferences among
    /// them), the construct twice, a word-boundary assertion, a part that can match the empty
    /// string, a flag directive before the construct, or a limit.
    pub fn compile(pattern: &str) -> Result<SplitPattern, SplitPatternError> {
        if pattern.is_empty() {
            return Err(err("the pattern is empty"));
        }
        let occurrences: Vec<usize> = pattern.match_indices(CONSTRUCT).map(|(i, _)| i).collect();
        let is_branch = |branches: &[(usize, usize, bool)], i: usize| {
            branches
                .iter()
                .any(|&(s, e, _)| s == i && e == i + CONSTRUCT.len())
        };
        // First with every occurrence replaced; then, if some occurrence isn't a whole top-level
        // alternative, with only those that are (the others are parsed as written).
        let mut constructs = occurrences.clone();
        let mut branches = match top_level(pattern, &constructs) {
            Ok(b) => b,
            Err(e) if occurrences.is_empty() => return Err(e),
            Err(_) => {
                constructs.clear();
                top_level(pattern, &constructs)?
            }
        };
        let kept: Vec<usize> = constructs
            .iter()
            .copied()
            .filter(|&i| is_branch(&branches, i))
            .collect();
        if kept != constructs {
            branches = top_level(pattern, &kept)?;
            if kept.iter().any(|&i| !is_branch(&branches, i)) {
                return Err(err(format!(
                    "the construct `{CONSTRUCT}` must be a whole top-level alternative"
                )));
            }
            constructs = kept;
        }
        if constructs.len() > 1 {
            return Err(err(format!(
                "the construct `{CONSTRUCT}` may appear at most once"
            )));
        }
        let construct = constructs.first().copied();
        if let Some(c) = construct
            && branches.iter().any(|&(s, _, flags)| s < c && flags)
        {
            return Err(err(format!(
                "a flag directive outside a group may not come before the construct `{CONSTRUCT}` (put the flags in a group, `(?i:…)`)"
            )));
        }
        // Group the ordinary alternatives around the construct into parts.
        let mut spans: Vec<Option<(usize, usize)>> = Vec::new();
        let mut current: Option<(usize, usize)> = None;
        for &(s, e, _) in &branches {
            if Some(s) == construct {
                spans.extend(current.take().map(Some));
                spans.push(None);
            } else {
                current = Some(current.map_or((s, e), |(cs, _)| (cs, e)));
            }
        }
        spans.extend(current.take().map(Some));
        let mut parts = Vec::with_capacity(spans.len());
        for span in spans {
            match span {
                None => parts.push(SplitPart::WhiteSpaceRun),
                Some((s, e)) => parts.push(compile_part(pattern.get(s..e).ok_or_else(|| {
                    err("an alternative's span is not on a character boundary")
                })?)?),
            }
        }
        Ok(SplitPattern {
            pattern: pattern.to_string(),
            parts,
        })
    }

    /// The pattern's text.
    pub fn pattern(&self) -> &str {
        &self.pattern
    }

    /// The parts, in pattern order: at most one [`SplitPart::WhiteSpaceRun`], with at most one
    /// [`SplitPart::Regex`] on each side of it.
    pub fn parts(&self) -> &[SplitPart] {
        &self.parts
    }
}

/// One part of ordinary alternatives: parsed (nesting, Unicode, UTF-8), checked (no word
/// boundary, no empty match) and compiled forward and reverse within [`MAX_NFA_BYTES`].
fn compile_part(source: &str) -> Result<SplitPart, SplitPatternError> {
    let hir = regex_syntax::ParserBuilder::new()
        .nest_limit(MAX_NESTING)
        .unicode(true)
        .utf8(true)
        .build()
        .parse(source)
        .map_err(|e| match e {
            regex_syntax::Error::Parse(e) => ast_error(&e),
            regex_syntax::Error::Translate(e) => err(format!(
                "{} (at byte {} of `{source}`)",
                e.kind(),
                e.span().start.offset
            )),
            other => err(other.to_string()),
        })?;
    let props = hir.properties();
    if props.look_set().contains_word() {
        return Err(err(format!(
            "`{source}` has a word-boundary assertion (\\b, \\B or a variant), which the splitter can't run"
        )));
    }
    if props.minimum_len() == Some(0) {
        return Err(err(format!(
            "an alternative of `{source}` can match the empty string"
        )));
    }
    let build = |reverse: bool| {
        thompson::Compiler::new()
            .configure(
                thompson::Config::new()
                    .nfa_size_limit(Some(MAX_NFA_BYTES))
                    // The lazy DFAs report no capture groups.
                    .which_captures(thompson::WhichCaptures::None)
                    .reverse(reverse),
            )
            .build_from_hir(&hir)
            .map_err(|e| {
                err(format!(
                    "`{source}` can't be compiled within the limits ({} NFA of at most {MAX_NFA_BYTES} bytes): {e}",
                    if reverse { "reverse" } else { "forward" }
                ))
            })
    };
    Ok(SplitPart::Regex {
        source: source.to_string(),
        forward: build(false)?,
        reverse: build(true)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const LLAMA3: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

    fn sources(p: &SplitPattern) -> Vec<Option<&str>> {
        p.parts()
            .iter()
            .map(|p| match p {
                SplitPart::Regex { source, .. } => Some(source.as_str()),
                SplitPart::WhiteSpaceRun => None,
            })
            .collect()
    }

    fn reason(pattern: &str) -> String {
        match SplitPattern::compile(pattern) {
            Ok(_) => panic!("{pattern} compiled"),
            Err(e) => e.0,
        }
    }

    #[test]
    fn llama3_has_three_parts() {
        let p = SplitPattern::compile(LLAMA3).expect("compiles");
        assert_eq!(
            sources(&p),
            vec![
                Some(
                    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+"
                ),
                None,
                Some(r"\s+"),
            ]
        );
        for part in p.parts() {
            if let SplitPart::Regex {
                forward, reverse, ..
            } = part
            {
                assert!(forward.memory_usage() < MAX_NFA_BYTES);
                assert!(reverse.memory_usage() < MAX_NFA_BYTES);
            }
        }
    }

    #[test]
    fn parts_around_the_construct() {
        let p = SplitPattern::compile(r"\s+(?!\S)").expect("compiles");
        assert_eq!(sources(&p), vec![None]);
        let p = SplitPattern::compile(r"\s+(?!\S)|a|b").expect("compiles");
        assert_eq!(sources(&p), vec![None, Some("a|b")]);
        let p = SplitPattern::compile(r"a|(b|c)|\s+(?!\S)").expect("compiles");
        assert_eq!(sources(&p), vec![Some("a|(b|c)"), None]);
        let p = SplitPattern::compile(r"a|b").expect("compiles");
        assert_eq!(sources(&p), vec![Some("a|b")]);
    }

    #[test]
    fn the_construct_only_as_a_whole_top_level_alternative() {
        // Literal text in a class: an ordinary pattern.
        let p = SplitPattern::compile(r"[\s+(?!\S)]").expect("a class");
        assert_eq!(sources(&p), vec![Some(r"[\s+(?!\S)]")]);
        for bad in [
            r"(\s+(?!\S))",
            r"a\s+(?!\S)",
            r"\s+(?!\S)b|c",
            r"\\s+(?!\S)",
            r"(?!x)a",
            r"(?<=a)b",
            r"\s+(?!\s)",
        ] {
            assert!(
                reason(bad).contains("look-around"),
                "{bad}: {}",
                reason(bad)
            );
        }
        assert!(reason(r"\s+(?!\S)|a|\s+(?!\S)").contains("at most once"));
    }

    #[test]
    fn rejects_what_the_language_excludes() {
        assert!(reason("").contains("empty"));
        assert!(reason(r"(a)\1").contains("backreferences"));
        assert!(reason(r"\bfoo").contains("word-boundary"));
        assert!(reason(r"a|\B").contains("word-boundary"));
        assert!(reason(r"a|\b{start}x").contains("word-boundary"));
        assert!(reason(r"a|b*").contains("empty string"));
        assert!(reason(r"a||b").contains("empty string"));
        assert!(reason(r"a|").contains("empty string"));
        assert!(reason(r"|\s+(?!\S)").contains("empty string"));
        assert!(reason(r"^").contains("empty string"));
        assert!(reason(r"(?-u:\xFF)").contains("invalid UTF-8"));
        assert!(reason(r"(?i)a|\s+(?!\S)").contains("flag directive"));
        assert!(reason(r"a(?-u)b|\s+(?!\S)|c").contains("flag directive"));
        // After the construct, a directive only reaches the alternatives of its own part.
        SplitPattern::compile(r"\s+(?!\S)|(?i)a|b").expect("compiles");
        // In a pattern without the construct, the whole pattern is one part.
        SplitPattern::compile(r"(?i)a|b").expect("compiles");
        // A pattern that never matches can't match the empty string.
        SplitPattern::compile(r"[^\s\S]").expect("compiles");
    }

    #[test]
    fn nesting_and_size_limits() {
        let deep = format!("{}a{}", "(".repeat(70), ")".repeat(70));
        assert!(reason(&deep).contains("nest"), "{}", reason(&deep));
        let ok = format!("{}a{}", "(".repeat(30), ")".repeat(30));
        SplitPattern::compile(&ok).expect("compiles");
        // `\w{100}` repeated is far over 1 MiB of NFA.
        assert!(
            reason(r"\w{1000}").contains("limits"),
            "{}",
            reason(r"\w{1000}")
        );
    }

    #[test]
    fn rust_white_space_is_the_regex_crates() {
        // The construct's `\s` (pipelines.md §2.3.9) is checked with `char::is_whitespace` by the
        // splitter; both are Unicode's White_Space.
        let re = regex_automata::meta::Regex::new(r"\A\s\z").expect("regex");
        for c in (0..=0x10FFFF).filter_map(char::from_u32) {
            let mut b = [0; 4];
            let s = c.encode_utf8(&mut b);
            assert_eq!(re.is_match(s.as_bytes()), c.is_whitespace(), "{c:?}");
        }
    }
}
