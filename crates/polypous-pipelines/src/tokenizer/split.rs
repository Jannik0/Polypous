//! The bounded splitter (`docs/specs/pipelines.md` §2.3.9): splits a text by a split pattern
//! (compiled by `polypous_polyp::split_pattern`, which defines the language and its limits) into
//! the pieces of `Isolated` splitting, on `regex-automata`'s lazy DFAs driven by this module's own
//! search loop, with the scan budget of §2.3.9. It never stops silently: it splits the whole text
//! or returns an error (register finding M3-9 is about `tokenizers` doing the opposite).
//!
//! **Search.** Each [`SplitPart::Regex`] part has a forward lazy DFA (leftmost-first) and a
//! reverse one (`MatchKind::All`, anchored at the match's end), as `regex-automata`'s own
//! `hybrid::regex` uses them: the forward DFA runs from the current position until it is dead or
//! the text ends and gives the end of the leftmost-first match; the reverse DFA runs back from that
//! end to the current position and gives the leftmost start. [`SplitPart::WhiteSpaceRun`] (the
//! construct `\s+(?!\S)`) scans white-space runs. A part's match is kept while the current
//! position is at most its start; a part without a match from some position has none later.
//!
//! **Why leftmost-first over the whole pattern comes out** (the equality with a backtracking
//! engine that §2.9 tests): a backtracking engine tries the start positions from left to right
//! and, at each, the top-level alternatives in order, taking the first that matches with its own
//! preferred match. So its match starts at the leftmost position `s` where any alternative
//! matches, which is the smallest of the parts' leftmost starts. At `s`, the alternatives of an
//! earlier part come first, so the earliest part with a match starting at `s` wins (ties go to
//! the earlier part). Within a part, the `regex` crate's leftmost-first semantics are defined as
//! that backtracking preference, so the part's match at `s` is the backtracking engine's. For the
//! construct, `\s+` first takes the maximal run `[s, r)`; `(?!\S)` holds at the end of the text or
//! before white space, so it succeeds at `r` only when `r` is the end of the text, and otherwise
//! after one step back, which needs a run of at least two characters; that is what
//! [`Splitter::run_from`] computes. A cached match stays the leftmost from any later position up
//! to its start because no match starts between them (it was the leftmost from an earlier
//! position).
//!
//! **Budget.** Every byte a DFA transition reads, and every byte the construct decodes, counts.
//! [`with_budget`] gives one encode (all its raw fragments) `32 × its text's bytes + 1 MiB`;
//! a split outside it (an empty encode while building) gets that budget for its own text.

use std::cell::Cell;
use std::sync::{Arc, Mutex};

use polypous_polyp::split_pattern::{DFA_CACHE_BYTES, SplitPart, SplitPattern};
use regex_automata::hybrid::dfa::{Cache, DFA};
use regex_automata::nfa::thompson::NFA;
use regex_automata::{Anchored, Input, MatchKind};
use tokenizers::tokenizer::pattern::Pattern;
use tokenizers::{
    DecoderWrapper, ModelWrapper, NormalizerWrapper, Offsets, PostProcessorWrapper,
    PreTokenizedString, PreTokenizer, SplitDelimiterBehavior, TokenizerImpl,
};

/// The `tokenizers` tokenizer Polypous builds: `tokenizers`' own parts with [`PreTok`] as the
/// pre-tokenizer.
pub(crate) type Tk =
    TokenizerImpl<ModelWrapper, NormalizerWrapper, PreTok, PostProcessorWrapper, DecoderWrapper>;

/// The scan budget's factor per byte of the text (§2.3.9).
pub(crate) const BUDGET_PER_BYTE: u64 = 32;
/// The scan budget's constant (§2.3.9).
pub(crate) const BUDGET_CONSTANT: u64 = 1 << 20;

/// The budget of a text of `len` bytes.
pub(crate) fn budget_for(len: usize) -> u64 {
    BUDGET_PER_BYTE
        .saturating_mul(len as u64)
        .saturating_add(BUDGET_CONSTANT)
}

/// The scan budget of one encode.
#[derive(Clone, Copy)]
struct Budget {
    /// The text's length in bytes.
    len: usize,
    /// The bytes it may still examine.
    left: u64,
}

thread_local! {
    /// The current encode's budget; `None` outside [`with_budget`].
    static BUDGET: Cell<Option<Budget>> = const { Cell::new(None) };
    /// The bytes examined since the last [`take_examined`] (statistics for tests and reports).
    static EXAMINED: Cell<u64> = const { Cell::new(0) };
}

/// Runs `f` (one encode) with the scan budget of a text of `len` bytes, shared by every split it
/// makes. Inside another `with_budget`, the outer budget stays.
pub(crate) fn with_budget<T>(len: usize, f: impl FnOnce() -> T) -> T {
    if BUDGET.with(Cell::get).is_some() {
        return f();
    }
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            BUDGET.with(|b| b.set(None));
        }
    }
    BUDGET.with(|b| {
        b.set(Some(Budget {
            len,
            left: budget_for(len),
        }))
    });
    let _reset = Reset;
    f()
}

/// The bytes the splitters examined on this thread since the last call (§2.9's measurements).
#[cfg(test)]
pub(crate) fn take_examined() -> u64 {
    EXAMINED.with(|e| e.replace(0))
}

/// Why a split failed.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub(crate) enum SplitError {
    /// The scan budget is exhausted (§2.3.9, §2.8: `UnsupportedModel`, the pattern is at fault).
    #[error(
        "the split pattern {pattern:?} ({origin}) exceeded its scan budget of {budget} bytes examined (32 × the text's {len} bytes + 1 MiB, pipelines.md §2.3.9)"
    )]
    Budget {
        pattern: String,
        origin: String,
        budget: u64,
        len: usize,
    },
    /// The engine failed (it is configured never to; reported, never ignored, M3-9).
    #[error("the split pattern {pattern:?} ({origin}) failed: {message}")]
    Engine {
        pattern: String,
        origin: String,
        message: String,
    },
}

/// A compiled part with its DFAs.
enum Part {
    Regex {
        forward: Box<DFA>,
        reverse: Box<DFA>,
    },
    WhiteSpaceRun,
}

/// A part's state during one split.
#[derive(Clone, Copy)]
enum Found {
    /// Not searched yet, or the kept match starts before the current position.
    Unknown,
    /// No match from some earlier position, so none later.
    None,
    /// The leftmost match from the position it was searched from.
    At(usize, usize),
}

/// The construct's last white-space run: `[start, end)`, its last character at `last`.
#[derive(Clone, Copy)]
struct Run {
    start: usize,
    end: usize,
    last: usize,
}

/// The caches of one split: the forward and reverse DFA caches of each regex part.
type Caches = Vec<Option<(Cache, Cache)>>;

/// A split pattern ready to split texts. `Send` and `Sync`; the DFA caches are pooled.
pub(crate) struct Splitter {
    pattern: String,
    /// Where the pattern comes from, for messages.
    origin: String,
    parts: Vec<Part>,
    pool: Mutex<Vec<Caches>>,
}

impl std::fmt::Debug for Splitter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Splitter")
            .field("pattern", &self.pattern)
            .field("origin", &self.origin)
            .finish_non_exhaustive()
    }
}

/// Spends the budget of one split.
struct Meter {
    left: u64,
    spent: u64,
    /// The budget ran out: the search that saw it stopped without an answer.
    exhausted: bool,
}

impl Meter {
    /// Spends `n` bytes; `false` (and exhausted) if fewer are left.
    #[inline]
    fn spend(&mut self, n: u64) -> bool {
        match self.left.checked_sub(n) {
            Some(l) => {
                self.left = l;
                self.spent += n;
                true
            }
            None => {
                self.exhausted = true;
                false
            }
        }
    }
}

/// Builds a lazy DFA from a part's NFA with §2.3.9's cache: 2 MiB, cleared when full, never given
/// up (no fallback to another engine).
fn lazy_dfa(nfa: &NFA, kind: MatchKind) -> Result<DFA, String> {
    DFA::builder()
        .configure(
            DFA::config()
                .match_kind(kind)
                .cache_capacity(DFA_CACHE_BYTES)
                .minimum_cache_clear_count(None)
                .minimum_bytes_per_state(None)
                .specialize_start_states(false),
        )
        .build_from_nfa(nfa.clone())
        .map_err(|e| e.to_string())
}

impl Splitter {
    /// The splitter of a compiled pattern; `origin` names where it comes from (a definition's
    /// `pre_tokenizers` entry, `tokenizer.json`).
    ///
    /// # Errors
    ///
    /// The DFA builder's message (a cache too small for the NFA).
    pub(crate) fn new(pattern: &SplitPattern, origin: String) -> Result<Splitter, String> {
        let mut parts = Vec::with_capacity(pattern.parts().len());
        for p in pattern.parts() {
            parts.push(match p {
                SplitPart::Regex {
                    forward, reverse, ..
                } => Part::Regex {
                    forward: Box::new(lazy_dfa(forward, MatchKind::LeftmostFirst)?),
                    reverse: Box::new(lazy_dfa(reverse, MatchKind::All)?),
                },
                SplitPart::WhiteSpaceRun => Part::WhiteSpaceRun,
            });
        }
        Ok(Splitter {
            pattern: pattern.pattern().to_string(),
            origin,
            parts,
            pool: Mutex::new(Vec::new()),
        })
    }

    fn engine(&self, message: impl Into<String>) -> SplitError {
        SplitError::Engine {
            pattern: self.pattern.clone(),
            origin: self.origin.clone(),
            message: message.into(),
        }
    }

    fn take_caches(&self) -> Caches {
        let pooled = self
            .pool
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .pop();
        pooled.unwrap_or_else(|| {
            self.parts
                .iter()
                .map(|p| match p {
                    Part::Regex { forward, reverse } => {
                        Some((forward.create_cache(), reverse.create_cache()))
                    }
                    Part::WhiteSpaceRun => None,
                })
                .collect()
        })
    }

    /// Splits `text` into the pieces of `Isolated` splitting (§2.3.9): `(start, end, is_match)`
    /// in order, covering the text. Spends the current encode's budget (or a budget of its own
    /// outside [`with_budget`]).
    pub(crate) fn split(&self, text: &str) -> Result<Vec<(usize, usize, bool)>, SplitError> {
        let shared = BUDGET.with(Cell::get);
        let budget = shared.unwrap_or(Budget {
            len: text.len(),
            left: budget_for(text.len()),
        });
        let mut meter = Meter {
            left: budget.left,
            spent: 0,
            exhausted: false,
        };
        let mut caches = self.take_caches();
        let result = self.split_with(text, &mut meter, &mut caches);
        self.pool
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(caches);
        if shared.is_some() {
            BUDGET.with(|b| {
                b.set(Some(Budget {
                    left: meter.left,
                    ..budget
                }))
            });
        }
        EXAMINED.with(|e| e.set(e.get().saturating_add(meter.spent)));
        if meter.exhausted {
            return Err(SplitError::Budget {
                pattern: self.pattern.clone(),
                origin: self.origin.clone(),
                budget: budget_for(budget.len),
                len: budget.len,
            });
        }
        result
    }

    fn split_with(
        &self,
        text: &str,
        meter: &mut Meter,
        caches: &mut [Option<(Cache, Cache)>],
    ) -> Result<Vec<(usize, usize, bool)>, SplitError> {
        let n = text.len();
        let mut pieces = Vec::new();
        let mut found = vec![Found::Unknown; self.parts.len()];
        let mut run: Option<Run> = None;
        let mut pos = 0;
        while pos < n {
            let mut best: Option<(usize, usize)> = None;
            for (i, part) in self.parts.iter().enumerate() {
                let current = match found[i] {
                    Found::At(s, _) if s >= pos => found[i],
                    Found::None => Found::None,
                    _ => {
                        let r = match part {
                            Part::Regex { forward, reverse } => {
                                let Some((fc, rc)) = caches.get_mut(i).and_then(Option::as_mut)
                                else {
                                    return Err(self.engine("a part has no DFA cache"));
                                };
                                self.regex_from(text, pos, forward, reverse, fc, rc, meter)?
                            }
                            Part::WhiteSpaceRun => Self::run_from(text, pos, &mut run, meter),
                        };
                        if meter.exhausted {
                            // The caller reports the budget.
                            return Ok(pieces);
                        }
                        match r {
                            Some((s, e)) => Found::At(s, e),
                            None => Found::None,
                        }
                    }
                };
                found[i] = current;
                if let Found::At(s, e) = current
                    && best.is_none_or(|(bs, _)| s < bs)
                {
                    best = Some((s, e));
                }
            }
            let Some((s, e)) = best else { break };
            if s < pos || e <= s || !text.is_char_boundary(s) || !text.is_char_boundary(e) {
                return Err(self.engine(format!("an invalid match [{s}, {e}) from position {pos}")));
            }
            if s > pos {
                pieces.push((pos, s, false));
            }
            pieces.push((s, e, true));
            pos = e;
        }
        if pos < n {
            pieces.push((pos, n, false));
        }
        Ok(pieces)
    }

    /// The leftmost-first match of a regex part from `pos`: the forward DFA to the match's end,
    /// the reverse DFA back to its start. `None` if there is none (or the budget ran out, which
    /// the caller reports).
    #[allow(clippy::too_many_arguments)] // The DFAs, their caches and the meter of one search.
    fn regex_from(
        &self,
        text: &str,
        pos: usize,
        forward: &DFA,
        reverse: &DFA,
        fc: &mut Cache,
        rc: &mut Cache,
        meter: &mut Meter,
    ) -> Result<Option<(usize, usize)>, SplitError> {
        let hay = text.as_bytes();
        let n = hay.len();
        let gave_up = |e: &dyn std::fmt::Display| self.engine(format!("the lazy DFA: {e}"));
        // Forward: the end of the leftmost-first match.
        let input = Input::new(hay).span(pos..n).anchored(Anchored::No);
        let mut sid = forward
            .start_state_forward(fc, &input)
            .map_err(|e| gave_up(&e))?;
        let mut end = None;
        let mut dead = sid.is_dead();
        if sid.is_quit() {
            return Err(self.engine("the lazy DFA quit at the start"));
        }
        let mut at = pos;
        while !dead && at < n {
            if !meter.spend(1) {
                return Ok(None);
            }
            sid = forward
                .next_state(fc, sid, hay[at])
                .map_err(|e| gave_up(&e))?;
            if sid.is_tagged() {
                if sid.is_match() {
                    end = Some(at);
                } else if sid.is_dead() {
                    dead = true;
                } else if sid.is_quit() {
                    return Err(self.engine(format!("the lazy DFA quit at byte {at}")));
                } else if sid.is_unknown() {
                    return Err(self.engine("the lazy DFA gave an unknown state"));
                }
            }
            at += 1;
        }
        if !dead {
            sid = forward.next_eoi_state(fc, sid).map_err(|e| gave_up(&e))?;
            if sid.is_match() {
                end = Some(n);
            } else if sid.is_quit() {
                return Err(self.engine("the lazy DFA quit at the end of the text"));
            }
        }
        let Some(end) = end else { return Ok(None) };
        if end <= pos {
            return Err(self.engine(format!("an empty match at {end}")));
        }
        // Reverse, anchored at the end: the leftmost start (`MatchKind::All` runs until dead).
        let input = Input::new(hay).span(pos..end).anchored(Anchored::Yes);
        let mut sid = reverse
            .start_state_reverse(rc, &input)
            .map_err(|e| gave_up(&e))?;
        let mut start = None;
        let mut dead = sid.is_dead();
        let mut at = end;
        while !dead && at > pos {
            at -= 1;
            if !meter.spend(1) {
                return Ok(None);
            }
            sid = reverse
                .next_state(rc, sid, hay[at])
                .map_err(|e| gave_up(&e))?;
            if sid.is_tagged() {
                if sid.is_match() {
                    start = Some(at + 1);
                } else if sid.is_dead() {
                    dead = true;
                } else if sid.is_quit() {
                    return Err(self.engine(format!("the reverse lazy DFA quit at byte {at}")));
                } else if sid.is_unknown() {
                    return Err(self.engine("the reverse lazy DFA gave an unknown state"));
                }
            }
        }
        if !dead {
            // The look-behind context of `pos`: the byte before it, or the start of the text.
            sid = if pos > 0 {
                if !meter.spend(1) {
                    return Ok(None);
                }
                reverse.next_state(rc, sid, hay[pos - 1])
            } else {
                reverse.next_eoi_state(rc, sid)
            }
            .map_err(|e| gave_up(&e))?;
            if sid.is_match() {
                start = Some(pos);
            } else if sid.is_quit() {
                return Err(self.engine("the reverse lazy DFA quit at the start"));
            }
        }
        match start {
            Some(s) if s >= pos && s < end => Ok(Some((s, end))),
            _ => Err(self.engine(format!(
                "the reverse search found no start for the match ending at {end}"
            ))),
        }
    }

    /// The construct's leftmost match from `pos` (§2.3.9): at the first position `p` whose maximal
    /// white-space run reaches the end of the text (the whole run) or has at least two
    /// characters (the run without its last character). The last run scanned is kept, so a later
    /// search inside it costs nothing (a long run is scanned once).
    fn run_from(
        text: &str,
        pos: usize,
        run: &mut Option<Run>,
        meter: &mut Meter,
    ) -> Option<(usize, usize)> {
        let n = text.len();
        let mut i = pos;
        while i < n {
            let r = match *run {
                Some(r) if r.start <= i && i < r.end => r,
                _ => {
                    let c = text.get(i..)?.chars().next()?;
                    let len = c.len_utf8();
                    if !meter.spend(len as u64) {
                        return None;
                    }
                    if !c.is_whitespace() {
                        i += len;
                        continue;
                    }
                    // Scan the maximal run from `i`.
                    let base = i + len;
                    let mut end = base;
                    let mut last = i;
                    for (off, c) in text.get(base..)?.char_indices() {
                        if !meter.spend(c.len_utf8() as u64) {
                            return None;
                        }
                        if !c.is_whitespace() {
                            break;
                        }
                        last = base + off;
                        end = last + c.len_utf8();
                    }
                    let r = Run {
                        start: i,
                        end,
                        last,
                    };
                    *run = Some(r);
                    r
                }
            };
            // The run from `i` is `[i, r.end)`.
            if r.end == n {
                return Some((i, n));
            }
            if i < r.last {
                return Some((i, r.last));
            }
            // A run of one character before other text: no match in it; continue after it.
            i = r.end;
        }
        None
    }
}

impl Pattern for &Splitter {
    fn find_matches(&self, inside: &str) -> tokenizers::Result<Vec<(Offsets, bool)>> {
        if inside.is_empty() {
            return Ok(vec![((0, 0), false)]);
        }
        // `?` boxes the `SplitError` itself, so `encode_error` can downcast it.
        let pieces = self.split(inside)?;
        Ok(pieces.into_iter().map(|(s, e, m)| ((s, e), m)).collect())
    }
}

/// A pre-tokenizer of `tokenizers` with split patterns on [`Splitter`]: the `Split` pre-tokenizers
/// with a `Regex` pattern (`Isolated`, not inverted) and the `gpt2` pattern of a GGUF file run on
/// it, every other pre-tokenizer is `tokenizers`' own.
#[derive(Clone, Debug)]
pub(crate) enum PreTok {
    /// A pre-tokenizer of `tokenizers` (no regex search that can fail).
    Wrapped(tokenizers::pre_tokenizers::PreTokenizerWrapper),
    /// `Split(pattern, Isolated, invert: false)` on the splitter.
    Split(Arc<Splitter>),
    /// The pre-tokenizers in order.
    Sequence(Vec<PreTok>),
}

impl PreTokenizer for PreTok {
    fn pre_tokenize(&self, pretokenized: &mut PreTokenizedString) -> tokenizers::Result<()> {
        match self {
            PreTok::Wrapped(w) => w.pre_tokenize(pretokenized),
            PreTok::Split(s) => pretokenized
                .split(|_, normalized| normalized.split(&**s, SplitDelimiterBehavior::Isolated)),
            PreTok::Sequence(items) => {
                for p in items {
                    p.pre_tokenize(pretokenized)?;
                }
                Ok(())
            }
        }
    }
}

/// The [`TokenizerError`](super::TokenizerError) of a failed `tokenizers` call while encoding: an
/// exceeded scan budget is `Unsupported` (`UnsupportedModel`, §2.8), any other error `Internal`.
pub(crate) fn encode_error(e: &tokenizers::Error) -> super::TokenizerError {
    match e.downcast_ref::<SplitError>() {
        Some(s @ SplitError::Budget { .. }) => super::TokenizerError::Unsupported(s.to_string()),
        Some(s) => super::TokenizerError::Internal(s.to_string()),
        None => super::TokenizerError::Internal(format!("tokenizing failed: {e}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn splitter(p: &str) -> Splitter {
        Splitter::new(
            &SplitPattern::compile(p).expect("compiles"),
            "a test".into(),
        )
        .expect("builds")
    }

    fn texts<'a>(text: &'a str, pieces: &[(usize, usize, bool)]) -> Vec<&'a str> {
        pieces.iter().map(|&(s, e, _)| &text[s..e]).collect()
    }

    #[test]
    fn isolated_pieces_cover_the_text() {
        let s = splitter(r"\d+");
        let t = "ab12c345";
        let p = s.split(t).unwrap();
        assert_eq!(
            p,
            vec![(0, 2, false), (2, 4, true), (4, 5, false), (5, 8, true)]
        );
        assert_eq!(s.split("").unwrap(), vec![]);
        assert_eq!(s.split("xyz").unwrap(), vec![(0, 3, false)]);
    }

    #[test]
    fn the_construct_alone() {
        let s = splitter(r"\s+(?!\S)");
        let cases: &[(&str, &[&str])] = &[
            // A run reaching the end of the text: all of it.
            ("a   ", &["a", "   "]),
            // Runs of one and of two characters before a letter.
            ("a b", &["a b"]),
            ("a  b", &["a", " ", " b"]),
            ("a   b", &["a", "  ", " b"]),
            // A run inside other white space (`\n` among spaces), and non-ASCII white space.
            ("a \n  b", &["a", " \n ", " b"]),
            (
                "x\u{a0}\u{3000}\u{2028}y",
                &["x", "\u{a0}\u{3000}", "\u{2028}y"],
            ),
            ("\u{3000}", &["\u{3000}"]),
            ("  ", &["  "]),
            (" a", &[" a"]),
        ];
        for (t, want) in cases {
            let p = s.split(t).unwrap();
            assert_eq!(texts(t, &p), *want, "{t:?}");
        }
    }

    #[test]
    fn earlier_parts_win_ties() {
        // At position 1, both `\s` (before the construct) and the construct match: `\s` wins.
        let s = splitter(r"\s|\s+(?!\S)|x");
        let t = "a   b";
        assert_eq!(
            texts(t, &s.split(t).unwrap()),
            vec!["a", " ", " ", " ", "b"]
        );
        let s = splitter(r"\s+(?!\S)|\s");
        assert_eq!(texts(t, &s.split(t).unwrap()), vec!["a", "  ", " ", "b"]);
    }

    #[test]
    fn anchors_see_the_whole_text() {
        let s = splitter(r"^a|b$");
        let t = "aab ab";
        assert_eq!(texts(t, &s.split(t).unwrap()), vec!["a", "ab a", "b"]);
    }

    #[test]
    fn the_budget_stops_a_quadratic_pattern() {
        // The `regex` crate's documented worst case for iterating matches.
        let s = splitter(r".*[^A-Z]|[A-Z]");
        let t = "A".repeat(1 << 20);
        let e = with_budget(t.len(), || s.split(&t)).unwrap_err();
        assert!(matches!(e, SplitError::Budget { .. }), "{e}");
        assert!(e.to_string().contains("scan budget"), "{e}");
        // A short text of the same pattern is fine.
        let t = "A".repeat(100);
        assert_eq!(with_budget(t.len(), || s.split(&t)).unwrap().len(), 100);
    }

    #[test]
    fn the_budget_is_shared_by_one_encode() {
        let s = splitter(r"\p{L}+");
        let t = "a".repeat(1000);
        // Each split examines about the text's bytes; a budget for 10 bytes of text is 1 MiB +
        // 320 bytes, so 1,100 splits of 1,000 bytes exceed it.
        let r = with_budget(10, || {
            for _ in 0..1100 {
                s.split(&t)?;
            }
            Ok::<_, SplitError>(())
        });
        assert!(matches!(r, Err(SplitError::Budget { .. })), "{r:?}");
        // Outside an encode, each split has its own budget.
        for _ in 0..1100 {
            s.split(&t).unwrap();
        }
    }
}

#[cfg(test)]
#[path = "split_reference_tests.rs"]
mod reference_tests;
