//! The reply text of a call as it streams (`docs/specs/pipelines.md` §2.6.5): the tokenizer's
//! incremental [`Detokenizer`] (the UTF-8 hold-back), the stop strings across token boundaries,
//! and the held-back tail.
//!
//! After each generated id, [`ReplyStream::push`] returns either the newly releasable text or the
//! stop: the reply text then ends just before the stop string's first occurrence (at the same
//! position, the longest). The held-back tail is the incomplete UTF-8 sequence at the end (kept
//! in the detokenizer) and, before it, the longest suffix of the decoded text that is a proper
//! prefix of a stop string.

use crate::tokenizer::Detokenizer;

/// What one pushed id gives.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Pushed {
    /// The newly releasable text (possibly empty).
    Text(String),
    /// A stop string occurs: the text up to it that wasn't emitted yet, and the stop string.
    Stop { text: String, stop: String },
}

/// The reply of one call.
pub(crate) struct ReplyStream {
    detok: Detokenizer,
    stops: Vec<String>,
    /// The decoded reply text (without the incomplete UTF-8 sequence the detokenizer holds).
    text: String,
    /// How many bytes of `text` were emitted.
    emitted: usize,
    /// Set after a stop string: `text` ends there.
    stopped: bool,
}

impl ReplyStream {
    pub(crate) fn new(detok: Detokenizer, stops: &[String]) -> ReplyStream {
        ReplyStream {
            detok,
            stops: stops.iter().filter(|s| !s.is_empty()).cloned().collect(),
            text: String::new(),
            emitted: 0,
            stopped: false,
        }
    }

    /// Appends `id`'s piece (§2.6.5 step 4).
    pub(crate) fn push(&mut self, id: u32) -> Pushed {
        let old = self.text.len();
        let new = self.detok.push(id).to_string();
        self.text.push_str(&new);
        if let Some((pos, stop)) = self.first_stop(old) {
            // `pos ≥ emitted`: the part of the occurrence before the new text was a suffix of the
            // old text that is a proper prefix of `stop`, so it was held back.
            let start = self.emitted.min(pos);
            let text = self.text.get(start..pos).unwrap_or_default().to_string();
            self.text.truncate(pos);
            self.emitted = pos;
            self.stopped = true;
            return Pushed::Stop { text, stop };
        }
        let release = self.text.len() - self.held_suffix();
        let out = if release > self.emitted {
            // Both ends are char boundaries: a match of a valid UTF-8 stop string's prefix
            // starts at one.
            self.text
                .get(self.emitted..release)
                .unwrap_or_default()
                .to_string()
        } else {
            String::new()
        };
        self.emitted = self.emitted.max(release);
        Pushed::Text(out)
    }

    /// The first occurrence of a stop string that includes text after byte `old` (earlier ones
    /// were found before): its position and the stop string, the longest at the same position.
    fn first_stop(&self, old: usize) -> Option<(usize, String)> {
        let hay = self.text.as_bytes();
        let mut best: Option<(usize, &String)> = None;
        for s in &self.stops {
            let needle = s.as_bytes();
            // An occurrence ending after `old` starts at or after `old + 1 − len`.
            let from = (old + 1).saturating_sub(needle.len());
            if hay.len() < needle.len() || from > hay.len() - needle.len() {
                continue;
            }
            // Byte search: in valid UTF-8, a match of valid UTF-8 starts at a char boundary.
            let found = hay[from..]
                .windows(needle.len())
                .position(|w| w == needle)
                .map(|p| p + from);
            if let Some(p) = found {
                best = match best {
                    Some((bp, bs)) if bp < p || (bp == p && bs.len() >= s.len()) => Some((bp, bs)),
                    _ => Some((p, s)),
                };
            }
        }
        best.map(|(p, s)| (p, s.clone()))
    }

    /// The length of the longest suffix of `text` that is a proper prefix of a stop string.
    fn held_suffix(&self) -> usize {
        let hay = self.text.as_bytes();
        let mut best = 0;
        for s in &self.stops {
            let needle = s.as_bytes();
            let max = (needle.len() - 1).min(hay.len());
            for k in (best + 1..=max).rev() {
                if hay[hay.len() - k..] == needle[..k] {
                    best = k;
                    break;
                }
            }
        }
        best
    }

    /// The rest of the reply text not yet emitted: the held-back tail with an incomplete UTF-8
    /// sequence as U+FFFD; empty after a stop string. The reply is complete afterwards.
    pub(crate) fn finish(&mut self) -> String {
        if !self.stopped {
            let tail = self.detok.finish();
            self.text.push_str(&tail);
        }
        let out = self
            .text
            .get(self.emitted..)
            .unwrap_or_default()
            .to_string();
        self.emitted = self.text.len();
        out
    }

    /// The reply text so far (complete after [`finish`](Self::finish)).
    pub(crate) fn text(&self) -> &str {
        &self.text
    }
}
