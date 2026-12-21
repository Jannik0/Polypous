//! The tokenizer component of text generation (`docs/specs/pipelines.md` §2.3): built from a GGUF
//! file's `tokenizer.ggml.*` metadata (§2.3.1) or an HF directory's `tokenizer.json` (§2.3.2), with
//! the limits of §2.3.3, the EOG set of §2.3.4 and the detokenization of §2.3.5.
//!
//! [`Tokenizer::encode`] tokenizes a whole text with special tokens parsed. For the content mode of
//! §2.2.1 (#149), [`Tokenizer::split_special`] gives the tokenizer's own split of a text into
//! special tokens and raw fragments, and [`Tokenizer::encode_fragments`] tokenizes a sequence of
//! special tokens and fragments, each fragment with or without special-token parsing.
//! [`Detokenizer`] turns generated ids into text incrementally, holding back an incomplete UTF-8
//! sequence at the end (§2.3.5, §2.6.5).
//!
//! Calls into the `tokenizers` crate are wrapped with `catch_unwind`: a panic there becomes
//! [`TokenizerError::Unsupported`] while building and [`TokenizerError::Internal`] afterwards.

mod bytelevel;
mod gguf;
pub use gguf::{MAX_DERIVED_MERGE_BYTES, MAX_MERGE_DERIVATION_WORK};
mod hf;
pub(crate) mod json;
pub(crate) mod split;

/// The bytes the split patterns (pipelines.md §2.3.9) examined on this thread since the last
/// call, for every tokenizer: statistics for tests and reports (the scan budget is
/// `32 × text bytes + 1 MiB` per encode). Resets the count.
pub fn take_split_bytes_examined() -> u64 {
    split::take_examined()
}

use std::borrow::Cow;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::sync::Arc;

use polypous_formats::gguf::GgufFile;
use polypous_polyp::model::{SourceKind, TokenLists, TokenizerComponent};
use polypous_polyp::source::ModelSource;

/// The most token ids a tokenizer may have (§2.3.1, §2.3.2).
pub const MAX_VOCAB: usize = 1_048_576;
/// The longest token text of a GGUF vocabulary, in bytes (§2.3.1).
pub const MAX_TOKEN_BYTES: usize = 4096;
/// The most merges (§2.3.1 `tokenizer.ggml.merges`, §2.3.2; also applied to the merges a
/// SentencePiece-style (`llama`) tokenizer derives from its scores).
pub const MAX_MERGES: usize = 4_194_304;
/// The most added tokens of a `tokenizer.json` (§2.3.2).
pub const MAX_ADDED_TOKENS: usize = 65_536;

/// Why a tokenizer can't be built or used.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum TokenizerError {
    /// The model's tokenizer can't be used (`unsupported_tokenizer`, `UnsupportedModel`): an
    /// unsupported kind, model or pre-tokenizer, malformed or out-of-limit metadata, a malformed
    /// file, or a panic inside the `tokenizers` crate while building; while encoding, a split
    /// pattern that exceeds its scan budget (§2.3.9, §2.8: the pattern is at fault).
    #[error("{0}")]
    Unsupported(String),
    /// A file of the model source can't be read (`Io`).
    #[error("{0}")]
    Io(String),
    /// The built tokenizer failed (`Internal`): an error or a panic inside the `tokenizers` crate
    /// while encoding.
    #[error("{0}")]
    Internal(String),
}

/// Where a tokenizer was built from (§2.3). JSON (`TextGenerationInfo.tokenizer`): `"gguf"` or
/// `"hf_json"`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TokenizerKind {
    /// A GGUF file's metadata (§2.3.1).
    Gguf,
    /// An HF directory's `tokenizer.json` (§2.3.2).
    HfJson,
}

/// A special token's id and text (BOS, EOS). JSON: `{"id": 128000, "text": "<|begin_of_text|>"}`.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct SpecialToken {
    /// The id.
    pub id: u32,
    /// The token's text.
    pub text: String,
}

/// A piece of the input of [`Tokenizer::encode_fragments`], and of the output of
/// [`Tokenizer::split_special`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Fragment<'a> {
    /// A special token, by id.
    Special(u32),
    /// Text tokenized by the model.
    Text {
        /// The text.
        text: Cow<'a, str>,
        /// `true`: special tokens in the text are split out first (as [`Tokenizer::encode`]
        /// does). `false`: control-like tokens are not matched, other special tokens still are
        /// (`gguf`: llama.cpp's `parse_special = false`, which matches user-defined tokens;
        /// `hf_json`: `tokenizers`' `encode_special_tokens = true`, which matches non-special
        /// added tokens), §2.2.1 step 3.
        parse_special: bool,
    },
}

impl<'a> Fragment<'a> {
    /// A text fragment with special tokens parsed.
    pub fn text(text: impl Into<Cow<'a, str>>) -> Fragment<'a> {
        Fragment::Text {
            text: text.into(),
            parse_special: true,
        }
    }

    /// A text fragment whose control-like tokens are tokenized as ordinary text.
    pub fn plain(text: impl Into<Cow<'a, str>>) -> Fragment<'a> {
        Fragment::Text {
            text: text.into(),
            parse_special: false,
        }
    }
}

/// The bytes of every id (§2.3.5), in one buffer.
#[derive(Debug, Default)]
struct Pieces {
    bytes: Vec<u8>,
    /// `n_vocab + 1` offsets into `bytes`.
    offsets: Vec<usize>,
}

impl Pieces {
    fn get(&self, id: u32) -> Option<&[u8]> {
        let i = id as usize;
        let start = *self.offsets.get(i)?;
        let end = *self.offsets.get(i + 1)?;
        self.bytes.get(start..end)
    }
}

/// The leading-space strip of the reply (§2.3.5).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Strip {
    /// Nothing is stripped.
    None,
    /// `hf_json` with `Strip(" ", n, 0)`: `n` leading spaces of the reply (the decoder works on
    /// the fused text, so empty pieces don't end it).
    Reply(usize),
    /// `gguf` SentencePiece-style (`llama`, llama.cpp's `lstrip = 1` per piece): one leading space
    /// of the first id's piece (`add_space_prefix`), and with the prepend scheme `first` of every
    /// piece up to and including the first id that isn't control-like.
    Pieces {
        first_id: bool,
        until_not_control: bool,
    },
}

/// What every tokenizer provides (§2.3), whatever its source.
#[derive(Debug)]
struct Common {
    n_vocab: u32,
    bos: Option<SpecialToken>,
    eos: Option<SpecialToken>,
    add_bos: bool,
    add_eos: bool,
    /// Sorted, without duplicates.
    eog: Vec<u32>,
    /// Per id: control-like (empty piece, not matched with special parsing off).
    control: Vec<bool>,
    pieces: Pieces,
    /// Which leading spaces the reply drops (§2.3.5).
    strip: Strip,
    /// Warnings found while building (ignored ids, an empty EOG set), also logged.
    warnings: Vec<TokenizerWarning>,
}

enum Engine {
    Gguf(Box<gguf::GgufTokenizer>),
    Hf(Box<hf::HfTokenizer>),
}

struct Inner {
    common: Common,
    engine: Engine,
}

/// A text-generation tokenizer (§2.3). Cheap to clone; `Send` and `Sync`.
#[derive(Clone)]
pub struct Tokenizer {
    inner: Arc<Inner>,
}

impl std::fmt::Debug for Tokenizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Tokenizer")
            .field("kind", &self.kind())
            .field("n_vocab", &self.inner.common.n_vocab)
            .field("bos", &self.inner.common.bos)
            .field("eos", &self.inner.common.eos)
            .finish_non_exhaustive()
    }
}

/// Runs `f`, turning a panic into `err(message)`.
pub(crate) fn guarded<T>(
    f: impl FnOnce() -> Result<T, TokenizerError>,
    err: impl FnOnce(String) -> TokenizerError,
) -> Result<T, TokenizerError> {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(r) => r,
        Err(payload) => {
            let message = payload
                .downcast_ref::<&str>()
                .map(|s| (*s).to_string())
                .or_else(|| payload.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "a panic without a message".to_string());
            Err(err(format!("panic in the tokenizer: {message}")))
        }
    }
}

impl Tokenizer {
    /// Builds a `gguf` tokenizer from a GGUF file's metadata (§2.3.1).
    ///
    /// # Errors
    ///
    /// [`TokenizerError::Unsupported`] naming the reason.
    pub fn from_gguf(file: &GgufFile) -> Result<Tokenizer, TokenizerError> {
        Self::from_gguf_with_lists(file, &TokenLists::default())
    }

    /// Builds a `gguf` tokenizer with the data of a definition's tokenizer component (pipelines.md
    /// §2.3.6–§2.3.8): the texts of end-of-generation and FIM tokens, the strip after special
    /// tokens, the BOS/EOS defaults and the byte-level BPE pre-tokenizer patterns.
    /// [`from_gguf`](Self::from_gguf) is this with no data: only the metadata's EOG ids and token
    /// types, so a byte-level BPE (`gpt2`) file and a file without `add_bos_token`/`add_eos_token`
    /// fail.
    ///
    /// # Errors
    ///
    /// [`TokenizerError::Unsupported`] naming the reason.
    pub fn from_gguf_with_lists(
        file: &GgufFile,
        lists: &TokenLists,
    ) -> Result<Tokenizer, TokenizerError> {
        guarded(|| gguf::build(file, lists), TokenizerError::Unsupported)
    }

    /// Builds an `hf_json` tokenizer from an HF directory (§2.3.2): `tokenizer.json`, and when
    /// present `tokenizer_config.json`, `generation_config.json` and `config.json`.
    ///
    /// # Errors
    ///
    /// [`TokenizerError::Unsupported`] naming the reason; [`TokenizerError::Io`] if a file exists
    /// but can't be read.
    pub fn from_hf_dir(dir: &Path) -> Result<Tokenizer, TokenizerError> {
        guarded(|| hf::build(dir), TokenizerError::Unsupported)
    }

    /// Builds the tokenizer a `.polyp`'s tokenizer component selects for a model source (§2.3):
    /// `auto` is `gguf` for a GGUF source and `hf_json` for an HF directory.
    ///
    /// # Errors
    ///
    /// [`TokenizerError::Unsupported`] for a kind that doesn't fit the source, and as
    /// [`from_gguf`](Self::from_gguf) and [`from_hf_dir`](Self::from_hf_dir).
    pub fn from_source(
        source: &ModelSource,
        component: &TokenizerComponent,
    ) -> Result<Tokenizer, TokenizerError> {
        match (component, source.kind()) {
            (TokenizerComponent::Auto(_) | TokenizerComponent::Gguf(_), SourceKind::Gguf) => {
                match source.gguf() {
                    Some(f) => Self::from_gguf_with_lists(f, component.token_lists()),
                    None => Err(TokenizerError::Unsupported(
                        "the GGUF model source has no GGUF file".into(),
                    )),
                }
            }
            (TokenizerComponent::Auto(_) | TokenizerComponent::HfJson {}, SourceKind::Hf) => {
                Self::from_hf_dir(source.path())
            }
            (_, kind) => Err(TokenizerError::Unsupported(format!(
                "the tokenizer kind doesn't fit this `{}` model source",
                kind.as_str()
            ))),
        }
    }

    fn new(common: Common, engine: Engine) -> Tokenizer {
        for w in &common.warnings {
            tracing::warn!("tokenizer: {}", w.message);
        }
        Tokenizer {
            inner: Arc::new(Inner { common, engine }),
        }
    }

    /// Where the tokenizer was built from.
    pub fn kind(&self) -> TokenizerKind {
        match self.inner.engine {
            Engine::Gguf(_) => TokenizerKind::Gguf,
            Engine::Hf(_) => TokenizerKind::HfJson,
        }
    }

    /// The number of token ids; every id the tokenizer gives is below it.
    pub fn n_vocab(&self) -> u32 {
        self.inner.common.n_vocab
    }

    /// The BOS token, if the tokenizer has one.
    pub fn bos(&self) -> Option<&SpecialToken> {
        self.inner.common.bos.as_ref()
    }

    /// The EOS token, if the tokenizer has one.
    pub fn eos(&self) -> Option<&SpecialToken> {
        self.inner.common.eos.as_ref()
    }

    /// Whether `encode(…, add_special = true)` puts the BOS id first.
    pub fn adds_bos(&self) -> bool {
        self.inner.common.add_bos
    }

    /// Whether `encode(…, add_special = true)` puts the EOS id last.
    pub fn adds_eos(&self) -> bool {
        self.inner.common.add_eos
    }

    /// The ids that end generation (§2.3.4), sorted. May be empty.
    pub fn eog(&self) -> &[u32] {
        &self.inner.common.eog
    }

    /// Whether `id` ends generation.
    pub fn is_eog(&self, id: u32) -> bool {
        self.inner.common.eog.binary_search(&id).is_ok()
    }

    /// Whether `id` is a control-like token (§2.3.1, §2.3.2): its piece is empty.
    pub fn is_control(&self, id: u32) -> bool {
        self.inner
            .common
            .control
            .get(id as usize)
            .copied()
            .unwrap_or(false)
    }

    /// Warnings found while building (ids ≥ `n_vocab` that were ignored, an empty EOG set).
    pub fn warnings(&self) -> &[TokenizerWarning] {
        &self.inner.common.warnings
    }

    /// Tokenizes `text` with special tokens parsed (§2.3). With `add_special`, the BOS and EOS
    /// ids are added as the tokenizer adds them. The split patterns of the encode share one scan
    /// budget (§2.3.9).
    ///
    /// # Errors
    ///
    /// [`TokenizerError::Unsupported`] if a split pattern exceeds its scan budget (the pattern is
    /// at fault, §2.8); [`TokenizerError::Internal`] if the `tokenizers` crate fails or panics.
    pub fn encode(&self, text: &str, add_special: bool) -> Result<Vec<u32>, TokenizerError> {
        guarded(
            || {
                split::with_budget(text.len(), || match &self.inner.engine {
                    Engine::Gguf(g) => g.encode(&self.inner.common, text, add_special),
                    Engine::Hf(h) => h.encode(text, add_special),
                })
            },
            TokenizerError::Internal,
        )
    }

    /// Splits `text` into special tokens and raw text the way [`encode`](Self::encode) does
    /// before tokenizing (§2.3.1 step 1; `hf_json`: the special added tokens `tokenizers` matches,
    /// with the whitespace their `lstrip`/`rstrip` consume). Raw fragments come back as
    /// [`Fragment::Text`] with `parse_special: true`; `encode_fragments` of the result equals
    /// `encode` of the text.
    ///
    /// # Errors
    ///
    /// [`TokenizerError::Internal`] if the `tokenizers` crate fails or panics.
    pub fn split_special<'a>(&self, text: &'a str) -> Result<Vec<Fragment<'a>>, TokenizerError> {
        guarded(
            || match &self.inner.engine {
                Engine::Gguf(g) => Ok(g.split_special(text)),
                Engine::Hf(h) => h.split_special(text),
            },
            TokenizerError::Internal,
        )
    }

    /// The byte ranges of the special-token texts in `text` that the content mode of §2.2.1
    /// replaces by placeholders (step 1): `gguf` the control-like tokens, longest first;
    /// `hf_json` the added tokens with `special: true` as `tokenizers` matches them. Sorted.
    ///
    /// # Errors
    ///
    /// [`TokenizerError::Internal`] if the `tokenizers` crate fails or panics.
    pub fn special_occurrences(&self, text: &str) -> Result<Vec<(usize, usize)>, TokenizerError> {
        guarded(
            || match &self.inner.engine {
                Engine::Gguf(g) => Ok(g.special_occurrences(text)),
                Engine::Hf(h) => h.special_occurrences(text),
            },
            TokenizerError::Internal,
        )
    }

    /// Tokenizes a sequence of special tokens and text fragments as one input: the BOS and EOS ids
    /// with `add_special`, a special token's id as it is, each text fragment by the model with the
    /// state a whole-text `encode` would carry into it (`gguf` SentencePiece-style: the `▁` prefix
    /// after a special token; `hf_json`: a `Metaspace` prefix only for a fragment at the start).
    ///
    /// # Errors
    ///
    /// [`TokenizerError::Unsupported`] if a split pattern exceeds the encode's scan budget (§2.3.9;
    /// the text fragments' lengths count); [`TokenizerError::Internal`] for an id ≥ `n_vocab`, or
    /// if the `tokenizers` crate fails or panics.
    pub fn encode_fragments(
        &self,
        fragments: &[Fragment<'_>],
        add_special: bool,
    ) -> Result<Vec<u32>, TokenizerError> {
        for f in fragments {
            if let Fragment::Special(id) = f
                && *id >= self.n_vocab()
            {
                return Err(TokenizerError::Internal(format!(
                    "token id {id} is not below n_vocab {}",
                    self.n_vocab()
                )));
            }
        }
        let len = fragments
            .iter()
            .map(|f| match f {
                Fragment::Special(_) => 0,
                Fragment::Text { text, .. } => text.len(),
            })
            .fold(0usize, usize::saturating_add);
        guarded(
            || {
                split::with_budget(len, || match &self.inner.engine {
                    Engine::Gguf(g) => {
                        g.encode_fragments(&self.inner.common, fragments, add_special)
                    }
                    Engine::Hf(h) => h.encode_fragments(fragments, add_special),
                })
            },
            TokenizerError::Internal,
        )
    }

    /// The bytes of `id` (§2.3.5): empty for a control-like token; `None` for an id ≥ `n_vocab`.
    pub fn piece(&self, id: u32) -> Option<&[u8]> {
        self.inner.common.pieces.get(id)
    }

    /// How many leading spaces the reply drops at most (§2.3.5): 1 for SentencePiece-style with
    /// `add_space_prefix` or the prepend scheme `first` (from the first id's piece, or with `first`
    /// from the first piece of an id that isn't control-like); `n` for an `hf_json` decoder ending
    /// with `Strip(" ", n, 0)`; else 0.
    pub fn strip_leading_spaces(&self) -> usize {
        match self.inner.common.strip {
            Strip::None => 0,
            Strip::Reply(n) => n,
            Strip::Pieces { .. } => 1,
        }
    }

    /// The reply bytes of `ids` (§2.3.5): their pieces in order, without the leading spaces the
    /// tokenizer strips. Ids ≥ `n_vocab` contribute nothing.
    pub fn reply_bytes(&self, ids: &[u32]) -> Vec<u8> {
        let mut d = self.detokenizer();
        for &id in ids {
            d.push_bytes(id);
        }
        d.bytes
    }

    /// The reply text of `ids` (§2.3.5): the reply bytes as UTF-8, each maximal invalid sequence
    /// (an incomplete one at the end included) replaced by U+FFFD.
    pub fn decode(&self, ids: &[u32]) -> String {
        String::from_utf8_lossy(&self.reply_bytes(ids)).into_owned()
    }

    /// An incremental detokenizer for a reply (§2.3.5, §2.6.5).
    pub fn detokenizer(&self) -> Detokenizer {
        Detokenizer {
            tokenizer: self.clone(),
            bytes: Vec::new(),
            released: 0,
            strip_left: match self.inner.common.strip {
                Strip::Reply(n) => n,
                _ => 0,
            },
            pushed: 0,
            seen_not_control: false,
            pending: String::new(),
        }
    }
}

/// Turns generated ids into reply text incrementally (§2.3.5): the text decoded so far, minus an
/// incomplete UTF-8 sequence at the end, which is held back until the next id completes it (or
/// [`finish`](Self::finish) replaces it by U+FFFD). The concatenation of every [`push`](Self::push)
/// and the final `finish` equals [`Tokenizer::decode`] of the same ids.
///
/// The stop-string hold-back of §2.6.5 is the generation loop's: it works on the text this
/// releases.
#[derive(Debug, Clone)]
pub struct Detokenizer {
    tokenizer: Tokenizer,
    /// Every reply byte so far (after the leading-space strip).
    bytes: Vec<u8>,
    /// How many of `bytes` were released as text.
    released: usize,
    /// `Strip::Reply`: leading spaces still to strip at the start of the reply.
    strip_left: usize,
    /// Ids pushed so far (below `n_vocab`).
    pushed: usize,
    /// Whether an id that isn't control-like was pushed.
    seen_not_control: bool,
    /// Scratch for `push`.
    pending: String,
}

impl Detokenizer {
    fn push_bytes(&mut self, id: u32) {
        let Some(mut piece) = self.tokenizer.piece(id) else {
            return;
        };
        if let Strip::Pieces {
            first_id,
            until_not_control,
        } = self.tokenizer.inner.common.strip
        {
            let strip =
                (first_id && self.pushed == 0) || (until_not_control && !self.seen_not_control);
            if strip && let Some((b' ', rest)) = piece.split_first() {
                piece = rest;
            }
            self.pushed += 1;
            self.seen_not_control |= !self.tokenizer.is_control(id);
        }
        while self.strip_left > 0 {
            match piece.split_first() {
                Some((b' ', rest)) => {
                    piece = rest;
                    self.strip_left -= 1;
                }
                // A first byte that isn't a space ends the strip.
                Some(_) => self.strip_left = 0,
                // An empty piece (a control-like token) leaves it pending.
                None => break,
            }
        }
        self.bytes.extend_from_slice(piece);
    }

    /// Appends `id`'s piece and returns the newly releasable text: the decoded bytes after what
    /// was already released, up to an incomplete UTF-8 sequence at the end. An id ≥ `n_vocab`
    /// adds nothing.
    pub fn push(&mut self, id: u32) -> &str {
        self.push_bytes(id);
        self.pending.clear();
        let mut pos = self.released;
        loop {
            let rest = self.bytes.get(pos..).unwrap_or_default();
            match std::str::from_utf8(rest) {
                Ok(s) => {
                    self.pending.push_str(s);
                    pos = self.bytes.len();
                    break;
                }
                Err(e) => {
                    let valid = e.valid_up_to();
                    // `valid` bytes of `rest` are UTF-8.
                    self.pending
                        .push_str(std::str::from_utf8(&rest[..valid]).unwrap_or_default());
                    match e.error_len() {
                        Some(n) => {
                            self.pending.push(char::REPLACEMENT_CHARACTER);
                            pos += valid + n;
                        }
                        None => {
                            // An incomplete sequence at the end: hold it back.
                            pos += valid;
                            break;
                        }
                    }
                }
            }
        }
        self.released = pos;
        &self.pending
    }

    /// The held-back bytes decoded with U+FFFD for the incomplete sequence (empty if nothing is
    /// held back); the reply is complete afterwards.
    pub fn finish(&mut self) -> String {
        let rest = self.bytes.get(self.released..).unwrap_or_default();
        let s = String::from_utf8_lossy(rest).into_owned();
        self.released = self.bytes.len();
        s
    }

    /// Whether bytes are held back (an incomplete UTF-8 sequence at the end).
    pub fn has_pending(&self) -> bool {
        self.released < self.bytes.len()
    }

    /// The reply bytes so far.
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }
}

/// Builds the piece table from per-id texts and a function giving each id's bytes.
fn build_pieces(n: usize, mut piece: impl FnMut(usize, &mut Vec<u8>)) -> Pieces {
    let mut p = Pieces {
        bytes: Vec::new(),
        offsets: Vec::with_capacity(n + 1),
    };
    p.offsets.push(0);
    for i in 0..n {
        piece(i, &mut p.bytes);
        p.offsets.push(p.bytes.len());
    }
    p
}

/// The bytes of a `<0xXX>` text (two hex digits, either case), as HF's `ByteFallback` decoder
/// and SentencePiece's byte tokens write them.
fn byte_token(text: &str) -> Option<u8> {
    let hex = text.strip_prefix("<0x")?.strip_suffix('>')?;
    if hex.len() != 2 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    u8::from_str_radix(hex, 16).ok()
}

/// A warning found while building a tokenizer, with the code of public-api.md §1.5's load
/// `warning` events.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenizerWarning {
    /// [`TokenizerWarning::EOG_EMPTY`] or [`TokenizerWarning::SPECIAL_TOKEN_IGNORED`].
    pub code: &'static str,
    /// A human-readable description.
    pub message: String,
}

impl TokenizerWarning {
    /// The tokenizer has no end-of-generation token (§2.3.4).
    pub const EOG_EMPTY: &'static str = "eog_empty";
    /// A special-token id of the file is not below `n_vocab` and is ignored (§2.3.1).
    pub const SPECIAL_TOKEN_IGNORED: &'static str = "special_token_ignored";

    pub(crate) fn special_token_ignored(message: String) -> TokenizerWarning {
        TokenizerWarning {
            code: Self::SPECIAL_TOKEN_IGNORED,
            message,
        }
    }
}

/// Sorts and dedups the EOG ids, drops ids ≥ `n_vocab` with a warning, and warns when the set is
/// empty (§2.3.4).
fn finish_eog(mut ids: Vec<i128>, n_vocab: u32, warnings: &mut Vec<TokenizerWarning>) -> Vec<u32> {
    ids.sort_unstable();
    ids.dedup();
    let mut out = Vec::new();
    for id in ids {
        match u32::try_from(id) {
            Ok(v) if v < n_vocab => out.push(v),
            _ => warnings.push(TokenizerWarning::special_token_ignored(format!(
                "end-of-generation id {id} is not below n_vocab {n_vocab}; ignored"
            ))),
        }
    }
    if out.is_empty() {
        warnings.push(TokenizerWarning {
            code: TokenizerWarning::EOG_EMPTY,
            message: "the tokenizer has no end-of-generation token; generation stops only by max_tokens, a stop string or a full context".into(),
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_tokens() {
        assert_eq!(byte_token("<0x0A>"), Some(10));
        assert_eq!(byte_token("<0xff>"), Some(255));
        assert_eq!(byte_token("<0xF>"), None);
        assert_eq!(byte_token("<0x0G>"), None);
        assert_eq!(byte_token("<0x0A"), None);
        assert_eq!(byte_token("<0x+A>"), None);
    }

    #[test]
    fn eog_set_drops_out_of_range_and_warns_when_empty() {
        let mut w = Vec::new();
        assert_eq!(finish_eog(vec![5, 2, 5, 9, -1], 6, &mut w), vec![2, 5]);
        assert_eq!(w.len(), 2);
        let mut w = Vec::new();
        assert!(finish_eog(vec![], 6, &mut w).is_empty());
        assert_eq!(w.len(), 1);
    }

    #[test]
    fn guarded_turns_panics_into_errors() {
        let r: Result<(), _> = guarded(|| panic!("boom"), TokenizerError::Internal);
        assert_eq!(
            r,
            Err(TokenizerError::Internal(
                "panic in the tokenizer: boom".into()
            ))
        );
        let r: Result<(), _> = guarded(
            || panic!("{}", String::from("dyn")),
            TokenizerError::Unsupported,
        );
        assert!(matches!(r, Err(TokenizerError::Unsupported(m)) if m.ends_with("dyn")));
    }
}
