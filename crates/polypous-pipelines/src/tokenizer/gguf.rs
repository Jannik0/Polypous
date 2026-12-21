//! The `gguf` tokenizer (`docs/specs/pipelines.md` §2.3.1): llama.cpp's `llama_vocab` at the
//! reference commit, rebuilt on the `tokenizers` crate. Byte-level BPE (`gpt2`) uses the merges of
//! the file and the definition's `pre_tokenizers` entry for `tokenizer.ggml.pre` (§2.3.8), split by
//! the bounded splitter (§2.3.9); SentencePiece-style BPE (`llama`) has byte fallback and merges
//! derived from the scores. Whether BOS and EOS are added comes from the file, else the
//! definition (§2.3.7): Polypous has no per-model tables (ADR-0016).

use std::borrow::Cow;
use std::collections::HashMap;

use std::sync::Arc;

use polypous_formats::gguf::{GgufFile, MetadataArray, MetadataValue, ValueType};
use polypous_polyp::model::{PreTokenizerEntry, TokenLists};
use polypous_polyp::split_pattern::SplitPattern;
use tokenizers::models::ModelWrapper;
use tokenizers::models::bpe::{BPE, Vocab};
use tokenizers::pre_tokenizers::PreTokenizerWrapper;
use tokenizers::pre_tokenizers::byte_level::ByteLevel;

use super::split::{PreTok, Splitter, Tk, encode_error};

use super::bytelevel::CharToByte;
use super::{
    Common, Engine, Fragment, MAX_MERGES, MAX_TOKEN_BYTES, MAX_VOCAB, SpecialToken, Strip,
    Tokenizer, TokenizerError, TokenizerWarning, build_pieces, byte_token, finish_eog,
};

/// The most bytes the merge derivation of a SentencePiece-style (`llama`) vocabulary may hash
/// (the sum of the squared byte lengths of its normal tokens): 2^28, about 15 times Gemma 2's 17.6
/// million. Not in the spec (decision of #148): it bounds the time a hostile vocabulary can take.
pub const MAX_MERGE_DERIVATION_WORK: u64 = 1 << 28;
/// The most bytes of merge text a SentencePiece-style (`llama`) vocabulary may derive (the sum of
/// the merged tokens' lengths): 64 MiB, about 15 times Gemma 2's 4.6 MB. Not in the spec (decision
/// of #148): it bounds the memory a hostile vocabulary can take.
pub const MAX_DERIVED_MERGE_BYTES: u64 = 64 << 20;

/// The FIM groups (pipelines.md §2.3.6): name, metadata key, older key (wins when both are valid,
/// as llama.cpp reads it later), and whether the group's token ends generation.
const FIM_GROUPS: [(&str, &str, Option<&str>, bool); 6] = [
    (
        "pre",
        "tokenizer.ggml.fim_pre_token_id",
        Some("tokenizer.ggml.prefix_token_id"),
        false,
    ),
    (
        "suf",
        "tokenizer.ggml.fim_suf_token_id",
        Some("tokenizer.ggml.suffix_token_id"),
        false,
    ),
    (
        "mid",
        "tokenizer.ggml.fim_mid_token_id",
        Some("tokenizer.ggml.middle_token_id"),
        false,
    ),
    ("pad", "tokenizer.ggml.fim_pad_token_id", None, true),
    ("rep", "tokenizer.ggml.fim_rep_token_id", None, true),
    ("sep", "tokenizer.ggml.fim_sep_token_id", None, true),
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TokenType {
    Normal,
    Unknown,
    Control,
    UserDefined,
    Unused,
    Byte,
    Undefined,
}

impl TokenType {
    fn from_i32(v: i32) -> TokenType {
        match v {
            1 => TokenType::Normal,
            2 => TokenType::Unknown,
            3 => TokenType::Control,
            4 => TokenType::UserDefined,
            5 => TokenType::Unused,
            6 => TokenType::Byte,
            _ => TokenType::Undefined,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Model {
    /// Byte-level BPE, the GGUF value `gpt2`.
    ByteLevelBpe,
    /// SentencePiece-style BPE, the GGUF value `llama`.
    SentencePieceBpe,
}

/// A special token of the split (§2.3.1 step 1).
#[derive(Debug)]
struct SplitToken {
    id: u32,
    text: String,
    /// Control-like: not matched with special parsing off.
    control: bool,
    /// `strip_after_special` (pipelines.md §2.3.6): the ASCII whitespace after it is removed.
    rstrip: bool,
}

pub(crate) struct GgufTokenizer {
    model: Model,
    /// Special tokens, longest text first (ties: smaller id first).
    specials: Vec<SplitToken>,
    /// The `tokenizers` model for raw fragments.
    bpe: Tk,
    add_space_prefix: bool,
    prepend_first: bool,
    bos: Option<u32>,
    eos: Option<u32>,
}

fn unsupported(m: impl Into<String>) -> TokenizerError {
    TokenizerError::Unsupported(m.into())
}

fn get<'f>(file: &'f GgufFile, key: &str) -> Option<MetadataValue<'f>> {
    file.get(key)
}

fn get_str<'f>(file: &'f GgufFile, key: &str) -> Result<Option<&'f str>, TokenizerError> {
    match get(file, key) {
        None => Ok(None),
        Some(MetadataValue::String(s)) => Ok(Some(s)),
        Some(v) => Err(unsupported(format!(
            "`{key}` is {}, not a string",
            v.value_type().name()
        ))),
    }
}

fn get_bool(file: &GgufFile, key: &str) -> Result<Option<bool>, TokenizerError> {
    match get(file, key) {
        None => Ok(None),
        Some(MetadataValue::Bool(b)) => Ok(Some(b)),
        Some(v) => Err(unsupported(format!(
            "`{key}` is {}, not a bool",
            v.value_type().name()
        ))),
    }
}

/// An array of `types`, its length checked from the header (`min`..=`max` entries) before any
/// element is read.
fn get_array<'f>(
    file: &'f GgufFile,
    key: &str,
    types: &[ValueType],
    min: usize,
    max: usize,
) -> Result<Option<MetadataArray<'f>>, TokenizerError> {
    let Some(v) = get(file, key) else {
        return Ok(None);
    };
    let what = || {
        let names: Vec<&str> = types.iter().map(|t| t.name()).collect();
        format!("`{key}` must be an array of {}", names.join(" or "))
    };
    let MetadataValue::Array(a) = v else {
        return Err(unsupported(format!(
            "{}; it is {}",
            what(),
            v.value_type().name()
        )));
    };
    if !types.contains(&a.element_type()) {
        return Err(unsupported(format!(
            "{}; its elements are {}",
            what(),
            a.element_type().name()
        )));
    }
    if a.len() < min || a.len() > max {
        return Err(unsupported(format!(
            "`{key}` has {} entries; {min}–{max} are allowed",
            a.len()
        )));
    }
    Ok(Some(a))
}

/// An optional id key: an integer of any type; `None` (with a warning) if it isn't a valid id.
fn get_id(
    file: &GgufFile,
    key: &str,
    n_vocab: usize,
    warnings: &mut Vec<TokenizerWarning>,
) -> Result<Option<u32>, TokenizerError> {
    let Some(v) = get(file, key) else {
        return Ok(None);
    };
    let Some(id) = v.as_int() else {
        return Err(unsupported(format!(
            "`{key}` is {}, not an integer",
            v.value_type().name()
        )));
    };
    match u32::try_from(id) {
        Ok(id) if (id as usize) < n_vocab => Ok(Some(id)),
        _ => {
            warnings.push(TokenizerWarning::special_token_ignored(format!(
                "`{key}` {id} is not a token id below n_vocab {n_vocab}; ignored"
            )));
            Ok(None)
        }
    }
}

pub(crate) fn build(file: &GgufFile, lists: &TokenLists) -> Result<Tokenizer, TokenizerError> {
    let mut warnings = Vec::new();
    let model = match get_str(file, "tokenizer.ggml.model")? {
        Some("gpt2") => Model::ByteLevelBpe,
        Some("llama") => Model::SentencePieceBpe,
        Some(other) => {
            return Err(unsupported(format!(
                "the tokenizer model `{other}` is not supported (`gpt2`: byte-level BPE, `llama`: SentencePiece-style BPE)"
            )));
        }
        None => {
            return Err(unsupported(
                "the GGUF file has no tokenizer (`tokenizer.ggml.model`)",
            ));
        }
    };
    // The pre-tokenizer (§2.3.8), before anything large is read: the definition's entry for
    // `tokenizer.ggml.pre`, compiled for the bounded splitter (§2.3.9).
    let pre: Option<(&PreTokenizerEntry, Arc<Splitter>)> = if model == Model::ByteLevelBpe {
        match get_str(file, "tokenizer.ggml.pre")? {
            Some(p) => match lists.pre_tokenizers.get(p) {
                Some(entry) => {
                    let origin = format!("the definition's `pre_tokenizers` entry `{p}`");
                    let compiled = SplitPattern::compile(&entry.pattern).map_err(|e| {
                        unsupported(format!(
                            "the pattern of {origin} is not a split pattern: {e}"
                        ))
                    })?;
                    let splitter = Splitter::new(&compiled, origin.clone())
                        .map_err(|e| unsupported(format!("the pattern of {origin}: {e}")))?;
                    Some((entry, Arc::new(splitter)))
                }
                None => {
                    let known: Vec<&str> =
                        lists.pre_tokenizers.keys().map(String::as_str).collect();
                    return Err(unsupported(format!(
                        "the pre-tokenizer `{p}` (`tokenizer.ggml.pre`) has no `pre_tokenizers` entry in the definition ({})",
                        if known.is_empty() {
                            "it has none".to_string()
                        } else {
                            known.join(", ")
                        }
                    )));
                }
            },
            None => {
                return Err(unsupported(
                    "a byte-level BPE (`gpt2`) tokenizer needs `tokenizer.ggml.pre`; Polypous doesn't guess one",
                ));
            }
        }
    } else {
        None
    };

    // Array lengths, all from the headers, before reading any of them.
    let tokens = get_array(
        file,
        "tokenizer.ggml.tokens",
        &[ValueType::String],
        1,
        MAX_VOCAB,
    )?
    .ok_or_else(|| unsupported("the GGUF file has no `tokenizer.ggml.tokens`"))?;
    let n_vocab = tokens.len();
    let types = get_array(
        file,
        "tokenizer.ggml.token_type",
        &[ValueType::Int32],
        n_vocab,
        usize::MAX,
    )?;
    let scores = if model == Model::SentencePieceBpe {
        Some(
            get_array(
                file,
                "tokenizer.ggml.scores",
                &[ValueType::Float32, ValueType::Int32],
                n_vocab,
                usize::MAX,
            )?
            .ok_or_else(|| {
                unsupported(
                    "a SentencePiece-style (`llama`) tokenizer needs `tokenizer.ggml.scores`",
                )
            })?,
        )
    } else {
        None
    };
    let merges = if model == Model::ByteLevelBpe {
        Some(
            get_array(
                file,
                "tokenizer.ggml.merges",
                &[ValueType::String],
                0,
                MAX_MERGES,
            )?
            .ok_or_else(|| {
                unsupported("a byte-level BPE (`gpt2`) tokenizer needs `tokenizer.ggml.merges`")
            })?,
        )
    } else {
        None
    };

    // Token texts and types.
    let mut texts: Vec<String> = Vec::with_capacity(n_vocab);
    for (i, v) in tokens.iter().enumerate() {
        let s = v.as_str().unwrap_or_default();
        if s.len() > MAX_TOKEN_BYTES {
            return Err(unsupported(format!(
                "token {i} of `tokenizer.ggml.tokens` is {} bytes; at most {MAX_TOKEN_BYTES} are allowed",
                s.len()
            )));
        }
        texts.push(if s.is_empty() {
            format!("[EMPTY_{i}]")
        } else {
            s.to_string()
        });
    }
    if texts.len() != n_vocab {
        return Err(unsupported("`tokenizer.ggml.tokens` is truncated"));
    }
    let mut ttypes: Vec<TokenType> = match &types {
        Some(a) => a
            .iter()
            .take(n_vocab)
            .map(|v| match v {
                MetadataValue::I32(t) => TokenType::from_i32(t),
                _ => TokenType::Undefined,
            })
            .collect(),
        None => vec![TokenType::Normal; n_vocab],
    };
    ttypes.resize(n_vocab, TokenType::Undefined);
    // Text → last id with that text.
    let mut lookup: HashMap<&str, u32> = HashMap::with_capacity(n_vocab);
    for (i, t) in texts.iter().enumerate() {
        lookup.insert(t.as_str(), i as u32);
    }

    // Special ids.
    let bos = get_id(file, "tokenizer.ggml.bos_token_id", n_vocab, &mut warnings)?;
    let eos = get_id(file, "tokenizer.ggml.eos_token_id", n_vocab, &mut warnings)?;
    let eot = get_id(file, "tokenizer.ggml.eot_token_id", n_vocab, &mut warnings)?;
    let eom = get_id(file, "tokenizer.ggml.eom_token_id", n_vocab, &mut warnings)?;
    let unk = get_id(
        file,
        "tokenizer.ggml.unknown_token_id",
        n_vocab,
        &mut warnings,
    )?;
    // §2.3.7: the metadata key, then (BOS of byte-level BPE) the entry's `add_bos`, then the
    // component's; neither is unsupported (Polypous doesn't guess).
    let add_bos = match get_bool(file, "tokenizer.ggml.add_bos_token")? {
        Some(b) => b,
        None => pre
            .as_ref()
            .and_then(|(e, _)| e.add_bos)
            .or(lists.add_bos)
            .ok_or_else(|| {
                unsupported(
                    "the file has no tokenizer.ggml.add_bos_token and the definition no add_bos",
                )
            })?,
    };
    let add_eos = match get_bool(file, "tokenizer.ggml.add_eos_token")? {
        Some(b) => b,
        None => lists.add_eos.ok_or_else(|| {
            unsupported(
                "the file has no tokenizer.ggml.add_eos_token and the definition no add_eos",
            )
        })?,
    };
    if add_bos && bos.is_none() {
        return Err(unsupported(
            "the tokenizer adds a BOS token but has no valid `tokenizer.ggml.bos_token_id`",
        ));
    }
    if add_eos && eos.is_none() {
        return Err(unsupported(
            "the tokenizer adds an EOS token but has no valid `tokenizer.ggml.eos_token_id`",
        ));
    }
    let (add_space_prefix, prepend_first) = if model == Model::SentencePieceBpe {
        (
            get_bool(file, "tokenizer.ggml.add_space_prefix")?.unwrap_or(true),
            get_str(file, "tokenizer.ggml.metaspace.prepend_scheme")? == Some("first"),
        )
    } else {
        (false, false)
    };

    // EOG set (§2.3.4).
    // Tokens detected by name are forced to control type; ids given by a key keep the type the
    // file gives them (owner decision on #148, as llama.cpp at the D4 commit).
    let mut forced: Vec<u32> = Vec::new();
    let mut eog: Vec<i128> = [eos, eot, eom]
        .into_iter()
        .flatten()
        .map(i128::from)
        .collect();
    // A listed text that isn't a token is the normal case (one definition serves many models):
    // logged at debug only (pipelines.md §2.3.6).
    let find = |text: &str, what: &str| {
        let id = lookup.get(text).copied();
        if id.is_none() {
            tracing::debug!(
                "tokenizer: the {what} text {text:?} is not a token of this vocabulary"
            );
        }
        id
    };
    for text in &lists.eog_tokens {
        if let Some(id) = find(text, "eog_tokens") {
            eog.push(i128::from(id));
            forced.push(id);
        }
    }
    let groups = lists.fim_tokens.groups();
    for ((group, key, older, ends), (_, texts)) in FIM_GROUPS.into_iter().zip(groups) {
        let by_key = get_id(file, key, n_vocab, &mut warnings)?;
        let by_older = match older {
            Some(k) => get_id(file, k, n_vocab, &mut warnings)?,
            None => None,
        };
        let id = match by_older.or(by_key) {
            Some(id) => Some(id),
            None => {
                let what = format!("fim_tokens.{group}");
                let id = texts.iter().find_map(|t| lookup.get(t.as_str()).copied());
                if id.is_none() && !texts.is_empty() {
                    tracing::debug!("tokenizer: no {what} text is a token of this vocabulary");
                }
                forced.extend(id);
                id
            }
        };
        if ends && let Some(id) = id {
            eog.push(i128::from(id));
        }
    }
    let eog = finish_eog(eog, n_vocab as u32, &mut warnings);

    // Control-like tokens (control, by the file or forced, and unknown) and special tokens
    // (control-like and user-defined).
    for id in forced {
        ttypes[id as usize] = TokenType::Control;
    }
    let mut control = vec![false; n_vocab];
    let mut special = vec![false; n_vocab];
    for (i, t) in ttypes.iter().enumerate() {
        match t {
            TokenType::Control | TokenType::Unknown => {
                control[i] = true;
                special[i] = true;
            }
            TokenType::UserDefined => special[i] = true,
            _ => {}
        }
    }
    // `strip_after_special`: the ids of its `except` texts that are tokens.
    let strip_except: Option<Vec<u32>> = lists.strip_after_special.as_ref().map(|s| {
        s.except
            .iter()
            .filter_map(|t| find(t, "strip_after_special.except"))
            .collect()
    });
    let mut specials: Vec<SplitToken> = (0..n_vocab)
        .filter(|&i| special[i])
        .map(|i| SplitToken {
            id: i as u32,
            text: texts[i].clone(),
            control: control[i],
            rstrip: strip_except
                .as_ref()
                .is_some_and(|except| !except.contains(&(i as u32))),
        })
        .collect();
    specials.sort_by(|a, b| b.text.len().cmp(&a.text.len()).then(a.id.cmp(&b.id)));

    // The BPE model for raw fragments.
    let vocab: Vocab = lookup.iter().map(|(t, &i)| ((*t).to_string(), i)).collect();
    let bpe = match model {
        Model::ByteLevelBpe => {
            let merges = merges.ok_or_else(|| unsupported("no merges"))?;
            let mut list = Vec::with_capacity(merges.len());
            let mut seen = std::collections::HashSet::with_capacity(merges.len());
            for (i, m) in merges.iter().enumerate() {
                let s = m.as_str().unwrap_or_default();
                // The first space at byte index ≥ 1 (a space is never inside a multi-byte
                // character, so the split is on character boundaries).
                let split = s.bytes().skip(1).position(|b| b == b' ').map(|p| p + 1);
                let Some(split) = split else {
                    return Err(unsupported(format!(
                        "merge {i} of `tokenizer.ggml.merges` ({s:?}) has no space separating two parts"
                    )));
                };
                let (a, b) = (&s[..split], &s[split + 1..]);
                // The first occurrence of a pair has its rank (llama.cpp's `bpe_ranks.emplace`).
                if seen.insert((a, b)) {
                    list.push((a.to_string(), b.to_string()));
                }
            }
            let (entry, splitter) = pre
                .as_ref()
                .ok_or_else(|| unsupported("no pre-tokenizer"))?;
            let model = BPE::builder()
                .vocab_and_merges(vocab, list)
                .ignore_merges(entry.ignore_merges)
                .build()
                .map_err(|e| unsupported(format!("the BPE model can't be built: {e}")))?;
            let mut t = Tk::new(ModelWrapper::BPE(model));
            // Every match a piece of its own (`Isolated`), then the byte-level mapping per piece.
            t.with_pre_tokenizer(Some(PreTok::Sequence(vec![
                PreTok::Split(Arc::clone(splitter)),
                PreTok::Wrapped(PreTokenizerWrapper::ByteLevel(ByteLevel::new(
                    false, true, false,
                ))),
            ])));
            t
        }
        Model::SentencePieceBpe => {
            let scores = scores.ok_or_else(|| unsupported("no scores"))?;
            let score: Vec<f32> = scores
                .iter()
                .take(n_vocab)
                .map(|v| match v {
                    MetadataValue::F32(f) => f,
                    MetadataValue::I32(i) => i as f32,
                    _ => 0.0,
                })
                .collect();
            let merges = derive_merges(&texts, &ttypes, &score, &lookup)?;
            let unk_id = unk.unwrap_or(0) as usize;
            let model = BPE::builder()
                .vocab_and_merges(vocab, merges)
                .byte_fallback(true)
                .unk_token(texts[unk_id].clone())
                .fuse_unk(true)
                .build()
                .map_err(|e| unsupported(format!("the BPE model can't be built: {e}")))?;
            Tk::new(ModelWrapper::BPE(model))
        }
    };

    // Pieces (§2.3.5).
    let inv = CharToByte::new();
    let pieces = build_pieces(n_vocab, |i, out| {
        // Control-like, unused and undefined-type tokens give no bytes (llama.cpp's
        // `token_to_piece` gives nothing for the last two either).
        if control[i] || matches!(ttypes[i], TokenType::Unused | TokenType::Undefined) {
            return;
        }
        let t = &texts[i];
        match (model, ttypes[i]) {
            (_, TokenType::UserDefined) if model == Model::ByteLevelBpe => {
                out.extend_from_slice(t.as_bytes())
            }
            (Model::ByteLevelBpe, _) => inv.decode_into(t, out),
            (Model::SentencePieceBpe, TokenType::Byte) if byte_token(t).is_some() => {
                out.push(byte_token(t).unwrap_or_default());
            }
            (Model::SentencePieceBpe, _) => out.extend_from_slice(t.replace('▁', " ").as_bytes()),
        }
    });

    let token = |id: Option<u32>| {
        id.map(|id| SpecialToken {
            id,
            text: texts[id as usize].clone(),
        })
    };
    let common = Common {
        n_vocab: n_vocab as u32,
        bos: token(bos),
        eos: token(eos),
        add_bos,
        add_eos,
        eog,
        control,
        pieces,
        strip: if model == Model::SentencePieceBpe && (add_space_prefix || prepend_first) {
            Strip::Pieces {
                first_id: add_space_prefix,
                until_not_control: prepend_first,
            }
        } else {
            Strip::None
        },
        warnings,
    };
    let engine = GgufTokenizer {
        model,
        specials,
        bpe,
        add_space_prefix,
        prepend_first,
        bos,
        eos,
    };
    Ok(Tokenizer::new(common, Engine::Gguf(Box::new(engine))))
}

/// The merges of a SentencePiece-style (`llama`) vocabulary (§2.3.1): for every normal token `t`
/// and every split of `t` at a character boundary into two normal tokens `a`, `b`, the merge
/// `(a, b)`; ordered by the score of `t` (highest first), then its id, then the length of `a` in
/// characters. A pair that occurs again (a duplicate text) keeps its first rank.
fn derive_merges(
    texts: &[String],
    types: &[TokenType],
    score: &[f32],
    lookup: &HashMap<&str, u32>,
) -> Result<Vec<(String, String)>, TokenizerError> {
    let normal = |s: &str| {
        lookup
            .get(s)
            .is_some_and(|&id| types.get(id as usize) == Some(&TokenType::Normal))
    };
    // Bound the work before doing it: every split looks up both parts, so a token of `L` bytes
    // costs about `L²` bytes of hashing.
    let work: u64 = texts
        .iter()
        .zip(types)
        .filter(|(_, t)| **t == TokenType::Normal)
        .map(|(s, _)| (s.len() as u64).pow(2))
        .sum();
    if work > MAX_MERGE_DERIVATION_WORK {
        return Err(unsupported(format!(
            "deriving the merges would hash {work} bytes (the sum of the squared lengths of the normal tokens); at most {MAX_MERGE_DERIVATION_WORK} are allowed"
        )));
    }
    // (score of t, id of t, chars of a, byte split) for every candidate.
    let mut found: Vec<(f32, u32, u32, u32)> = Vec::new();
    let mut bytes: u64 = 0;
    for (id, t) in texts.iter().enumerate() {
        if types.get(id) != Some(&TokenType::Normal) {
            continue;
        }
        for (n, (split, _)) in t.char_indices().skip(1).enumerate() {
            if normal(&t[..split]) && normal(&t[split..]) {
                bytes += t.len() as u64;
                if found.len() >= MAX_MERGES || bytes > MAX_DERIVED_MERGE_BYTES {
                    return Err(unsupported(format!(
                        "the vocabulary gives more than {MAX_MERGES} merges or more than {MAX_DERIVED_MERGE_BYTES} bytes of merge text"
                    )));
                }
                let s = score.get(id).copied().unwrap_or(0.0);
                found.push((s, id as u32, n as u32 + 1, split as u32));
            }
        }
    }
    found.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
    let mut seen = std::collections::HashSet::with_capacity(found.len());
    let mut merges = Vec::with_capacity(found.len());
    for (_, id, _, split) in found {
        let t = &texts[id as usize];
        let (a, b) = t.split_at(split as usize);
        if seen.insert((a, b)) {
            merges.push((a.to_string(), b.to_string()));
        }
    }
    tracing::debug!("derived {} merges from the scores", merges.len());
    Ok(merges)
}

/// A piece of the split: a special token, or a raw byte range of the text.
enum Part {
    Special(u32),
    Raw(usize, usize),
}

impl GgufTokenizer {
    /// §2.3.1 step 1 on `text`. With `parse_special` false, control-like tokens are not split out.
    fn partition(&self, text: &str, parse_special: bool) -> Vec<Part> {
        let mut parts = Vec::new();
        if text.is_empty() {
            return parts;
        }
        parts.push(Part::Raw(0, text.len()));
        for st in &self.specials {
            if !parse_special && st.control {
                continue;
            }
            let mut next = Vec::with_capacity(parts.len());
            for p in parts {
                let Part::Raw(mut start, end) = p else {
                    next.push(p);
                    continue;
                };
                loop {
                    let Some(m) = text[start..end].find(&st.text).map(|m| start + m) else {
                        if start < end {
                            next.push(Part::Raw(start, end));
                        }
                        break;
                    };
                    if m > start {
                        next.push(Part::Raw(start, m));
                    }
                    next.push(Part::Special(st.id));
                    start = m + st.text.len();
                    if st.rstrip {
                        while start < end
                            && matches!(
                                text.as_bytes()[start],
                                b' ' | b'\t' | b'\n' | 0x0B | 0x0C | b'\r'
                            )
                        {
                            start += 1;
                        }
                    }
                }
            }
            parts = next;
        }
        parts
    }

    /// The byte ranges of the control-like tokens' texts in `text` (pipelines.md §2.2.1 step 1):
    /// longest first, each splitting the remaining raw ranges at every non-overlapping occurrence,
    /// left to right; no strip. Sorted by start.
    pub(crate) fn special_occurrences(&self, text: &str) -> Vec<(usize, usize)> {
        let mut raw = vec![(0, text.len())];
        let mut found = Vec::new();
        for st in self.specials.iter().filter(|s| s.control) {
            if raw.is_empty() {
                break;
            }
            let mut next = Vec::with_capacity(raw.len());
            for (mut start, end) in raw {
                while let Some(m) = text[start..end].find(&st.text).map(|m| start + m) {
                    if m > start {
                        next.push((start, m));
                    }
                    found.push((m, m + st.text.len()));
                    start = m + st.text.len();
                }
                if start < end {
                    next.push((start, end));
                }
            }
            raw = next;
        }
        found.sort_unstable();
        found
    }

    pub(crate) fn split_special<'a>(&self, text: &'a str) -> Vec<Fragment<'a>> {
        self.partition(text, true)
            .into_iter()
            .map(|p| match p {
                Part::Special(id) => Fragment::Special(id),
                Part::Raw(a, b) => Fragment::text(&text[a..b]),
            })
            .collect()
    }

    /// Tokenizes one raw fragment by the model (§2.3.1 step 3).
    fn raw(
        &self,
        text: &str,
        prepend: &mut bool,
        out: &mut Vec<u32>,
    ) -> Result<(), TokenizerError> {
        let input: Cow<'_, str> = match self.model {
            Model::ByteLevelBpe => Cow::Borrowed(text),
            Model::SentencePieceBpe => {
                let mut s = text.replace(' ', "▁");
                if *prepend && (!self.prepend_first || !s.starts_with('▁')) {
                    s.insert(0, '▁');
                }
                *prepend = false;
                Cow::Owned(s)
            }
        };
        let enc = self
            .bpe
            .encode_fast(input.as_ref(), false)
            .map_err(|e| encode_error(&e))?;
        out.extend_from_slice(enc.get_ids());
        Ok(())
    }

    fn special(&self, id: u32, prepend: &mut bool, out: &mut Vec<u32>) {
        out.push(id);
        *prepend = self.add_space_prefix && !self.prepend_first;
    }

    pub(crate) fn encode(
        &self,
        common: &Common,
        text: &str,
        add_special: bool,
    ) -> Result<Vec<u32>, TokenizerError> {
        self.encode_fragments(common, &[Fragment::text(text)], add_special)
    }

    pub(crate) fn encode_fragments(
        &self,
        common: &Common,
        fragments: &[Fragment<'_>],
        add_special: bool,
    ) -> Result<Vec<u32>, TokenizerError> {
        let mut out = Vec::new();
        if add_special
            && common.add_bos
            && let Some(bos) = self.bos
        {
            out.push(bos);
        }
        let mut prepend = self.add_space_prefix;
        for f in fragments {
            match f {
                Fragment::Special(id) => self.special(*id, &mut prepend, &mut out),
                Fragment::Text {
                    text,
                    parse_special,
                } => {
                    for p in self.partition(text, *parse_special) {
                        match p {
                            Part::Special(id) => self.special(id, &mut prepend, &mut out),
                            Part::Raw(a, b) => self.raw(&text[a..b], &mut prepend, &mut out)?,
                        }
                    }
                }
            }
        }
        if add_special
            && common.add_eos
            && let Some(eos) = self.eos
        {
            out.push(eos);
        }
        Ok(out)
    }
}
