//! The `hf_json` tokenizer (`docs/specs/pipelines.md` §2.3.2): the directory's `tokenizer.json`
//! loaded with the `tokenizers` crate (the single source of truth for ids), BOS/EOS from
//! `tokenizer_config.json`, the EOG set from `generation_config.json`, `config.json` and the EOS
//! token (§2.3.4). Regex `Split` pre-tokenizers run on the bounded splitter (§2.3.9) instead of
//! `tokenizers`' regex engine, and only the components §2.3.2 lists are accepted.

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::{Arc, OnceLock};

use polypous_polyp::split_pattern::SplitPattern;
use serde_json::{Map, Value};
use tokenizers::Model;
use tokenizers::models::ModelWrapper;
use tokenizers::pre_tokenizers::PreTokenizerWrapper;
use tokenizers::pre_tokenizers::metaspace::PrependScheme;
use tokenizers::pre_tokenizers::split::SplitPattern as TkSplitPattern;
use tokenizers::{
    Encoding, OffsetReferential, OffsetType, SplitDelimiterBehavior, Token,
    Tokenizer as TkTokenizer, TokenizerBuilder,
};

use super::bytelevel::CharToByte;
use super::json::{parse_object, scan_tokenizer_json};
use super::split::{PreTok, Splitter, Tk, encode_error};
use super::{
    Common, Engine, Fragment, MAX_ADDED_TOKENS, MAX_MERGES, MAX_VOCAB, SpecialToken, Strip,
    Tokenizer, TokenizerError, build_pieces, byte_token, finish_eog,
};

/// `tokenizer.json`'s size limit (polyp-format.md §6.2).
pub(crate) const MAX_TOKENIZER_JSON_BYTES: u64 = 64 * 1024 * 1024;
/// `tokenizer_config.json`'s.
pub(crate) const MAX_TOKENIZER_CONFIG_BYTES: u64 = 16 * 1024 * 1024;
/// `config.json`'s and `generation_config.json`'s.
pub(crate) const MAX_SMALL_JSON_BYTES: u64 = 1024 * 1024;

/// How pieces are made (§2.3.5), from the decoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Decoding {
    /// `ByteLevel`.
    ByteLevel,
    /// `Sequence[Replace("▁", " "), ByteFallback, Fuse, Strip(" ", n, 0)?]`.
    ByteFallback,
}

/// The tokenizer variants `encode_fragments` needs: special-token parsing on or off, and for a
/// `Metaspace` pre-tokenizer with `prepend_scheme: "first"`, the scheme `never` for a fragment
/// that doesn't start the text.
struct Variants {
    plain: OnceLock<Tk>,
    never: OnceLock<Tk>,
    never_plain: OnceLock<Tk>,
}

pub(crate) struct HfTokenizer {
    tok: Tk,
    n_vocab: u32,
    /// Ids of the added tokens with `special: true`.
    special: HashSet<u32>,
    /// The pre-tokenizer has a `Metaspace` with `prepend_scheme: "first"`.
    metaspace_first: bool,
    variants: Variants,
}

fn unsupported(m: impl Into<String>) -> TokenizerError {
    TokenizerError::Unsupported(m.into())
}

/// Reads a file of the directory: `Ok(None)` if it doesn't exist; at most `max` bytes.
fn read_file(path: &Path, max: u64) -> Result<Option<Vec<u8>>, TokenizerError> {
    let name = path.file_name().map_or_else(
        || path.display().to_string(),
        |n| n.to_string_lossy().into_owned(),
    );
    let meta = match std::fs::metadata(path) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => {
            return Err(TokenizerError::Io(format!(
                "could not read {}: {e}",
                path.display()
            )));
        }
    };
    if meta.len() > max {
        return Err(unsupported(format!(
            "{name} is {} bytes, more than {max}",
            meta.len()
        )));
    }
    use std::io::Read;
    let mut bytes = Vec::new();
    std::fs::File::open(path)
        .and_then(|f| f.take(max + 1).read_to_end(&mut bytes))
        .map_err(|e| TokenizerError::Io(format!("could not read {}: {e}", path.display())))?;
    if bytes.len() as u64 > max {
        return Err(unsupported(format!("{name} is more than {max} bytes")));
    }
    Ok(Some(bytes))
}

fn read_object(path: &Path, max: u64) -> Result<Option<Map<String, Value>>, TokenizerError> {
    let Some(bytes) = read_file(path, max)? else {
        return Ok(None);
    };
    let name = path
        .file_name()
        .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
    parse_object(&bytes)
        .map(Some)
        .map_err(|e| unsupported(format!("{name}: {e}")))
}

/// The decoder of §2.3.2, from `tokenizer.json`'s `decoder`: how pieces are made and how many
/// leading spaces are stripped.
fn decoding(decoder: Option<&Value>) -> Result<(Decoding, usize), TokenizerError> {
    let bad = || {
        unsupported(
            "the decoder of tokenizer.json must be `ByteLevel` or a `Sequence` of `Replace(\"▁\", \" \")`, `ByteFallback`, `Fuse` and an optional `Strip(\" \", n, 0)`",
        )
    };
    let ty = |v: &Value| v.get("type").and_then(Value::as_str).map(str::to_string);
    let Some(d) = decoder else {
        return Err(bad());
    };
    match ty(d).as_deref() {
        Some("ByteLevel") => Ok((Decoding::ByteLevel, 0)),
        Some("Sequence") => {
            let items = d
                .get("decoders")
                .and_then(Value::as_array)
                .ok_or_else(bad)?;
            let replace_ok = |v: &Value| {
                ty(v).as_deref() == Some("Replace")
                    && v.get("pattern")
                        .and_then(|p| p.get("String"))
                        .and_then(Value::as_str)
                        == Some("▁")
                    && v.get("content").and_then(Value::as_str) == Some(" ")
            };
            match items.as_slice() {
                [r, b, f, rest @ ..]
                    if replace_ok(r)
                        && ty(b).as_deref() == Some("ByteFallback")
                        && ty(f).as_deref() == Some("Fuse") =>
                {
                    match rest {
                        [] => Ok((Decoding::ByteFallback, 0)),
                        [s] if ty(s).as_deref() == Some("Strip")
                            && s.get("content").and_then(Value::as_str) == Some(" ")
                            && s.get("stop").and_then(Value::as_u64) == Some(0) =>
                        {
                            let n = s.get("start").and_then(Value::as_u64).ok_or_else(bad)?;
                            Ok((
                                Decoding::ByteFallback,
                                usize::try_from(n).map_err(|_| bad())?,
                            ))
                        }
                        _ => Err(bad()),
                    }
                }
                _ => Err(bad()),
            }
        }
        _ => Err(bad()),
    }
}

/// A `bos_token`/`eos_token` of `tokenizer_config.json`: a string, or an object with a string
/// `content`; absent or null: none.
fn config_token(cfg: &Map<String, Value>, key: &str) -> Result<Option<String>, TokenizerError> {
    match cfg.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.clone())),
        Some(Value::Object(o)) => match o.get("content") {
            Some(Value::String(s)) => Ok(Some(s.clone())),
            _ => Err(unsupported(format!(
                "tokenizer_config.json: `{key}` is an object without a string `content`"
            ))),
        },
        Some(_) => Err(unsupported(format!(
            "tokenizer_config.json: `{key}` must be a string, an object with `content`, or null"
        ))),
    }
}

/// `eos_token_id` of `generation_config.json` or `config.json`: an integer or an array of
/// integers; absent or null: none.
fn eos_ids(
    obj: &Map<String, Value>,
    file: &str,
    out: &mut Vec<i128>,
) -> Result<(), TokenizerError> {
    let int = |v: &Value| {
        v.as_i64()
            .map(i128::from)
            .or_else(|| v.as_u64().map(i128::from))
    };
    match obj.get("eos_token_id") {
        None | Some(Value::Null) => Ok(()),
        Some(Value::Array(items)) => {
            for v in items {
                out.push(int(v).ok_or_else(|| {
                    unsupported(format!("{file}: `eos_token_id` must be integers"))
                })?);
            }
            Ok(())
        }
        Some(v) => {
            out.push(int(v).ok_or_else(|| {
                unsupported(format!(
                    "{file}: `eos_token_id` must be an integer or an array of integers"
                ))
            })?);
            Ok(())
        }
    }
}

fn has_metaspace_first(p: &PreTok) -> bool {
    fn wrapped(p: &PreTokenizerWrapper) -> bool {
        match p {
            PreTokenizerWrapper::Metaspace(m) => m.get_prepend_scheme() == PrependScheme::First,
            PreTokenizerWrapper::Sequence(s) => AsRef::<[PreTokenizerWrapper]>::as_ref(s)
                .iter()
                .any(wrapped),
            _ => false,
        }
    }
    match p {
        PreTok::Wrapped(w) => wrapped(w),
        PreTok::Sequence(items) => items.iter().any(has_metaspace_first),
        PreTok::Split(_) => false,
    }
}

fn set_metaspace_never(p: &mut PreTok) {
    fn wrapped(p: &mut PreTokenizerWrapper) {
        match p {
            PreTokenizerWrapper::Metaspace(m) if m.get_prepend_scheme() == PrependScheme::First => {
                m.set_prepend_scheme(PrependScheme::Never);
            }
            PreTokenizerWrapper::Sequence(s) => {
                for p in AsMut::<[PreTokenizerWrapper]>::as_mut(s) {
                    wrapped(p);
                }
            }
            _ => {}
        }
    }
    match p {
        PreTok::Wrapped(w) => wrapped(w),
        PreTok::Sequence(items) => items.iter_mut().for_each(set_metaspace_never),
        PreTok::Split(_) => {}
    }
}

/// The JSON `type` of a component.
fn component_type(v: &Value) -> &str {
    v.get("type").and_then(Value::as_str).unwrap_or("(no type)")
}

/// Checks `tokenizer.json`'s `pre_tokenizer` against §2.3.2's list before `tokenizers` builds
/// it: none, `Sequence`, `Split`, `ByteLevel` with `use_regex: false`, `Metaspace`. A `Split` with
/// a `Regex` pattern must be `Isolated`, not inverted and in the language of §2.3.9; its splitter
/// is compiled here, by pattern.
fn check_pre_tokenizer(
    v: &Value,
    splitters: &mut HashMap<String, Arc<Splitter>>,
) -> Result<(), TokenizerError> {
    match component_type(v) {
        "Sequence" => {
            let items = v
                .get("pretokenizers")
                .and_then(Value::as_array)
                .ok_or_else(|| {
                    unsupported(
                        "tokenizer.json: a `Sequence` pre-tokenizer without `pretokenizers`",
                    )
                })?;
            for item in items {
                check_pre_tokenizer(item, splitters)?;
            }
            Ok(())
        }
        "Split" => {
            let Some(regex) = v
                .get("pattern")
                .and_then(|p| p.get("Regex"))
                .and_then(Value::as_str)
            else {
                // A `String` pattern is a literal, matched by the `regex` crate's engine, which
                // can't fail (§2.3.2): it stays with `tokenizers`.
                return Ok(());
            };
            let behavior = v.get("behavior").and_then(Value::as_str);
            let invert = v.get("invert").and_then(Value::as_bool);
            if behavior != Some("Isolated") || invert != Some(false) {
                return Err(unsupported(format!(
                    "tokenizer.json: the `Split` pre-tokenizer with the pattern {regex:?} must have `behavior: \"Isolated\"` and `invert: false` (pipelines.md §2.3.2)"
                )));
            }
            if !splitters.contains_key(regex) {
                let origin = "tokenizer.json's `Split` pre-tokenizer".to_string();
                let compiled = SplitPattern::compile(regex).map_err(|e| {
                    unsupported(format!(
                        "tokenizer.json: the `Split` pattern {regex:?} is not a split pattern (pipelines.md §2.3.9): {e}"
                    ))
                })?;
                let splitter = Splitter::new(&compiled, origin).map_err(|e| {
                    unsupported(format!(
                        "tokenizer.json: the `Split` pattern {regex:?}: {e}"
                    ))
                })?;
                splitters.insert(regex.to_string(), Arc::new(splitter));
            }
            Ok(())
        }
        // `use_regex` defaults to true in `tokenizers`.
        "ByteLevel" if v.get("use_regex").and_then(Value::as_bool) == Some(false) => Ok(()),
        "ByteLevel" => Err(unsupported(
            "tokenizer.json: the `ByteLevel` pre-tokenizer with `use_regex: true` runs `tokenizers`' built-in regex, which can fail silently (pipelines.md §2.3.2, M3-9)",
        )),
        "Metaspace" => Ok(()),
        other => Err(unsupported(format!(
            "tokenizer.json: the pre-tokenizer `{other}` is not supported (none, Sequence, Split, ByteLevel with use_regex false, Metaspace; pipelines.md §2.3.2)"
        ))),
    }
}

/// Checks `tokenizer.json`'s `normalizer` (§2.3.2): no `Replace` with a `Regex` pattern, also
/// inside a `Sequence`.
fn check_normalizer(v: &Value) -> Result<(), TokenizerError> {
    match component_type(v) {
        "Sequence" => {
            for item in v
                .get("normalizers")
                .and_then(Value::as_array)
                .map_or(&[][..], Vec::as_slice)
            {
                check_normalizer(item)?;
            }
            Ok(())
        }
        "Replace" => match v
            .get("pattern")
            .and_then(|p| p.get("Regex"))
            .and_then(Value::as_str)
        {
            Some(regex) => Err(unsupported(format!(
                "tokenizer.json: the `Replace` normalizer with the regex pattern {regex:?} is not supported (only `String` patterns, pipelines.md §2.3.2)"
            ))),
            None => Ok(()),
        },
        _ => Ok(()),
    }
}

/// `tokenizers`' pre-tokenizer with every regex `Split` on its splitter (checked and compiled by
/// [`check_pre_tokenizer`]).
fn convert_pre_tokenizer(
    p: &PreTokenizerWrapper,
    splitters: &HashMap<String, Arc<Splitter>>,
) -> Result<PreTok, TokenizerError> {
    match p {
        PreTokenizerWrapper::Sequence(s) => Ok(PreTok::Sequence(
            AsRef::<[PreTokenizerWrapper]>::as_ref(s)
                .iter()
                .map(|p| convert_pre_tokenizer(p, splitters))
                .collect::<Result<_, _>>()?,
        )),
        PreTokenizerWrapper::Split(split) => match &split.pattern {
            TkSplitPattern::Regex(r) => {
                if split.behavior != SplitDelimiterBehavior::Isolated || split.invert {
                    return Err(unsupported(format!(
                        "tokenizer.json: the `Split` pattern {r:?} must be `Isolated` and not inverted"
                    )));
                }
                splitters
                    .get(r)
                    .map(|s| PreTok::Split(Arc::clone(s)))
                    .ok_or_else(|| {
                        unsupported(format!(
                            "tokenizer.json: the `Split` pattern {r:?} was not checked"
                        ))
                    })
            }
            TkSplitPattern::String(_) => Ok(PreTok::Wrapped(p.clone())),
        },
        PreTokenizerWrapper::ByteLevel(b) if b.use_regex => Err(unsupported(
            "tokenizer.json: the `ByteLevel` pre-tokenizer with `use_regex: true` is not supported",
        )),
        PreTokenizerWrapper::ByteLevel(_) | PreTokenizerWrapper::Metaspace(_) => {
            Ok(PreTok::Wrapped(p.clone()))
        }
        _ => Err(unsupported(
            "tokenizer.json: a pre-tokenizer that pipelines.md §2.3.2 doesn't list",
        )),
    }
}

/// The tokenizer `tokenizers` loaded, rebuilt with [`PreTok`] as its pre-tokenizer.
fn rebuild(
    tok: &TkTokenizer,
    splitters: &HashMap<String, Arc<Splitter>>,
) -> Result<Tk, TokenizerError> {
    let pre = tok
        .get_pre_tokenizer()
        .map(|p| convert_pre_tokenizer(p, splitters))
        .transpose()?;
    TokenizerBuilder::new()
        .with_model(tok.get_model().clone())
        .with_normalizer(tok.get_normalizer().cloned())
        .with_pre_tokenizer(pre)
        .with_post_processor(tok.get_post_processor().cloned())
        .with_decoder(tok.get_decoder().cloned())
        .with_added_vocabulary(tok.get_added_vocabulary().clone())
        .with_truncation(None)
        .with_padding(None)
        .build()
        .map_err(|e| unsupported(format!("tokenizer.json can't be rebuilt: {e}")))
}

pub(crate) fn build(dir: &Path) -> Result<Tokenizer, TokenizerError> {
    let mut warnings = Vec::new();
    let tj = dir.join("tokenizer.json");
    let bytes = read_file(&tj, MAX_TOKENIZER_JSON_BYTES)?
        .ok_or_else(|| unsupported("the model directory has no tokenizer.json"))?;
    // §2.3.3: count before the `tokenizers` crate builds anything.
    let scan =
        scan_tokenizer_json(&bytes).map_err(|e| unsupported(format!("tokenizer.json: {e}")))?;
    if scan.model_type.as_deref() != Some("BPE") {
        return Err(unsupported(format!(
            "the model of tokenizer.json is {}, not BPE",
            scan.model_type
                .as_deref()
                .map_or_else(|| "not given".to_string(), |t| format!("`{t}`"))
        )));
    }
    let max_id = scan.vocab_max_id.max(scan.added_max_id);
    if let Some(m) = max_id
        && m >= MAX_VOCAB as u64
    {
        return Err(unsupported(format!(
            "tokenizer.json has token id {m}; at most {MAX_VOCAB} ids are allowed"
        )));
    }
    if scan.vocab_len > MAX_VOCAB as u64 {
        return Err(unsupported(format!(
            "tokenizer.json has {} vocabulary entries; at most {MAX_VOCAB} are allowed",
            scan.vocab_len
        )));
    }
    if scan.merges_len > MAX_MERGES as u64 {
        return Err(unsupported(format!(
            "tokenizer.json has {} merges; at most {MAX_MERGES} are allowed",
            scan.merges_len
        )));
    }
    if scan.added_len > MAX_ADDED_TOKENS as u64 {
        return Err(unsupported(format!(
            "tokenizer.json has {} added tokens; at most {MAX_ADDED_TOKENS} are allowed",
            scan.added_len
        )));
    }
    let (decoding, strip) = decoding(scan.decoder.as_ref())?;
    // §2.3.2: the accepted pre-tokenizers and normalizers, before `tokenizers` builds them; every
    // regex `Split` compiled for the splitter.
    let mut splitters = HashMap::new();
    if let Some(p) = scan.pre_tokenizer.as_ref().filter(|p| !p.is_null()) {
        check_pre_tokenizer(p, &mut splitters)?;
    }
    if let Some(n) = scan.normalizer.as_ref().filter(|n| !n.is_null()) {
        check_normalizer(n)?;
    }
    let mut loaded = TkTokenizer::from_bytes(&bytes)
        .map_err(|e| unsupported(format!("tokenizer.json can't be loaded: {e}")))?;
    drop(bytes);
    let ModelWrapper::BPE(bpe) = loaded.get_model() else {
        return Err(unsupported("the model of tokenizer.json is not BPE"));
    };
    // An unknown token that isn't in the vocabulary would only fail later, when encoding.
    if let Some(unk) = bpe.get_unk_token()
        && bpe.token_to_id(unk).is_none()
    {
        return Err(unsupported(format!(
            "the unknown token {unk:?} of tokenizer.json is not in its vocabulary"
        )));
    }
    // A prompt must never be cut or padded (decision of #148, see the PR).
    loaded
        .with_truncation(None)
        .map_err(|e| unsupported(format!("tokenizer.json: {e}")))?;
    loaded.with_padding(None);
    let tok = rebuild(&loaded, &splitters)?;
    drop(loaded);

    let added = tok.get_added_tokens_decoder();
    let vocab = tok.get_model().get_vocab();
    let n_vocab = vocab
        .values()
        .chain(added.keys())
        .copied()
        .max()
        .map_or(0, |m| m as usize + 1);
    if n_vocab == 0 {
        return Err(unsupported("tokenizer.json has no tokens"));
    }
    // `tokenizers` assigns added tokens the ids after the model vocabulary, whatever the file
    // says (it only warns); `@tokenizer.vocab_size` (polyp-format.md §5.6) and the graph's logits
    // check use the file's ids, so they must agree.
    let file_n_vocab = max_id.map_or(0, |m| m as usize + 1);
    if n_vocab != file_n_vocab {
        return Err(unsupported(format!(
            "tokenizer.json's largest id gives {file_n_vocab} token ids, but the tokenizer has {n_vocab} (an added token's id is not where `tokenizers` puts it)"
        )));
    }
    if n_vocab > MAX_VOCAB {
        return Err(unsupported(format!(
            "tokenizer.json has {n_vocab} token ids; at most {MAX_VOCAB} are allowed"
        )));
    }

    // BOS/EOS (tokenizer_config.json).
    let cfg = read_object(
        &dir.join("tokenizer_config.json"),
        MAX_TOKENIZER_CONFIG_BYTES,
    )?
    .unwrap_or_default();
    let lookup =
        |text: Option<String>, key: &str| -> Result<Option<SpecialToken>, TokenizerError> {
            let Some(text) = text else { return Ok(None) };
            match tok.token_to_id(&text) {
                Some(id) => Ok(Some(SpecialToken { id, text })),
                None => Err(unsupported(format!(
                    "tokenizer_config.json: the `{key}` {text:?} is not a token of tokenizer.json"
                ))),
            }
        };
    let bos = lookup(config_token(&cfg, "bos_token")?, "bos_token")?;
    let eos = lookup(config_token(&cfg, "eos_token")?, "eos_token")?;
    // Whether encode adds them: the post-processor's work on an empty input.
    let added_ids = tok
        .encode_fast("", true)
        .map_err(|e| {
            unsupported(format!(
                "tokenizer.json: encoding failed: {}",
                encode_error(&e)
            ))
        })?
        .get_ids()
        .to_vec();
    if let Some(&bad) = added_ids.iter().find(|&&id| id as usize >= n_vocab) {
        return Err(unsupported(format!(
            "the post-processor of tokenizer.json adds the id {bad}, not below n_vocab {n_vocab}"
        )));
    }
    let add_bos = bos
        .as_ref()
        .is_some_and(|b| added_ids.first() == Some(&b.id));
    let add_eos = eos
        .as_ref()
        .is_some_and(|e| added_ids.last() == Some(&e.id) && (!add_bos || added_ids.len() >= 2));

    // EOG set (§2.3.4).
    let mut eog: Vec<i128> = Vec::new();
    if let Some(g) = read_object(&dir.join("generation_config.json"), MAX_SMALL_JSON_BYTES)? {
        eos_ids(&g, "generation_config.json", &mut eog)?;
    }
    if let Some(c) = read_object(&dir.join("config.json"), MAX_SMALL_JSON_BYTES)? {
        eos_ids(&c, "config.json", &mut eog)?;
    }
    if let Some(e) = &eos {
        eog.push(i128::from(e.id));
    }
    let eog = finish_eog(eog, n_vocab as u32, &mut warnings);

    // Control-like tokens and pieces.
    let special: HashSet<u32> = added
        .iter()
        .filter(|(_, t)| t.special)
        .map(|(&id, _)| id)
        .collect();
    let mut control = vec![false; n_vocab];
    for &id in special.iter().chain(&eog) {
        if let Some(c) = control.get_mut(id as usize) {
            *c = true;
        }
    }
    let mut texts: Vec<Option<(&str, bool)>> = vec![None; n_vocab];
    for (t, &id) in &vocab {
        if let Some(slot) = texts.get_mut(id as usize) {
            *slot = Some((t.as_str(), false));
        }
    }
    for (&id, t) in &added {
        if let Some(slot) = texts.get_mut(id as usize) {
            *slot = Some((t.content.as_str(), true));
        }
    }
    let inv = CharToByte::new();
    let pieces = build_pieces(n_vocab, |i, out| {
        if control[i] {
            return;
        }
        let Some((t, is_added)) = texts[i] else {
            return;
        };
        match decoding {
            Decoding::ByteLevel if is_added => out.extend_from_slice(t.as_bytes()),
            Decoding::ByteLevel => inv.decode_into(t, out),
            Decoding::ByteFallback => match byte_token(t) {
                Some(b) => out.push(b),
                None => out.extend_from_slice(t.replace('▁', " ").as_bytes()),
            },
        }
    });

    let metaspace_first = tok.get_pre_tokenizer().is_some_and(has_metaspace_first);
    let common = Common {
        n_vocab: n_vocab as u32,
        bos,
        eos,
        add_bos,
        add_eos,
        eog,
        control,
        pieces,
        strip: if strip == 0 {
            Strip::None
        } else {
            Strip::Reply(strip)
        },
        warnings,
    };
    let engine = HfTokenizer {
        tok,
        n_vocab: n_vocab as u32,
        special,
        metaspace_first,
        variants: Variants {
            plain: OnceLock::new(),
            never: OnceLock::new(),
            never_plain: OnceLock::new(),
        },
    };
    Ok(Tokenizer::new(common, Engine::Hf(Box::new(engine))))
}

fn internal(e: tokenizers::Error) -> TokenizerError {
    encode_error(&e)
}

impl HfTokenizer {
    pub(crate) fn encode(&self, text: &str, add_special: bool) -> Result<Vec<u32>, TokenizerError> {
        let enc = self.tok.encode_fast(text, add_special).map_err(internal)?;
        self.checked(enc.get_ids())
    }

    /// The ids, if every one is below `n_vocab` (the graph's logits cover only those).
    fn checked(&self, ids: &[u32]) -> Result<Vec<u32>, TokenizerError> {
        match ids.iter().find(|&&id| id >= self.n_vocab) {
            Some(bad) => Err(TokenizerError::Internal(format!(
                "the tokenizer gave the id {bad}, not below n_vocab {}",
                self.n_vocab
            ))),
            None => Ok(ids.to_vec()),
        }
    }

    /// The special added tokens `tokenizers` matches in `text` (their byte ranges include the
    /// whitespace `lstrip`/`rstrip` consume), and the raw text between them.
    pub(crate) fn split_special<'a>(
        &self,
        text: &'a str,
    ) -> Result<Vec<Fragment<'a>>, TokenizerError> {
        let pre = self
            .tok
            .get_added_vocabulary()
            .extract_and_normalize(self.tok.get_normalizer(), text);
        let mut out = Vec::new();
        let mut raw_start = 0;
        for (_, (start, end), tokens) in
            pre.get_splits(OffsetReferential::Original, OffsetType::Byte)
        {
            let Some(tokens) = tokens else { continue };
            let [t] = tokens.as_slice() else { continue };
            if !self.special.contains(&t.id) {
                continue;
            }
            if start > raw_start {
                let raw = text.get(raw_start..start).ok_or_else(|| {
                    TokenizerError::Internal(
                        "an added token's offsets are not on a character boundary".into(),
                    )
                })?;
                out.push(Fragment::text(raw));
            }
            out.push(Fragment::Special(t.id));
            raw_start = end;
        }
        if raw_start < text.len() {
            let raw = text.get(raw_start..).ok_or_else(|| {
                TokenizerError::Internal(
                    "an added token's offsets are not on a character boundary".into(),
                )
            })?;
            out.push(Fragment::text(raw));
        }
        Ok(out)
    }

    /// The byte ranges of the special added tokens' texts that `tokenizers` matches in `text`
    /// (pipelines.md §2.2.1 step 1): each match's token text inside the range the match consumed
    /// (which includes the whitespace `lstrip`/`rstrip` take), or the whole range if the text
    /// isn't found there (a normalized token). Sorted by start.
    pub(crate) fn special_occurrences(
        &self,
        text: &str,
    ) -> Result<Vec<(usize, usize)>, TokenizerError> {
        let pre = self
            .tok
            .get_added_vocabulary()
            .extract_and_normalize(self.tok.get_normalizer(), text);
        let mut out = Vec::new();
        for (_, (start, end), tokens) in
            pre.get_splits(OffsetReferential::Original, OffsetType::Byte)
        {
            let Some(tokens) = tokens else { continue };
            let [t] = tokens.as_slice() else { continue };
            if !self.special.contains(&t.id) {
                continue;
            }
            let span = text.get(start..end).ok_or_else(|| {
                TokenizerError::Internal(
                    "an added token's offsets are not on a character boundary".into(),
                )
            })?;
            let content = self.tok.id_to_token(t.id).unwrap_or_default();
            match span.find(content.as_str()).filter(|_| !content.is_empty()) {
                Some(k) => out.push((start + k, start + k + content.len())),
                None => out.push((start, end)),
            }
        }
        out.sort_unstable();
        Ok(out)
    }

    /// The tokenizer for a fragment: `never` the `Metaspace` scheme `never` instead of `first`,
    /// `plain` with `encode_special_tokens` (special added tokens not matched). Built on first use.
    fn variant(&self, never: bool, plain: bool) -> &Tk {
        let cell = match (never, plain) {
            (false, false) => return &self.tok,
            (false, true) => &self.variants.plain,
            (true, false) => &self.variants.never,
            (true, true) => &self.variants.never_plain,
        };
        cell.get_or_init(|| {
            let mut t = self.tok.clone();
            if never && let Some(p) = t.get_pre_tokenizer() {
                let mut p = p.clone();
                set_metaspace_never(&mut p);
                t.with_pre_tokenizer(Some(p));
            }
            t.set_encode_special_tokens(plain);
            t
        })
    }

    pub(crate) fn encode_fragments(
        &self,
        fragments: &[Fragment<'_>],
        add_special: bool,
    ) -> Result<Vec<u32>, TokenizerError> {
        let mut encodings = Vec::with_capacity(fragments.len());
        let mut at_start = true;
        for f in fragments {
            match f {
                Fragment::Special(id) => {
                    let content = self.tok.id_to_token(*id).unwrap_or_default();
                    encodings.push(Encoding::from_tokens(
                        vec![Token::new(*id, content, (0, 0))],
                        0,
                    ));
                    at_start = false;
                }
                Fragment::Text {
                    text,
                    parse_special,
                } => {
                    if text.is_empty() {
                        continue;
                    }
                    let never = self.metaspace_first && !at_start;
                    let t = self.variant(never, !parse_special);
                    encodings.push(t.encode_fast(text.as_ref(), false).map_err(internal)?);
                    at_start = false;
                }
            }
        }
        let merged = Encoding::merge(encodings, false);
        let enc = self
            .tok
            .post_process(merged, None, add_special)
            .map_err(internal)?;
        self.checked(enc.get_ids())
    }
}
