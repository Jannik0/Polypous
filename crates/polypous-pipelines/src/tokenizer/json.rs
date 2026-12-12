//! Reading the JSON files of an HF directory (`docs/specs/polyp-format.md` §6.2): a UTF-8 JSON
//! object within its size limit, nesting ≤ 128, no duplicate keys. `tokenizer.json` is walked
//! without building it, counting the vocabulary, merges and added tokens (pipelines.md §2.3.2,
//! §2.3.3) before the `tokenizers` crate allocates anything for them.

use std::collections::HashSet;
use std::fmt;

use serde::de::{self, DeserializeSeed, Deserializer, MapAccess, SeqAccess, Visitor};
use serde_json::{Map, Number, Value};

/// JSON nesting limit (§6.2).
pub(crate) const MAX_JSON_DEPTH: usize = 128;

/// What the walk found in `tokenizer.json`.
#[derive(Debug, Default)]
pub(crate) struct TokenizerJsonScan {
    /// `model.type`.
    pub model_type: Option<String>,
    /// Entries of `model.vocab` and the largest integer id among them.
    pub vocab_len: u64,
    pub vocab_max_id: Option<u64>,
    /// Entries of `model.merges`.
    pub merges_len: u64,
    /// Entries of `added_tokens` and the largest integer `id` among them.
    pub added_len: u64,
    pub added_max_id: Option<u64>,
    /// `decoder`, built (it is small).
    pub decoder: Option<Value>,
    /// `pre_tokenizer`, built (it is small).
    pub pre_tokenizer: Option<Value>,
    /// `normalizer`, built (it is small, a `Precompiled` table at most a few hundred KB).
    pub normalizer: Option<Value>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// The top-level object of `tokenizer.json`.
    Root,
    /// `model`.
    Model,
    /// `model.vocab`.
    Vocab,
    /// `model.merges`.
    Merges,
    /// `added_tokens`.
    Added,
    /// One entry of `added_tokens`.
    AddedEntry,
    /// An integer id to record (vocabulary value, added token `id`).
    VocabId,
    AddedId,
    /// `model.type`.
    ModelType,
    /// Anything else: checked, not kept.
    Skip,
    /// Checked and built as a `serde_json::Value`.
    Build,
}

struct Node<'s> {
    kind: Kind,
    depth: usize,
    scan: &'s mut TokenizerJsonScan,
}

impl<'de> DeserializeSeed<'de> for Node<'_> {
    type Value = Option<Value>;

    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Option<Value>, D::Error> {
        d.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for Node<'_> {
    type Value = Option<Value>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a JSON value")
    }

    fn visit_bool<E: de::Error>(self, v: bool) -> Result<Option<Value>, E> {
        Ok((self.kind == Kind::Build).then_some(Value::Bool(v)))
    }

    fn visit_i64<E: de::Error>(self, v: i64) -> Result<Option<Value>, E> {
        if v >= 0 {
            return self.visit_u64(v as u64);
        }
        Ok((self.kind == Kind::Build).then(|| Value::Number(v.into())))
    }

    fn visit_u64<E: de::Error>(self, v: u64) -> Result<Option<Value>, E> {
        match self.kind {
            Kind::VocabId => {
                self.scan.vocab_max_id = Some(self.scan.vocab_max_id.map_or(v, |m| m.max(v)));
            }
            Kind::AddedId => {
                self.scan.added_max_id = Some(self.scan.added_max_id.map_or(v, |m| m.max(v)));
            }
            _ => {}
        }
        Ok((self.kind == Kind::Build).then(|| Value::Number(v.into())))
    }

    fn visit_f64<E: de::Error>(self, v: f64) -> Result<Option<Value>, E> {
        Ok(if self.kind == Kind::Build {
            Some(Number::from_f64(v).map_or(Value::Null, Value::Number))
        } else {
            None
        })
    }

    fn visit_str<E: de::Error>(self, v: &str) -> Result<Option<Value>, E> {
        if self.kind == Kind::ModelType {
            self.scan.model_type = Some(v.to_string());
        }
        Ok((self.kind == Kind::Build).then(|| Value::String(v.to_string())))
    }

    fn visit_unit<E: de::Error>(self) -> Result<Option<Value>, E> {
        Ok((self.kind == Kind::Build).then_some(Value::Null))
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Option<Value>, A::Error> {
        too_deep(self.depth)?;
        let child = match self.kind {
            Kind::Added => Kind::AddedEntry,
            Kind::Build => Kind::Build,
            _ => Kind::Skip,
        };
        let mut items = Vec::new();
        let mut n = 0u64;
        while let Some(v) = seq.next_element_seed(Node {
            kind: child,
            depth: self.depth + 1,
            scan: self.scan,
        })? {
            n += 1;
            if self.kind == Kind::Build {
                items.push(v.unwrap_or(Value::Null));
            }
        }
        match self.kind {
            Kind::Merges => self.scan.merges_len = n,
            Kind::Added => self.scan.added_len = n,
            _ => {}
        }
        Ok((self.kind == Kind::Build).then_some(Value::Array(items)))
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Option<Value>, A::Error> {
        too_deep(self.depth)?;
        let mut keys = HashSet::new();
        let mut built = Map::new();
        let mut n = 0u64;
        while let Some(key) = map.next_key::<String>()? {
            if !keys.insert(key.clone()) {
                return Err(de::Error::custom(format!("duplicate key `{key}`")));
            }
            n += 1;
            let child = match (self.kind, key.as_str()) {
                (Kind::Root, "model") => Kind::Model,
                (Kind::Root, "added_tokens") => Kind::Added,
                (Kind::Root, "decoder" | "pre_tokenizer" | "normalizer") => Kind::Build,
                (Kind::Model, "vocab") => Kind::Vocab,
                (Kind::Model, "merges") => Kind::Merges,
                (Kind::Model, "type") => Kind::ModelType,
                (Kind::Vocab, _) => Kind::VocabId,
                (Kind::AddedEntry, "id") => Kind::AddedId,
                (Kind::Build, _) => Kind::Build,
                _ => Kind::Skip,
            };
            let v = map.next_value_seed(Node {
                kind: child,
                depth: self.depth + 1,
                scan: self.scan,
            })?;
            match (self.kind, key.as_str()) {
                (Kind::Root, "decoder") => self.scan.decoder = v,
                (Kind::Root, "pre_tokenizer") => self.scan.pre_tokenizer = v,
                (Kind::Root, "normalizer") => self.scan.normalizer = v,
                (Kind::Build, _) => {
                    built.insert(key, v.unwrap_or(Value::Null));
                }
                _ => {}
            }
        }
        if self.kind == Kind::Vocab {
            self.scan.vocab_len = n;
        }
        Ok((self.kind == Kind::Build).then_some(Value::Object(built)))
    }
}

/// `depth` is the container's nesting level (the top-level object is 1).
fn too_deep<E: de::Error>(depth: usize) -> Result<(), E> {
    if depth > MAX_JSON_DEPTH {
        return Err(E::custom(format!("nesting deeper than {MAX_JSON_DEPTH}")));
    }
    Ok(())
}

fn walk(bytes: &[u8], kind: Kind, scan: &mut TokenizerJsonScan) -> Result<Option<Value>, String> {
    if std::str::from_utf8(bytes).is_err() {
        return Err("not UTF-8".into());
    }
    let first = bytes.iter().find(|b| !b.is_ascii_whitespace());
    if first != Some(&b'{') {
        return Err("not a JSON object".into());
    }
    let mut d = serde_json::Deserializer::from_slice(bytes);
    // `too_deep` bounds the nesting at 128 containers (serde_json's own limit stops at 127).
    d.disable_recursion_limit();
    let v = Node {
        kind,
        depth: 1,
        scan,
    }
    .deserialize(&mut d)
    .map_err(|e| e.to_string())?;
    d.end().map_err(|e| e.to_string())?;
    Ok(v)
}

/// Checks `tokenizer.json` (§6.2) and counts what §2.3.3 limits.
pub(crate) fn scan_tokenizer_json(bytes: &[u8]) -> Result<TokenizerJsonScan, String> {
    let mut scan = TokenizerJsonScan::default();
    walk(bytes, Kind::Root, &mut scan)?;
    Ok(scan)
}

/// Checks a small JSON file of the directory (§6.2) and returns its object.
pub(crate) fn parse_object(bytes: &[u8]) -> Result<Map<String, Value>, String> {
    let mut scan = TokenizerJsonScan::default();
    match walk(bytes, Kind::Build, &mut scan)? {
        Some(Value::Object(m)) => Ok(m),
        _ => Err("not a JSON object".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scan_counts_and_checks() {
        let j = br#"{"added_tokens":[{"id":5,"content":"<s>"},{"id":9}],
            "decoder":{"type":"ByteLevel"},
            "model":{"type":"BPE","vocab":{"a":0,"b":7,"c":3},"merges":["a b",["b","c"]]}}"#;
        let s = scan_tokenizer_json(j).unwrap();
        assert_eq!(s.model_type.as_deref(), Some("BPE"));
        assert_eq!((s.vocab_len, s.vocab_max_id), (3, Some(7)));
        assert_eq!(s.merges_len, 2);
        assert_eq!((s.added_len, s.added_max_id), (2, Some(9)));
        assert_eq!(s.decoder, Some(serde_json::json!({"type": "ByteLevel"})));
    }

    #[test]
    fn rejects_duplicates_depth_and_non_objects() {
        assert!(
            scan_tokenizer_json(br#"{"model":{"vocab":{"a":1,"a":2}}}"#)
                .unwrap_err()
                .contains("duplicate key")
        );
        assert!(parse_object(br#"{"a":1,"a":1}"#).is_err());
        assert!(parse_object(b"[1]").is_err());
        assert!(parse_object(b"\xEF\xBB\xBF{}").is_err());
        assert!(parse_object(b"{} x").is_err());
        assert!(parse_object(b"{\"a\":\"\xFF\"}").is_err());
        let deep = format!("{{\"a\":{}1{}}}", "[".repeat(127), "]".repeat(127));
        assert!(parse_object(deep.as_bytes()).is_ok());
        let deeper = format!("{{\"a\":{}1{}}}", "[".repeat(128), "]".repeat(128));
        assert!(parse_object(deeper.as_bytes()).is_err());
        let m = parse_object(br#"{"x":[1,-2,0.5,null,true,"s"]}"#).unwrap();
        assert_eq!(m["x"], serde_json::json!([1, -2, 0.5, null, true, "s"]));
    }
}
