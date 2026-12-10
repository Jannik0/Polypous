//! JSON of `.polyp` files and of model directories: parsing under the limits of
//! `docs/specs/polyp-format.md` §3.1 and §3.3, pointers, and helpers for typed conversion.
//!
//! Values are [`polypous_ir::json::Value`]s: object members in document order with duplicate keys
//! kept, so that duplicates are reported with a pointer instead of silently dropped.

use polypous_ir::json::{Number, Value, escape_pointer_token};
use serde::Deserialize;

use crate::diag::{Code, Diagnostics};
use crate::limits;

/// Limits of one JSON document.
#[derive(Debug, Clone, Copy)]
pub(crate) struct JsonLimits {
    pub max_bytes: usize,
    pub max_values: usize,
    pub max_depth: usize,
}

/// The limits of a `.polyp` file (§3.3).
pub(crate) const POLYP_LIMITS: JsonLimits = JsonLimits {
    max_bytes: limits::MAX_FILE_BYTES,
    max_values: limits::MAX_JSON_VALUES,
    max_depth: limits::MAX_JSON_DEPTH,
};

/// Why a document could not be parsed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ParseError {
    TooLarge(String),
    TooDeep(String),
    Syntax(String),
}

impl ParseError {
    pub(crate) fn code(&self) -> Code {
        match self {
            ParseError::TooLarge(_) => Code::DocumentTooLarge,
            ParseError::TooDeep(_) => Code::JsonTooDeep,
            ParseError::Syntax(_) => Code::InvalidJson,
        }
    }

    pub(crate) fn message(&self) -> &str {
        match self {
            ParseError::TooLarge(m) | ParseError::TooDeep(m) | ParseError::Syntax(m) => m,
        }
    }
}

/// Parses a JSON document: the size is checked before anything else, the value count and nesting
/// by a pre-scan before the parser allocates or recurses. A byte order mark and trailing data are
/// syntax errors.
pub(crate) fn parse(bytes: &[u8], lim: JsonLimits) -> Result<Value, ParseError> {
    if bytes.len() > lim.max_bytes {
        return Err(ParseError::TooLarge(format!(
            "the document is {} bytes, more than the limit of {} bytes",
            bytes.len(),
            lim.max_bytes
        )));
    }
    if bytes.starts_with(&[0xef, 0xbb, 0xbf]) {
        return Err(ParseError::Syntax(
            "the document starts with a byte order mark".into(),
        ));
    }
    prescan(bytes, lim)?;
    let mut de = serde_json::Deserializer::from_slice(bytes);
    // serde_json's own limit is 127 levels; the pre-scan bounded the depth to `max_depth`.
    de.disable_recursion_limit();
    let value = Value::deserialize(&mut de)
        .map_err(|e| ParseError::Syntax(format!("invalid JSON: {e}")))?;
    de.end()
        .map_err(|e| ParseError::Syntax(format!("invalid JSON: {e}")))?;
    Ok(value)
}

/// The size, value count and nesting checks of [`parse`] without parsing (for documents read by a
/// streaming visitor).
pub(crate) fn prescan_only(bytes: &[u8], lim: JsonLimits) -> Result<(), ParseError> {
    if bytes.len() > lim.max_bytes {
        return Err(ParseError::TooLarge(format!(
            "the document is {} bytes, more than the limit of {} bytes",
            bytes.len(),
            lim.max_bytes
        )));
    }
    prescan(bytes, lim)
}

/// Counts JSON values and nesting from the raw bytes, skipping string contents. Doesn't validate.
fn prescan(bytes: &[u8], lim: JsonLimits) -> Result<(), ParseError> {
    let mut depth = 0usize;
    let mut values = 0usize;
    let mut in_string = false;
    let mut escaped = false;
    let mut in_token = false;
    let mut after_string = false;
    for (offset, &b) in bytes.iter().enumerate() {
        if in_string {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_string = false;
                after_string = true;
            }
            continue;
        }
        if matches!(b, b' ' | b'\t' | b'\n' | b'\r') {
            in_token = false;
            continue;
        }
        if after_string {
            after_string = false;
            if b == b':' {
                // The string was an object key, which doesn't count.
                values = values.saturating_sub(1);
            }
        }
        let starts_value = match b {
            b'"' => {
                in_string = true;
                in_token = false;
                true
            }
            b'[' | b'{' => {
                in_token = false;
                depth += 1;
                if depth > lim.max_depth {
                    return Err(ParseError::TooDeep(format!(
                        "JSON nesting exceeds {} levels at byte offset {offset}",
                        lim.max_depth
                    )));
                }
                true
            }
            b']' | b'}' => {
                in_token = false;
                depth = depth.saturating_sub(1);
                false
            }
            b',' | b':' => {
                in_token = false;
                false
            }
            _ => {
                let start = !in_token;
                in_token = true;
                start
            }
        };
        if starts_value {
            values += 1;
            if values > lim.max_values {
                return Err(ParseError::TooLarge(format!(
                    "the document has more than {} JSON values (byte offset {offset})",
                    lim.max_values
                )));
            }
        }
    }
    Ok(())
}

/// Appends `/token` (escaped, RFC 6901) to a pointer.
pub fn ptr(base: &str, token: &str) -> String {
    let mut p = String::with_capacity(base.len() + token.len() + 1);
    p.push_str(base);
    p.push('/');
    p.push_str(&escape_pointer_token(token));
    p
}

/// Appends `/index` to a pointer.
pub fn ptr_i(base: &str, index: usize) -> String {
    format!("{base}/{index}")
}

/// Reports duplicate object keys (`invalid_json`) and strings or keys longer than `max_string`
/// (`string_too_long`) anywhere in `value`. Returns whether something was reported.
pub(crate) fn check_keys_and_strings(
    value: &Value,
    pointer: &str,
    max_string: usize,
    out: &mut Diagnostics,
) -> bool {
    let before = out.items.len();
    walk_check(value, &mut pointer.to_string(), max_string, out);
    out.items.len() > before
}

fn walk_check(value: &Value, pointer: &mut String, max_string: usize, out: &mut Diagnostics) {
    match value {
        Value::String(s) if s.len() > max_string => out.error(
            Code::StringTooLong,
            pointer.clone(),
            format!(
                "a string of {} bytes is longer than the limit of {max_string} bytes",
                s.len()
            ),
        ),
        Value::Array(items) => {
            for (i, item) in items.iter().enumerate() {
                let len = pointer.len();
                pointer.push('/');
                pointer.push_str(&i.to_string());
                walk_check(item, pointer, max_string, out);
                pointer.truncate(len);
            }
        }
        Value::Object(members) => {
            let mut seen = std::collections::HashSet::with_capacity(members.len());
            for (key, item) in members {
                let len = pointer.len();
                pointer.push('/');
                pointer.push_str(&escape_pointer_token(key));
                if key.len() > max_string {
                    out.error(
                        Code::StringTooLong,
                        pointer.clone(),
                        format!(
                            "an object key of {} bytes is longer than the limit of {max_string} bytes",
                            key.len()
                        ),
                    );
                } else if !seen.insert(key.as_str()) {
                    out.error(
                        Code::InvalidJson,
                        pointer.clone(),
                        format!("duplicate key `{key}`"),
                    );
                }
                walk_check(item, pointer, max_string, out);
                pointer.truncate(len);
            }
        }
        _ => {}
    }
}

/// Removes every `_comment` member of every object, except inside the root's `meta` value and the
/// `meta` values of graph templates (§3.1).
pub(crate) fn strip_comments_root(value: &mut Value) {
    let Value::Object(members) = value else {
        return;
    };
    members.retain(|(k, _)| k != "_comment");
    for (key, item) in members.iter_mut() {
        match key.as_str() {
            "meta" => {}
            "graphs" => {
                if let Value::Object(graphs) = item {
                    graphs.retain(|(k, _)| k != "_comment");
                    for (_, graph) in graphs.iter_mut() {
                        strip_comments_graph(graph);
                    }
                }
            }
            _ => strip_all(item),
        }
    }
}

/// Removes every `_comment` member recursively.
fn strip_all(value: &mut Value) {
    match value {
        Value::Array(items) => items.iter_mut().for_each(strip_all),
        Value::Object(members) => {
            members.retain(|(k, _)| k != "_comment");
            for (_, item) in members.iter_mut() {
                strip_all(item);
            }
        }
        _ => {}
    }
}

/// A graph template: `meta` of the graph, of inputs, outputs, params and nodes (in any scope) is
/// kept verbatim.
fn strip_comments_graph(value: &mut Value) {
    let Value::Object(members) = value else {
        strip_all(value);
        return;
    };
    members.retain(|(k, _)| k != "_comment");
    for (key, item) in members.iter_mut() {
        match key.as_str() {
            "meta" => {}
            "inputs" | "outputs" | "params" => strip_entries(item),
            "nodes" => strip_nodes(item),
            _ => strip_all(item),
        }
    }
}

/// An array of objects whose `meta` member is kept.
fn strip_entries(value: &mut Value) {
    let Value::Array(items) = value else {
        strip_all(value);
        return;
    };
    for item in items {
        if let Value::Object(members) = item {
            members.retain(|(k, _)| k != "_comment");
            for (key, v) in members.iter_mut() {
                if key != "meta" {
                    strip_all(v);
                }
            }
        } else {
            strip_all(item);
        }
    }
}

fn strip_nodes(value: &mut Value) {
    let Value::Array(items) = value else {
        strip_all(value);
        return;
    };
    for item in items {
        let Value::Object(members) = item else {
            strip_all(item);
            continue;
        };
        members.retain(|(k, _)| k != "_comment");
        for (key, v) in members.iter_mut() {
            match key.as_str() {
                "meta" => {}
                "body" => {
                    if let Value::Object(body) = v {
                        body.retain(|(k, _)| k != "_comment");
                        for (bk, bv) in body.iter_mut() {
                            if bk == "nodes" {
                                strip_nodes(bv);
                            } else {
                                strip_all(bv);
                            }
                        }
                    } else {
                        strip_all(v);
                    }
                }
                _ => strip_all(v),
            }
        }
    }
}

/// The member `key` of an object (the first one; duplicates are reported separately).
pub fn get<'a>(value: &'a Value, key: &str) -> Option<&'a Value> {
    match value {
        Value::Object(members) => members.iter().find(|(k, _)| k == key).map(|(_, v)| v),
        _ => None,
    }
}

/// Resolves an RFC 6901 pointer.
pub fn resolve<'a>(value: &'a Value, pointer: &str) -> Option<&'a Value> {
    if pointer.is_empty() {
        return Some(value);
    }
    let mut current = value;
    for token in pointer.strip_prefix('/')?.split('/') {
        let token = token.replace("~1", "/").replace("~0", "~");
        current = match current {
            Value::Object(_) => get(current, &token)?,
            Value::Array(items) => items.get(token.parse::<usize>().ok()?)?,
            _ => return None,
        };
    }
    Some(current)
}

/// The longest prefix of `pointer` that resolves in `value`.
pub fn deepest_existing(value: &Value, pointer: &str) -> String {
    let Some(rest) = pointer.strip_prefix('/') else {
        return String::new();
    };
    let mut current = value;
    let mut out = String::new();
    for raw in rest.split('/') {
        let token = raw.replace("~1", "/").replace("~0", "~");
        let next = match current {
            Value::Object(_) => get(current, &token),
            Value::Array(items) => token.parse::<usize>().ok().and_then(|i| items.get(i)),
            _ => None,
        };
        match next {
            Some(v) => {
                current = v;
                out.push('/');
                out.push_str(raw);
            }
            None => break,
        }
    }
    out
}

/// An integer that fits in `i64`, if `number` is one.
pub(crate) fn as_i64(number: &Number) -> Option<i64> {
    number.as_i64()
}

/// Reads an object's members field by field and reports unknown and missing fields.
pub(crate) struct Obj<'a> {
    members: &'a [(String, Value)],
    pub pointer: String,
    used: Vec<bool>,
}

impl<'a> Obj<'a> {
    /// `None` (with `invalid_json`) if `value` isn't an object.
    pub fn new(value: &'a Value, pointer: &str, what: &str, out: &mut Diagnostics) -> Option<Self> {
        match value {
            Value::Object(members) => Some(Obj {
                members,
                pointer: pointer.to_string(),
                used: vec![false; members.len()],
            }),
            other => {
                out.error(
                    Code::InvalidJson,
                    pointer,
                    format!("{what} must be an object, not {}", other.type_name()),
                );
                None
            }
        }
    }

    /// The field `name` (its first occurrence) and its pointer.
    pub fn take(&mut self, name: &str) -> Option<(&'a Value, String)> {
        let members = self.members;
        for (i, (key, value)) in members.iter().enumerate() {
            if key == name {
                self.used[i] = true;
                return Some((value, ptr(&self.pointer, key)));
            }
        }
        None
    }

    /// The required field `name`; `missing_field` if absent.
    pub fn require(&mut self, name: &str, out: &mut Diagnostics) -> Option<(&'a Value, String)> {
        let field = self.take(name);
        if field.is_none() {
            out.error(
                Code::MissingField,
                self.pointer.clone(),
                format!("missing required field `{name}`"),
            );
        }
        field
    }

    /// Reports every member not taken as `unknown_field`.
    pub fn finish(self, out: &mut Diagnostics) {
        for (i, (key, _)) in self.members.iter().enumerate() {
            if !self.used[i] {
                out.error(
                    Code::UnknownField,
                    ptr(&self.pointer, key),
                    format!("unknown field `{key}`"),
                );
            }
        }
    }
}

/// A string field; `invalid_json` for another JSON type.
pub(crate) fn string<'a>(
    value: &'a Value,
    pointer: &str,
    what: &str,
    out: &mut Diagnostics,
) -> Option<&'a str> {
    match value {
        Value::String(s) => Some(s),
        other => {
            out.error(
                Code::InvalidJson,
                pointer,
                format!("{what} must be a string, not {}", other.type_name()),
            );
            None
        }
    }
}

/// An integer field that fits in `i64`: `invalid_json` for a non-number, `invalid_value` for a
/// float or an integer outside `i64`.
pub(crate) fn integer(
    value: &Value,
    pointer: &str,
    what: &str,
    out: &mut Diagnostics,
) -> Option<i64> {
    match value {
        Value::Number(n) => match n {
            Number::Float(_) => {
                out.error(
                    Code::InvalidValue,
                    pointer,
                    format!("{what} must be an integer, not a float"),
                );
                None
            }
            _ => match as_i64(n) {
                Some(v) => Some(v),
                None => {
                    out.error(
                        Code::InvalidValue,
                        pointer,
                        format!("{what} doesn't fit in a 64-bit signed integer"),
                    );
                    None
                }
            },
        },
        other => {
            out.error(
                Code::InvalidJson,
                pointer,
                format!("{what} must be an integer, not {}", other.type_name()),
            );
            None
        }
    }
}

/// An array field.
pub(crate) fn array<'a>(
    value: &'a Value,
    pointer: &str,
    what: &str,
    out: &mut Diagnostics,
) -> Option<&'a [Value]> {
    match value {
        Value::Array(items) => Some(items),
        other => {
            out.error(
                Code::InvalidJson,
                pointer,
                format!("{what} must be an array, not {}", other.type_name()),
            );
            None
        }
    }
}

/// An object field's members.
pub(crate) fn object<'a>(
    value: &'a Value,
    pointer: &str,
    what: &str,
    out: &mut Diagnostics,
) -> Option<&'a [(String, Value)]> {
    match value {
        Value::Object(members) => Some(members),
        other => {
            out.error(
                Code::InvalidJson,
                pointer,
                format!("{what} must be an object, not {}", other.type_name()),
            );
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn nested(depth: usize) -> String {
        "[".repeat(depth) + &"]".repeat(depth)
    }

    #[test]
    fn depth_limit_is_128() {
        assert!(parse(nested(128).as_bytes(), POLYP_LIMITS).is_ok());
        assert!(matches!(
            parse(nested(129).as_bytes(), POLYP_LIMITS),
            Err(ParseError::TooDeep(_))
        ));
    }

    #[test]
    fn value_limit_is_one_million() {
        let doc = |n: usize| format!("[{}]", vec!["0"; n].join(","));
        // The array itself is one value.
        assert!(parse(doc(999_999).as_bytes(), POLYP_LIMITS).is_ok());
        assert!(matches!(
            parse(doc(1_000_000).as_bytes(), POLYP_LIMITS),
            Err(ParseError::TooLarge(_))
        ));
    }

    #[test]
    fn bom_trailing_data_and_bad_utf8_are_syntax_errors() {
        assert!(matches!(
            parse(b"\xef\xbb\xbf{}", POLYP_LIMITS),
            Err(ParseError::Syntax(_))
        ));
        assert!(matches!(
            parse(b"{} {}", POLYP_LIMITS),
            Err(ParseError::Syntax(_))
        ));
        assert!(matches!(
            parse(b"\"\xff\"", POLYP_LIMITS),
            Err(ParseError::Syntax(_))
        ));
        assert!(matches!(
            parse(b"{\"a\":1,}", POLYP_LIMITS),
            Err(ParseError::Syntax(_))
        ));
        assert!(matches!(
            parse(b"// x\n{}", POLYP_LIMITS),
            Err(ParseError::Syntax(_))
        ));
    }

    #[test]
    fn duplicates_and_long_strings_are_reported() {
        let v = parse(br#"{"a": {"b": 1, "b": 2}, "c": "xxxx"}"#, POLYP_LIMITS).unwrap();
        let mut out = Diagnostics::default();
        assert!(check_keys_and_strings(&v, "", 3, &mut out));
        let codes: Vec<_> = out
            .items
            .iter()
            .map(|d| (d.code, d.pointer.as_str()))
            .collect();
        assert_eq!(
            codes,
            [(Code::InvalidJson, "/a/b"), (Code::StringTooLong, "/c")]
        );
    }

    #[test]
    fn comments_are_stripped_except_in_meta() {
        let mut v = parse(
            br#"{"_comment": 1, "meta": {"_comment": 2}, "a": [{"_comment": 3, "x": 1}],
                "graphs": {"_comment": 0, "g": {"_comment": 4, "meta": {"_comment": 5},
                  "params": [{"_comment": 6, "meta": {"_comment": 7}}],
                  "nodes": [{"_comment": 8, "meta": {"_comment": 9},
                    "body": {"_comment": 10, "nodes": [{"meta": {"_comment": 11}, "attrs": {"_comment": 12}}]}}]}}}"#,
            POLYP_LIMITS,
        )
        .unwrap();
        strip_comments_root(&mut v);
        let text = v.to_canonical_string();
        for kept in ["2", "5", "7", "9", "11"] {
            assert!(
                text.contains(&format!("\"_comment\": {kept}")),
                "{kept}: {text}"
            );
        }
        for gone in ["0", "1", "3", "4", "6", "8", "10", "12"] {
            assert!(
                !text.contains(&format!("\"_comment\": {gone}\n")),
                "{gone}: {text}"
            );
            assert!(
                !text.contains(&format!("\"_comment\": {gone},")),
                "{gone}: {text}"
            );
        }
    }

    #[test]
    fn pointers() {
        assert_eq!(ptr("/a", "b/c~d"), "/a/b~1c~0d");
        let v = parse(br#"{"a/b": [1, {"c": 2}]}"#, POLYP_LIMITS).unwrap();
        assert!(matches!(resolve(&v, "/a~1b/1/c"), Some(Value::Number(_))));
        assert_eq!(deepest_existing(&v, "/a~1b/1/x/y"), "/a~1b/1");
        assert_eq!(deepest_existing(&v, ""), "");
    }
}
