//! An ordered JSON value: object members in document order with duplicate keys kept, so that a
//! request's duplicate keys are reported with a pointer (pipelines.md §2.1) and the chat template's
//! `tojson` writes keys in insertion order, as Python's `json.dumps` does (§2.4).

use std::fmt;

use serde::de::{Deserialize, Deserializer, MapAccess, SeqAccess, Visitor};
use serde::ser::{Serialize, SerializeMap, SerializeSeq, Serializer};

/// A JSON number as it was written: an integer (non-negative or negative) or a float.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum JsonNumber {
    /// A non-negative integer.
    UInt(u64),
    /// A negative integer.
    Int(i64),
    /// A number with a fraction or an exponent, or an integer outside `i64`/`u64`. Must be finite.
    Float(f64),
}

impl JsonNumber {
    /// The value as an `f64` (JSON integers are accepted for number fields, §2.1).
    pub fn as_f64(self) -> f64 {
        match self {
            JsonNumber::UInt(v) => v as f64,
            JsonNumber::Int(v) => v as f64,
            JsonNumber::Float(v) => v,
        }
    }
}

/// A JSON value whose objects keep their members in order (`chat_template_kwargs`, §2.1).
///
/// JSON: the value itself. An object given twice the same key is kept as written and rejected by
/// the request's validation (§2.1: a duplicate key is `InvalidInput`).
#[derive(Clone, Debug, PartialEq)]
pub enum JsonValue {
    /// `null`
    Null,
    /// `true` or `false`
    Bool(bool),
    /// A number.
    Number(JsonNumber),
    /// A string.
    String(String),
    /// An array.
    Array(Vec<JsonValue>),
    /// An object, members in order.
    Object(Vec<(String, JsonValue)>),
}

impl JsonValue {
    /// The JSON type, for messages.
    pub(crate) fn type_name(&self) -> &'static str {
        match self {
            JsonValue::Null => "null",
            JsonValue::Bool(_) => "a boolean",
            JsonValue::Number(JsonNumber::Float(_)) => "a number",
            JsonValue::Number(_) => "an integer",
            JsonValue::String(_) => "a string",
            JsonValue::Array(_) => "an array",
            JsonValue::Object(_) => "an object",
        }
    }

    /// Parses JSON text (strict JSON: no NaN, no trailing data). Floats are read exactly (the
    /// nearest `f64`).
    pub(crate) fn parse(text: &str) -> Result<JsonValue, String> {
        let mut de = serde_json::Deserializer::from_str(text);
        // serde_json's recursion limit (128 levels) stays on: a request is never that deep.
        let v = JsonValue::deserialize(&mut de).map_err(|e| e.to_string())?;
        de.end().map_err(|e| e.to_string())?;
        Ok(v)
    }

    /// The compact JSON text (no spaces), as `serde_json` writes it.
    pub(crate) fn to_compact(&self) -> String {
        // Writing to a `String` can't fail, and every float of a valid value is finite.
        serde_json::to_string(self).unwrap_or_default()
    }
}

/// Appends `/token` (escaped as RFC 6901 says) to a pointer.
pub(crate) fn ptr(base: &str, token: &str) -> String {
    let mut p = String::with_capacity(base.len() + token.len() + 1);
    p.push_str(base);
    p.push('/');
    for c in token.chars() {
        match c {
            '~' => p.push_str("~0"),
            '/' => p.push_str("~1"),
            c => p.push(c),
        }
    }
    p
}

/// Appends `/index` to a pointer.
pub(crate) fn ptr_i(base: &str, index: usize) -> String {
    format!("{base}/{index}")
}

impl Serialize for JsonValue {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        match self {
            JsonValue::Null => s.serialize_unit(),
            JsonValue::Bool(b) => s.serialize_bool(*b),
            JsonValue::Number(JsonNumber::UInt(v)) => s.serialize_u64(*v),
            JsonValue::Number(JsonNumber::Int(v)) => s.serialize_i64(*v),
            JsonValue::Number(JsonNumber::Float(v)) => s.serialize_f64(*v),
            JsonValue::String(v) => s.serialize_str(v),
            JsonValue::Array(items) => {
                let mut seq = s.serialize_seq(Some(items.len()))?;
                for i in items {
                    seq.serialize_element(i)?;
                }
                seq.end()
            }
            JsonValue::Object(members) => {
                let mut map = s.serialize_map(Some(members.len()))?;
                for (k, v) in members {
                    map.serialize_entry(k, v)?;
                }
                map.end()
            }
        }
    }
}

impl<'de> Deserialize<'de> for JsonValue {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(ValueVisitor)
    }
}

struct ValueVisitor;

impl<'de> Visitor<'de> for ValueVisitor {
    type Value = JsonValue;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a JSON value")
    }

    fn visit_bool<E>(self, v: bool) -> Result<JsonValue, E> {
        Ok(JsonValue::Bool(v))
    }

    fn visit_i64<E>(self, v: i64) -> Result<JsonValue, E> {
        Ok(JsonValue::Number(if v < 0 {
            JsonNumber::Int(v)
        } else {
            JsonNumber::UInt(v.unsigned_abs())
        }))
    }

    fn visit_u64<E>(self, v: u64) -> Result<JsonValue, E> {
        Ok(JsonValue::Number(JsonNumber::UInt(v)))
    }

    fn visit_f64<E>(self, v: f64) -> Result<JsonValue, E> {
        Ok(JsonValue::Number(JsonNumber::Float(v)))
    }

    fn visit_str<E>(self, v: &str) -> Result<JsonValue, E> {
        Ok(JsonValue::String(v.to_owned()))
    }

    fn visit_string<E>(self, v: String) -> Result<JsonValue, E> {
        Ok(JsonValue::String(v))
    }

    fn visit_unit<E>(self) -> Result<JsonValue, E> {
        Ok(JsonValue::Null)
    }

    fn visit_none<E>(self) -> Result<JsonValue, E> {
        Ok(JsonValue::Null)
    }

    fn visit_some<D: Deserializer<'de>>(self, d: D) -> Result<JsonValue, D::Error> {
        JsonValue::deserialize(d)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<JsonValue, A::Error> {
        // No size hint is trusted: the vector grows with the input, which is bounded by its size.
        let mut items = Vec::new();
        while let Some(item) = seq.next_element::<JsonValue>()? {
            items.push(item);
        }
        Ok(JsonValue::Array(items))
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<JsonValue, A::Error> {
        let mut members = Vec::new();
        while let Some((k, v)) = map.next_entry::<String, JsonValue>()? {
            members.push((k, v));
        }
        Ok(JsonValue::Object(members))
    }
}
