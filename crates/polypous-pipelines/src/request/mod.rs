//! The text-generation request (`docs/specs/pipelines.md` §2.1) and its result without a session,
//! [`RenderedPrompt`] (public-api.md §1.5).
//!
//! [`TextRequest::from_json`] parses and checks a request; [`TextRequest::validate`] checks one
//! built in Rust. Every violation is `InvalidInput` with the JSON pointer of the offending value,
//! found before anything else (a session, the template, the tokenizer) is touched.
//!
//! The types are plain data for the facade (#150) to re-export (public-api.md §2): no generics
//! or lifetimes, serde with the documented JSON form, `from_json`/`to_json`.

pub mod json;

use serde::de::{Deserialize, Deserializer};
use serde::ser::{Serialize, SerializeMap, Serializer};

pub use json::{JsonNumber, JsonValue};
use json::{ptr, ptr_i};

use crate::error::PipelineError;

/// The most messages of a request.
pub const MAX_MESSAGES: usize = 4096;
/// The longest role, in bytes.
pub const MAX_ROLE_BYTES: usize = 32;
/// The most stop strings.
pub const MAX_STOP: usize = 16;
/// The longest stop string, in bytes.
pub const MAX_STOP_BYTES: usize = 256;
/// The most top-level keys of `chat_template_kwargs`.
pub const MAX_KWARGS_KEYS: usize = 64;
/// The most bytes of `chat_template_kwargs` as compact JSON.
pub const MAX_KWARGS_JSON_BYTES: usize = 64 * 1024;
/// The most bytes of all text of a request: contents, `prompt`, `stop`, the kwargs' JSON.
pub const MAX_TEXT_BYTES: usize = 4 * 1024 * 1024;
/// The most bytes of a request's JSON text (Polypous's limit, checked before parsing: the 4 MiB
/// of text written as `\u` escapes, with room for the rest).
pub const MAX_REQUEST_JSON_BYTES: usize = 32 * 1024 * 1024;
/// The deepest nesting of `chat_template_kwargs` (arrays and objects), serde_json's own limit for
/// a request's JSON text, so a request built in Rust can't be deeper than one parsed from JSON.
pub const MAX_KWARGS_DEPTH: usize = 127;
/// The largest `max_tokens`, `top_k` and `repeat_last_n`.
pub const MAX_COUNT: u32 = 1_048_576;

/// The keys `chat_template_kwargs` may not use: the template's own variables and functions (§2.4).
pub const RESERVED_KWARGS: [&str; 6] = [
    "messages",
    "add_generation_prompt",
    "bos_token",
    "eos_token",
    "raise_exception",
    "strftime_now",
];

/// A chat message (§2.1): `{"role": string, "content": string}`.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Message {
    /// 1–32 bytes of `[a-z][a-z0-9_]*` (`system`, `user`, `assistant`, `tool`, …; the template
    /// decides what it accepts).
    pub role: String,
    /// Any text.
    pub content: String,
}

impl Message {
    /// A message with this role and content.
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Message {
        Message {
            role: role.into(),
            content: content.into(),
        }
    }

    /// A `system` message.
    pub fn system(content: impl Into<String>) -> Message {
        Message::new("system", content)
    }

    /// A `user` message.
    pub fn user(content: impl Into<String>) -> Message {
        Message::new("user", content)
    }

    /// An `assistant` message.
    pub fn assistant(content: impl Into<String>) -> Message {
        Message::new("assistant", content)
    }
}

/// What a request generates from: exactly one of `messages` and `prompt` (§2.1).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TextInput {
    /// `messages`: a chat, rendered with the chat template (§2.4).
    Messages(Vec<Message>),
    /// `prompt`: raw text, tokenized as it is (§2.2).
    Prompt(String),
}

/// A text-generation request (§2.1). JSON: an object with the fields of §2.1's table; an absent
/// field takes the `.polyp` default, then the built-in default (applied by the generation loop).
///
/// `None` means absent. `max_tokens` distinguishes absent (`None`: the default) from `null`
/// (`Some(None)`: no limit).
#[derive(Clone, Debug, PartialEq)]
pub struct TextRequest {
    /// `messages` or `prompt`.
    pub input: TextInput,
    /// Most tokens to generate, 1–1,048,576; `Some(None)` is JSON `null`: until another stop
    /// condition.
    pub max_tokens: Option<Option<u32>>,
    /// Exactly `0` (greedy), or `1e-6`–`100`.
    pub temperature: Option<f64>,
    /// 0–1,048,576; `0` turns it off.
    pub top_k: Option<u32>,
    /// 0–1; `1` turns it off.
    pub top_p: Option<f64>,
    /// 0–1; `0` turns it off.
    pub min_p: Option<f64>,
    /// Above 0, at most 100; `1` turns it off.
    pub repeat_penalty: Option<f64>,
    /// 0–1,048,576 recent tokens penalized; `0` turns it off.
    pub repeat_last_n: Option<u32>,
    /// The seed (§1); `None` (absent or `null`): drawn by the pipeline.
    pub seed: Option<u64>,
    /// 0–16 stop strings, each 1–256 bytes (empty: absent).
    pub stop: Vec<String>,
    /// Passed to the chat template (default `true`); must be absent with `prompt`.
    pub add_generation_prompt: Option<bool>,
    /// Extra template variables (default `{}`), ≤ 64 keys of `[A-Za-z_][A-Za-z0-9_]*`, none of
    /// [`RESERVED_KWARGS`], ≤ 64 KiB of JSON; must be absent with `prompt`.
    pub chat_template_kwargs: Option<Vec<(String, JsonValue)>>,
    /// `false` (default): special-token texts in message contents are ordinary text; `true`: they
    /// are parsed, as llama.cpp and transformers do (§2.2.1). Must be absent with `prompt`.
    pub parse_special_in_content: Option<bool>,
}

impl TextRequest {
    /// A request with these messages and every other field absent.
    pub fn chat(messages: Vec<Message>) -> TextRequest {
        TextRequest::with_input(TextInput::Messages(messages))
    }

    /// A request with this prompt and every other field absent.
    pub fn prompt(text: impl Into<String>) -> TextRequest {
        TextRequest::with_input(TextInput::Prompt(text.into()))
    }

    fn with_input(input: TextInput) -> TextRequest {
        TextRequest {
            input,
            max_tokens: None,
            temperature: None,
            top_k: None,
            top_p: None,
            min_p: None,
            repeat_penalty: None,
            repeat_last_n: None,
            seed: None,
            stop: Vec::new(),
            add_generation_prompt: None,
            chat_template_kwargs: None,
            parse_special_in_content: None,
        }
    }

    /// The messages, or `None` for a `prompt` request.
    pub fn messages(&self) -> Option<&[Message]> {
        match &self.input {
            TextInput::Messages(m) => Some(m),
            TextInput::Prompt(_) => None,
        }
    }

    /// `parse_special_in_content`, `false` if absent.
    pub fn parses_special_in_content(&self) -> bool {
        self.parse_special_in_content.unwrap_or(false)
    }

    /// `add_generation_prompt`, `true` if absent.
    pub fn adds_generation_prompt(&self) -> bool {
        self.add_generation_prompt.unwrap_or(true)
    }

    /// Parses and checks a request (§2.1).
    ///
    /// # Errors
    ///
    /// `InvalidInput` with the pointer of the offending value (`""` for the whole request: not
    /// JSON, not an object, over [`MAX_REQUEST_JSON_BYTES`], neither or both of `messages` and
    /// `prompt`).
    pub fn from_json(text: &str) -> Result<TextRequest, PipelineError> {
        if text.len() > MAX_REQUEST_JSON_BYTES {
            return Err(PipelineError::request(
                "",
                format!(
                    "the request is {} bytes of JSON; at most {MAX_REQUEST_JSON_BYTES} are allowed",
                    text.len()
                ),
            ));
        }
        let value = JsonValue::parse(text).map_err(|e| {
            PipelineError::request("", format!("the request is not valid JSON: {e}"))
        })?;
        TextRequest::from_value(&value)
    }

    /// Reads and checks a parsed request.
    ///
    /// # Errors
    ///
    /// As [`from_json`](Self::from_json).
    pub fn from_value(value: &JsonValue) -> Result<TextRequest, PipelineError> {
        let request = read_request(value)?;
        request.validate()?;
        Ok(request)
    }

    /// The JSON form: the fields in §2.1's order, absent ones left out.
    pub fn to_json(&self) -> String {
        serde_json::to_string(self).unwrap_or_default()
    }

    /// Checks the ranges and limits of §2.1 (what [`from_json`](Self::from_json) checks after
    /// the JSON types), for a request built in Rust.
    ///
    /// # Errors
    ///
    /// `InvalidInput` with the pointer the value would have in the JSON form.
    pub fn validate(&self) -> Result<(), PipelineError> {
        let plain = !self.parses_special_in_content();
        let mut text: usize = 0;
        let mut add_text = |n: usize, p: &str| -> Result<(), PipelineError> {
            text = text.saturating_add(n);
            if text > MAX_TEXT_BYTES {
                return Err(PipelineError::request(
                    p,
                    format!(
                        "the request's text (contents, prompt, stop strings and the kwargs' JSON) is more than {MAX_TEXT_BYTES} bytes (4 MiB)"
                    ),
                ));
            }
            Ok(())
        };
        match &self.input {
            TextInput::Messages(messages) => {
                if messages.is_empty() || messages.len() > MAX_MESSAGES {
                    return Err(PipelineError::request(
                        "/messages",
                        format!(
                            "`messages` has {} messages; 1–{MAX_MESSAGES} are allowed",
                            messages.len()
                        ),
                    ));
                }
                for (i, m) in messages.iter().enumerate() {
                    let p = ptr_i("/messages", i);
                    check_role(&m.role, &ptr(&p, "role"))?;
                    let cp = ptr(&p, "content");
                    add_text(m.content.len(), &cp)?;
                    if plain && let Some(c) = first_noncharacter(&m.content) {
                        return Err(noncharacter_error(&cp, c));
                    }
                }
            }
            TextInput::Prompt(prompt) => {
                add_text(prompt.len(), "/prompt")?;
                for (field, given) in [
                    (
                        "add_generation_prompt",
                        self.add_generation_prompt.is_some(),
                    ),
                    ("chat_template_kwargs", self.chat_template_kwargs.is_some()),
                    (
                        "parse_special_in_content",
                        self.parse_special_in_content.is_some(),
                    ),
                ] {
                    if given {
                        return Err(PipelineError::request(
                            ptr("", field),
                            format!("`{field}` must be absent in a `prompt` request"),
                        ));
                    }
                }
            }
        }
        if let Some(Some(n)) = self.max_tokens
            && !(1..=MAX_COUNT).contains(&n)
        {
            return Err(range_error("max_tokens", f64::from(n)));
        }
        for (field, v) in [
            ("temperature", self.temperature),
            ("top_p", self.top_p),
            ("min_p", self.min_p),
            ("repeat_penalty", self.repeat_penalty),
        ] {
            if let Some(v) = v
                && !number_in_range(field, v)
            {
                return Err(range_error(field, v));
            }
        }
        for (field, v) in [("top_k", self.top_k), ("repeat_last_n", self.repeat_last_n)] {
            if let Some(v) = v
                && v > MAX_COUNT
            {
                return Err(range_error(field, f64::from(v)));
            }
        }
        if self.stop.len() > MAX_STOP {
            return Err(PipelineError::request(
                "/stop",
                format!(
                    "`stop` has {} strings; at most {MAX_STOP} are allowed",
                    self.stop.len()
                ),
            ));
        }
        for (i, s) in self.stop.iter().enumerate() {
            let p = ptr_i("/stop", i);
            if s.is_empty() || s.len() > MAX_STOP_BYTES {
                return Err(PipelineError::request(
                    p,
                    format!(
                        "a stop string is {} bytes; 1–{MAX_STOP_BYTES} are allowed",
                        s.len()
                    ),
                ));
            }
            add_text(s.len(), &p)?;
        }
        if let Some(kwargs) = &self.chat_template_kwargs {
            let base = "/chat_template_kwargs";
            if kwargs.len() > MAX_KWARGS_KEYS {
                return Err(PipelineError::request(
                    base,
                    format!(
                        "`chat_template_kwargs` has {} keys; at most {MAX_KWARGS_KEYS} are allowed",
                        kwargs.len()
                    ),
                ));
            }
            for (i, (k, _)) in kwargs.iter().enumerate() {
                let p = ptr(base, k);
                if kwargs[..i].iter().any(|(e, _)| e == k) {
                    return Err(duplicate_error(&p, k));
                }
                if !is_kwarg_key(k) {
                    return Err(PipelineError::request(
                        p,
                        format!("the kwargs key `{k}` doesn't match [A-Za-z_][A-Za-z0-9_]*"),
                    ));
                }
                if RESERVED_KWARGS.contains(&k.as_str()) {
                    return Err(PipelineError::request(
                        p,
                        format!("the kwargs key `{k}` is reserved: the chat template defines it"),
                    ));
                }
            }
            // The depth first (without recursion), so the recursive checks below are bounded.
            check_depth(kwargs, base)?;
            for (k, v) in kwargs {
                check_value(v, &ptr(base, k), plain)?;
            }
            let json = JsonValue::Object(kwargs.clone()).to_compact();
            if json.len() > MAX_KWARGS_JSON_BYTES {
                return Err(PipelineError::request(
                    base,
                    format!(
                        "`chat_template_kwargs` is {} bytes of JSON; at most {MAX_KWARGS_JSON_BYTES} (64 KiB) are allowed",
                        json.len()
                    ),
                ));
            }
            add_text(json.len(), base)?;
        }
        Ok(())
    }
}

/// The range rule of a number field (§2.1). `false` for NaN.
fn number_in_range(field: &str, v: f64) -> bool {
    match field {
        "temperature" => v == 0.0 || (1e-6..=100.0).contains(&v),
        "top_p" | "min_p" => (0.0..=1.0).contains(&v),
        "repeat_penalty" => v > 0.0 && v <= 100.0,
        _ => true,
    }
}

fn range_error(field: &str, v: f64) -> PipelineError {
    let message = match field {
        "temperature" if v > 0.0 && v < 1e-6 => {
            format!("temperature must be 0 (greedy) or at least 1e-6, not {v}")
        }
        "temperature" => format!("`temperature` {v} is out of range (exactly 0, or 1e-6–100)"),
        "top_p" | "min_p" => format!("`{field}` {v} is out of range (0–1)"),
        "repeat_penalty" => format!("`repeat_penalty` {v} is out of range (above 0, at most 100)"),
        "max_tokens" => format!("`max_tokens` {v} is out of range (1–{MAX_COUNT}, or null)"),
        _ => format!("`{field}` {v} is out of range (0–{MAX_COUNT})"),
    };
    PipelineError::request(ptr("", field), message)
}

fn duplicate_error(pointer: &str, key: &str) -> PipelineError {
    PipelineError::request(pointer, format!("the key `{key}` is given twice"))
}

/// Whether `c` is one of the noncharacters U+FDD0–U+FDEF that §2.2.1's placeholders use.
pub(crate) fn is_placeholder_char(c: char) -> bool {
    ('\u{FDD0}'..='\u{FDEF}').contains(&c)
}

fn first_noncharacter(s: &str) -> Option<char> {
    s.chars().find(|&c| is_placeholder_char(c))
}

fn noncharacter_error(pointer: &str, c: char) -> PipelineError {
    PipelineError::request(
        pointer,
        format!(
            "the text contains U+{:04X}; the characters U+FDD0–U+FDEF are not allowed unless `parse_special_in_content` is true",
            c as u32
        ),
    )
}

fn check_role(role: &str, pointer: &str) -> Result<(), PipelineError> {
    let b = role.as_bytes();
    let ok = (1..=MAX_ROLE_BYTES).contains(&b.len())
        && b[0].is_ascii_lowercase()
        && b[1..]
            .iter()
            .all(|&c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'_');
    if ok {
        Ok(())
    } else {
        Err(PipelineError::request(
            pointer,
            format!("the role `{role}` must be 1–{MAX_ROLE_BYTES} bytes of [a-z][a-z0-9_]*"),
        ))
    }
}

fn is_kwarg_key(k: &str) -> bool {
    let b = k.as_bytes();
    !b.is_empty()
        && (b[0].is_ascii_alphabetic() || b[0] == b'_')
        && b[1..]
            .iter()
            .all(|&c| c.is_ascii_alphanumeric() || c == b'_')
}

/// The kwargs' nesting, iteratively: at most [`MAX_KWARGS_DEPTH`] levels below the kwargs object.
fn check_depth(kwargs: &[(String, JsonValue)], base: &str) -> Result<(), PipelineError> {
    let mut stack: Vec<(&JsonValue, usize)> = kwargs.iter().map(|(_, v)| (v, 1)).collect();
    while let Some((v, depth)) = stack.pop() {
        let children: Box<dyn Iterator<Item = &JsonValue>> = match v {
            JsonValue::Array(items) => Box::new(items.iter()),
            JsonValue::Object(members) => Box::new(members.iter().map(|(_, v)| v)),
            _ => continue,
        };
        if depth >= MAX_KWARGS_DEPTH {
            return Err(PipelineError::request(
                base,
                format!("`chat_template_kwargs` nests deeper than {MAX_KWARGS_DEPTH} levels"),
            ));
        }
        stack.extend(children.map(|c| (c, depth + 1)));
    }
    Ok(())
}

/// A kwargs value: no duplicate keys, finite numbers, and (in the default content mode) no
/// noncharacter in a key or string.
fn check_value(v: &JsonValue, pointer: &str, plain: bool) -> Result<(), PipelineError> {
    match v {
        JsonValue::Number(JsonNumber::Float(f)) if !f.is_finite() => Err(PipelineError::request(
            pointer,
            "a kwargs number must be finite",
        )),
        JsonValue::String(s) => match first_noncharacter(s) {
            Some(c) if plain => Err(noncharacter_error(pointer, c)),
            _ => Ok(()),
        },
        JsonValue::Array(items) => {
            for (i, item) in items.iter().enumerate() {
                check_value(item, &ptr_i(pointer, i), plain)?;
            }
            Ok(())
        }
        JsonValue::Object(members) => {
            for (i, (k, item)) in members.iter().enumerate() {
                let p = ptr(pointer, k);
                if members[..i].iter().any(|(e, _)| e == k) {
                    return Err(duplicate_error(&p, k));
                }
                if plain && let Some(c) = first_noncharacter(k) {
                    return Err(noncharacter_error(&p, c));
                }
                check_value(item, &p, plain)?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

// ---- reading the JSON form ----

const FIELDS: [&str; 14] = [
    "messages",
    "prompt",
    "max_tokens",
    "temperature",
    "top_k",
    "top_p",
    "min_p",
    "repeat_penalty",
    "repeat_last_n",
    "seed",
    "stop",
    "add_generation_prompt",
    "chat_template_kwargs",
    "parse_special_in_content",
];

/// An object's members after the duplicate and unknown-field checks.
fn members<'a>(
    v: &'a JsonValue,
    pointer: &str,
    what: &str,
    known: &[&str],
) -> Result<&'a [(String, JsonValue)], PipelineError> {
    let JsonValue::Object(members) = v else {
        return Err(PipelineError::request(
            pointer,
            format!("{what} must be an object, not {}", v.type_name()),
        ));
    };
    for (i, (k, _)) in members.iter().enumerate() {
        let p = ptr(pointer, k);
        if members[..i].iter().any(|(e, _)| e == k) {
            return Err(duplicate_error(&p, k));
        }
        if !known.contains(&k.as_str()) {
            return Err(PipelineError::request(p, format!("unknown field `{k}`")));
        }
    }
    Ok(members)
}

fn get<'a>(members: &'a [(String, JsonValue)], key: &str) -> Option<&'a JsonValue> {
    members.iter().find(|(k, _)| k == key).map(|(_, v)| v)
}

fn type_error(pointer: &str, field: &str, want: &str, got: &JsonValue) -> PipelineError {
    PipelineError::request(
        pointer,
        format!("`{field}` must be {want}, not {}", got.type_name()),
    )
}

fn string(v: &JsonValue, pointer: &str, field: &str) -> Result<String, PipelineError> {
    match v {
        JsonValue::String(s) => Ok(s.clone()),
        other => Err(type_error(pointer, field, "a string", other)),
    }
}

fn boolean(v: &JsonValue, pointer: &str, field: &str) -> Result<bool, PipelineError> {
    match v {
        JsonValue::Bool(b) => Ok(*b),
        other => Err(type_error(pointer, field, "a boolean", other)),
    }
}

/// A number field: any JSON number (integers are accepted, §2.1).
fn number(v: &JsonValue, field: &str) -> Result<f64, PipelineError> {
    match v {
        JsonValue::Number(n) => Ok(n.as_f64()),
        other => Err(type_error(&ptr("", field), field, "a number", other)),
    }
}

/// An integer field of 0–1,048,576 (`max_tokens` checks its lower bound in `validate`).
fn count(v: &JsonValue, field: &str) -> Result<u32, PipelineError> {
    match v {
        JsonValue::Number(JsonNumber::UInt(n)) => match u32::try_from(*n) {
            Ok(n) if n <= MAX_COUNT => Ok(n),
            _ => Err(range_error(field, *n as f64)),
        },
        JsonValue::Number(JsonNumber::Int(n)) => Err(range_error(field, *n as f64)),
        other => Err(type_error(&ptr("", field), field, "an integer", other)),
    }
}

fn read_request(value: &JsonValue) -> Result<TextRequest, PipelineError> {
    let m = members(value, "", "the request", &FIELDS)?;
    let input = match (get(m, "messages"), get(m, "prompt")) {
        (Some(v), None) => TextInput::Messages(read_messages(v)?),
        (None, Some(v)) => TextInput::Prompt(string(v, "/prompt", "prompt")?),
        (Some(_), Some(_)) => {
            return Err(PipelineError::request(
                "",
                "a request has exactly one of `messages` and `prompt`, not both",
            ));
        }
        (None, None) => {
            return Err(PipelineError::request(
                "",
                "a request needs `messages` or `prompt`",
            ));
        }
    };
    let mut r = TextRequest::with_input(input);
    if let Some(v) = get(m, "max_tokens") {
        r.max_tokens = Some(match v {
            JsonValue::Null => None,
            v => Some(count(v, "max_tokens")?),
        });
    }
    let num = |f: &str| get(m, f).map(|v| number(v, f)).transpose();
    r.temperature = num("temperature")?;
    r.top_p = num("top_p")?;
    r.min_p = num("min_p")?;
    r.repeat_penalty = num("repeat_penalty")?;
    let cnt = |f: &str| get(m, f).map(|v| count(v, f)).transpose();
    r.top_k = cnt("top_k")?;
    r.repeat_last_n = cnt("repeat_last_n")?;
    if let Some(v) = get(m, "seed") {
        r.seed = match v {
            JsonValue::Null => None,
            JsonValue::Number(JsonNumber::UInt(n)) => Some(*n),
            JsonValue::Number(JsonNumber::Int(_)) => {
                return Err(PipelineError::request(
                    "/seed",
                    "`seed` must be 0 – 2^64 − 1",
                ));
            }
            other => {
                return Err(type_error(
                    "/seed",
                    "seed",
                    "an integer 0 – 2^64 − 1 or null",
                    other,
                ));
            }
        };
    }
    if let Some(v) = get(m, "stop") {
        let JsonValue::Array(items) = v else {
            return Err(type_error("/stop", "stop", "an array of strings", v));
        };
        if items.len() > MAX_STOP {
            return Err(PipelineError::request(
                "/stop",
                format!(
                    "`stop` has {} strings; at most {MAX_STOP} are allowed",
                    items.len()
                ),
            ));
        }
        r.stop = items
            .iter()
            .enumerate()
            .map(|(i, s)| string(s, &ptr_i("/stop", i), "stop"))
            .collect::<Result<_, _>>()?;
    }
    if let Some(v) = get(m, "add_generation_prompt") {
        r.add_generation_prompt = Some(boolean(
            v,
            "/add_generation_prompt",
            "add_generation_prompt",
        )?);
    }
    if let Some(v) = get(m, "chat_template_kwargs") {
        let JsonValue::Object(kw) = v else {
            return Err(type_error(
                "/chat_template_kwargs",
                "chat_template_kwargs",
                "an object",
                v,
            ));
        };
        r.chat_template_kwargs = Some(kw.clone());
    }
    if let Some(v) = get(m, "parse_special_in_content") {
        r.parse_special_in_content = Some(boolean(
            v,
            "/parse_special_in_content",
            "parse_special_in_content",
        )?);
    }
    Ok(r)
}

fn read_messages(v: &JsonValue) -> Result<Vec<Message>, PipelineError> {
    let JsonValue::Array(items) = v else {
        return Err(type_error("/messages", "messages", "an array", v));
    };
    if items.is_empty() || items.len() > MAX_MESSAGES {
        return Err(PipelineError::request(
            "/messages",
            format!(
                "`messages` has {} messages; 1–{MAX_MESSAGES} are allowed",
                items.len()
            ),
        ));
    }
    let mut out = Vec::with_capacity(items.len());
    for (i, item) in items.iter().enumerate() {
        let p = ptr_i("/messages", i);
        let m = members(item, &p, "a message", &["role", "content"])?;
        let field = |name: &str| -> Result<String, PipelineError> {
            match get(m, name) {
                Some(v) => string(v, &ptr(&p, name), name),
                None => Err(PipelineError::request(
                    p.clone(),
                    format!("a message needs `{name}`"),
                )),
            }
        };
        out.push(Message {
            role: field("role")?,
            content: field("content")?,
        });
    }
    Ok(out)
}

// ---- serde ----

impl Serialize for TextRequest {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        let mut map = s.serialize_map(None)?;
        match &self.input {
            TextInput::Messages(m) => map.serialize_entry("messages", m)?,
            TextInput::Prompt(p) => map.serialize_entry("prompt", p)?,
        }
        if let Some(v) = &self.max_tokens {
            map.serialize_entry("max_tokens", v)?;
        }
        if let Some(v) = self.temperature {
            map.serialize_entry("temperature", &v)?;
        }
        if let Some(v) = self.top_k {
            map.serialize_entry("top_k", &v)?;
        }
        if let Some(v) = self.top_p {
            map.serialize_entry("top_p", &v)?;
        }
        if let Some(v) = self.min_p {
            map.serialize_entry("min_p", &v)?;
        }
        if let Some(v) = self.repeat_penalty {
            map.serialize_entry("repeat_penalty", &v)?;
        }
        if let Some(v) = self.repeat_last_n {
            map.serialize_entry("repeat_last_n", &v)?;
        }
        if let Some(v) = self.seed {
            map.serialize_entry("seed", &v)?;
        }
        if !self.stop.is_empty() {
            map.serialize_entry("stop", &self.stop)?;
        }
        if let Some(v) = self.add_generation_prompt {
            map.serialize_entry("add_generation_prompt", &v)?;
        }
        if let Some(kw) = &self.chat_template_kwargs {
            map.serialize_entry("chat_template_kwargs", &JsonValue::Object(kw.clone()))?;
        }
        if let Some(v) = self.parse_special_in_content {
            map.serialize_entry("parse_special_in_content", &v)?;
        }
        map.end()
    }
}

impl<'de> Deserialize<'de> for TextRequest {
    /// Through [`TextRequest::from_value`], so every check of §2.1 applies (duplicate keys
    /// included: the value keeps them).
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = JsonValue::deserialize(deserializer)?;
        TextRequest::from_value(&value).map_err(|e| serde::de::Error::custom(e.to_string()))
    }
}

/// The prompt of a request without a session (public-api.md §1.5, `render_prompt`):
/// `{"text": string or null, "tokens": [ids]}`.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RenderedPrompt {
    /// The rendered chat template with the original contents (pipelines.md §2.2), `None` for a
    /// `prompt` request.
    pub text: Option<String>,
    /// The prompt tokens (§2.2, §2.2.1).
    pub tokens: Vec<u32>,
}

impl RenderedPrompt {
    /// The JSON form.
    pub fn to_json(&self) -> String {
        serde_json::to_string(self).unwrap_or_default()
    }

    /// Parses the JSON form.
    ///
    /// # Errors
    ///
    /// `InvalidInput` (pointer `""`) if the text isn't the JSON form.
    pub fn from_json(text: &str) -> Result<RenderedPrompt, PipelineError> {
        serde_json::from_str(text).map_err(|e| PipelineError::request("", e.to_string()))
    }
}
