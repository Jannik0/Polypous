//! The plain data of text sessions (`docs/specs/pipelines.md` §2.6, §2.7; public-api.md §1.5):
//! [`TextSessionOptions`] (an input: `from_json`/`to_json`), [`TextEvent`], [`TextResult`] and
//! [`TextSessionInfo`] (outputs: `to_json`). The facade (#150) re-exports them.

use serde::{Deserialize, Serialize, Serializer};

use crate::error::PipelineError;

/// The default `prefill_chunk` (§2.6.4).
pub const DEFAULT_PREFILL_CHUNK: u32 = 512;
/// The largest `prefill_chunk` (public-api.md §1.5).
pub const MAX_PREFILL_CHUNK: u32 = 65_536;

/// What a request does when its prompt doesn't fit the context (§2.6.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContextOverflow {
    /// A prompt longer than `max_context` is `InvalidInput` (the default).
    #[default]
    Error,
    /// Drop the oldest messages (keeping the first `system` message and the last message) until
    /// the prompt and a reserve for the reply fit.
    TruncateOldest,
}

/// The options of a new text session (public-api.md §1.5). JSON: an object, every field optional,
/// unknown fields rejected.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TextSessionOptions {
    /// Context length in tokens, 1 … the definition's `context.limit`; `None` (null): the
    /// definition's `context.default`.
    #[serde(default)]
    pub max_context: Option<u64>,
    /// §2.6.2.
    #[serde(default)]
    pub context_overflow: ContextOverflow,
    /// Most prompt tokens per graph call, 1–65,536 (§2.6.4).
    #[serde(default = "default_prefill_chunk")]
    pub prefill_chunk: u32,
}

fn default_prefill_chunk() -> u32 {
    DEFAULT_PREFILL_CHUNK
}

impl Default for TextSessionOptions {
    fn default() -> Self {
        TextSessionOptions {
            max_context: None,
            context_overflow: ContextOverflow::Error,
            prefill_chunk: DEFAULT_PREFILL_CHUNK,
        }
    }
}

impl TextSessionOptions {
    /// Parses the JSON form. The ranges are checked when the session is created.
    ///
    /// # Errors
    ///
    /// `InvalidInput` (pointer `""`) for text that isn't the JSON form: not an object, an unknown
    /// or duplicate field, a value of the wrong JSON type (integers only for the integer fields).
    pub fn from_json(text: &str) -> Result<TextSessionOptions, PipelineError> {
        // serde also reads a struct from an array; the JSON form is an object.
        if !text.trim_start().starts_with('{') {
            return Err(PipelineError::request(
                "",
                "the session options must be a JSON object",
            ));
        }
        serde_json::from_str(text).map_err(|e| {
            PipelineError::request("", format!("the session options are not valid: {e}"))
        })
    }

    /// The JSON form.
    pub fn to_json(&self) -> String {
        serde_json::to_string(self).unwrap_or_default()
    }
}

/// Why a call finished (§2.6.5, §2.7). Readers must accept new values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum FinishReason {
    /// An end-of-generation token or a stop string ([`TextResult::stop`] says which).
    Stop,
    /// `max_tokens` tokens were generated.
    Length,
    /// The session holds `max_context` tokens.
    ContextFull,
    /// The cancellation token was set.
    Cancelled,
}

/// What stopped a call that finished with [`FinishReason::Stop`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
#[non_exhaustive]
pub enum StopReason {
    /// An id of the EOG set (§2.3.4), not part of the result.
    Eog {
        /// The id.
        token: u32,
    },
    /// A stop string of the request; the reply text ends just before it.
    String {
        /// The stop string.
        string: String,
    },
}

/// The token counts of a call (§2.7).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Usage {
    /// `|P|`, the prompt tokens after fitting.
    pub prompt_tokens: u64,
    /// The reused prefix `c` (§2.6.3).
    pub cached_tokens: u64,
    /// The generated tokens (without an EOG id).
    pub completion_tokens: u64,
}

/// Informative timings of a call (§2.7); each field is null when it is undefined.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize)]
pub struct Timings {
    /// From the start of the call to the end of the prompt processing; null if the prompt wasn't
    /// processed (cancelled before).
    #[serde(serialize_with = "opt_number")]
    pub prompt_ms: Option<f64>,
    /// From the end of the prompt processing to the end of the call; null if the prompt wasn't
    /// processed.
    #[serde(serialize_with = "opt_number")]
    pub generation_ms: Option<f64>,
    /// The processed prompt tokens (`|P| − c`) per second of `prompt_ms`; null if `prompt_ms` is
    /// null or 0.
    #[serde(serialize_with = "opt_number")]
    pub prompt_tokens_per_second: Option<f64>,
    /// The generated tokens per second of `generation_ms`; null if `generation_ms` is null or 0,
    /// or no token was generated.
    #[serde(serialize_with = "opt_number")]
    pub tokens_per_second: Option<f64>,
}

/// A finite number, or null (JSON has no NaN or infinity).
fn opt_number<S: Serializer>(v: &Option<f64>, s: S) -> Result<S::Ok, S::Error> {
    match v {
        Some(x) if x.is_finite() => s.serialize_f64(*x),
        _ => s.serialize_none(),
    }
}

fn number<S: Serializer>(v: &f64, s: S) -> Result<S::Ok, S::Error> {
    opt_number(&Some(*v), s)
}

/// The result of a call (§2.7).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TextResult {
    /// The reply text (§2.3.5, §2.6.5): the concatenation of every event's `text_delta`.
    pub text: String,
    /// The generated ids, without an EOG id.
    pub tokens: Vec<u32>,
    /// Why the call finished.
    pub finish_reason: FinishReason,
    /// What stopped it; `None` (null) unless `finish_reason` is `stop`.
    pub stop: Option<StopReason>,
    /// The token counts.
    pub usage: Usage,
    /// The messages dropped by `truncate_oldest` (§2.6.2).
    pub truncated_messages: u64,
    /// The seed used: the request's, or the one drawn (§1).
    pub seed: u64,
    /// Informative timings.
    pub timings: Timings,
}

impl TextResult {
    /// The JSON form.
    pub fn to_json(&self) -> String {
        serde_json::to_string(self).unwrap_or_default()
    }
}

/// An event of a call (§2.7), in this order: `prompt_processed` once (unless the call is
/// cancelled or fails before), one `token` per emitted token, `finished` last. JSON: an object
/// with an `"event"` tag. Readers must accept new events.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "event", rename_all = "snake_case")]
#[non_exhaustive]
pub enum TextEvent {
    /// The prompt is in the session.
    PromptProcessed {
        /// `|P|`.
        prompt_tokens: u64,
        /// The reused prefix `c`.
        cached_tokens: u64,
        /// From the start of the call (informative).
        #[serde(serialize_with = "number")]
        elapsed_ms: f64,
    },
    /// A generated token.
    Token {
        /// Its id.
        id: u32,
        /// The newly releasable reply text, possibly empty (§2.6.5).
        text_delta: String,
    },
    /// The last event of a successful call.
    Finished {
        /// The rest of the reply text (the held-back tail).
        text_delta: String,
        /// The result, also returned by `generate`.
        result: Box<TextResult>,
    },
}

impl TextEvent {
    /// The JSON form.
    pub fn to_json(&self) -> String {
        serde_json::to_string(self).unwrap_or_default()
    }

    /// The `"event"` tag.
    pub fn name(&self) -> &'static str {
        match self {
            TextEvent::PromptProcessed { .. } => "prompt_processed",
            TextEvent::Token { .. } => "token",
            TextEvent::Finished { .. } => "finished",
        }
    }
}

/// A session's state (public-api.md §1.5).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct TextSessionInfo {
    /// The context length.
    pub max_context: u64,
    /// The number of session tokens.
    pub tokens: u64,
    /// The KV caches' dtype (`"f16"`).
    pub kv_cache_dtype: String,
    /// The KV caches' bytes on the device (0 after `close`).
    pub kv_cache_bytes: u64,
}

impl TextSessionInfo {
    /// The JSON form.
    pub fn to_json(&self) -> String {
        serde_json::to_string(self).unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn options_json() {
        let o = TextSessionOptions::from_json("{}").unwrap();
        assert_eq!(o, TextSessionOptions::default());
        assert_eq!(o.prefill_chunk, 512);
        let o = TextSessionOptions::from_json(
            r#"{"max_context": 512, "context_overflow": "truncate_oldest", "prefill_chunk": 7}"#,
        )
        .unwrap();
        assert_eq!(o.max_context, Some(512));
        assert_eq!(o.context_overflow, ContextOverflow::TruncateOldest);
        assert_eq!(TextSessionOptions::from_json(&o.to_json()).as_ref(), Ok(&o));
        assert_eq!(
            TextSessionOptions::from_json(r#"{"max_context": null}"#)
                .unwrap()
                .max_context,
            None
        );
        for bad in [
            r#"{"x": 1}"#,
            r#"{"prefill_chunk": 512.0}"#,
            r#"{"prefill_chunk": -1}"#,
            r#"{"max_context": "512"}"#,
            r#"{"context_overflow": "drop"}"#,
            r#"{"max_context": 1, "max_context": 2}"#,
            "[]",
            "",
        ] {
            let e = TextSessionOptions::from_json(bad).unwrap_err();
            assert_eq!(e.kind(), crate::PipelineErrorKind::InvalidInput, "{bad}");
            assert_eq!(e.pointer(), Some(""), "{bad}");
        }
    }

    #[test]
    fn event_and_result_json() {
        let result = TextResult {
            text: "Hi".into(),
            tokens: vec![1, 2],
            finish_reason: FinishReason::Stop,
            stop: Some(StopReason::Eog { token: 9 }),
            usage: Usage {
                prompt_tokens: 3,
                cached_tokens: 1,
                completion_tokens: 2,
            },
            truncated_messages: 0,
            seed: u64::MAX,
            timings: Timings {
                prompt_ms: Some(1.5),
                generation_ms: Some(0.0),
                prompt_tokens_per_second: Some(f64::NAN),
                tokens_per_second: None,
            },
        };
        assert_eq!(
            result.to_json(),
            r#"{"text":"Hi","tokens":[1,2],"finish_reason":"stop","stop":{"kind":"eog","token":9},"usage":{"prompt_tokens":3,"cached_tokens":1,"completion_tokens":2},"truncated_messages":0,"seed":18446744073709551615,"timings":{"prompt_ms":1.5,"generation_ms":0.0,"prompt_tokens_per_second":null,"tokens_per_second":null}}"#
        );
        let e = TextEvent::Finished {
            text_delta: String::new(),
            result: Box::new(TextResult {
                finish_reason: FinishReason::ContextFull,
                stop: None,
                ..result
            }),
        };
        assert!(
            e.to_json()
                .starts_with(r#"{"event":"finished","text_delta":"","result":{"#)
        );
        assert!(
            e.to_json()
                .contains(r#""finish_reason":"context_full","stop":null"#)
        );
        assert_eq!(
            TextEvent::Token {
                id: 5,
                text_delta: "a".into()
            }
            .to_json(),
            r#"{"event":"token","id":5,"text_delta":"a"}"#
        );
        assert_eq!(
            TextEvent::PromptProcessed {
                prompt_tokens: 3,
                cached_tokens: 0,
                elapsed_ms: 2.0
            }
            .to_json(),
            r#"{"event":"prompt_processed","prompt_tokens":3,"cached_tokens":0,"elapsed_ms":2.0}"#
        );
        assert_eq!(
            serde_json::to_string(&StopReason::String {
                string: "\n\n".into()
            })
            .unwrap(),
            r#"{"kind":"string","string":"\n\n"}"#
        );
    }
}
