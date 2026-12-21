//! The chat template of text generation (`docs/specs/pipelines.md` §2.4), rendered with minijinja
//! configured as transformers' environment.
//!
//! - [`ChatTemplate::compile`] compiles Jinja text (at most 256 KiB) in the sandbox: no template
//!   loader (minijinja's `multi_template` feature is off, so `include`, `import` and `extends`
//!   fail), no filesystem, no environment variables, no Python-compatibility methods;
//!   `trim_blocks`, `lstrip_blocks`, no trailing newline, lenient undefined values.
//! - [`ChatTemplate::render`] renders with fuel [`FUEL`], recursion limit [`RECURSION_LIMIT`] and
//!   the output capped at [`MAX_OUTPUT_BYTES`]; the variables `messages`, `add_generation_prompt`,
//!   `bos_token`, `eos_token` and the request's kwargs; the functions `raise_exception` and
//!   `strftime_now` ([`strftime`]) and transformers' `tojson` ([`tojson`]); printed values (the
//!   formatter and the `string` filter) as Python's `str()`, floats as their `repr`.
//! - [`load`] picks the template of a `.polyp`'s chat-template component for a model source: the
//!   model's own (GGUF `tokenizer.chat_template`; HF `chat_template.jinja`, else
//!   `tokenizer_config.json`'s `chat_template`), the fallback, or the inline text.
//!
//! Errors (§2.4, §2.8): a template that doesn't compile, or any rendering error other than
//! `raise_exception`, is `UnsupportedModel` with the code `chat_template_error` and minijinja's
//! message; `raise_exception` is `InvalidInput` with the template's message. Panics inside
//! minijinja are caught: `chat_template_error` while compiling, `Internal` while rendering.

mod pystr;
pub mod strftime;
mod tojson;

use std::io;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::sync::Arc;

use minijinja::syntax::SyntaxConfig;
use minijinja::value::Value;
use minijinja::{AutoEscape, Environment, ErrorKind, UndefinedBehavior};
use polypous_formats::gguf::MetadataValue;
use polypous_polyp::model::{ChatTemplateComponent, SourceKind};
use polypous_polyp::source::ModelSource;

use crate::error::{CHAT_TEMPLATE_ERROR, PipelineError, PipelineErrorKind};
use crate::request::{JsonNumber, JsonValue, Message};

pub use polypous_polyp::limits::MAX_CHAT_TEMPLATE_BYTES;

/// The fuel of one render, in minijinja instructions (§2.4).
pub const FUEL: u64 = 10_000_000;
/// The recursion limit of a render (§2.4).
pub const RECURSION_LIMIT: usize = 64;
/// The most bytes a render may write (§2.4).
pub const MAX_OUTPUT_BYTES: usize = 16 * 1024 * 1024;
/// The largest `tokenizer_config.json` read for its template (polyp-format.md §6.2).
const MAX_TOKENIZER_CONFIG_BYTES: u64 = polypous_polyp::limits::MAX_TOKENIZER_CONFIG_BYTES;

/// The template's name inside its environment.
const NAME: &str = "chat_template";

/// A compiled chat template. Cheap to clone; `Send` and `Sync`.
#[derive(Clone)]
pub struct ChatTemplate {
    env: Arc<Environment<'static>>,
}

impl std::fmt::Debug for ChatTemplate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ChatTemplate").finish_non_exhaustive()
    }
}

/// The variables of one render besides the template's own (§2.4).
#[derive(Debug, Clone, Copy)]
pub struct RenderVars<'a> {
    /// `messages`, as `{role, content}` objects.
    pub messages: &'a [Message],
    /// `add_generation_prompt`.
    pub add_generation_prompt: bool,
    /// `bos_token`: the BOS token's text, `""` if none.
    pub bos_token: &'a str,
    /// `eos_token`: the EOS token's text, `""` if none.
    pub eos_token: &'a str,
    /// The request's `chat_template_kwargs`, each a variable.
    pub kwargs: &'a [(String, JsonValue)],
}

/// The error `raise_exception(message)` raises, found in the error chain after the render.
#[derive(Debug)]
struct RaiseException(String);

impl std::fmt::Display for RaiseException {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for RaiseException {}

/// A writer that fails once more than [`MAX_OUTPUT_BYTES`] would be written.
struct CappedWriter {
    buf: Vec<u8>,
    over: bool,
}

impl io::Write for CappedWriter {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        if self.buf.len().saturating_add(data.len()) > MAX_OUTPUT_BYTES {
            self.over = true;
            return Err(io::Error::other(format!(
                "the chat template's output is more than {MAX_OUTPUT_BYTES} bytes"
            )));
        }
        self.buf.extend_from_slice(data);
        Ok(data.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn panic_message(payload: &(dyn std::any::Any + Send)) -> String {
    payload
        .downcast_ref::<&str>()
        .map(|s| (*s).to_string())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "a panic without a message".to_string())
}

/// minijinja's message with its causes.
fn describe(e: &minijinja::Error) -> String {
    let mut s = e.to_string();
    let mut cur = std::error::Error::source(e);
    while let Some(c) = cur {
        s.push_str(": ");
        s.push_str(&c.to_string());
        cur = c.source();
    }
    s
}

/// The environment of §2.4, without a template.
fn environment() -> Result<Environment<'static>, minijinja::Error> {
    let mut env = Environment::new();
    env.set_syntax(
        SyntaxConfig::builder()
            .trim_blocks(true)
            .lstrip_blocks(true)
            .keep_trailing_newline(false)
            .build()?,
    );
    env.set_undefined_behavior(UndefinedBehavior::Lenient);
    env.set_auto_escape_callback(|_| AutoEscape::None);
    env.set_fuel(Some(FUEL));
    env.set_recursion_limit(RECURSION_LIMIT);
    env.add_filter("tojson", tojson::tojson);
    // Printed values as Python's `str()` (§2.4): floats as their `repr`, also in printed lists
    // and dicts; everything else as minijinja prints it.
    env.set_formatter(|out, state, value| match pystr::python_str(value) {
        Some(s) => out.write_str(&s).map_err(minijinja::Error::from),
        None => minijinja::escape_formatter(out, state, value),
    });
    env.add_filter("string", pystr::string_filter);
    env.add_function(
        "raise_exception",
        |message: Value| -> Result<Value, minijinja::Error> {
            let text = match message.as_str() {
                Some(s) => s.to_string(),
                None => message.to_string(),
            };
            Err(
                minijinja::Error::new(ErrorKind::InvalidOperation, text.clone())
                    .with_source(RaiseException(text)),
            )
        },
    );
    env.add_function("strftime_now", |format: String| {
        strftime::format_utc(&format, strftime::now_secs())
            .map_err(|m| minijinja::Error::new(ErrorKind::InvalidOperation, m))
    });
    Ok(env)
}

impl ChatTemplate {
    /// Compiles `source` (§2.4).
    ///
    /// # Errors
    ///
    /// `UnsupportedModel` with the code `chat_template_error` and minijinja's message, for a
    /// template over [`MAX_CHAT_TEMPLATE_BYTES`] or one that doesn't compile (or makes minijinja
    /// panic). Whoever compiles a definition's template reports it as `invalid_component`.
    pub fn compile(source: &str) -> Result<ChatTemplate, PipelineError> {
        if source.len() > MAX_CHAT_TEMPLATE_BYTES {
            return Err(PipelineError::chat_template(
                "the chat template is too large",
                format!(
                    "the chat template is {} bytes, more than {MAX_CHAT_TEMPLATE_BYTES}",
                    source.len()
                ),
            ));
        }
        let fail = |details: String| {
            PipelineError::chat_template("the chat template doesn't compile", details)
        };
        let built = catch_unwind(AssertUnwindSafe(|| {
            let mut env = environment()?;
            env.add_template_owned(NAME, source.to_string())?;
            Ok::<_, minijinja::Error>(env)
        }));
        match built {
            Ok(Ok(env)) => Ok(ChatTemplate { env: Arc::new(env) }),
            Ok(Err(e)) => Err(fail(describe(&e))),
            Err(p) => Err(fail(format!("panic in minijinja: {}", panic_message(&*p)))),
        }
    }

    /// Renders the template (§2.4).
    ///
    /// # Errors
    ///
    /// `InvalidInput` with the template's message in `details` for `raise_exception`;
    /// `UnsupportedModel` (`chat_template_error`) with minijinja's message for any other error
    /// (an unknown method or filter, fuel, recursion, the output cap); `Internal` for a panic.
    pub fn render(&self, vars: &RenderVars<'_>) -> Result<String, PipelineError> {
        let rendered = catch_unwind(AssertUnwindSafe(|| self.render_inner(vars)));
        match rendered {
            Ok(r) => r,
            Err(p) => Err(PipelineError::internal(format!(
                "panic while rendering the chat template: {}",
                panic_message(&*p)
            ))),
        }
    }

    fn render_inner(&self, vars: &RenderVars<'_>) -> Result<String, PipelineError> {
        let messages: Vec<Value> = vars
            .messages
            .iter()
            .map(|m| {
                Value::from_pairs([
                    ("role", Value::from(m.role.as_str())),
                    ("content", Value::from(m.content.as_str())),
                ])
            })
            .collect();
        let mut context: Vec<(String, Value)> = Vec::with_capacity(4 + vars.kwargs.len());
        for (k, v) in vars.kwargs {
            context.push((k.clone(), to_value(v)));
        }
        context.push(("messages".into(), Value::from(messages)));
        context.push((
            "add_generation_prompt".into(),
            Value::from(vars.add_generation_prompt),
        ));
        context.push(("bos_token".into(), Value::from(vars.bos_token)));
        context.push(("eos_token".into(), Value::from(vars.eos_token)));
        let ctx = Value::from_pairs(context);
        let template = self
            .env
            .get_template(NAME)
            .map_err(|e| PipelineError::internal(describe(&e)))?;
        let mut w = CappedWriter {
            buf: Vec::new(),
            over: false,
        };
        let result = template.render_captured_to(ctx, &mut w).map(|_| ());
        match result {
            Ok(()) => String::from_utf8(w.buf)
                .map_err(|_| PipelineError::internal("the chat template wrote invalid UTF-8")),
            Err(e) => {
                let mut cur: Option<&(dyn std::error::Error + 'static)> = Some(&e);
                while let Some(c) = cur {
                    if let Some(r) = c.downcast_ref::<RaiseException>() {
                        return Err(PipelineError::new(
                            PipelineErrorKind::InvalidInput,
                            format!("The chat template rejected the request: {}", r.0),
                        )
                        .with_details(r.0.clone()));
                    }
                    cur = c.source();
                }
                let details = if w.over {
                    format!("the chat template's output is more than {MAX_OUTPUT_BYTES} bytes")
                } else {
                    describe(&e)
                };
                Err(PipelineError::chat_template(
                    "the model's chat template failed to render",
                    details,
                ))
            }
        }
    }
}

/// A kwargs value as a template value (objects keep their order: minijinja's `preserve_order`).
fn to_value(v: &JsonValue) -> Value {
    match v {
        JsonValue::Null => Value::from(()),
        JsonValue::Bool(b) => Value::from(*b),
        JsonValue::Number(JsonNumber::UInt(n)) => Value::from(*n),
        JsonValue::Number(JsonNumber::Int(n)) => Value::from(*n),
        JsonValue::Number(JsonNumber::Float(f)) => Value::from(*f),
        JsonValue::String(s) => Value::from(s.as_str()),
        JsonValue::Array(items) => Value::from(items.iter().map(to_value).collect::<Vec<_>>()),
        JsonValue::Object(members) => {
            Value::from_pairs(members.iter().map(|(k, v)| (k.as_str(), to_value(v))))
        }
    }
}

// ---- the template of a definition and a model ----

/// Where the template a model uses comes from (public-api.md §1.5 `TextGenerationInfo`
/// `chat_template`). JSON: `"model"`, `"fallback"` or `"inline"`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ChatTemplateOrigin {
    /// The model's own template.
    Model,
    /// The `.polyp`'s `from_model` fallback.
    Fallback,
    /// The `.polyp`'s `inline` template.
    Inline,
}

impl ChatTemplateOrigin {
    /// `"model"`, `"fallback"` or `"inline"`.
    pub fn as_str(self) -> &'static str {
        match self {
            ChatTemplateOrigin::Model => "model",
            ChatTemplateOrigin::Fallback => "fallback",
            ChatTemplateOrigin::Inline => "inline",
        }
    }
}

/// A warning of [`load`], with the code of public-api.md §1.5's load events.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatTemplateWarning {
    /// `chat_template_error` (the model's template doesn't compile), `chat_template_fallback`
    /// (the fallback is used) or `no_chat_template` (none: `messages` requests fail).
    pub code: &'static str,
    /// The message.
    pub message: String,
}

/// The chat template of a loaded model.
#[derive(Debug, Clone)]
pub struct LoadedChatTemplate {
    /// The template and where it comes from; `None`: the model has no usable template and no
    /// fallback, and `messages` requests fail with `UnsupportedOperation`.
    pub template: Option<(ChatTemplate, ChatTemplateOrigin)>,
    /// Warnings, in the order they were found.
    pub warnings: Vec<ChatTemplateWarning>,
}

/// The texts a definition's chat-template component compiles when the definition is validated
/// (§2.4): the `inline` template or the `from_model` fallback, with its pointer.
pub fn definition_templates(component: &ChatTemplateComponent) -> Option<(&str, &'static str)> {
    match component {
        ChatTemplateComponent::Inline { template } => {
            Some((template, "/pipeline/components/chat_template/template"))
        }
        ChatTemplateComponent::FromModel { fallback: Some(f) } => Some((
            &f.template,
            "/pipeline/components/chat_template/fallback/template",
        )),
        ChatTemplateComponent::FromModel { fallback: None } => None,
    }
}

/// The model's own template text (§2.4), `None` if it has none.
///
/// # Errors
///
/// `chat_template_error` for a template over 256 KiB, a GGUF value that isn't a string, a
/// `chat_template.jinja` that isn't UTF-8, a `tokenizer_config.json` that is too large or not
/// JSON; `Io` if a file exists but can't be read.
pub fn model_template_text(source: &ModelSource) -> Result<Option<String>, PipelineError> {
    let too_large = |n: usize| {
        PipelineError::chat_template(
            "the model's chat template is too large",
            format!("the model's chat template is {n} bytes, more than {MAX_CHAT_TEMPLATE_BYTES}"),
        )
    };
    match source.kind() {
        SourceKind::Gguf => match source.gguf_meta("tokenizer.chat_template") {
            None => Ok(None),
            Some(MetadataValue::String(s)) if s.len() > MAX_CHAT_TEMPLATE_BYTES => {
                Err(too_large(s.len()))
            }
            Some(MetadataValue::String(s)) => Ok(Some(s.to_string())),
            Some(_) => Err(PipelineError::chat_template(
                "the model's chat template can't be read",
                "`tokenizer.chat_template` is not a string",
            )),
        },
        SourceKind::Hf => hf_template_text(source.path()),
    }
}

fn read_capped(path: &Path, max: u64) -> Result<Option<Vec<u8>>, PipelineError> {
    use std::io::Read;
    let file = match std::fs::File::open(path) {
        Ok(f) => f,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => {
            return Err(PipelineError::new(
                PipelineErrorKind::Io,
                format!("could not read {}: {e}", path.display()),
            ));
        }
    };
    let mut bytes = Vec::new();
    file.take(max + 1).read_to_end(&mut bytes).map_err(|e| {
        PipelineError::new(
            PipelineErrorKind::Io,
            format!("could not read {}: {e}", path.display()),
        )
    })?;
    Ok(Some(bytes))
}

/// The template of an HF model directory (§2.4): `chat_template.jinja` if present, else
/// `tokenizer_config.json`'s `chat_template` (a string, or the `default` entry of an array).
///
/// # Errors
///
/// As [`model_template_text`].
pub fn hf_template_text(dir: &Path) -> Result<Option<String>, PipelineError> {
    let too_large = |n: usize| {
        PipelineError::chat_template(
            "the model's chat template is too large",
            format!("the model's chat template is {n} bytes, more than {MAX_CHAT_TEMPLATE_BYTES}"),
        )
    };
    let max = MAX_CHAT_TEMPLATE_BYTES as u64;
    if let Some(bytes) = read_capped(&dir.join("chat_template.jinja"), max)? {
        if bytes.len() > MAX_CHAT_TEMPLATE_BYTES {
            return Err(too_large(bytes.len()));
        }
        return String::from_utf8(bytes).map(Some).map_err(|_| {
            PipelineError::chat_template(
                "the model's chat template can't be read",
                "chat_template.jinja is not UTF-8",
            )
        });
    }
    let Some(bytes) = read_capped(
        &dir.join("tokenizer_config.json"),
        MAX_TOKENIZER_CONFIG_BYTES,
    )?
    else {
        return Ok(None);
    };
    if bytes.len() as u64 > MAX_TOKENIZER_CONFIG_BYTES {
        return Err(PipelineError::chat_template(
            "the model's chat template can't be read",
            format!("tokenizer_config.json is more than {MAX_TOKENIZER_CONFIG_BYTES} bytes"),
        ));
    }
    let config: serde_json::Value = serde_json::from_slice(&bytes).map_err(|e| {
        PipelineError::chat_template(
            "the model's chat template can't be read",
            format!("tokenizer_config.json is not valid JSON: {e}"),
        )
    })?;
    let text = match config.get("chat_template") {
        Some(serde_json::Value::String(s)) => Some(s.as_str()),
        Some(serde_json::Value::Array(items)) => items
            .iter()
            .find(|i| i.get("name").and_then(serde_json::Value::as_str) == Some("default"))
            .and_then(|i| i.get("template"))
            .and_then(serde_json::Value::as_str),
        _ => None,
    };
    match text {
        Some(s) if s.len() > MAX_CHAT_TEMPLATE_BYTES => Err(too_large(s.len())),
        Some(s) => Ok(Some(s.to_string())),
        None => Ok(None),
    }
}

/// The template of a definition's chat-template component for a model source (§2.4): `inline`
/// as written; `from_model` the model's own, compiled now, else (none, or it doesn't compile:
/// a `chat_template_error` warning) the fallback with a `chat_template_fallback` warning, else
/// none with a `no_chat_template` warning.
///
/// # Errors
///
/// As [`model_template_text`]; a definition template that doesn't compile (already
/// `invalid_component` when the definition was validated).
pub fn load(
    source: &ModelSource,
    component: &ChatTemplateComponent,
) -> Result<LoadedChatTemplate, PipelineError> {
    let mut warnings = Vec::new();
    let mut warn = |code: &'static str, message: String| {
        tracing::warn!("chat template: {message}");
        warnings.push(ChatTemplateWarning { code, message });
    };
    let fallback = match component {
        ChatTemplateComponent::Inline { template } => {
            let t = ChatTemplate::compile(template)?;
            return Ok(LoadedChatTemplate {
                template: Some((t, ChatTemplateOrigin::Inline)),
                warnings,
            });
        }
        ChatTemplateComponent::FromModel { fallback } => fallback,
    };
    if let Some(text) = model_template_text(source)? {
        match ChatTemplate::compile(&text) {
            Ok(t) => {
                return Ok(LoadedChatTemplate {
                    template: Some((t, ChatTemplateOrigin::Model)),
                    warnings,
                });
            }
            Err(e) => warn(
                CHAT_TEMPLATE_ERROR,
                format!(
                    "the model's chat template doesn't compile: {}",
                    e.details().unwrap_or(e.message())
                ),
            ),
        }
    }
    let template = match fallback {
        Some(f) => {
            let t = ChatTemplate::compile(&f.template)?;
            warn(
                "chat_template_fallback",
                "the model has no usable chat template; the definition's fallback is used".into(),
            );
            Some((t, ChatTemplateOrigin::Fallback))
        }
        None => {
            warn(
                "no_chat_template",
                "the model has no usable chat template and the definition no fallback; `messages` requests fail, use `prompt`".into(),
            );
            None
        }
    };
    Ok(LoadedChatTemplate { template, warnings })
}
