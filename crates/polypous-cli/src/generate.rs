//! `polyp generate` (public-api.md §1.5, "CLI"): loads a model with `Engine::load`, creates one
//! session and runs one request.
//!
//! Output: load progress on stderr (each stage, the definition, warnings, and the weights'
//! percentage); the reply text on stdout, each `text_delta` written and flushed as it arrives,
//! then a newline; a summary on stderr. With `--json`: every load event and text event as one JSON
//! line on stdout (JSON Lines), `finished` last, and errors as the error JSON on stderr (as for
//! `train`, so stdout stays valid JSON Lines when a call fails).
//!
//! Ctrl-C ([`crate::interrupt`]): the first cancels: during loading `Engine::load` returns
//! `Cancelled` (an error, exit code 1); during generation the current token finishes and the
//! result is printed (exit code 4). A second Ctrl-C ends the process at once (exit code 130).

use std::fmt::Write as _;
use std::io::Write as _;
use std::path::PathBuf;
use std::process::ExitCode;

use polypous::text::{ContextOverflow, FinishReason, StopReason};
use polypous::{
    CancellationToken, ComputeDtype, DefinitionRef, DeviceId, Engine, EngineConfig, KvCacheDtype,
    LoadEvent, LoadOptions, Message, ModelSource, TextEvent, TextRequest, TextResult,
    TextSessionOptions,
};

use crate::graphs::CliError;
use crate::interrupt::{EXIT_CANCELLED, install_ctrl_c};

/// The largest `--messages` file (public-api.md §1.5, "CLI").
pub(crate) const MAX_MESSAGES_FILE: u64 = 4 << 20;

/// What the first Ctrl-C prints.
const CANCELLING: &str =
    "Cancelling: loading stops, or the current token finishes and the result is printed.";

/// The request's input, as given.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Input {
    /// `--prompt TEXT`.
    Prompt(String),
    /// `--user TEXT` with an optional `--system TEXT`.
    User {
        system: Option<String>,
        user: String,
    },
    /// `--messages FILE`: a JSON array of messages.
    Messages(PathBuf),
}

/// Options of `polyp generate`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GenerateArgs {
    pub model: PathBuf,
    pub definition: Option<DefinitionRef>,
    pub input: Input,
    pub parse_special_in_content: bool,
    pub max_tokens: Option<u32>,
    pub temperature: Option<f64>,
    pub top_k: Option<u32>,
    pub top_p: Option<f64>,
    pub min_p: Option<f64>,
    pub repeat_penalty: Option<f64>,
    pub repeat_last_n: Option<u32>,
    pub seed: Option<u64>,
    pub stop: Vec<String>,
    pub session: TextSessionOptions,
    pub device: Option<DeviceId>,
    pub compute_dtype: ComputeDtype,
    pub kv_cache_dtype: KvCacheDtype,
    pub json: bool,
    pub software_rasterizers: bool,
    pub probe_cache_dir: Option<PathBuf>,
    pub prober_path: Option<PathBuf>,
}

fn number<T: std::str::FromStr>(arg: &str, text: &str) -> Result<T, String> {
    text.parse()
        .map_err(|_| format!("`{arg}` needs a number, got `{text}`"))
}

fn kv_cache_dtype(text: &str) -> Result<KvCacheDtype, String> {
    serde_json::from_value(serde_json::Value::String(text.to_string()))
        .map_err(|_| format!("unknown KV cache dtype `{text}` (f16, f32, bf16, compute)"))
}

/// Parses the arguments after `generate`. `Err` is a usage error.
pub(crate) fn parse(args: &[String]) -> Result<GenerateArgs, String> {
    let mut model = None;
    let mut definition_id = None;
    let mut polyp = None;
    let mut prompt = None;
    let mut user = None;
    let mut system = None;
    let mut messages = None;
    let mut parsed = GenerateArgs {
        model: PathBuf::new(),
        definition: None,
        input: Input::Prompt(String::new()),
        parse_special_in_content: false,
        max_tokens: None,
        temperature: None,
        top_k: None,
        top_p: None,
        min_p: None,
        repeat_penalty: None,
        repeat_last_n: None,
        seed: None,
        stop: Vec::new(),
        session: TextSessionOptions::default(),
        device: None,
        compute_dtype: ComputeDtype::default(),
        kv_cache_dtype: KvCacheDtype::default(),
        json: false,
        software_rasterizers: false,
        probe_cache_dir: None,
        prober_path: None,
    };
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        let a = arg.as_str();
        let mut value = || {
            args.next()
                .cloned()
                .ok_or_else(|| format!("`{arg}` needs a value"))
        };
        match a {
            "--definition" => definition_id = Some(value()?),
            "--polyp" => polyp = Some(PathBuf::from(value()?)),
            "--prompt" => prompt = Some(value()?),
            "--user" => user = Some(value()?),
            "--system" => system = Some(value()?),
            "--messages" => messages = Some(PathBuf::from(value()?)),
            "--parse-special-in-content" => parsed.parse_special_in_content = true,
            "--max-tokens" => parsed.max_tokens = Some(number(a, &value()?)?),
            "--temperature" => parsed.temperature = Some(number(a, &value()?)?),
            "--top-k" => parsed.top_k = Some(number(a, &value()?)?),
            "--top-p" => parsed.top_p = Some(number(a, &value()?)?),
            "--min-p" => parsed.min_p = Some(number(a, &value()?)?),
            "--repeat-penalty" => parsed.repeat_penalty = Some(number(a, &value()?)?),
            "--repeat-last-n" => parsed.repeat_last_n = Some(number(a, &value()?)?),
            "--seed" => parsed.seed = Some(number(a, &value()?)?),
            "--stop" => parsed.stop.push(value()?),
            "--max-context" => parsed.session.max_context = Some(number(a, &value()?)?),
            "--context-overflow" => {
                parsed.session.context_overflow = match value()?.as_str() {
                    "error" => ContextOverflow::Error,
                    "truncate_oldest" => ContextOverflow::TruncateOldest,
                    other => {
                        return Err(format!(
                            "unknown `--context-overflow` `{other}` (error, truncate_oldest)"
                        ));
                    }
                };
            }
            "--prefill-chunk" => parsed.session.prefill_chunk = number(a, &value()?)?,
            "--device" => {
                let text = value()?;
                parsed.device = Some(DeviceId::parse(&text).map_err(|error| error.message)?);
            }
            "--compute-dtype" => {
                parsed.compute_dtype = crate::graphs::parse_compute_dtype(&value()?)?;
            }
            "--kv-cache-dtype" => parsed.kv_cache_dtype = kv_cache_dtype(&value()?)?,
            "--json" => parsed.json = true,
            "--software-rasterizers" => parsed.software_rasterizers = true,
            "--probe-cache-dir" => parsed.probe_cache_dir = Some(PathBuf::from(value()?)),
            "--prober-path" => parsed.prober_path = Some(PathBuf::from(value()?)),
            other if other.starts_with("--") => {
                return Err(format!("unknown argument for `generate`: {other}"));
            }
            other if model.is_none() => model = Some(PathBuf::from(other)),
            other => return Err(format!("`generate` takes one model, got also {other}")),
        }
    }
    parsed.model = model.ok_or_else(|| {
        "`generate` needs a model (a GGUF file or a Hugging Face directory)".to_string()
    })?;
    parsed.definition = match (definition_id, polyp) {
        (Some(_), Some(_)) => return Err("`--definition` and `--polyp` exclude each other".into()),
        (Some(id), None) => Some(DefinitionRef::id(id)),
        (None, Some(file)) => Some(DefinitionRef::path(file)),
        (None, None) => None,
    };
    if system.is_some() && user.is_none() {
        return Err("`--system` needs `--user`".into());
    }
    parsed.input = match (prompt, user, messages) {
        (Some(p), None, None) => Input::Prompt(p),
        (None, Some(user), None) => Input::User { system, user },
        (None, None, Some(file)) => Input::Messages(file),
        (None, None, None) => {
            return Err("`generate` needs one of `--prompt`, `--user` and `--messages`".into());
        }
        _ => return Err("`--prompt`, `--user` and `--messages` exclude each other".into()),
    };
    if parsed.parse_special_in_content && matches!(parsed.input, Input::Prompt(_)) {
        return Err(
            "`--parse-special-in-content` applies to messages (`--user`, `--messages`), not to `--prompt`"
                .into(),
        );
    }
    Ok(parsed)
}

/// The messages of a `--messages` file: a JSON array of messages, at most 4 MiB.
fn read_messages(file: &std::path::Path) -> Result<Vec<Message>, CliError> {
    let cli = |kind: &'static str, message: String| CliError::Cli {
        kind,
        message,
        file: Some(file.display().to_string()),
        pointer: None,
    };
    let len = std::fs::metadata(file)
        .map_err(|e| {
            cli(
                "io",
                format!("Could not read the messages file {}: {e}.", file.display()),
            )
        })?
        .len();
    if len > MAX_MESSAGES_FILE {
        return Err(cli(
            "invalid_input",
            format!(
                "The messages file {} has {len} bytes, more than the limit of 4 MiB.",
                file.display()
            ),
        ));
    }
    let text = std::fs::read_to_string(file).map_err(|e| {
        cli(
            "io",
            format!("Could not read the messages file {}: {e}.", file.display()),
        )
    })?;
    let value: serde_json::Value = serde_json::from_str(&text).map_err(|e| {
        cli(
            "invalid_input",
            format!(
                "The messages file {} is not valid JSON: {e}.",
                file.display()
            ),
        )
    })?;
    if !value.is_array() {
        return Err(cli(
            "invalid_input",
            format!(
                "The messages file {} must hold a JSON array of messages.",
                file.display()
            ),
        ));
    }
    let request = TextRequest::from_json(&serde_json::json!({ "messages": value }).to_string())
        .map_err(|mut e| {
            e.context.file = Some(file.display().to_string());
            e
        })?;
    Ok(request.messages().unwrap_or_default().to_vec())
}

/// The request of `args`; the messages of a file are read here.
fn request(args: &GenerateArgs) -> Result<TextRequest, CliError> {
    let mut r = match &args.input {
        Input::Prompt(p) => TextRequest::prompt(p.clone()),
        Input::User { system, user } => {
            let mut m = Vec::new();
            if let Some(s) = system {
                m.push(Message::system(s.clone()));
            }
            m.push(Message::user(user.clone()));
            TextRequest::chat(m)
        }
        Input::Messages(file) => TextRequest::chat(read_messages(file)?),
    };
    if args.parse_special_in_content {
        r.parse_special_in_content = Some(true);
    }
    r.max_tokens = args.max_tokens.map(Some);
    r.temperature = args.temperature;
    r.top_k = args.top_k;
    r.top_p = args.top_p;
    r.min_p = args.min_p;
    r.repeat_penalty = args.repeat_penalty;
    r.repeat_last_n = args.repeat_last_n;
    r.seed = args.seed;
    r.stop = args.stop.clone();
    Ok(r)
}

/// The human progress line of a load event, or `None`. `last_percent` keeps the last weights
/// percentage printed (every 10%).
pub(crate) fn load_line(event: &LoadEvent, last_percent: &mut Option<u64>) -> Option<String> {
    let name = |v: serde_json::Value| v.as_str().unwrap_or_default().to_string();
    match event {
        LoadEvent::StageStarted { stage } => Some(format!(
            "load: {}",
            name(serde_json::to_value(stage).unwrap_or_default())
        )),
        LoadEvent::DefinitionSelected {
            id,
            version,
            origin,
            file,
            ..
        } => {
            let mut line = format!(
                "definition: {id} {version} ({})",
                name(serde_json::to_value(origin).unwrap_or_default())
            );
            if let Some(f) = file {
                let _ = write!(line, " {}", f.display());
            }
            Some(line)
        }
        LoadEvent::Warning {
            code,
            message,
            tensor,
        } => Some(match tensor {
            Some(t) => format!("warning: {code}: {message} ({t})"),
            None => format!("warning: {code}: {message}"),
        }),
        LoadEvent::WeightsProgress {
            bytes_done,
            bytes_total,
            params_done,
            params_total,
            ..
        } => {
            let percent = if *bytes_total > 0 {
                bytes_done.saturating_mul(100) / bytes_total
            } else if *params_total > 0 {
                params_done.saturating_mul(100) / params_total
            } else {
                100
            };
            let step = percent / 10 * 10;
            if last_percent.is_some_and(|p| p >= step) {
                return None;
            }
            *last_percent = Some(step);
            Some(format!(
                "load: weights {step}% ({params_done}/{params_total} params)"
            ))
        }
        LoadEvent::Loaded { info } => Some(format!(
            "loaded: {} params on {}",
            info.params.len(),
            info.device
        )),
        // An event added later: its JSON.
        other => Some(other.to_json()),
    }
}

/// The summary line of a result (stderr).
pub(crate) fn summary(result: &TextResult) -> String {
    let reason = match result.finish_reason {
        FinishReason::Stop => match &result.stop {
            Some(StopReason::Eog { token }) => format!("stop (end-of-generation token {token})"),
            Some(StopReason::String { string }) => format!("stop (stop string {string:?})"),
            _ => "stop".to_string(),
        },
        FinishReason::Length => "length".to_string(),
        FinishReason::ContextFull => "context_full".to_string(),
        FinishReason::Cancelled => "cancelled".to_string(),
        _ => serde_json::to_value(result.finish_reason)
            .ok()
            .and_then(|v| v.as_str().map(str::to_string))
            .unwrap_or_default(),
    };
    let u = &result.usage;
    let speed = result
        .timings
        .tokens_per_second
        .map_or_else(|| "-".to_string(), |s| format!("{s:.1}"));
    let mut line = format!(
        "finished: {reason}; prompt {} tokens ({} cached), generated {} tokens, {speed} tokens/s, seed {}",
        u.prompt_tokens, u.cached_tokens, u.completion_tokens, result.seed
    );
    if result.truncated_messages > 0 {
        let _ = write!(line, ", {} messages truncated", result.truncated_messages);
    }
    line
}

/// Runs `polyp generate` and returns the exit code.
pub(crate) fn generate(args: &GenerateArgs) -> ExitCode {
    match run(args) {
        Ok(result) => {
            if result.finish_reason == FinishReason::Cancelled {
                ExitCode::from(EXIT_CANCELLED)
            } else {
                ExitCode::SUCCESS
            }
        }
        Err(error) => crate::report_error(&error, args.json),
    }
}

fn run(args: &GenerateArgs) -> Result<TextResult, CliError> {
    let json = args.json;
    let request = request(args)?;
    let mut engine_config = EngineConfig::default();
    engine_config.software_rasterizers = args.software_rasterizers;
    engine_config.probe_cache_dir = args.probe_cache_dir.clone();
    engine_config.prober_path = args.prober_path.clone();
    let engine = Engine::new(engine_config)?;
    let cancel = CancellationToken::new();
    install_ctrl_c(&cancel, CANCELLING);

    let mut options = LoadOptions::default();
    options.device = args.device;
    options.compute_dtype = args.compute_dtype;
    options.kv_cache_dtype = args.kv_cache_dtype;
    options.definition = args.definition.clone();
    // Write errors (a closed pipe) must not stop the call: they are ignored.
    let mut out = std::io::stdout().lock();
    let mut last_percent = None;
    let model = engine.load(ModelSource::path(&args.model), options, &cancel, |event| {
        if json {
            let _ = writeln!(out, "{}", event.to_json());
            let _ = out.flush();
        } else if let Some(line) = load_line(&event, &mut last_percent) {
            eprintln!("{line}");
        }
    })?;
    let chat = model.text_generation()?;
    let session = chat.new_session(args.session.clone())?;
    let mut wrote = false;
    let result = session.generate(request, &cancel, |event| {
        if json {
            let _ = writeln!(out, "{}", event.to_json());
            let _ = out.flush();
            return;
        }
        let delta = match &event {
            TextEvent::Token { text_delta, .. } | TextEvent::Finished { text_delta, .. } => {
                text_delta.as_str()
            }
            _ => "",
        };
        if !delta.is_empty() {
            wrote = true;
            let _ = out.write_all(delta.as_bytes());
            let _ = out.flush();
        }
    });
    if !json && (result.is_ok() || wrote) {
        // The text ends with a newline, also when the call failed after some text.
        let _ = writeln!(out);
        let _ = out.flush();
    }
    drop(out);
    let result = result?;
    if !json {
        eprintln!("{}", summary(&result));
    }
    session.close();
    model.close();
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(args: &[&str]) -> Result<GenerateArgs, String> {
        parse(&args.iter().map(ToString::to_string).collect::<Vec<_>>())
    }

    #[test]
    fn parses_every_option() {
        let a = p(&[
            "m.gguf",
            "--polyp",
            "x.polyp",
            "--user",
            "Hi",
            "--system",
            "Be brief.",
            "--parse-special-in-content",
            "--max-tokens",
            "32",
            "--temperature",
            "0",
            "--top-k",
            "5",
            "--top-p",
            "0.9",
            "--min-p",
            "0.1",
            "--repeat-penalty",
            "1.1",
            "--repeat-last-n",
            "16",
            "--seed",
            "18446744073709551615",
            "--stop",
            "\n\n",
            "--stop",
            "END",
            "--max-context",
            "512",
            "--context-overflow",
            "truncate_oldest",
            "--prefill-chunk",
            "64",
            "--device",
            "cpu",
            "--compute-dtype",
            "f16",
            "--kv-cache-dtype",
            "compute",
            "--json",
        ])
        .unwrap();
        assert_eq!(a.model, PathBuf::from("m.gguf"));
        assert_eq!(a.definition, Some(DefinitionRef::path("x.polyp")));
        assert_eq!(
            a.input,
            Input::User {
                system: Some("Be brief.".into()),
                user: "Hi".into()
            }
        );
        assert!(a.parse_special_in_content && a.json);
        assert_eq!(
            (a.max_tokens, a.temperature, a.top_k, a.top_p, a.min_p),
            (Some(32), Some(0.0), Some(5), Some(0.9), Some(0.1))
        );
        assert_eq!(
            (a.repeat_penalty, a.repeat_last_n, a.seed),
            (Some(1.1), Some(16), Some(u64::MAX))
        );
        assert_eq!(a.stop, vec!["\n\n".to_string(), "END".to_string()]);
        assert_eq!(a.session.max_context, Some(512));
        assert_eq!(a.session.context_overflow, ContextOverflow::TruncateOldest);
        assert_eq!(a.session.prefill_chunk, 64);
        assert_eq!(a.device, Some(DeviceId::Cpu));
        assert_eq!(a.compute_dtype, ComputeDtype::F16);
        assert_eq!(a.kv_cache_dtype, KvCacheDtype::Compute);
        let a = p(&["m", "--definition", "polypous.llama", "--prompt", "x"]).unwrap();
        assert_eq!(a.definition, Some(DefinitionRef::id("polypous.llama")));
        assert_eq!(a.input, Input::Prompt("x".into()));
        let a = p(&["m", "--messages", "chat.json"]).unwrap();
        assert_eq!(a.input, Input::Messages("chat.json".into()));
        // The request's ranges are checked after loading, not here.
        assert_eq!(
            p(&["m", "--prompt", "x", "--temperature", "1e-7"])
                .unwrap()
                .temperature,
            Some(1e-7)
        );
    }

    #[test]
    fn usage_errors() {
        for (args, text) in [
            (&["--prompt", "x"][..], "needs a model"),
            (&["m"][..], "needs one of"),
            (
                &["m", "--prompt", "x", "--user", "y"][..],
                "exclude each other",
            ),
            (
                &["m", "--user", "x", "--messages", "f"][..],
                "exclude each other",
            ),
            (
                &["m", "--prompt", "x", "--messages", "f"][..],
                "exclude each other",
            ),
            (
                &["m", "--prompt", "x", "--system", "s"][..],
                "needs `--user`",
            ),
            (&["m", "--system", "s"][..], "needs `--user`"),
            (
                &["m", "--prompt", "x", "--parse-special-in-content"][..],
                "not to `--prompt`",
            ),
            (
                &["m", "--prompt", "x", "--definition", "a", "--polyp", "b"][..],
                "exclude each other",
            ),
            (
                &["m", "--prompt", "x", "--max-tokens", "ten"][..],
                "needs a number",
            ),
            (
                &["m", "--prompt", "x", "--max-tokens", "-1"][..],
                "needs a number",
            ),
            (&["m", "--prompt", "x", "--seed"][..], "needs a value"),
            (
                &["m", "--prompt", "x", "--context-overflow", "drop"][..],
                "--context-overflow",
            ),
            (
                &["m", "--prompt", "x", "--kv-cache-dtype", "f8"][..],
                "KV cache dtype",
            ),
            (
                &["m", "--prompt", "x", "--compute-dtype", "f8"][..],
                "compute dtype",
            ),
            (
                &["m", "--prompt", "x", "--device", "gpu"][..],
                "not a device id",
            ),
            (&["m", "--prompt", "x", "--yaml"][..], "--yaml"),
            (&["m", "n", "--prompt", "x"][..], "one model"),
        ] {
            let e = p(args).unwrap_err();
            assert!(e.contains(text), "{args:?}: {e}");
        }
    }

    #[test]
    fn progress_lines() {
        let mut last = None;
        let progress = |done: u64, last: &mut Option<u64>| {
            load_line(
                &LoadEvent::WeightsProgress {
                    param: format!("p{done}"),
                    tensor: None,
                    params_done: done,
                    params_total: 10,
                    bytes_done: done * 100,
                    bytes_total: 1000,
                },
                last,
            )
        };
        assert_eq!(
            progress(1, &mut last).as_deref(),
            Some("load: weights 10% (1/10 params)")
        );
        assert_eq!(progress(1, &mut last), None);
        assert_eq!(
            progress(10, &mut last).as_deref(),
            Some("load: weights 100% (10/10 params)")
        );
        assert_eq!(
            load_line(
                &LoadEvent::StageStarted {
                    stage: polypous::LoadStage::OpenSource
                },
                &mut last
            )
            .as_deref(),
            Some("load: open_source")
        );
    }
}
