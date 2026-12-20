//! The pipeline section with a model (`docs/specs/polyp-format.md` §11, §12 steps 5 and 6): the
//! `text-generation` graph contract, the context values, the request defaults, and the
//! component checks that need no tokenizer or template engine.
//!
//! Building the tokenizer and compiling chat templates belong to `polypous-pipelines` (#148, #149).
//! They plug in through [`ComponentHook`]; without one, [`check_components`] does every check that
//! needs neither (owner-confirm decision of #147).

use std::collections::{BTreeSet, HashSet};

use polypous_formats::gguf::{MetadataValue, ValueType};
use polypous_ir::json::Value;
use polypous_ir::model::{InputRef, Node, NodeKind, StateEntry};
use polypous_ir::{Dtype, DtypeSpec, ValidateOptions};

use crate::check::default_range_error;
use crate::diag::{Code, Diagnostic, Diagnostics};
use crate::expr::Val;
use crate::hyper::{EvalEnv, Hyperparameters, LoadValues};
use crate::instantiate::{InstantiatedGraph, compute_dtype};
use crate::limits::{
    MAX_CHAT_TEMPLATE_BYTES, MAX_TOKENIZER_CONFIG_BYTES, MAX_TOKENIZER_JSON_BYTES, MAX_VOCAB,
};
use crate::model::{
    ChatTemplateComponent, Components, Defaults, NullableInt, NumberOrExpr, Pipeline, SourceKind,
    TokenLists, TokenizerComponent,
};
use crate::source::ModelSource;
use crate::template::{Shorthand, Template};

/// The pipeline's values after evaluation (§11.2).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct PipelineValues {
    /// `io.tokens`, `io.past`, `io.logits` (text generation).
    pub io: Option<(String, String, String)>,
    /// `context.dim`, `context.limit`, `context.default` (text generation).
    pub context: Option<(String, i64, i64)>,
    /// Request defaults that the definition sets, by field name (`max_tokens: null` is absent).
    pub defaults: Vec<(String, f64)>,
}

/// Builds and checks the components that need code from `polypous-pipelines`: the tokenizer
/// (pipelines.md §2.3) and the chat template (§2.4). `polypous-pipelines`' `TokenizerHook`
/// implements it (#148, #149).
pub trait ComponentHook {
    /// The checks of a definition without a model (§11.2, pipelines.md §2.4): compiles the
    /// `inline` template and the `from_model` fallback, reporting `invalid_component` for one that
    /// doesn't compile. [`validate`](crate::validate::validate) calls it after parsing, and
    /// [`Polyp::check_model`](crate::polyp::Polyp::check_model) in [`Mode::Load`](crate::polyp::Mode)
    /// before the model checks. The default does nothing.
    fn check_definition(&self, components: &Components, out: &mut Diagnostics) {
        let _ = (components, out);
    }

    /// Builds the tokenizer and compiles the model's chat template for `source` (§12 step 6),
    /// after `polypous-polyp`'s own component checks, reporting `unsupported_tokenizer` (an error)
    /// and `chat_template_error` (a warning: the model's template doesn't compile, so the
    /// fallback, if any, is used, pipelines.md §2.4) diagnostics.
    fn check_components(
        &self,
        source: &ModelSource,
        components: &Components,
        out: &mut Diagnostics,
    );
}

fn eval_str(s: &str, p: &str, env: &EvalEnv<'_>, out: &mut Diagnostics) -> Option<String> {
    let t = match Template::parse(s, Shorthand::Off) {
        Ok(t) => t,
        Err(e) => {
            out.push(Diagnostic::error(e.code, p, e.message));
            return None;
        }
    };
    match t.eval_string(env) {
        Ok(v) => Some(v),
        Err(e) => {
            out.push(Diagnostic::error(e.code, p, e.message));
            None
        }
    }
}

fn eval_i(v: &NumberOrExpr<i64>, p: &str, env: &EvalEnv<'_>, out: &mut Diagnostics) -> Option<i64> {
    match v {
        NumberOrExpr::Literal(x) => Some(*x),
        NumberOrExpr::Expr(s) => match Template::parse(s, Shorthand::Off)
            .map_err(|e| (e.code, e.message))
            .and_then(|t| t.eval(env).map_err(|e| (e.code, e.message)))
        {
            Ok(Val::Int(x)) => Some(x),
            Ok(other) => {
                out.error(
                    Code::TypeMismatch,
                    p,
                    format!("expected an int, got {}", other.ty()),
                );
                None
            }
            Err((code, message)) => {
                out.push(Diagnostic::error(code, p, message));
                None
            }
        },
    }
}

fn eval_f(v: &NumberOrExpr<f64>, p: &str, env: &EvalEnv<'_>, out: &mut Diagnostics) -> Option<f64> {
    match v {
        NumberOrExpr::Literal(x) => Some(*x),
        NumberOrExpr::Expr(s) => match Template::parse(s, Shorthand::Off)
            .map_err(|e| (e.code, e.message))
            .and_then(|t| t.eval(env).map_err(|e| (e.code, e.message)))
        {
            Ok(Val::Int(x)) => Some(x as f64),
            Ok(Val::Float(x)) => Some(x),
            Ok(other) => {
                out.error(
                    Code::TypeMismatch,
                    p,
                    format!("expected a number, got {}", other.ty()),
                );
                None
            }
            Err((code, message)) => {
                out.push(Diagnostic::error(code, p, message));
                None
            }
        },
    }
}

/// Evaluates the pipeline's template strings and numbers (§11.1) and checks the ranges.
pub(crate) fn evaluate(
    pl: &Pipeline,
    hps: &Hyperparameters,
    source: &ModelSource,
    load: &LoadValues,
    out: &mut Diagnostics,
) -> PipelineValues {
    let env = EvalEnv {
        values: &hps.values,
        i: None,
        load,
        source: Some(source),
    };
    let mut values = PipelineValues::default();
    if let Some(io) = &pl.io {
        let t = eval_str(&io.tokens, "/pipeline/io/tokens", &env, out);
        let p = eval_str(&io.past, "/pipeline/io/past", &env, out);
        let l = eval_str(&io.logits, "/pipeline/io/logits", &env, out);
        if let (Some(t), Some(p), Some(l)) = (t, p, l) {
            values.io = Some((t, p, l));
        }
    }
    if let Some(c) = &pl.context {
        let dim = eval_str(&c.dim, "/pipeline/context/dim", &env, out);
        let limit = eval_i(&c.limit, "/pipeline/context/limit", &env, out);
        let default = eval_i(&c.default, "/pipeline/context/default", &env, out);
        if let (Some(dim), Some(limit), Some(default)) = (dim, limit, default) {
            if limit < 1 {
                out.error(
                    Code::InvalidValue,
                    "/pipeline/context/limit",
                    format!("`limit` {limit} must be ≥ 1"),
                );
            } else if default < 1 || default > limit {
                out.error(
                    Code::InvalidValue,
                    "/pipeline/context/default",
                    format!("`default` {default} must be 1 … `limit` ({limit})"),
                );
            } else {
                values.context = Some((dim, limit, default));
            }
        }
    }
    if let Some(d) = &pl.defaults {
        values.defaults = evaluate_defaults(d, &env, out);
    }
    values
}

fn evaluate_defaults(d: &Defaults, env: &EvalEnv<'_>, out: &mut Diagnostics) -> Vec<(String, f64)> {
    let mut result = Vec::new();
    let mut push = |field: &str, v: Option<f64>, out: &mut Diagnostics| {
        let Some(v) = v else { return };
        match default_range_error(field, v) {
            Some(m) => out.error(Code::InvalidValue, format!("/pipeline/defaults/{field}"), m),
            None => result.push((field.to_string(), v)),
        }
    };
    if let Some(NullableInt::Value(v)) = &d.max_tokens {
        let x = eval_i(v, "/pipeline/defaults/max_tokens", env, out);
        push("max_tokens", x.map(|x| x as f64), out);
    }
    for (field, v) in [("top_k", &d.top_k), ("repeat_last_n", &d.repeat_last_n)] {
        if let Some(v) = v {
            let x = eval_i(v, &format!("/pipeline/defaults/{field}"), env, out);
            push(field, x.map(|x| x as f64), out);
        }
    }
    for (field, v) in [
        ("temperature", &d.temperature),
        ("top_p", &d.top_p),
        ("min_p", &d.min_p),
        ("repeat_penalty", &d.repeat_penalty),
    ] {
        if let Some(v) = v {
            let x = eval_f(v, &format!("/pipeline/defaults/{field}"), env, out);
            push(field, x, out);
        }
    }
    result
}

/// The state entries of every scope that are the `k_cache` or `v_cache` input of a
/// `transformer.attention` node of that scope, and every state entry with its scope.
fn kv_caches<'g>(
    nodes: &'g [Node],
    state: &'g [StateEntry],
    scope: &str,
    all: &mut Vec<(String, &'g StateEntry, bool)>,
) {
    let mut caches = HashSet::new();
    for n in nodes {
        match &n.kind {
            NodeKind::Op(op) if op.op == "transformer.attention" => {
                for (name, r) in &op.inputs {
                    if (name == "k_cache" || name == "v_cache")
                        && let InputRef::One(s) = r
                    {
                        caches.insert(s.as_str());
                    }
                }
            }
            NodeKind::Repeat(r) => {
                kv_caches(
                    &r.body.nodes,
                    &r.body.state,
                    &format!("{scope}{}/", n.id),
                    all,
                );
            }
            NodeKind::Op(_) => {}
        }
    }
    for s in state {
        all.push((
            format!("{scope}{}", s.name),
            s,
            caches.contains(s.name.as_str()),
        ));
    }
}

/// The `text-generation` graph contract (§11.2), on the instantiated pipeline graph.
pub(crate) fn check_contract(
    graph: &InstantiatedGraph,
    values: &PipelineValues,
    source: &ModelSource,
    load: &LoadValues,
    out: &mut Diagnostics,
) {
    let (Some((tokens, past, logits)), Some((ctx_dim, _, _))) = (&values.io, &values.context)
    else {
        return;
    };
    let gname = graph.name.as_str();
    let mismatch = |out: &mut Diagnostics, pointer: &str, what: String, msg: String| {
        out.push(
            Diagnostic::error(Code::PipelineGraphMismatch, pointer, msg)
                .with_graph(gname.to_string())
                .with_tensor(what),
        );
    };
    let g = &graph.graph;
    let analysis = match g.analyze(&ValidateOptions {
        compute_dtype: compute_dtype(load),
    }) {
        Ok(a) => a,
        // Validation already reported the graph's errors.
        Err(_) => return,
    };
    let names: Vec<&str> = g.inputs.iter().map(|i| i.name.as_str()).collect();
    if names.len() != 2 || !names.contains(&tokens.as_str()) || !names.contains(&past.as_str()) {
        mismatch(
            out,
            "/pipeline/io",
            tokens.clone(),
            format!(
                "the graph `{gname}` must have exactly the inputs `{tokens}` and `{past}`; it has {}",
                names
                    .iter()
                    .map(|n| format!("`{n}`"))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        );
    }
    let index_dtype = |d: DtypeSpec| matches!(d, DtypeSpec::Concrete(Dtype::I64 | Dtype::I32));
    let mut b_symbol: Option<String> = None;
    let mut s_symbol: Option<String> = None;
    let mut b_literal_one = false;
    if let Some(t) = g.inputs.iter().find(|i| &i.name == tokens) {
        let dims: Vec<Option<String>> = t
            .shape
            .iter()
            .map(|d| match d {
                polypous_ir::model::Dim::Literal(1) => Some("1".to_string()),
                polypous_ir::model::Dim::Expr(s) => Some(s.trim().to_string()),
                polypous_ir::model::Dim::Literal(_) => None,
            })
            .collect();
        let ok_shape =
            dims.len() == 2 && dims[0].is_some() && dims[1].as_deref().is_some_and(|s| s != "1");
        if !index_dtype(t.dtype) || !ok_shape {
            mismatch(
                out,
                "/pipeline/io/tokens",
                tokens.clone(),
                format!(
                    "the input `{tokens}` must be i64 or i32 with shape [b, s] (b the literal 1 or a symbol, s a symbol)"
                ),
            );
        } else {
            let b = dims[0].clone().unwrap_or_default();
            if b == "1" {
                b_literal_one = true;
            } else {
                b_symbol = Some(b);
            }
            s_symbol = dims[1].clone();
        }
    }
    if let Some(p) = g.inputs.iter().find(|i| &i.name == past) {
        let ok = index_dtype(p.dtype)
            && matches!(p.shape.as_slice(), [polypous_ir::model::Dim::Literal(1)]);
        if !ok {
            mismatch(
                out,
                "/pipeline/io/past",
                past.clone(),
                format!("the input `{past}` must be i64 or i32 with shape [1]"),
            );
        }
    }
    match analysis.outputs.iter().find(|o| &o.name == logits) {
        None => mismatch(
            out,
            "/pipeline/io/logits",
            logits.clone(),
            format!("the graph `{gname}` has no output `{logits}`"),
        ),
        Some(o) => {
            let float = matches!(o.info.dtype, Dtype::F32 | Dtype::F16 | Dtype::Bf16);
            let shape = &o.info.shape;
            let b_ok = shape.first().is_some_and(|d| {
                (b_literal_one && d.as_literal() == Some(1))
                    || (b_symbol.is_some() && d.as_symbol() == b_symbol.as_deref())
            });
            let s_ok = shape.get(1).is_some_and(|d| {
                d.as_literal() == Some(1)
                    || (s_symbol.is_some() && d.as_symbol() == s_symbol.as_deref())
            });
            let v = shape.get(2).and_then(|d| d.as_literal());
            if !float || shape.len() != 3 || !b_ok || !s_ok || v.is_none() {
                mismatch(
                    out,
                    "/pipeline/io/logits",
                    logits.clone(),
                    format!(
                        "the output `{logits}` must be a float with shape [b, 1, V] or [b, s, V] (V a literal); it is {} {}",
                        o.info.dtype.as_str(),
                        o.info.shape_string()
                    ),
                );
            } else if let Some(v) = v {
                match source.tokenizer_vocab_size() {
                    Ok(n) if (v as u64) >= n => {}
                    Ok(n) => mismatch(
                        out,
                        "/pipeline/io/logits",
                        logits.clone(),
                        format!(
                            "the output `{logits}` has {v} logits, fewer than the tokenizer's {n} token ids"
                        ),
                    ),
                    Err(d) => out.push(d.with_graph(gname.to_string())),
                }
            }
        }
    }
    // State: every entry a KV cache with the load's dtype, shapes over `context.dim` and `b`.
    let mut entries = Vec::new();
    kv_caches(&g.nodes, &g.state, "", &mut entries);
    if entries.is_empty() {
        mismatch(
            out,
            "/pipeline/io",
            gname.to_string(),
            format!("the graph `{gname}` has no state entry (a KV cache)"),
        );
    }
    for (name, entry, is_cache) in &entries {
        if !is_cache {
            mismatch(
                out,
                "/pipeline/io",
                name.clone(),
                format!(
                    "the state entry `{name}` is not a KV cache (the k_cache or v_cache of a transformer.attention node)"
                ),
            );
            continue;
        }
        let dtype = match entry.dtype {
            DtypeSpec::Concrete(d) => d.as_str(),
            DtypeSpec::Float => load.compute_dtype.as_str(),
        };
        if dtype != load.kv_cache_dtype {
            mismatch(
                out,
                "/pipeline/io",
                name.clone(),
                format!(
                    "the KV cache entry `{name}` is {dtype}, not the load's KV cache dtype {} (write `\"dtype\": \"${{@load.kv_cache_dtype}}\"`)",
                    load.kv_cache_dtype
                ),
            );
        }
    }
    let mut symbols = BTreeSet::new();
    for s in &analysis.state {
        symbols.extend(s.info.shape.iter().flat_map(|d| d.symbols()));
    }
    for s in &symbols {
        if s != ctx_dim && Some(s) != b_symbol.as_ref() {
            mismatch(
                out,
                "/pipeline/context/dim",
                s.clone(),
                format!(
                    "the state shapes use the symbol `{s}`; only `{ctx_dim}` (context.dim) and the batch symbol are allowed"
                ),
            );
        }
    }
    if !entries.is_empty() && !symbols.contains(ctx_dim) {
        mismatch(
            out,
            "/pipeline/context/dim",
            ctx_dim.clone(),
            format!("`context.dim` `{ctx_dim}` appears in no state shape"),
        );
    }
}

/// The component checks of §12 step 6 that need no tokenizer or template engine: the tokenizer
/// kind fits the source and its metadata or file exists with supported values, and the model's
/// chat template, if any, is within its size limit. Building the tokenizer, the EOG set and
/// compiling templates is [`ComponentHook`]'s.
pub(crate) fn check_components(
    components: &Components,
    source: &ModelSource,
    out: &mut Diagnostics,
) {
    let tp = "/pipeline/components/tokenizer";
    let kind = match (&components.tokenizer, source.kind()) {
        (TokenizerComponent::Auto(_), k) => k,
        (TokenizerComponent::Gguf(_), SourceKind::Gguf) => SourceKind::Gguf,
        (TokenizerComponent::HfJson {}, SourceKind::Hf) => SourceKind::Hf,
        (TokenizerComponent::Gguf(_), SourceKind::Hf)
        | (TokenizerComponent::HfJson {}, SourceKind::Gguf) => {
            out.error(
                Code::UnsupportedTokenizer,
                tp,
                format!(
                    "the tokenizer kind doesn't fit this `{}` model source",
                    source.kind().as_str()
                ),
            );
            return;
        }
    };
    match kind {
        SourceKind::Gguf => {
            check_gguf_tokenizer(source, components.tokenizer.token_lists(), tp, out);
        }
        SourceKind::Hf => match source.tokenizer_json() {
            None => out.push(
                Diagnostic::error(
                    Code::MetadataMissing,
                    tp,
                    "the model directory has no tokenizer.json",
                )
                .with_tensor(source.path().join("tokenizer.json").display().to_string()),
            ),
            Some((path, size)) if size > MAX_TOKENIZER_JSON_BYTES => out.push(
                Diagnostic::error(
                    Code::UnsupportedTokenizer,
                    tp,
                    format!("tokenizer.json is {size} bytes, more than {MAX_TOKENIZER_JSON_BYTES}"),
                )
                .with_tensor(path.display().to_string()),
            ),
            Some(_) => {
                if let Err(d) = source.tokenizer_vocab_size() {
                    out.push(d);
                } else if source.tokenizer_vocab_size().is_ok_and(|n| n > MAX_VOCAB) {
                    out.error(
                        Code::UnsupportedTokenizer,
                        tp,
                        format!("more than {MAX_VOCAB} token ids"),
                    );
                }
            }
        },
    }
    if let ChatTemplateComponent::FromModel { .. } = components.chat_template {
        check_model_chat_template(source, out);
    }
}

fn check_gguf_tokenizer(source: &ModelSource, lists: &TokenLists, tp: &str, out: &mut Diagnostics) {
    let bad = |out: &mut Diagnostics, m: String| out.error(Code::UnsupportedTokenizer, tp, m);
    let model = match source.gguf_meta("tokenizer.ggml.model") {
        Some(MetadataValue::String(s)) => s.to_string(),
        Some(_) => return bad(out, "`tokenizer.ggml.model` is not a string".into()),
        None => {
            out.error(
                Code::MetadataMissing,
                tp,
                "the GGUF file has no tokenizer (`tokenizer.ggml.model`)",
            );
            return;
        }
    };
    if model != "gpt2" && model != "llama" {
        return bad(
            out,
            format!(
                "the tokenizer model `{model}` is not supported (`gpt2`: byte-level BPE, `llama`: SentencePiece-style BPE)"
            ),
        );
    }
    match source.gguf_meta("tokenizer.ggml.tokens") {
        Some(MetadataValue::Array(a))
            if a.element_type() == ValueType::String
                && !a.is_empty()
                && a.len() as u64 <= MAX_VOCAB => {}
        Some(_) => bad(
            out,
            format!("`tokenizer.ggml.tokens` must be an array of 1–{MAX_VOCAB} strings"),
        ),
        None => out.error(
            Code::MetadataMissing,
            tp,
            "the GGUF file has no `tokenizer.ggml.tokens`",
        ),
    }
    // The `pre_tokenizers` entry of a byte-level BPE (`gpt2`) tokenizer (pipelines.md §2.3.8).
    let mut entry_add_bos = None;
    if model == "gpt2" {
        match source.gguf_meta("tokenizer.ggml.pre") {
            Some(MetadataValue::String(p)) => match lists.pre_tokenizers.get(p) {
                Some(e) => entry_add_bos = e.add_bos,
                None => bad(
                    out,
                    format!(
                        "the definition has no `pre_tokenizers` entry for the pre-tokenizer `{p}` (`tokenizer.ggml.pre`){}",
                        known_pre(lists)
                    ),
                ),
            },
            Some(_) => bad(out, "`tokenizer.ggml.pre` is not a string".into()),
            None => bad(
                out,
                "a byte-level BPE (`gpt2`) tokenizer needs `tokenizer.ggml.pre`; Polypous doesn't guess one".into(),
            ),
        }
        match source.gguf_meta("tokenizer.ggml.merges") {
            Some(MetadataValue::Array(a)) if a.element_type() == ValueType::String => {}
            _ => bad(
                out,
                "a byte-level BPE (`gpt2`) tokenizer needs `tokenizer.ggml.merges` (an array of strings)".into(),
            ),
        }
    } else {
        match source.gguf_meta("tokenizer.ggml.scores") {
            Some(MetadataValue::Array(a))
                if matches!(a.element_type(), ValueType::Float32 | ValueType::Int32) => {}
            _ => bad(
                out,
                "a SentencePiece-style (`llama`) tokenizer needs `tokenizer.ggml.scores`".into(),
            ),
        }
    }
    for key in ["bos", "eos", "eot", "eom", "unknown"] {
        let k = format!("tokenizer.ggml.{key}_token_id");
        if let Some(v) = source.gguf_meta(&k)
            && v.as_int().is_none()
        {
            bad(out, format!("`{k}` must be an integer"));
        }
    }
    // Whether BOS and EOS are added (pipelines.md §2.3.7): the metadata key, then (BOS of
    // byte-level BPE) the `pre_tokenizers` entry, then the component; neither is
    // `unsupported_tokenizer`.
    for (key, field, entry, component) in [
        ("add_bos_token", "add_bos", entry_add_bos, lists.add_bos),
        ("add_eos_token", "add_eos", None, lists.add_eos),
    ] {
        let k = format!("tokenizer.ggml.{key}");
        match source.gguf_meta(&k) {
            Some(MetadataValue::Bool(_)) => {}
            Some(_) => bad(out, format!("`{k}` must be a bool")),
            None if entry.or(component).is_some() => {}
            None => bad(
                out,
                format!("the file has no {k} and the definition no {field}"),
            ),
        }
    }
}

/// The `pre_tokenizers` keys of the definition, for a message.
fn known_pre(lists: &TokenLists) -> String {
    if lists.pre_tokenizers.is_empty() {
        return "; it has none".into();
    }
    let keys: Vec<&str> = lists.pre_tokenizers.keys().map(String::as_str).collect();
    format!(" ({})", keys.join(", "))
}

fn check_model_chat_template(source: &ModelSource, out: &mut Diagnostics) {
    let cp = "/pipeline/components/chat_template";
    match source.kind() {
        SourceKind::Gguf => match source.gguf_meta("tokenizer.chat_template") {
            Some(MetadataValue::String(s)) if s.len() > MAX_CHAT_TEMPLATE_BYTES => out.error(
                Code::ChatTemplateError,
                cp,
                format!(
                    "the model's chat template is {} bytes, more than {MAX_CHAT_TEMPLATE_BYTES}",
                    s.len()
                ),
            ),
            Some(MetadataValue::String(_)) | None => {}
            Some(_) => out.error(
                Code::ChatTemplateError,
                cp,
                "`tokenizer.chat_template` is not a string",
            ),
        },
        SourceKind::Hf => {
            let jinja = source.path().join("chat_template.jinja");
            if let Ok(m) = std::fs::metadata(&jinja) {
                if m.len() > MAX_CHAT_TEMPLATE_BYTES as u64 {
                    out.push(
                        Diagnostic::error(
                            Code::ChatTemplateError,
                            cp,
                            format!("chat_template.jinja is {} bytes, more than {MAX_CHAT_TEMPLATE_BYTES}", m.len()),
                        )
                        .with_tensor(jinja.display().to_string()),
                    );
                }
                return;
            }
            let cfg = source.path().join("tokenizer_config.json");
            let Ok(m) = std::fs::metadata(&cfg) else {
                return;
            };
            if m.len() > MAX_TOKENIZER_CONFIG_BYTES {
                out.push(
                    Diagnostic::error(
                        Code::ChatTemplateError,
                        cp,
                        format!("tokenizer_config.json is {} bytes, more than {MAX_TOKENIZER_CONFIG_BYTES}", m.len()),
                    )
                    .with_tensor(cfg.display().to_string()),
                );
                return;
            }
            let Ok(bytes) = std::fs::read(&cfg) else {
                return;
            };
            let limits = crate::json::JsonLimits {
                max_bytes: MAX_TOKENIZER_CONFIG_BYTES as usize,
                max_values: usize::MAX,
                max_depth: crate::limits::MAX_JSON_DEPTH,
            };
            let Ok(v) = crate::json::parse(&bytes, limits) else {
                out.push(
                    Diagnostic::error(
                        Code::ChatTemplateError,
                        cp,
                        "tokenizer_config.json is not valid JSON",
                    )
                    .with_tensor(cfg.display().to_string()),
                );
                return;
            };
            let template = match crate::json::get(&v, "chat_template") {
                Some(Value::String(s)) => Some(s.len()),
                Some(Value::Array(items)) => items
                    .iter()
                    .find(|i| matches!(crate::json::get(i, "name"), Some(Value::String(n)) if n == "default"))
                    .and_then(|i| match crate::json::get(i, "template") {
                        Some(Value::String(s)) => Some(s.len()),
                        _ => None,
                    }),
                _ => None,
            };
            if let Some(len) = template
                && len > MAX_CHAT_TEMPLATE_BYTES
            {
                out.push(
                    Diagnostic::error(
                        Code::ChatTemplateError,
                        cp,
                        format!("the model's chat template is {len} bytes, more than {MAX_CHAT_TEMPLATE_BYTES}"),
                    )
                    .with_tensor(cfg.display().to_string()),
                );
            }
        }
    }
}
