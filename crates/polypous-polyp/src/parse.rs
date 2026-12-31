//! Parsing a `.polyp` file into the typed [`Definition`] (`docs/specs/polyp-format.md` §3).
//!
//! Errors that make later checks meaningless stop early (§3.4): a JSON syntax error, a limit
//! (§3.3), a duplicate key, an unsupported `format`. Everything else is collected: every unknown or
//! missing field, wrong JSON type and out-of-range value is a diagnostic with its pointer, and the
//! conversion continues with the rest of the file.

use polypous_ir::json::{Number, Value};

use crate::diag::{Code, Diagnostics};
use crate::json::{self, Obj, POLYP_LIMITS, ptr, ptr_i};
use crate::limits::*;
use crate::model::*;

/// Parses and type-converts a `.polyp` file. Returns the definition if the structure converted
/// without errors, and every diagnostic found.
pub(crate) fn parse_definition(bytes: &[u8]) -> (Option<(Definition, Value)>, Diagnostics) {
    let mut out = Diagnostics::default();
    let mut value = match json::parse(bytes, POLYP_LIMITS) {
        Ok(v) => v,
        Err(e) => {
            out.error(e.code(), "", e.message());
            return (None, out);
        }
    };
    if !matches!(value, Value::Object(_)) {
        out.error(
            Code::InvalidJson,
            "",
            format!("the root must be an object, not {}", value.type_name()),
        );
        return (None, out);
    }
    if json::check_keys_and_strings(&value, "", MAX_STRING_BYTES, &mut out) {
        return (None, out);
    }
    if !check_format(&value, &mut out) {
        return (None, out);
    }
    json::strip_comments_root(&mut value);
    let definition = convert(&value, &mut out);
    (definition.map(|d| (d, value)), out)
}

/// `format` and `format_version`, checked first (§3.2).
fn check_format(root: &Value, out: &mut Diagnostics) -> bool {
    let mut ok = true;
    match json::get(root, "format") {
        Some(Value::String(s)) if s == "polypous.polyp" => {}
        Some(other) => {
            out.error(
                Code::UnsupportedFormat,
                "/format",
                format!(
                    "`format` must be \"polypous.polyp\", not {}",
                    describe(other)
                ),
            );
            ok = false;
        }
        None => {
            out.error(
                Code::UnsupportedFormat,
                "",
                "missing `format` (\"polypous.polyp\")",
            );
            ok = false;
        }
    }
    match json::get(root, "format_version") {
        Some(Value::Number(n)) if n.as_i64() == Some(1) && n.is_integer() => {}
        Some(other) => {
            out.error(
                Code::UnsupportedFormat,
                "/format_version",
                format!(
                    "`format_version` {} is not supported (this Polypous reads version 1)",
                    describe(other)
                ),
            );
            ok = false;
        }
        None => {
            out.error(Code::UnsupportedFormat, "", "missing `format_version` (1)");
            ok = false;
        }
    }
    ok
}

fn describe(v: &Value) -> String {
    match v {
        Value::String(s) if s.len() <= 64 => format!("\"{s}\""),
        Value::Number(n) => match n {
            Number::PosInt(x) => x.to_string(),
            Number::NegInt(x) => x.to_string(),
            Number::Float(x) => x.to_string(),
        },
        other => other.type_name().to_string(),
    }
}

/// A template or expression string: at most 4,096 bytes (§3.3).
fn template_string(
    value: &Value,
    pointer: &str,
    what: &str,
    out: &mut Diagnostics,
) -> Option<String> {
    let s = json::string(value, pointer, what, out)?;
    if s.len() > MAX_TEMPLATE_BYTES {
        out.error(
            Code::StringTooLong,
            pointer,
            format!(
                "{what} is {} bytes, longer than the {MAX_TEMPLATE_BYTES} bytes of an expression or template string",
                s.len()
            ),
        );
        return None;
    }
    Some(s.to_string())
}

fn plain_string(value: &Value, pointer: &str, what: &str, out: &mut Diagnostics) -> Option<String> {
    json::string(value, pointer, what, out).map(str::to_string)
}

/// A string whose byte length must be in `min..=max` (`invalid_value` otherwise).
fn bounded_string(
    value: &Value,
    pointer: &str,
    what: &str,
    min: usize,
    max: usize,
    out: &mut Diagnostics,
) -> Option<String> {
    let s = json::string(value, pointer, what, out)?;
    if s.len() < min || s.len() > max {
        out.error(
            Code::InvalidValue,
            pointer,
            format!("{what} must be {min}–{max} bytes, not {}", s.len()),
        );
        return None;
    }
    Some(s.to_string())
}

fn too_many(out: &mut Diagnostics, pointer: &str, what: &str, n: usize, max: usize) {
    out.error(
        Code::TooManyItems,
        pointer,
        format!("{n} {what}, more than the limit of {max}"),
    );
}

/// Every field of a struct converted; `None` if any required part failed.
macro_rules! all {
    ($($x:expr),* $(,)?) => { (|| Some(($($x?,)*)))() };
}

fn convert(root: &Value, out: &mut Diagnostics) -> Option<Definition> {
    let mut obj = Obj::new(root, "", "the root", out)?;
    // `format` and `format_version` were checked first.
    obj.take("format");
    obj.take("format_version");
    let id = obj
        .require("id", out)
        .and_then(|(v, p)| plain_string(v, &p, "`id`", out));
    let version = obj
        .require("version", out)
        .and_then(|(v, p)| plain_string(v, &p, "`version`", out));
    let name = obj
        .require("name", out)
        .and_then(|(v, p)| bounded_string(v, &p, "`name`", 1, 128, out));
    let description = match obj.take("description") {
        Some((v, p)) => bounded_string(v, &p, "`description`", 0, 4096, out),
        None => Some(String::new()),
    };
    let license = match obj.take("license") {
        Some((v, p)) => bounded_string(v, &p, "`license`", 1, 256, out).map(Some),
        None => Some(None),
    };
    let authors = match obj.take("authors") {
        Some((v, p)) => convert_authors(v, &p, out),
        None => Some(Vec::new()),
    };
    let homepage = match obj.take("homepage") {
        Some((v, p)) => convert_homepage(v, &p, out).map(Some),
        None => Some(None),
    };
    let requires = obj
        .require("requires", out)
        .and_then(|(v, p)| convert_requires(v, &p, out));
    let match_ = obj
        .require("match", out)
        .and_then(|(v, p)| convert_match(v, &p, out));
    let hyperparameters = match obj.take("hyperparameters") {
        Some((v, p)) => convert_map(
            v,
            &p,
            "`hyperparameters`",
            MAX_HYPERPARAMETERS,
            "hyperparameters",
            out,
            convert_hyperparameter,
        ),
        None => Some(Map::default()),
    };
    let checks = match obj.take("checks") {
        Some((v, p)) => convert_list(v, &p, "`checks`", MAX_CHECKS, "checks", out, convert_check),
        None => Some(Vec::new()),
    };
    let graphs = obj.require("graphs", out).and_then(|(v, p)| {
        let members = json::object(v, &p, "`graphs`", out)?;
        if members.is_empty() || members.len() > MAX_GRAPHS {
            out.error(
                Code::TooManyItems,
                p.clone(),
                format!("{} graphs; a definition has 1–{MAX_GRAPHS}", members.len()),
            );
            return None;
        }
        let mut ok = true;
        let mut graphs = Vec::new();
        for (name, g) in members {
            let gp = ptr(&p, name);
            if !is_graph_name(name) {
                out.error(
                    Code::InvalidValue,
                    gp.clone(),
                    format!("graph name `{name}` must be 1–64 bytes of `[a-z][a-z0-9_]*`"),
                );
                ok = false;
            }
            match g {
                Value::Object(_) => graphs.push((name.clone(), GraphTemplate(g.clone()))),
                other => {
                    out.error(
                        Code::InvalidJson,
                        gp,
                        format!(
                            "a graph template must be an object, not {}",
                            other.type_name()
                        ),
                    );
                    ok = false;
                }
            }
        }
        ok.then_some(Map(graphs))
    });
    let weights = obj.require("weights", out).and_then(|(v, p)| {
        convert_map(
            v,
            &p,
            "`weights`",
            MAX_GRAPHS,
            "weight maps",
            out,
            convert_weight_map,
        )
    });
    let pipeline = obj
        .require("pipeline", out)
        .and_then(|(v, p)| convert_pipeline(v, &p, out));
    let meta = obj.take("meta").map(|(v, _)| AnyValue(v.clone()));
    obj.finish(out);
    let (
        id,
        version,
        name,
        description,
        license,
        authors,
        homepage,
        requires,
        match_,
        hyperparameters,
        checks,
        graphs,
        weights,
        pipeline,
    ) = all!(
        id,
        version,
        name,
        description,
        license,
        authors,
        homepage,
        requires,
        match_,
        hyperparameters,
        checks,
        graphs,
        weights,
        pipeline
    )?;
    Some(Definition {
        format: FormatTag::Polyp,
        format_version: FormatVersion,
        id,
        version,
        name,
        description,
        license,
        authors,
        homepage,
        requires,
        match_,
        hyperparameters,
        checks,
        graphs,
        weights,
        pipeline,
        meta,
    })
}

pub(crate) fn is_graph_name(name: &str) -> bool {
    let b = name.as_bytes();
    !b.is_empty()
        && b.len() <= 64
        && b[0].is_ascii_lowercase()
        && b.iter()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || *c == b'_')
}

fn convert_authors(v: &Value, p: &str, out: &mut Diagnostics) -> Option<Vec<String>> {
    let items = json::array(v, p, "`authors`", out)?;
    if items.len() > 32 {
        out.error(
            Code::InvalidValue,
            p,
            format!("{} authors, more than 32", items.len()),
        );
        return None;
    }
    let mut ok = true;
    let mut authors = Vec::new();
    for (i, item) in items.iter().enumerate() {
        match bounded_string(item, &ptr_i(p, i), "an author", 1, 256, out) {
            Some(s) => authors.push(s),
            None => ok = false,
        }
    }
    ok.then_some(authors)
}

fn convert_homepage(v: &Value, p: &str, out: &mut Diagnostics) -> Option<String> {
    let s = bounded_string(v, p, "`homepage`", 1, 1024, out)?;
    let rest = s
        .strip_prefix("https://")
        .or_else(|| s.strip_prefix("http://"));
    match rest {
        Some(host) if !host.is_empty() && !s.chars().any(char::is_whitespace) => Some(s),
        _ => {
            out.error(
                Code::InvalidValue,
                p,
                "`homepage` must be an https:// or http:// URL",
            );
            None
        }
    }
}

fn convert_requires(v: &Value, p: &str, out: &mut Diagnostics) -> Option<Requires> {
    let mut obj = Obj::new(v, p, "`requires`", out)?;
    let polypous = obj
        .require("polypous", out)
        .and_then(|(v, p)| plain_string(v, &p, "`requires.polypous`", out));
    let opsets = obj.require("opsets", out).and_then(|(v, p)| {
        let members = json::object(v, &p, "`requires.opsets`", out)?;
        let mut ok = true;
        let mut opsets = Vec::new();
        for (name, ver) in members {
            let vp = ptr(&p, name);
            match json::integer(ver, &vp, "an opset version", out) {
                Some(x) if x >= 1 => opsets.push((name.clone(), x as u64)),
                Some(x) => {
                    out.error(
                        Code::InvalidValue,
                        vp,
                        format!("opset version {x} must be at least 1"),
                    );
                    ok = false;
                }
                None => ok = false,
            }
        }
        ok.then_some(Map(opsets))
    });
    obj.finish(out);
    let (polypous, opsets) = all!(polypous, opsets)?;
    Some(Requires { polypous, opsets })
}

fn convert_list<T>(
    v: &Value,
    p: &str,
    what: &str,
    max: usize,
    items_name: &str,
    out: &mut Diagnostics,
    f: fn(&Value, &str, &mut Diagnostics) -> Option<T>,
) -> Option<Vec<T>> {
    let items = json::array(v, p, what, out)?;
    if items.len() > max {
        too_many(out, p, items_name, items.len(), max);
        return None;
    }
    let mut ok = true;
    let mut result = Vec::with_capacity(items.len());
    for (i, item) in items.iter().enumerate() {
        match f(item, &ptr_i(p, i), out) {
            Some(x) => result.push(x),
            None => ok = false,
        }
    }
    ok.then_some(result)
}

fn convert_map<T>(
    v: &Value,
    p: &str,
    what: &str,
    max: usize,
    items_name: &str,
    out: &mut Diagnostics,
    f: fn(&Value, &str, &mut Diagnostics) -> Option<T>,
) -> Option<Map<T>> {
    let members = json::object(v, p, what, out)?;
    if members.len() > max {
        too_many(out, p, items_name, members.len(), max);
        return None;
    }
    let mut ok = true;
    let mut result = Vec::with_capacity(members.len());
    for (k, item) in members {
        match f(item, &ptr(p, k), out) {
            Some(x) => result.push((k.clone(), x)),
            None => ok = false,
        }
    }
    ok.then_some(Map(result))
}

fn convert_match(v: &Value, p: &str, out: &mut Diagnostics) -> Option<Vec<MatchAlternative>> {
    let items = json::array(v, p, "`match`", out)?;
    if items.is_empty() || items.len() > MAX_MATCH_ALTERNATIVES {
        out.error(
            Code::TooManyItems,
            p,
            format!(
                "{} alternatives; `match` has 1–{MAX_MATCH_ALTERNATIVES}",
                items.len()
            ),
        );
        return None;
    }
    let mut ok = true;
    let mut result = Vec::new();
    for (i, item) in items.iter().enumerate() {
        match convert_alternative(item, &ptr_i(p, i), out) {
            Some(a) => result.push(a),
            None => ok = false,
        }
    }
    ok.then_some(result)
}

fn convert_source(v: &Value, p: &str, out: &mut Diagnostics) -> Option<SourceKind> {
    let s = json::string(v, p, "`source`", out)?;
    match s {
        "gguf" => Some(SourceKind::Gguf),
        "hf" => Some(SourceKind::Hf),
        other => {
            out.error(
                Code::InvalidValue,
                p,
                format!("unknown source kind `{other}` (gguf, hf)"),
            );
            None
        }
    }
}

fn convert_alternative(v: &Value, p: &str, out: &mut Diagnostics) -> Option<MatchAlternative> {
    let mut obj = Obj::new(v, p, "a `match` alternative", out)?;
    let source = obj
        .require("source", out)
        .and_then(|(v, p)| convert_source(v, &p, out));
    let mut conditions = 0usize;
    let mut conds = |field: &str,
                     obj: &mut Obj<'_>,
                     out: &mut Diagnostics|
     -> Option<Option<Map<MatchValues>>> {
        let Some((v, p)) = obj.take(field) else {
            return Some(None);
        };
        let members = json::object(v, &p, &format!("`{field}`"), out)?;
        conditions += members.len();
        let mut ok = true;
        let mut result = Vec::new();
        for (k, item) in members {
            match convert_match_values(item, &ptr(&p, k), out) {
                Some(x) => result.push((k.clone(), x)),
                None => ok = false,
            }
        }
        ok.then_some(Some(Map(result)))
    };
    let metadata = conds("metadata", &mut obj, out);
    let config = conds("config", &mut obj, out);
    let tensors = match obj.take("tensors") {
        Some((v, tp)) => {
            let items = json::array(v, &tp, "`tensors`", out);
            items.and_then(|items| {
                conditions += items.len();
                let mut ok = true;
                let mut names = Vec::new();
                for (i, item) in items.iter().enumerate() {
                    match plain_string(item, &ptr_i(&tp, i), "a tensor name", out) {
                        Some(s) => names.push(s),
                        None => ok = false,
                    }
                }
                ok.then_some(Some(names))
            })
        }
        None => Some(None),
    };
    obj.finish(out);
    let (source, metadata, config, tensors) = all!(source, metadata, config, tensors)?;
    let mut ok = true;
    if source == SourceKind::Hf && metadata.is_some() {
        out.error(
            Code::InvalidValue,
            ptr(p, "metadata"),
            "`metadata` conditions are for `gguf` sources; use `config` for `hf`",
        );
        ok = false;
    }
    if source == SourceKind::Gguf && config.is_some() {
        out.error(
            Code::InvalidValue,
            ptr(p, "config"),
            "`config` conditions are for `hf` sources; use `metadata` for `gguf`",
        );
        ok = false;
    }
    if conditions == 0 {
        out.error(
            Code::InvalidValue,
            p,
            "an alternative needs at least one condition",
        );
        ok = false;
    } else if conditions > MAX_MATCH_CONDITIONS {
        too_many(out, p, "conditions", conditions, MAX_MATCH_CONDITIONS);
        ok = false;
    }
    ok.then_some(MatchAlternative {
        source,
        metadata,
        config,
        tensors,
    })
}

fn convert_match_value(v: &Value, p: &str, out: &mut Diagnostics) -> Option<MatchValue> {
    match v {
        Value::Bool(b) => Some(MatchValue::Bool(*b)),
        Value::String(s) => Some(MatchValue::Str(s.clone())),
        Value::Number(Number::Float(x)) => Some(MatchValue::Float(*x)),
        Value::Number(n) => match n.as_i64() {
            Some(x) => Some(MatchValue::Int(x)),
            None => {
                out.error(
                    Code::InvalidValue,
                    p,
                    "the integer doesn't fit in a 64-bit signed integer",
                );
                None
            }
        },
        other => {
            out.error(
                Code::InvalidJson,
                p,
                format!(
                    "a condition value must be a string, number or boolean, not {}",
                    other.type_name()
                ),
            );
            None
        }
    }
}

fn convert_match_values(v: &Value, p: &str, out: &mut Diagnostics) -> Option<MatchValues> {
    match v {
        Value::Array(items) => {
            if items.is_empty() || items.len() > MAX_MATCH_VALUES {
                // An empty list is a value outside the allowed set; a long one a limit (§3.3).
                let code = if items.is_empty() {
                    Code::InvalidValue
                } else {
                    Code::TooManyItems
                };
                out.error(
                    code,
                    p,
                    format!(
                        "{} values; a condition lists 1–{MAX_MATCH_VALUES}",
                        items.len()
                    ),
                );
                return None;
            }
            let mut ok = true;
            let mut values = Vec::new();
            for (i, item) in items.iter().enumerate() {
                match convert_match_value(item, &ptr_i(p, i), out) {
                    Some(x) => values.push(x),
                    None => ok = false,
                }
            }
            ok.then_some(MatchValues::Many(values))
        }
        other => convert_match_value(other, p, out).map(MatchValues::One),
    }
}

fn convert_hyperparameter(v: &Value, p: &str, out: &mut Diagnostics) -> Option<Hyperparameter> {
    let mut obj = Obj::new(v, p, "a hyperparameter", out)?;
    let ty = obj.require("type", out).and_then(|(v, tp)| {
        let s = json::string(v, &tp, "`type`", out)?;
        let t = match s {
            "int" => HyperparameterType::Int,
            "float" => HyperparameterType::Float,
            "bool" => HyperparameterType::Bool,
            "string" => HyperparameterType::String,
            "int[]" => HyperparameterType::IntArray,
            "float[]" => HyperparameterType::FloatArray,
            "string[]" => HyperparameterType::StringArray,
            other => {
                out.error(
                    Code::InvalidValue,
                    tp,
                    format!("unknown type `{other}` (int, float, bool, string, int[], float[], string[])"),
                );
                return None;
            }
        };
        Some(t)
    });
    let from = match obj.take("from") {
        Some((v, fp)) => convert_from(v, &fp, out).map(Some),
        None => Some(None),
    };
    let default = match obj.take("default") {
        Some((v, dp)) => {
            if let Value::String(s) = v
                && s.len() > MAX_TEMPLATE_BYTES
            {
                out.error(
                    Code::StringTooLong,
                    dp,
                    format!("a string `default` is a template string of at most {MAX_TEMPLATE_BYTES} bytes"),
                );
                None
            } else {
                Some(Some(AnyValue(v.clone())))
            }
        }
        None => Some(None),
    };
    let expr = match obj.take("expr") {
        Some((v, ep)) => template_string(v, &ep, "`expr`", out).map(Some),
        None => Some(None),
    };
    obj.finish(out);
    let (ty, from, default, expr) = all!(ty, from, default, expr)?;
    Some(Hyperparameter {
        ty,
        from,
        default,
        expr,
    })
}

fn convert_key_list(v: &Value, p: &str, out: &mut Diagnostics) -> Option<KeyList> {
    match v {
        Value::Array(items) => {
            if items.is_empty() || items.len() > MAX_FROM_KEYS {
                out.error(
                    Code::InvalidValue,
                    p,
                    format!(
                        "{} keys; `from` lists 1–{MAX_FROM_KEYS} keys per source",
                        items.len()
                    ),
                );
                return None;
            }
            let mut ok = true;
            let mut keys = Vec::new();
            for (i, item) in items.iter().enumerate() {
                match template_string(item, &ptr_i(p, i), "a key", out) {
                    Some(s) => keys.push(s),
                    None => ok = false,
                }
            }
            ok.then_some(KeyList::Many(keys))
        }
        other => template_string(other, p, "a key", out).map(KeyList::One),
    }
}

fn convert_from(v: &Value, p: &str, out: &mut Diagnostics) -> Option<FromKeys> {
    let mut obj = Obj::new(v, p, "`from`", out)?;
    let gguf = match obj.take("gguf") {
        Some((v, kp)) => convert_key_list(v, &kp, out).map(Some),
        None => Some(None),
    };
    let hf = match obj.take("hf") {
        Some((v, kp)) => convert_key_list(v, &kp, out).map(Some),
        None => Some(None),
    };
    obj.finish(out);
    let (gguf, hf) = all!(gguf, hf)?;
    Some(FromKeys { gguf, hf })
}

fn convert_check(v: &Value, p: &str, out: &mut Diagnostics) -> Option<Check> {
    let mut obj = Obj::new(v, p, "a check", out)?;
    let expr = obj
        .require("expr", out)
        .and_then(|(v, ep)| template_string(v, &ep, "`expr`", out));
    let message = obj
        .require("message", out)
        .and_then(|(v, mp)| template_string(v, &mp, "`message`", out));
    obj.finish(out);
    let (expr, message) = all!(expr, message)?;
    Some(Check { expr, message })
}

fn convert_weight_map(v: &Value, p: &str, out: &mut Diagnostics) -> Option<WeightMap> {
    let mut obj = Obj::new(v, p, "a weight map", out)?;
    let rules = obj.require("rules", out).and_then(|(v, rp)| {
        convert_list(
            v,
            &rp,
            "`rules`",
            MAX_WEIGHT_RULES,
            "weight rules",
            out,
            convert_rule,
        )
    });
    let ignore = match obj.take("ignore") {
        Some((v, ip)) => convert_ignore(v, &ip, out).map(Some),
        None => Some(None),
    };
    obj.finish(out);
    let (rules, ignore) = all!(rules, ignore)?;
    Some(WeightMap { rules, ignore })
}

fn convert_patterns(v: &Value, p: &str, out: &mut Diagnostics) -> Option<Vec<String>> {
    let items = json::array(v, p, "an `ignore` list", out)?;
    if items.len() > MAX_IGNORE_PATTERNS {
        too_many(out, p, "patterns", items.len(), MAX_IGNORE_PATTERNS);
        return None;
    }
    let mut ok = true;
    let mut result = Vec::new();
    for (i, item) in items.iter().enumerate() {
        let ip = ptr_i(p, i);
        let Some(s) = bounded_string(item, &ip, "a pattern", 1, MAX_IGNORE_PATTERN_BYTES, out)
        else {
            ok = false;
            continue;
        };
        let stars = s.matches('*').count();
        if stars > MAX_IGNORE_STARS {
            out.error(
                Code::InvalidValue,
                ip,
                format!("a pattern has {stars} `*`, more than {MAX_IGNORE_STARS}"),
            );
            ok = false;
            continue;
        }
        result.push(s);
    }
    ok.then_some(result)
}

fn convert_ignore(v: &Value, p: &str, out: &mut Diagnostics) -> Option<IgnorePatterns> {
    let mut obj = Obj::new(v, p, "`ignore`", out)?;
    let gguf = match obj.take("gguf") {
        Some((v, ip)) => convert_patterns(v, &ip, out).map(Some),
        None => Some(None),
    };
    let hf = match obj.take("hf") {
        Some((v, ip)) => convert_patterns(v, &ip, out).map(Some),
        None => Some(None),
    };
    obj.finish(out);
    let (gguf, hf) = all!(gguf, hf)?;
    Some(IgnorePatterns { gguf, hf })
}

fn convert_rule(v: &Value, p: &str, out: &mut Diagnostics) -> Option<WeightRule> {
    let mut obj = Obj::new(v, p, "a weight rule", out)?;
    let param = obj
        .require("param", out)
        .and_then(|(v, pp)| template_string(v, &pp, "`param`", out));
    let opt_template = |field: &str, obj: &mut Obj<'_>, out: &mut Diagnostics| match obj.take(field)
    {
        Some((v, fp)) => template_string(v, &fp, &format!("`{field}`"), out).map(Some),
        None => Some(None),
    };
    let gguf = opt_template("gguf", &mut obj, out);
    let hf = opt_template("hf", &mut obj, out);
    let when = opt_template("when", &mut obj, out);
    let transforms = |field: &str, obj: &mut Obj<'_>, out: &mut Diagnostics| match obj.take(field) {
        Some((v, tp)) => convert_list(
            v,
            &tp,
            &format!("`{field}`"),
            MAX_TRANSFORMS,
            "transforms",
            out,
            convert_transform,
        )
        .map(Some),
        None => Some(None),
    };
    let gguf_transform = transforms("gguf_transform", &mut obj, out);
    let hf_transform = transforms("hf_transform", &mut obj, out);
    obj.finish(out);
    let (param, gguf, hf, when, gguf_transform, hf_transform) =
        all!(param, gguf, hf, when, gguf_transform, hf_transform)?;
    let mut ok = true;
    if gguf.is_none() && hf.is_none() {
        out.error(
            Code::MissingField,
            p,
            "a rule needs a tensor name for at least one source (`gguf`, `hf`)",
        );
        ok = false;
    }
    if gguf_transform.is_some() && gguf.is_none() {
        out.error(
            Code::InvalidValue,
            ptr(p, "gguf_transform"),
            "`gguf_transform` without a `gguf` name",
        );
        ok = false;
    }
    if hf_transform.is_some() && hf.is_none() {
        out.error(
            Code::InvalidValue,
            ptr(p, "hf_transform"),
            "`hf_transform` without an `hf` name",
        );
        ok = false;
    }
    ok.then_some(WeightRule {
        param,
        gguf,
        hf,
        gguf_transform,
        hf_transform,
        when,
    })
}

fn number_or_expr_i(
    v: &Value,
    p: &str,
    what: &str,
    out: &mut Diagnostics,
) -> Option<NumberOrExpr<i64>> {
    match v {
        Value::String(_) => template_string(v, p, what, out).map(NumberOrExpr::Expr),
        other => json::integer(other, p, what, out).map(NumberOrExpr::Literal),
    }
}

fn number_or_expr_f(
    v: &Value,
    p: &str,
    what: &str,
    out: &mut Diagnostics,
) -> Option<NumberOrExpr<f64>> {
    match v {
        Value::String(_) => template_string(v, p, what, out).map(NumberOrExpr::Expr),
        Value::Number(n) => Some(NumberOrExpr::Literal(n.as_f64())),
        other => {
            out.error(
                Code::InvalidJson,
                p,
                format!("{what} must be a number, not {}", other.type_name()),
            );
            None
        }
    }
}

fn ints_or_expr(v: &Value, p: &str, what: &str, out: &mut Diagnostics) -> Option<IntsOrExpr> {
    match v {
        Value::String(_) => template_string(v, p, what, out).map(IntsOrExpr::Expr),
        Value::Array(items) => {
            if items.len() > MAX_SPLIT_SIZES {
                too_many(out, p, "entries", items.len(), MAX_SPLIT_SIZES);
                return None;
            }
            let mut ok = true;
            let mut result = Vec::new();
            for (i, item) in items.iter().enumerate() {
                match number_or_expr_i(item, &ptr_i(p, i), "an entry", out) {
                    Some(x) => result.push(x),
                    None => ok = false,
                }
            }
            ok.then_some(IntsOrExpr::List(result))
        }
        other => {
            out.error(
                Code::InvalidJson,
                p,
                format!(
                    "{what} must be an array of integers, not {}",
                    other.type_name()
                ),
            );
            None
        }
    }
}

fn convert_transform(v: &Value, p: &str, out: &mut Diagnostics) -> Option<Transform> {
    let mut obj = Obj::new(v, p, "a transform", out)?;
    let kind = obj
        .require("kind", out)
        .and_then(|(v, kp)| plain_string(v, &kp, "`kind`", out).map(|k| (k, kp)));
    let Some((kind, kp)) = kind else {
        // Report the other fields only once the kind is known.
        for f in ["dim", "sizes", "index", "shape", "dims", "factor", "value"] {
            obj.take(f);
        }
        obj.finish(out);
        return None;
    };
    let result = match kind.as_str() {
        "split" => {
            let dim = obj
                .require("dim", out)
                .and_then(|(v, fp)| number_or_expr_i(v, &fp, "`dim`", out));
            let sizes = obj
                .require("sizes", out)
                .and_then(|(v, fp)| ints_or_expr(v, &fp, "`sizes`", out));
            let index = obj
                .require("index", out)
                .and_then(|(v, fp)| number_or_expr_i(v, &fp, "`index`", out));
            all!(dim, sizes, index).map(|(dim, sizes, index)| Transform::Split {
                dim,
                sizes,
                index,
            })
        }
        "reshape" => obj
            .require("shape", out)
            .and_then(|(v, fp)| ints_or_expr(v, &fp, "`shape`", out))
            .map(|shape| Transform::Reshape { shape }),
        "transpose" => Some(Transform::Transpose {}),
        "permute" => obj
            .require("dims", out)
            .and_then(|(v, fp)| ints_or_expr(v, &fp, "`dims`", out))
            .map(|dims| Transform::Permute { dims }),
        "scale" => obj
            .require("factor", out)
            .and_then(|(v, fp)| number_or_expr_f(v, &fp, "`factor`", out))
            .map(|factor| Transform::Scale { factor }),
        "add" => obj
            .require("value", out)
            .and_then(|(v, fp)| number_or_expr_f(v, &fp, "`value`", out))
            .map(|value| Transform::Add { value }),
        other => {
            out.error(
                Code::InvalidTransform,
                kp,
                format!(
                    "unknown transform `{other}` (split, reshape, transpose, permute, scale, add)"
                ),
            );
            for f in ["dim", "sizes", "index", "shape", "dims", "factor", "value"] {
                obj.take(f);
            }
            None
        }
    };
    obj.finish(out);
    result
}

fn convert_pipeline(v: &Value, p: &str, out: &mut Diagnostics) -> Option<Pipeline> {
    let mut obj = Obj::new(v, p, "`pipeline`", out)?;
    let task = obj.require("task", out).and_then(|(v, tp)| {
        let s = json::string(v, &tp, "`task`", out)?;
        match s {
            "text-generation" => Some(Task::TextGeneration),
            "graph" => Some(Task::Graph),
            other => {
                out.error(
                    Code::UnknownTask,
                    tp,
                    format!("unknown task `{other}` (text-generation, graph)"),
                );
                None
            }
        }
    });
    let graph = obj
        .require("graph", out)
        .and_then(|(v, gp)| plain_string(v, &gp, "`graph`", out));
    let text = task == Some(Task::TextGeneration);
    let io = section(&mut obj, "io", text, out).map(|(v, ip)| convert_io(v, &ip, out));
    let context =
        section(&mut obj, "context", text, out).map(|(v, cp)| convert_context(v, &cp, out));
    let components =
        section(&mut obj, "components", text, out).map(|(v, cp)| convert_components(v, &cp, out));
    let defaults = obj
        .take("defaults")
        .map(|(v, dp)| convert_defaults(v, &dp, out));
    let task_fields_given =
        io.is_some() || context.is_some() || components.is_some() || defaults.is_some();
    obj.finish(out);
    if task == Some(Task::Graph) && task_fields_given {
        for field in ["io", "context", "components", "defaults"] {
            if json::get(v, field).is_some() {
                out.error(
                    Code::UnknownField,
                    ptr(p, field),
                    format!("the task `graph` has no `{field}`"),
                );
            }
        }
        return None;
    }
    let (task, graph, io, context, components, defaults) = all!(
        task,
        graph,
        flip(io),
        flip(context),
        flip(components),
        flip(defaults)
    )?;
    if text && (io.is_none() || context.is_none() || components.is_none()) {
        return None;
    }
    Some(Pipeline {
        task,
        graph,
        io,
        context,
        components,
        defaults,
    })
}

/// A pipeline section, required for `text-generation`.
fn section<'a>(
    obj: &mut Obj<'a>,
    field: &str,
    required: bool,
    out: &mut Diagnostics,
) -> Option<(&'a Value, String)> {
    if required {
        obj.require(field, out)
    } else {
        obj.take(field)
    }
}

/// An optional section: absent (`Some(None)`), converted (`Some(Some(_))`) or failed (`None`).
fn flip<T>(x: Option<Option<T>>) -> Option<Option<T>> {
    match x {
        None => Some(None),
        Some(Some(v)) => Some(Some(v)),
        Some(None) => None,
    }
}

fn convert_io(v: &Value, p: &str, out: &mut Diagnostics) -> Option<Io> {
    let mut obj = Obj::new(v, p, "`io`", out)?;
    let name = |field: &str, obj: &mut Obj<'_>, out: &mut Diagnostics| {
        obj.require(field, out)
            .and_then(|(v, fp)| template_string(v, &fp, &format!("`io.{field}`"), out))
    };
    let tokens = name("tokens", &mut obj, out);
    let past = name("past", &mut obj, out);
    let logits = name("logits", &mut obj, out);
    obj.finish(out);
    let (tokens, past, logits) = all!(tokens, past, logits)?;
    Some(Io {
        tokens,
        past,
        logits,
    })
}

fn convert_context(v: &Value, p: &str, out: &mut Diagnostics) -> Option<Context> {
    let mut obj = Obj::new(v, p, "`context`", out)?;
    let dim = obj
        .require("dim", out)
        .and_then(|(v, dp)| template_string(v, &dp, "`context.dim`", out));
    let limit = obj
        .require("limit", out)
        .and_then(|(v, lp)| number_or_expr_i(v, &lp, "`context.limit`", out));
    let default = obj
        .require("default", out)
        .and_then(|(v, dp)| number_or_expr_i(v, &dp, "`context.default`", out));
    obj.finish(out);
    let (dim, limit, default) = all!(dim, limit, default)?;
    Some(Context {
        dim,
        limit,
        default,
    })
}

/// The kind of a component object, and its object reader.
fn component_kind<'a>(
    v: &'a Value,
    p: &str,
    role: &str,
    out: &mut Diagnostics,
) -> Option<(Obj<'a>, String, String)> {
    let mut obj = Obj::new(v, p, &format!("the `{role}` component"), out)?;
    let Some((kv, kp)) = obj.take("kind") else {
        out.error(
            Code::InvalidComponent,
            p,
            format!("the `{role}` component has no `kind`"),
        );
        return None;
    };
    let Value::String(kind) = kv else {
        out.error(
            Code::InvalidComponent,
            kp,
            format!("`kind` must be a string, not {}", kv.type_name()),
        );
        return None;
    };
    Some((obj, kind.clone(), kp))
}

/// Reports every member of a component not taken as `invalid_component` (§11.1).
fn finish_component(obj: Obj<'_>, role: &str, kind: &str, out: &mut Diagnostics) -> bool {
    let mut tmp = Diagnostics::default();
    obj.finish(&mut tmp);
    let ok = tmp.items.is_empty();
    for mut d in tmp.items {
        d.code = Code::InvalidComponent;
        d.class = Code::InvalidComponent.class();
        d.message = format!("{} of the `{role}` kind `{kind}`", d.message);
        out.push(d);
    }
    ok
}

fn unknown_kind(out: &mut Diagnostics, kp: &str, role: &str, kind: &str, known: &str) {
    out.error(
        Code::UnknownComponent,
        kp,
        format!("unknown `{role}` kind `{kind}` ({known})"),
    );
}

fn convert_components(v: &Value, p: &str, out: &mut Diagnostics) -> Option<Components> {
    let members = json::object(v, p, "`components`", out)?;
    if members.len() > MAX_COMPONENTS {
        too_many(out, p, "components", members.len(), MAX_COMPONENTS);
        return None;
    }
    let mut ok = true;
    let mut tokenizer = None;
    let mut chat_template = None;
    let mut sampler = None;
    for (role, cv) in members {
        let cp = ptr(p, role);
        match role.as_str() {
            "tokenizer" => tokenizer = convert_tokenizer(cv, &cp, out),
            "chat_template" => chat_template = convert_chat_template(cv, &cp, out),
            "sampler" => sampler = convert_sampler(cv, &cp, out),
            other => {
                out.error(
                    Code::UnknownComponent,
                    cp,
                    format!("unknown component role `{other}` (tokenizer, chat_template, sampler)"),
                );
                ok = false;
            }
        }
    }
    for (role, present) in [
        ("tokenizer", json::get(v, "tokenizer").is_some()),
        ("chat_template", json::get(v, "chat_template").is_some()),
        ("sampler", json::get(v, "sampler").is_some()),
    ] {
        if !present {
            out.error(
                Code::MissingField,
                p,
                format!("missing the `{role}` component"),
            );
            ok = false;
        }
    }
    let (tokenizer, chat_template, sampler) = all!(tokenizer, chat_template, sampler)?;
    ok.then_some(Components {
        tokenizer,
        chat_template,
        sampler,
    })
}

pub(crate) fn convert_tokenizer(
    v: &Value,
    p: &str,
    out: &mut Diagnostics,
) -> Option<TokenizerComponent> {
    let (mut obj, kind, kp) = component_kind(v, p, "tokenizer", out)?;
    let c = match kind.as_str() {
        "auto" => token_lists(&mut obj, out).map(TokenizerComponent::Auto),
        "gguf" => token_lists(&mut obj, out).map(TokenizerComponent::Gguf),
        "hf_json" => {
            for field in [
                "eog_tokens",
                "fim_tokens",
                "strip_after_special",
                "add_bos",
                "add_eos",
                "pre_tokenizers",
            ] {
                if let Some((_, fp)) = obj.take(field) {
                    out.error(
                        Code::InvalidComponent,
                        fp,
                        format!(
                            "`{field}` is for `gguf` tokenizers (pipelines.md §2.3.6–§2.3.8); `hf_json` takes its tokenizer from tokenizer.json"
                        ),
                    );
                    return None;
                }
            }
            Some(TokenizerComponent::HfJson {})
        }
        other => {
            unknown_kind(out, &kp, "tokenizer", other, "auto, gguf, hf_json");
            return None;
        }
    };
    let finished = finish_component(obj, "tokenizer", &kind, out);
    let c = c?;
    finished.then_some(c)
}

/// The token lists of a `gguf`/`auto` tokenizer component (pipelines.md §2.3.6, §3.3).
fn token_lists(obj: &mut Obj<'_>, out: &mut Diagnostics) -> Option<TokenLists> {
    let mut lists = TokenLists::default();
    let mut ok = true;
    if let Some((v, fp)) = obj.take("eog_tokens") {
        match token_texts(v, &fp, "eog_tokens", out) {
            Some(t) => lists.eog_tokens = t,
            None => ok = false,
        }
    }
    if let Some((v, fp)) = obj.take("fim_tokens") {
        match json::object(v, &fp, "`fim_tokens`", out) {
            Some(members) => {
                for (group, gv) in members {
                    let gp = ptr(&fp, group);
                    let slot = match group.as_str() {
                        "pre" => &mut lists.fim_tokens.pre,
                        "suf" => &mut lists.fim_tokens.suf,
                        "mid" => &mut lists.fim_tokens.mid,
                        "pad" => &mut lists.fim_tokens.pad,
                        "rep" => &mut lists.fim_tokens.rep,
                        "sep" => &mut lists.fim_tokens.sep,
                        other => {
                            out.error(
                                Code::InvalidComponent,
                                gp,
                                format!(
                                    "unknown FIM group `{other}` (pre, suf, mid, pad, rep, sep)"
                                ),
                            );
                            ok = false;
                            continue;
                        }
                    };
                    match token_texts(gv, &gp, &format!("fim_tokens.{group}"), out) {
                        Some(t) => *slot = t,
                        None => ok = false,
                    }
                }
            }
            None => ok = false,
        }
    }
    if let Some((v, fp)) = obj.take("strip_after_special") {
        match v {
            Value::Null => {}
            Value::Object(_) => {
                let mut so = Obj::new(v, &fp, "`strip_after_special`", out)?;
                match so.require("except", out) {
                    Some((ev, ep)) => match token_texts(ev, &ep, "except", out) {
                        Some(except) => {
                            lists.strip_after_special = Some(StripAfterSpecial { except });
                        }
                        None => ok = false,
                    },
                    None => ok = false,
                }
                let mut tmp = Diagnostics::default();
                so.finish(&mut tmp);
                for mut d in tmp.items {
                    d.code = Code::InvalidComponent;
                    d.class = Code::InvalidComponent.class();
                    out.push(d);
                    ok = false;
                }
            }
            other => {
                out.error(
                    Code::InvalidComponent,
                    fp,
                    format!(
                        "`strip_after_special` must be an object {{\"except\": [...]}} or null, not {}",
                        other.type_name()
                    ),
                );
                ok = false;
            }
        }
    }
    for field in ["add_bos", "add_eos"] {
        if let Some((v, fp)) = obj.take(field) {
            match nullable_bool(v, &fp, field, out) {
                Some(b) if field == "add_bos" => lists.add_bos = b,
                Some(b) => lists.add_eos = b,
                None => ok = false,
            }
        }
    }
    if let Some((v, fp)) = obj.take("pre_tokenizers") {
        match pre_tokenizers(v, &fp, out) {
            Some(p) => lists.pre_tokenizers = p,
            None => ok = false,
        }
    }
    ok.then_some(lists)
}

/// A bool or null field of the tokenizer component (pipelines.md §2.3.7, §2.3.8).
fn nullable_bool(v: &Value, p: &str, field: &str, out: &mut Diagnostics) -> Option<Option<bool>> {
    match v {
        Value::Null => Some(None),
        Value::Bool(b) => Some(Some(*b)),
        other => {
            out.error(
                Code::InvalidComponent,
                p,
                format!(
                    "`{field}` must be a bool or null, not {}",
                    other.type_name()
                ),
            );
            None
        }
    }
}

/// `pre_tokenizers` (pipelines.md §2.3.8, §3.3): at most 64 entries, keys 1–256 bytes, each entry
/// `{pattern, ignore_merges, add_bos?}` with a pattern of 1–4,096 bytes in the language of
/// pipelines.md §2.3.9, compiled here within its limits.
fn pre_tokenizers(
    v: &Value,
    p: &str,
    out: &mut Diagnostics,
) -> Option<std::collections::BTreeMap<String, PreTokenizerEntry>> {
    let Value::Object(members) = v else {
        out.error(
            Code::InvalidComponent,
            p,
            format!(
                "`pre_tokenizers` must be an object (`tokenizer.ggml.pre` value → entry), not {}",
                v.type_name()
            ),
        );
        return None;
    };
    if members.len() > MAX_PRE_TOKENIZERS {
        too_many(
            out,
            p,
            "`pre_tokenizers` entries",
            members.len(),
            MAX_PRE_TOKENIZERS,
        );
        return None;
    }
    let mut map = std::collections::BTreeMap::new();
    let mut ok = true;
    for (key, ev) in members {
        let ep = ptr(p, key);
        if key.is_empty() {
            out.error(
                Code::InvalidComponent,
                &ep,
                "a `pre_tokenizers` key can't be empty (it is a `tokenizer.ggml.pre` value)",
            );
            ok = false;
            continue;
        }
        if key.len() > MAX_PRE_TOKENIZER_KEY_BYTES {
            out.error(
                Code::StringTooLong,
                &ep,
                format!(
                    "the `pre_tokenizers` key is {} bytes, longer than {MAX_PRE_TOKENIZER_KEY_BYTES}",
                    key.len()
                ),
            );
            ok = false;
            continue;
        }
        match pre_tokenizer_entry(key, ev, &ep, out) {
            Some(e) => {
                map.insert(key.clone(), e);
            }
            None => ok = false,
        }
    }
    ok.then_some(map)
}

fn pre_tokenizer_entry(
    key: &str,
    v: &Value,
    p: &str,
    out: &mut Diagnostics,
) -> Option<PreTokenizerEntry> {
    let what = format!("the `pre_tokenizers` entry `{key}`");
    let Value::Object(_) = v else {
        out.error(
            Code::InvalidComponent,
            p,
            format!(
                "{what} must be an object {{\"pattern\", \"ignore_merges\", \"add_bos\"}}, not {}",
                v.type_name()
            ),
        );
        return None;
    };
    // Every diagnostic of the entry's structure is `invalid_component` (§2.3.8).
    let mut tmp = Diagnostics::default();
    let mut obj = Obj::new(v, p, &what, &mut tmp)?;
    let pattern = obj.require("pattern", &mut tmp);
    let ignore_merges = obj.require("ignore_merges", &mut tmp);
    let add_bos = obj.take("add_bos");
    obj.finish(&mut tmp);
    let mut ok = tmp.items.is_empty();
    for mut d in tmp.items {
        d.code = Code::InvalidComponent;
        d.class = Code::InvalidComponent.class();
        out.push(d);
    }
    let pattern = match pattern {
        Some((Value::String(s), pp)) if s.is_empty() => {
            out.error(
                Code::InvalidComponent,
                pp,
                format!("{what} has an empty pattern"),
            );
            None
        }
        Some((Value::String(s), pp)) if s.len() > MAX_PRE_TOKENIZER_PATTERN_BYTES => {
            out.error(
                Code::StringTooLong,
                pp,
                format!(
                    "the pattern of {what} is {} bytes, longer than {MAX_PRE_TOKENIZER_PATTERN_BYTES}",
                    s.len()
                ),
            );
            None
        }
        Some((Value::String(s), pp)) => match crate::split_pattern::SplitPattern::compile(s) {
            Ok(_) => Some(s.clone()),
            Err(e) => {
                out.error(
                    Code::InvalidComponent,
                    pp,
                    format!(
                        "the pattern of {what} is not a split pattern (pipelines.md §2.3.9): {e}"
                    ),
                );
                None
            }
        },
        Some((other, pp)) => {
            out.error(
                Code::InvalidComponent,
                pp,
                format!(
                    "the pattern of {what} must be a string, not {}",
                    other.type_name()
                ),
            );
            None
        }
        None => None,
    };
    let ignore_merges = match ignore_merges {
        Some((Value::Bool(b), _)) => Some(*b),
        Some((other, ip)) => {
            out.error(
                Code::InvalidComponent,
                ip,
                format!(
                    "`ignore_merges` of {what} must be a bool, not {}",
                    other.type_name()
                ),
            );
            None
        }
        None => None,
    };
    let add_bos = match add_bos {
        Some((v, bp)) => nullable_bool(v, &bp, "add_bos", out),
        None => Some(None),
    };
    ok &= pattern.is_some() && ignore_merges.is_some() && add_bos.is_some();
    if !ok {
        return None;
    }
    Some(PreTokenizerEntry {
        pattern: pattern?,
        ignore_merges: ignore_merges?,
        add_bos: add_bos?,
    })
}

/// A list of token texts: at most 64, each 1–4,096 bytes, taken verbatim (§3.3, §11.1).
fn token_texts(v: &Value, p: &str, what: &str, out: &mut Diagnostics) -> Option<Vec<String>> {
    let Value::Array(items) = v else {
        out.error(
            Code::InvalidComponent,
            p,
            format!(
                "`{what}` must be an array of token texts, not {}",
                v.type_name()
            ),
        );
        return None;
    };
    if items.len() > MAX_TOKEN_LIST_ITEMS {
        too_many(
            out,
            p,
            &format!("token texts in `{what}`"),
            items.len(),
            MAX_TOKEN_LIST_ITEMS,
        );
        return None;
    }
    let mut texts = Vec::with_capacity(items.len());
    let mut ok = true;
    for (i, item) in items.iter().enumerate() {
        let ip = ptr_i(p, i);
        match item {
            Value::String(s) if s.is_empty() => {
                out.error(
                    Code::InvalidComponent,
                    ip,
                    "an empty token text can never match a token",
                );
                ok = false;
            }
            Value::String(s) if s.len() > MAX_TOKEN_TEXT_BYTES => {
                out.error(
                    Code::StringTooLong,
                    ip,
                    format!(
                        "the token text is {} bytes, longer than {MAX_TOKEN_TEXT_BYTES}",
                        s.len()
                    ),
                );
                ok = false;
            }
            Value::String(s) => texts.push(s.clone()),
            other => {
                out.error(
                    Code::InvalidComponent,
                    ip,
                    format!("a token text must be a string, not {}", other.type_name()),
                );
                ok = false;
            }
        }
    }
    ok.then_some(texts)
}

fn convert_sampler(v: &Value, p: &str, out: &mut Diagnostics) -> Option<SamplerComponent> {
    let (obj, kind, kp) = component_kind(v, p, "sampler", out)?;
    let c = match kind.as_str() {
        "standard" => SamplerComponent::Standard {},
        "greedy" => SamplerComponent::Greedy {},
        other => {
            unknown_kind(out, &kp, "sampler", other, "standard, greedy");
            return None;
        }
    };
    finish_component(obj, "sampler", &kind, out).then_some(c)
}

fn component_string(
    obj: &mut Obj<'_>,
    field: &str,
    max: usize,
    out: &mut Diagnostics,
) -> Option<Option<String>> {
    let Some((v, fp)) = obj.take(field) else {
        return Some(None);
    };
    match v {
        Value::String(s) if s.len() <= max => Some(Some(s.clone())),
        Value::String(s) => {
            out.error(
                Code::StringTooLong,
                fp,
                format!("`{field}` is {} bytes, longer than {max}", s.len()),
            );
            None
        }
        other => {
            out.error(
                Code::InvalidComponent,
                fp,
                format!("`{field}` must be a string, not {}", other.type_name()),
            );
            None
        }
    }
}

fn convert_chat_template(
    v: &Value,
    p: &str,
    out: &mut Diagnostics,
) -> Option<ChatTemplateComponent> {
    let (mut obj, kind, kp) = component_kind(v, p, "chat_template", out)?;
    let c = match kind.as_str() {
        "from_model" => match obj.take("fallback") {
            None => Some(ChatTemplateComponent::FromModel { fallback: None }),
            Some((v, fp)) => chat_fallback(v, &fp, out)
                .map(|fallback| ChatTemplateComponent::FromModel { fallback }),
        },
        "inline" => match component_string(&mut obj, "template", MAX_CHAT_TEMPLATE_BYTES, out) {
            Some(Some(template)) => Some(ChatTemplateComponent::Inline { template }),
            Some(None) => {
                out.error(
                    Code::InvalidComponent,
                    p,
                    "the `inline` chat template needs a `template`",
                );
                None
            }
            None => None,
        },
        other => {
            unknown_kind(out, &kp, "chat_template", other, "from_model, inline");
            return None;
        }
    };
    let finished = finish_component(obj, "chat_template", &kind, out);
    c.filter(|_| finished)
}

/// A `from_model` chat template's `fallback` (pipelines.md §2.4): `{"template": "…"}` (Jinja
/// text ≤ 256 KiB, verbatim) or null. A string, as the earlier built-in names were written, is
/// `invalid_component`.
fn chat_fallback(
    v: &Value,
    p: &str,
    out: &mut Diagnostics,
) -> Option<Option<ChatTemplateFallback>> {
    match v {
        Value::Null => Some(None),
        Value::Object(_) => {
            let mut tmp = Diagnostics::default();
            let mut obj = Obj::new(v, p, "the `fallback`", &mut tmp)?;
            let template = obj.require("template", &mut tmp);
            obj.finish(&mut tmp);
            let ok = tmp.items.is_empty();
            for mut d in tmp.items {
                d.code = Code::InvalidComponent;
                d.class = Code::InvalidComponent.class();
                out.push(d);
            }
            let template = match template {
                Some((Value::String(s), _)) if s.len() <= MAX_CHAT_TEMPLATE_BYTES => s.clone(),
                Some((Value::String(s), tp)) => {
                    out.error(
                        Code::StringTooLong,
                        tp,
                        format!(
                            "the fallback template is {} bytes, longer than {MAX_CHAT_TEMPLATE_BYTES}",
                            s.len()
                        ),
                    );
                    return None;
                }
                Some((other, tp)) => {
                    out.error(
                        Code::InvalidComponent,
                        tp,
                        format!(
                            "the fallback's `template` must be a string, not {}",
                            other.type_name()
                        ),
                    );
                    return None;
                }
                None => return None,
            };
            ok.then_some(Some(ChatTemplateFallback { template }))
        }
        Value::String(s) => {
            out.error(
                Code::InvalidComponent,
                p,
                format!(
                    "`fallback` must be an object {{\"template\": \"<Jinja text>\"}} or null, not the string {s:?}: Polypous has no built-in chat templates (pipelines.md §2.4)"
                ),
            );
            None
        }
        other => {
            out.error(
                Code::InvalidComponent,
                p,
                format!(
                    "`fallback` must be an object {{\"template\": \"<Jinja text>\"}} or null, not {}",
                    other.type_name()
                ),
            );
            None
        }
    }
}

fn convert_defaults(v: &Value, p: &str, out: &mut Diagnostics) -> Option<Defaults> {
    let mut obj = Obj::new(v, p, "`defaults`", out)?;
    let int = |field: &str, obj: &mut Obj<'_>, out: &mut Diagnostics| match obj.take(field) {
        Some((v, fp)) => number_or_expr_i(v, &fp, &format!("`{field}`"), out).map(Some),
        None => Some(None),
    };
    let max_tokens = match obj.take("max_tokens") {
        Some((Value::Null, _)) => Some(Some(NullableInt::Null(()))),
        Some((v, fp)) => {
            number_or_expr_i(v, &fp, "`max_tokens`", out).map(|x| Some(NullableInt::Value(x)))
        }
        None => Some(None),
    };
    let top_k = int("top_k", &mut obj, out);
    let repeat_last_n = int("repeat_last_n", &mut obj, out);
    let float = |field: &str, obj: &mut Obj<'_>, out: &mut Diagnostics| match obj.take(field) {
        Some((v, fp)) => number_or_expr_f(v, &fp, &format!("`{field}`"), out).map(Some),
        None => Some(None),
    };
    let temperature = float("temperature", &mut obj, out);
    let top_p = float("top_p", &mut obj, out);
    let min_p = float("min_p", &mut obj, out);
    let repeat_penalty = float("repeat_penalty", &mut obj, out);
    obj.finish(out);
    let (max_tokens, temperature, top_k, top_p, min_p, repeat_penalty, repeat_last_n) = all!(
        max_tokens,
        temperature,
        top_k,
        top_p,
        min_p,
        repeat_penalty,
        repeat_last_n
    )?;
    Some(Defaults {
        max_tokens,
        temperature,
        top_k,
        top_p,
        min_p,
        repeat_penalty,
        repeat_last_n,
    })
}
