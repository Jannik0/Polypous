//! Hyperparameters and checks with a model (`docs/specs/polyp-format.md` §8), and `match`
//! scoring (§7.1).

use std::collections::HashMap;
use std::sync::Arc;

use polypous_formats::gguf::{MetadataValue, ValueType};
use polypous_ir::json::{Number, Value};

use crate::check::{Bare, Compiled, DefaultValue, Hp, Tpl};
use crate::diag::{Code, Diagnostic, Diagnostics};
use crate::expr::{self, AtName, Env, ExprError, ModelQuery, Type, Val};
use crate::limits::{
    MAX_ARRAY_ELEMENTS, MAX_CHECK_MESSAGE_BYTES, MAX_STRING_ARRAY_BYTES, MAX_STRING_VALUE_BYTES,
};
use crate::model::{Definition, MatchValue, MatchValues, SourceKind};
use crate::source::ModelSource;

/// The `@load` values of a load or a validation (§5.6).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadValues {
    /// `@load.compute_dtype`: `"f32"`, `"f16"` or `"bf16"`.
    pub compute_dtype: String,
    /// `@load.kv_cache_dtype`: `"f16"`, `"f32"` or `"bf16"`.
    pub kv_cache_dtype: String,
    /// `@load.index_dtype`: `"i64"` or `"i32"`.
    pub index_dtype: String,
}

impl Default for LoadValues {
    /// The defaults of `polyp validate`: `f32`, `f16`, `i64` (§5.6).
    fn default() -> Self {
        LoadValues {
            compute_dtype: "f32".into(),
            kv_cache_dtype: "f16".into(),
            index_dtype: "i64".into(),
        }
    }
}

/// The values expressions read: hyperparameters, `i`, `@`-names and the model source.
pub(crate) struct EvalEnv<'a> {
    pub values: &'a HashMap<String, Val>,
    pub i: Option<i64>,
    pub load: &'a LoadValues,
    pub source: Option<&'a ModelSource>,
}

impl Env for EvalEnv<'_> {
    fn name(&self, name: &str) -> Option<Val> {
        if name == "i" {
            return self.i.map(Val::Int);
        }
        self.values.get(name).cloned()
    }

    fn at(&self, name: AtName) -> Result<Val, ExprError> {
        let s = |v: &str| Ok(Val::Str(Arc::from(v)));
        match name {
            AtName::LoadComputeDtype => s(&self.load.compute_dtype),
            AtName::LoadKvCacheDtype => s(&self.load.kv_cache_dtype),
            AtName::LoadIndexDtype => s(&self.load.index_dtype),
            AtName::TokenizerVocabSize => {
                let Some(src) = self.source else {
                    return Err(ExprError {
                        code: Code::EvaluationError,
                        message: "`@tokenizer.vocab_size` needs a model source".into(),
                    });
                };
                match src.tokenizer_vocab_size() {
                    Ok(n) => i64::try_from(n).map(Val::Int).map_err(|_| ExprError {
                        code: Code::MetadataType,
                        message: "the vocabulary size doesn't fit in an int".into(),
                    }),
                    Err(d) => Err(ExprError {
                        code: d.code,
                        message: d.message,
                    }),
                }
            }
        }
    }

    fn model(&self) -> Option<&dyn ModelQuery> {
        self.source.map(|s| s as &dyn ModelQuery)
    }
}

/// Evaluates a bare expression; an error becomes a diagnostic at its pointer.
pub(crate) fn eval_bare(b: &Bare, env: &EvalEnv<'_>) -> Result<Val, Diagnostic> {
    expr::eval(&b.expr, &b.src, env)
        .map_err(|e| Diagnostic::error(e.code, b.pointer.clone(), e.message))
}

/// Evaluates a template string; an error becomes a diagnostic at its pointer.
pub(crate) fn eval_tpl(t: &Tpl, env: &EvalEnv<'_>) -> Result<Val, Diagnostic> {
    t.template
        .eval(env)
        .map_err(|e| Diagnostic::error(e.code, t.pointer.clone(), e.message))
}

/// The evaluated hyperparameters: by name, and in file order for reports.
#[derive(Debug, Clone, Default)]
pub struct Hyperparameters {
    /// Name → value.
    pub values: HashMap<String, Val>,
    /// `(name, value)` in the order the file lists them (evaluated ones only).
    pub ordered: Vec<(String, Val)>,
}

/// Evaluates every hyperparameter in dependency order (§8.2–§8.4). A hyperparameter that depends
/// on one that failed is skipped without a second error.
pub(crate) fn evaluate(
    compiled: &Compiled,
    source: &ModelSource,
    load: &LoadValues,
    out: &mut Diagnostics,
) -> Hyperparameters {
    let mut values: HashMap<String, Val> = HashMap::new();
    let mut failed: Vec<bool> = vec![false; compiled.hps.len()];
    let index: HashMap<&str, usize> = compiled
        .hps
        .iter()
        .enumerate()
        .map(|(i, h)| (h.name.as_str(), i))
        .collect();
    for &i in &compiled.order {
        let hp = &compiled.hps[i];
        let mut deps = Vec::new();
        if let Some(e) = &hp.expr {
            expr::names(&e.expr, &mut deps);
        }
        if let Some(from) = &hp.from {
            for t in from.iter().flatten().flatten() {
                t.template.names(&mut deps);
            }
        }
        if let Some(DefaultValue::Template(t)) = &hp.default {
            t.template.names(&mut deps);
        }
        if deps
            .iter()
            .any(|d| index.get(d.as_str()).is_some_and(|&j| failed[j]))
        {
            failed[i] = true;
            continue;
        }
        let env = EvalEnv {
            values: &values,
            i: None,
            load,
            source: Some(source),
        };
        match evaluate_one(hp, &env, source) {
            Ok(v) => {
                values.insert(hp.name.clone(), v);
            }
            Err(d) => {
                out.push(d);
                failed[i] = true;
            }
        }
    }
    let ordered = compiled
        .hps
        .iter()
        .filter_map(|h| values.get(&h.name).map(|v| (h.name.clone(), v.clone())))
        .collect();
    Hyperparameters { values, ordered }
}

fn convert_to(v: Val, hp: &Hp, pointer: &str, what: &str) -> Result<Val, Diagnostic> {
    let got = v.ty();
    v.convert(hp.ty).ok_or_else(|| {
        Diagnostic::error(
            Code::TypeMismatch,
            pointer,
            format!(
                "{what} is a {got}, the hyperparameter `{}` a {}",
                hp.name, hp.ty
            ),
        )
    })
}

fn evaluate_one(hp: &Hp, env: &EvalEnv<'_>, source: &ModelSource) -> Result<Val, Diagnostic> {
    if let Some(e) = &hp.expr {
        let v = eval_bare(e, env)?;
        return convert_to(v, hp, &e.pointer, "the expression");
    }
    let slot = match source.kind() {
        SourceKind::Gguf => 0,
        SourceKind::Hf => 1,
    };
    let keys = hp.from.as_ref().and_then(|f| f[slot].as_ref());
    let mut tried = Vec::new();
    if let Some(keys) = keys {
        for k in keys {
            let key = eval_tpl(k, env)?;
            let Val::Str(key) = key else {
                return Err(Diagnostic::error(
                    Code::TypeMismatch,
                    k.pointer.clone(),
                    format!("a key must be a string, not {}", key.ty()),
                ));
            };
            let found = match source.kind() {
                SourceKind::Gguf => source.gguf_meta(&key).map(|v| {
                    from_gguf(v, hp.ty).map_err(|why| {
                        Diagnostic::error(
                            Code::MetadataType,
                            k.pointer.clone(),
                            format!(
                                "GGUF key `{key}` is {}; the hyperparameter `{}` is a {}{why}",
                                gguf_type_name(&v),
                                hp.name,
                                hp.ty
                            ),
                        )
                    })
                }),
                SourceKind::Hf => source.config_path(&key).map(|v| {
                    from_config(v, hp.ty).map_err(|why| {
                        Diagnostic::error(
                            Code::MetadataType,
                            k.pointer.clone(),
                            format!(
                                "config.json `{key}` is {}; the hyperparameter `{}` is a {}{why}",
                                json_type_name(v),
                                hp.name,
                                hp.ty
                            ),
                        )
                    })
                }),
            };
            match found {
                Some(result) => return result,
                None => tried.push(key.to_string()),
            }
        }
    }
    match &hp.default {
        Some(DefaultValue::Literal(v)) => Ok(v.clone()),
        Some(DefaultValue::Template(t)) => {
            let v = eval_tpl(t, env)?;
            convert_to(v, hp, &t.pointer, "the default")
        }
        None => {
            let where_ = if tried.is_empty() {
                format!("`from` has no key for `{}` sources", source.kind().as_str())
            } else {
                let file = match source.kind() {
                    SourceKind::Gguf => "the GGUF metadata",
                    SourceKind::Hf => "config.json",
                };
                format!(
                    "{file} has none of {}",
                    tried
                        .iter()
                        .map(|k| format!("`{k}`"))
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            };
            Err(Diagnostic::error(
                Code::MetadataMissing,
                format!("{}/from", hp.pointer),
                format!(
                    "the model has no value for `{}`: {where_}, and there is no default",
                    hp.name
                ),
            ))
        }
    }
}

fn gguf_type_name(v: &MetadataValue<'_>) -> String {
    match v {
        MetadataValue::Array(a) => {
            format!("ARRAY[{}] of {} elements", a.element_type().name(), a.len())
        }
        other => other.value_type().name().to_string(),
    }
}

fn json_type_name(v: &Value) -> &'static str {
    v.type_name()
}

fn is_int_type(t: ValueType) -> bool {
    matches!(
        t,
        ValueType::Uint8
            | ValueType::Int8
            | ValueType::Uint16
            | ValueType::Int16
            | ValueType::Uint32
            | ValueType::Int32
            | ValueType::Uint64
            | ValueType::Int64
    )
}

fn checked_string(s: &str) -> Result<Val, String> {
    if s.len() > MAX_STRING_VALUE_BYTES {
        Err(format!(
            " (a string of {} bytes, more than {MAX_STRING_VALUE_BYTES})",
            s.len()
        ))
    } else {
        Ok(Val::Str(Arc::from(s)))
    }
}

/// An empty array of `ty` (an empty array fits every array type, §8.2).
fn empty_array(ty: Type) -> Option<Val> {
    match ty {
        Type::IntArr => Some(Val::IntArr(Arc::from(Vec::<i64>::new()))),
        Type::FloatArr => Some(Val::FloatArr(Arc::from(Vec::<f64>::new()))),
        Type::StrArr => Some(Val::StrArr(Arc::from(Vec::<Arc<str>>::new()))),
        _ => None,
    }
}

/// The count limit of an array (§3.3), checked before any element is read.
fn check_array_len(len: usize) -> Result<(), String> {
    if len > MAX_ARRAY_ELEMENTS {
        Err(format!(" ({len} elements, more than {MAX_ARRAY_ELEMENTS})"))
    } else {
        Ok(())
    }
}

/// Collects a `string[]` from its elements, checking the per-element and total byte limits of
/// §3.3 while reading (so at most [`MAX_STRING_ARRAY_BYTES`] are copied). The element count must
/// already be checked. `None` from `items` is a non-string element.
fn string_array<'s>(
    len: usize,
    items: impl Iterator<Item = Option<&'s str>>,
) -> Result<Val, String> {
    let mut out: Vec<Arc<str>> = Vec::with_capacity(len.min(MAX_ARRAY_ELEMENTS));
    let mut total = 0usize;
    for (k, item) in items.enumerate() {
        let Some(s) = item else {
            return Err(format!(" (element {k} is not a string)"));
        };
        if s.len() > MAX_STRING_VALUE_BYTES {
            return Err(format!(
                " (element {k} is a string of {} bytes, more than {MAX_STRING_VALUE_BYTES})",
                s.len()
            ));
        }
        total = total.saturating_add(s.len());
        if total > MAX_STRING_ARRAY_BYTES {
            return Err(format!(
                " (more than {MAX_STRING_ARRAY_BYTES} bytes of strings, at element {k})"
            ));
        }
        out.push(Arc::from(s));
    }
    Ok(Val::StrArr(out.into()))
}

fn finite(x: f64) -> Result<f64, String> {
    if x.is_finite() {
        Ok(x)
    } else {
        Err(" (not finite)".into())
    }
}

/// A GGUF integer (at most 64 bits) as a float, rounded once to nearest, ties to even.
fn int_to_f64(x: i128) -> f64 {
    match i64::try_from(x) {
        Ok(i) => i as f64,
        // Only `UINT64` values above `i64::MAX`: exact in `u64`, one rounding.
        Err(_) => u64::try_from(x).map_or(f64::MAX, |u| u as f64),
    }
}

/// A GGUF metadata value as a hyperparameter of type `ty` (§8.2). `Err` with a detail for the
/// message.
fn from_gguf(v: MetadataValue<'_>, ty: Type) -> Result<Val, String> {
    match (v, ty) {
        (MetadataValue::Bool(b), Type::Bool) => Ok(Val::Bool(b)),
        (MetadataValue::String(s), Type::Str) => checked_string(s),
        (MetadataValue::F32(x), Type::Float) => finite(f64::from(x)).map(Val::Float),
        (MetadataValue::F64(x), Type::Float) => finite(x).map(Val::Float),
        (v, Type::Int) if is_int_type(v.value_type()) => {
            let x = v.as_int().unwrap_or(0);
            i64::try_from(x)
                .map(Val::Int)
                .map_err(|_| format!(" ({x} doesn't fit in an int)"))
        }
        (v, Type::Float) if is_int_type(v.value_type()) => {
            // An integer of any GGUF type (≤ 64 bits) converts with one rounding.
            Ok(Val::Float(int_to_f64(v.as_int().unwrap_or(0))))
        }
        (MetadataValue::Array(a), Type::IntArr | Type::FloatArr | Type::StrArr) => {
            let et = a.element_type();
            check_array_len(a.len())?;
            if a.is_empty() {
                return empty_array(ty).ok_or_else(String::new);
            }
            if ty == Type::StrArr {
                return if et == ValueType::String {
                    string_array(a.len(), a.iter().map(|e| e.as_str()))
                } else {
                    Err(String::new())
                };
            }
            if is_int_type(et) {
                if ty == Type::IntArr {
                    let mut ints = Vec::with_capacity(a.len());
                    for e in a.iter() {
                        let x = e.as_int().unwrap_or(0);
                        ints.push(
                            i64::try_from(x)
                                .map_err(|_| format!(" ({x} doesn't fit in an int)"))?,
                        );
                    }
                    return Ok(Val::IntArr(ints.into()));
                }
                let floats: Vec<f64> = a
                    .iter()
                    .map(|e| int_to_f64(e.as_int().unwrap_or(0)))
                    .collect();
                Ok(Val::FloatArr(floats.into()))
            } else if matches!(et, ValueType::Float32 | ValueType::Float64) && ty == Type::FloatArr
            {
                let mut floats = Vec::with_capacity(a.len());
                for e in a.iter() {
                    floats.push(finite(e.as_float().unwrap_or(f64::NAN))?);
                }
                Ok(Val::FloatArr(floats.into()))
            } else {
                Err(String::new())
            }
        }
        _ => Err(String::new()),
    }
}

/// A `config.json` value as a hyperparameter of type `ty` (§8.2).
fn from_config(v: &Value, ty: Type) -> Result<Val, String> {
    let int_of = |n: &Number| n.as_i64().filter(|_| n.is_integer());
    match (v, ty) {
        (Value::Bool(b), Type::Bool) => Ok(Val::Bool(*b)),
        (Value::String(s), Type::Str) => checked_string(s),
        (Value::Number(n), Type::Int) if n.is_integer() => int_of(n)
            .map(Val::Int)
            .ok_or_else(|| " (doesn't fit in an int)".to_string()),
        (Value::Number(n), Type::Float) => finite(n.as_f64()).map(Val::Float),
        (Value::Array(items), Type::StrArr) => {
            check_array_len(items.len())?;
            string_array(
                items.len(),
                items.iter().map(|item| match item {
                    Value::String(s) => Some(s.as_str()),
                    _ => None,
                }),
            )
        }
        (Value::Array(items), Type::IntArr | Type::FloatArr) => {
            check_array_len(items.len())?;
            let mut nums = Vec::with_capacity(items.len());
            for item in items {
                match item {
                    Value::Number(n) => nums.push(*n),
                    _ => return Err(" (an array of numbers is needed)".into()),
                }
            }
            if ty == Type::IntArr {
                let ints: Option<Vec<i64>> = nums.iter().map(int_of).collect();
                ints.map(|i| Val::IntArr(i.into()))
                    .ok_or_else(|| " (an int[] needs integers that fit in an int)".to_string())
            } else {
                let floats: Result<Vec<f64>, String> =
                    nums.iter().map(|n| finite(n.as_f64())).collect();
                floats.map(|f| Val::FloatArr(f.into()))
            }
        }
        _ => Err(String::new()),
    }
}

/// Evaluates the checks (§8.5). With `all`, every failing check is reported (`polyp validate`);
/// otherwise the first stops.
pub(crate) fn run_checks(
    compiled: &Compiled,
    hps: &Hyperparameters,
    source: &ModelSource,
    load: &LoadValues,
    all: bool,
    out: &mut Diagnostics,
) {
    let env = EvalEnv {
        values: &hps.values,
        i: None,
        load,
        source: Some(source),
    };
    for c in &compiled.checks {
        let mut deps = Vec::new();
        expr::names(&c.expr.expr, &mut deps);
        c.message.template.names(&mut deps);
        if deps.iter().any(|d| !hps.values.contains_key(d)) {
            // A hyperparameter it reads failed (already reported).
            continue;
        }
        match eval_bare(&c.expr, &env) {
            Ok(Val::Bool(true)) => {}
            Ok(_) => {
                let message = match c.message.template.eval_string(&env) {
                    Ok(m) if !m.is_empty() && m.len() <= MAX_CHECK_MESSAGE_BYTES => m,
                    Ok(m) => {
                        out.error(
                            Code::EvaluationError,
                            c.message.pointer.clone(),
                            format!(
                                "the check's message is {} bytes after interpolation; it must be 1–{MAX_CHECK_MESSAGE_BYTES}",
                                m.len()
                            ),
                        );
                        continue;
                    }
                    Err(e) => {
                        out.push(Diagnostic::error(
                            e.code,
                            c.message.pointer.clone(),
                            e.message,
                        ));
                        continue;
                    }
                };
                out.push(Diagnostic::error(
                    Code::CheckFailed,
                    c.expr.pointer.trim_end_matches("/expr").to_string(),
                    message,
                ));
                if !all {
                    return;
                }
            }
            Err(d) => {
                out.push(d);
                if !all {
                    return;
                }
            }
        }
    }
}

/// The score of a definition for a model (§7.2): the largest number of conditions of an
/// alternative that matches, or `None` if none matches.
pub fn match_score(def: &Definition, source: &ModelSource) -> Option<usize> {
    let mut best = None;
    for alt in &def.match_ {
        if alt.source != source.kind() {
            continue;
        }
        let mut count = 0usize;
        let mut ok = true;
        let conds = alt.metadata.iter().chain(alt.config.iter());
        for map in conds {
            for (key, values) in map.iter() {
                count += 1;
                let satisfied = match source.kind() {
                    SourceKind::Gguf => source
                        .gguf_meta(key)
                        .is_some_and(|v| gguf_matches(&v, values)),
                    SourceKind::Hf => source
                        .config_path(key)
                        .is_some_and(|v| json_matches(v, values)),
                };
                ok &= satisfied;
            }
        }
        for t in alt.tensors.iter().flatten() {
            count += 1;
            ok &= source.tensor(t).is_some();
        }
        if ok {
            best = Some(best.map_or(count, |b: usize| b.max(count)));
        }
    }
    best
}

fn values_of(values: &MatchValues) -> &[MatchValue] {
    match values {
        MatchValues::One(v) => std::slice::from_ref(v),
        MatchValues::Many(vs) => vs,
    }
}

fn gguf_scalar_eq(v: &MetadataValue<'_>, m: &MatchValue) -> bool {
    match m {
        MatchValue::Str(s) => v.as_str() == Some(s.as_str()),
        MatchValue::Bool(b) => v.as_bool() == Some(*b),
        MatchValue::Int(i) => v.as_int() == Some(i128::from(*i)),
        MatchValue::Float(f) => v.as_float() == Some(*f),
    }
}

fn gguf_matches(v: &MetadataValue<'_>, values: &MatchValues) -> bool {
    let wanted = values_of(values);
    match v {
        MetadataValue::Array(a) if a.element_type() == ValueType::String => a
            .iter()
            .any(|e| wanted.iter().any(|m| gguf_scalar_eq(&e, m))),
        MetadataValue::Array(_) => false,
        other => wanted.iter().any(|m| gguf_scalar_eq(other, m)),
    }
}

fn json_scalar_eq(v: &Value, m: &MatchValue) -> bool {
    match (v, m) {
        (Value::String(s), MatchValue::Str(t)) => s == t,
        (Value::Bool(a), MatchValue::Bool(b)) => a == b,
        (Value::Number(n), MatchValue::Int(i)) => n.is_integer() && n.as_i64() == Some(*i),
        (Value::Number(Number::Float(x)), MatchValue::Float(f)) => x == f,
        _ => false,
    }
}

fn json_matches(v: &Value, values: &MatchValues) -> bool {
    let wanted = values_of(values);
    match v {
        Value::Array(items) => {
            items.iter().all(|i| matches!(i, Value::String(_)))
                && items
                    .iter()
                    .any(|e| wanted.iter().any(|m| json_scalar_eq(e, m)))
        }
        other => wanted.iter().any(|m| json_scalar_eq(other, m)),
    }
}
