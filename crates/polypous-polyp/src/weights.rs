//! Weight maps, `docs/specs/polyp-format.md` §10: rules (§10.1, §10.2), the transform catalog
//! (§10.3), views and host transforms (§10.4), `ignore` (§10.5), resolution and its load-time
//! checks (§10.6), and the resolved weight map the runtime loads (§10.7).
//!
//! Resolution reads header metadata only: no tensor data. [`apply_host_transform`] is the pure
//! `f32` function the runtime calls for an entry's host transform.

use std::collections::{HashMap, HashSet};
use std::ops::Range;
use std::path::PathBuf;

use crate::diag::{Code, Diagnostic, Diagnostics};
use crate::expr::Val;
use crate::hyper::{EvalEnv, Hyperparameters, LoadValues};
use crate::instantiate::InstantiatedGraph;
use crate::json::{ptr, ptr_i};
use crate::limits::{MAX_RESHAPE_RANK, MAX_RULE_INDEX, MAX_SPLIT_SIZES, MAX_UNMAPPED_NAMED};
use crate::model::{IntsOrExpr, NumberOrExpr, SourceKind, Transform, WeightMap, WeightRule};
use crate::source::{ModelSource, SourceTensor, StorageDtype, WeightClass};
use crate::template::{Part, Shorthand, Template};

/// A transform with its values (§10.3), as the resolved map carries it.
#[derive(Debug, Clone, PartialEq)]
pub enum ResolvedTransform {
    /// Part `index` of the split along `dim` into parts of `sizes`.
    Split {
        /// The dim.
        dim: usize,
        /// The part sizes.
        sizes: Vec<u64>,
        /// The part.
        index: usize,
    },
    /// The same elements, row-major, with a new shape.
    Reshape {
        /// The new shape.
        shape: Vec<u64>,
    },
    /// The matrix transposed.
    Transpose,
    /// `torch.permute(t, dims)`.
    Permute {
        /// A permutation of `0 … rank − 1`.
        dims: Vec<usize>,
    },
    /// `x · factor` in `f32` (`factor` is `fl32` of the written value).
    Scale {
        /// The factor, rounded once to `f32`.
        factor: f32,
    },
    /// `x + value` in `f32`.
    Add {
        /// The value, rounded once to `f32`.
        value: f32,
    },
}

impl ResolvedTransform {
    fn describe(&self) -> String {
        match self {
            ResolvedTransform::Split { dim, sizes, index } => {
                format!("split(dim {dim}, sizes {sizes:?}, index {index})")
            }
            ResolvedTransform::Reshape { shape } => format!("reshape({shape:?})"),
            ResolvedTransform::Transpose => "transpose".into(),
            ResolvedTransform::Permute { dims } => format!("permute({dims:?})"),
            ResolvedTransform::Scale { factor } => format!("scale({factor})"),
            ResolvedTransform::Add { value } => format!("add({value})"),
        }
    }

    /// The output shape for an input shape (§10.3), or why the input doesn't fit.
    pub fn output_shape(&self, shape: &[u64]) -> Result<Vec<u64>, String> {
        let rank = shape.len();
        match self {
            ResolvedTransform::Split { dim, sizes, index } => {
                if *dim >= rank {
                    return Err(format!("dim {dim} is not a dim of a rank-{rank} tensor"));
                }
                if sizes.is_empty() || sizes.len() > MAX_SPLIT_SIZES || sizes.contains(&0) {
                    return Err(format!("1–{MAX_SPLIT_SIZES} sizes, each ≥ 1, are needed"));
                }
                let total = sizes.iter().try_fold(0u64, |a, &s| a.checked_add(s));
                if total != Some(shape[*dim]) {
                    return Err(format!(
                        "the sizes {sizes:?} don't sum to dim {dim}'s size {}",
                        shape[*dim]
                    ));
                }
                if *index >= sizes.len() {
                    return Err(format!("index {index} is not one of {} parts", sizes.len()));
                }
                let mut out = shape.to_vec();
                out[*dim] = sizes[*index];
                Ok(out)
            }
            ResolvedTransform::Reshape { shape: new } => {
                if new.is_empty() || new.len() > MAX_RESHAPE_RANK || new.contains(&0) {
                    return Err(format!(
                        "the shape must have rank 1–{MAX_RESHAPE_RANK} and entries ≥ 1"
                    ));
                }
                let count = |s: &[u64]| s.iter().try_fold(1u64, |a, &d| a.checked_mul(d));
                if count(new) != count(shape) {
                    return Err(format!(
                        "{new:?} doesn't have the element count of {shape:?}"
                    ));
                }
                Ok(new.clone())
            }
            ResolvedTransform::Transpose => {
                if rank != 2 {
                    return Err(format!("`transpose` needs rank 2, not {rank}"));
                }
                Ok(vec![shape[1], shape[0]])
            }
            ResolvedTransform::Permute { dims } => {
                let mut seen = vec![false; rank];
                if dims.len() != rank
                    || dims
                        .iter()
                        .any(|&d| d >= rank || std::mem::replace(&mut seen[d], true))
                {
                    return Err(format!(
                        "{dims:?} is not a permutation of 0 … {}",
                        rank.saturating_sub(1)
                    ));
                }
                Ok(dims.iter().map(|&d| shape[d]).collect())
            }
            ResolvedTransform::Scale { .. } | ResolvedTransform::Add { .. } => Ok(shape.to_vec()),
        }
    }
}

/// One entry of the resolved weight map (§10.7).
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedEntry {
    /// The graph param name.
    pub param: String,
    /// The file holding the tensor (a GGUF file, or one safetensors shard).
    pub file: PathBuf,
    /// The tensor's name in the file.
    pub tensor: String,
    /// The tensor's storage dtype.
    pub storage_dtype: StorageDtype,
    /// The shape after the leading views, in graph order.
    pub shape: Vec<u64>,
    /// The tensor data's bytes after the leading views, `[begin, end)` in the file.
    pub byte_range: Range<u64>,
    /// The remaining transforms (§10.4), possibly empty: the runtime dequantizes or widens the
    /// tensor to `f32`, calls [`apply_host_transform`], then casts once.
    pub host_transform: Vec<ResolvedTransform>,
}

impl ResolvedEntry {
    /// Whether the entry stays quantized on the device (a native or fallback block type without a
    /// host transform; fallback types are still dequantized by the runtime).
    pub fn is_quantized(&self) -> bool {
        self.storage_dtype.is_quantized()
    }

    /// The bytes of the entry's data.
    pub fn bytes(&self) -> u64 {
        self.byte_range.end.saturating_sub(self.byte_range.start)
    }
}

/// The resolved weight map of one graph (§10.7): one entry per declared param, in declaration
/// order.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedWeightMap {
    /// The graph's name.
    pub graph: String,
    /// The entries.
    pub entries: Vec<ResolvedEntry>,
}

/// A rule with its template strings parsed.
struct Rule<'a> {
    rule: &'a WeightRule,
    pointer: String,
    /// The param template; `{i}` position split: (prefix parts, suffix parts).
    param: Template,
    pattern: Option<(Vec<Part>, Vec<Part>)>,
}

fn env<'a>(
    hps: &'a Hyperparameters,
    load: &'a LoadValues,
    source: &'a ModelSource,
    i: Option<i64>,
) -> EvalEnv<'a> {
    EvalEnv {
        values: &hps.values,
        i,
        load,
        source: Some(source),
    }
}

fn eval_parts(parts: Vec<Part>, e: &EvalEnv<'_>) -> Result<String, crate::expr::ExprError> {
    Template { parts }.eval_string(e)
}

/// Splits a template at its single `{i}` (in literal text) into the prefix and suffix parts.
fn split_pattern(t: &Template) -> Option<(Vec<Part>, Vec<Part>)> {
    let mut prefix = Vec::new();
    let mut suffix = Vec::new();
    let mut found = false;
    for p in &t.parts {
        match p {
            Part::Lit(s) if !found && s.contains("{i}") => {
                let (a, b) = s.split_once("{i}")?;
                if !a.is_empty() {
                    prefix.push(Part::Lit(a.to_string()));
                }
                if !b.is_empty() {
                    suffix.push(Part::Lit(b.to_string()));
                }
                found = true;
            }
            other if found => suffix.push(other.clone()),
            other => prefix.push(other.clone()),
        }
    }
    found.then_some((prefix, suffix))
}

/// The `i` of a param name `prefix` + decimal (no leading zeros, ≤ 65,535) + `suffix`.
fn pattern_index(name: &str, prefix: &str, suffix: &str) -> Option<i64> {
    let mid = name.strip_prefix(prefix)?.strip_suffix(suffix)?;
    if mid.is_empty() || mid.len() > 5 || !mid.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    if mid.len() > 1 && mid.starts_with('0') {
        return None;
    }
    let v: u64 = mid.parse().ok()?;
    (v <= MAX_RULE_INDEX).then_some(v as i64)
}

/// Matches `name` against an `ignore` pattern (§10.5): `*` matches any sequence.
pub fn ignore_matches(pattern: &str, name: &str) -> bool {
    let parts: Vec<&str> = pattern.split('*').collect();
    if parts.len() == 1 {
        return pattern == name;
    }
    let (first, rest) = (parts[0], &parts[1..]);
    let Some(mut tail) = name.strip_prefix(first) else {
        return false;
    };
    let last = rest[rest.len() - 1];
    for mid in &rest[..rest.len() - 1] {
        match tail.find(mid) {
            Some(pos) => tail = &tail[pos + mid.len()..],
            None => return false,
        }
    }
    tail.len() >= last.len() && tail.ends_with(last)
}

/// The data of a resolution, kept for the unmapped-tensor warnings across graphs.
#[derive(Debug, Default)]
pub(crate) struct Mapped {
    pub tensors: HashSet<String>,
}

fn eval_int(v: &NumberOrExpr<i64>, e: &EvalEnv<'_>) -> Result<i64, String> {
    match v {
        NumberOrExpr::Literal(x) => Ok(*x),
        NumberOrExpr::Expr(s) => match Template::parse(s, Shorthand::Off)
            .map_err(|e| e.message)?
            .eval(e)
        {
            Ok(Val::Int(x)) => Ok(x),
            Ok(other) => Err(format!("`{s}` is a {}, not an int", other.ty())),
            Err(err) => Err(err.message),
        },
    }
}

fn eval_float(v: &NumberOrExpr<f64>, e: &EvalEnv<'_>) -> Result<f64, String> {
    match v {
        NumberOrExpr::Literal(x) => Ok(*x),
        NumberOrExpr::Expr(s) => match Template::parse(s, Shorthand::Off)
            .map_err(|e| e.message)?
            .eval(e)
        {
            Ok(Val::Int(x)) => Ok(x as f64),
            Ok(Val::Float(x)) => Ok(x),
            Ok(other) => Err(format!("`{s}` is a {}, not a number", other.ty())),
            Err(err) => Err(err.message),
        },
    }
}

fn eval_ints(v: &IntsOrExpr, e: &EvalEnv<'_>) -> Result<Vec<i64>, String> {
    match v {
        IntsOrExpr::List(items) => items.iter().map(|x| eval_int(x, e)).collect(),
        IntsOrExpr::Expr(s) => match Template::parse(s, Shorthand::Off)
            .map_err(|e| e.message)?
            .eval(e)
        {
            Ok(Val::IntArr(a)) => Ok(a.to_vec()),
            Ok(other) => Err(format!("`{s}` is a {}, not an int[]", other.ty())),
            Err(err) => Err(err.message),
        },
    }
}

fn to_u64s(v: Vec<i64>, what: &str) -> Result<Vec<u64>, String> {
    v.into_iter()
        .map(|x| u64::try_from(x).map_err(|_| format!("{what} must not be negative ({x})")))
        .collect()
}

fn to_usize(x: i64, what: &str) -> Result<usize, String> {
    usize::try_from(x).map_err(|_| format!("{what} must not be negative ({x})"))
}

/// Evaluates a transform's fields (§10.3).
fn resolve_transform(t: &Transform, e: &EvalEnv<'_>) -> Result<ResolvedTransform, String> {
    Ok(match t {
        Transform::Split { dim, sizes, index } => ResolvedTransform::Split {
            dim: to_usize(eval_int(dim, e)?, "`dim`")?,
            sizes: to_u64s(eval_ints(sizes, e)?, "a size")?,
            index: to_usize(eval_int(index, e)?, "`index`")?,
        },
        Transform::Reshape { shape } => ResolvedTransform::Reshape {
            shape: to_u64s(eval_ints(shape, e)?, "a dim")?,
        },
        Transform::Transpose {} => ResolvedTransform::Transpose,
        Transform::Permute { dims } => ResolvedTransform::Permute {
            dims: eval_ints(dims, e)?
                .into_iter()
                .map(|d| to_usize(d, "a dim"))
                .collect::<Result<_, _>>()?,
        },
        Transform::Scale { factor } => {
            let f = eval_float(factor, e)?;
            let f32v = f as f32;
            if !f.is_finite() || !f32v.is_finite() || f32v == 0.0 {
                return Err(format!("`factor` {f} must be finite and non-zero in f32"));
            }
            ResolvedTransform::Scale { factor: f32v }
        }
        Transform::Add { value } => {
            let v = eval_float(value, e)?;
            let v32 = v as f32;
            if !v.is_finite() || !v32.is_finite() {
                return Err(format!("`value` {v} must be finite in f32"));
            }
            ResolvedTransform::Add { value: v32 }
        }
    })
}

/// Whether `t` is a view of a tensor of `shape` and `dtype` (§10.4).
fn is_view(t: &ResolvedTransform, shape: &[u64], dtype: StorageDtype) -> bool {
    let float = dtype.class() == WeightClass::Float;
    match t {
        ResolvedTransform::Split { dim: 0, .. } => shape.len() >= 2 || float,
        ResolvedTransform::Reshape { shape: new } => {
            float || (new.last() == shape.last() && !shape.is_empty())
        }
        _ => false,
    }
}

/// Bytes of a tensor of `shape` in `dtype`, `None` on overflow or a row that isn't whole blocks.
fn tensor_bytes(shape: &[u64], dtype: StorageDtype) -> Option<u64> {
    let (block, block_bytes) = dtype.block();
    let numel = shape.iter().try_fold(1u64, |a, &d| a.checked_mul(d))?;
    let last = *shape.last().unwrap_or(&1);
    if block > 1 && !last.is_multiple_of(block) {
        return None;
    }
    (numel / block).checked_mul(block_bytes)
}

/// Resolves one graph's weight map against the model (§10.6 steps 1–6). Errors go to `out` with
/// `graph` set (each failure of a step is reported). Returns the map if every param resolved.
#[allow(clippy::too_many_arguments)]
pub(crate) fn resolve(
    graph: &InstantiatedGraph,
    map: &WeightMap,
    hps: &Hyperparameters,
    source: &ModelSource,
    load: &LoadValues,
    mapped: &mut Mapped,
    out: &mut Diagnostics,
) -> Option<ResolvedWeightMap> {
    let gname = graph.name.as_str();
    let wp = ptr("/weights", gname);
    let errors_before = out.error_count();
    let err = |out: &mut Diagnostics, d: Diagnostic| out.push(d.with_graph(gname.to_string()));
    let declared: Vec<(&str, Vec<u64>)> = graph
        .graph
        .params
        .iter()
        .map(|p| {
            let shape = p
                .shape
                .iter()
                .map(|d| match d {
                    polypous_ir::model::Dim::Literal(x) => u64::try_from(*x).unwrap_or(0),
                    polypous_ir::model::Dim::Expr(_) => 0,
                })
                .collect();
            (p.name.as_str(), shape)
        })
        .collect();
    let declared_index: HashMap<&str, usize> = declared
        .iter()
        .enumerate()
        .map(|(i, (n, _))| (*n, i))
        .collect();

    // Step 1: rules → params.
    let mut rules = Vec::with_capacity(map.rules.len());
    for (k, rule) in map.rules.iter().enumerate() {
        let rp = ptr_i(&ptr(&wp, "rules"), k);
        let Ok(param) = Template::parse(&rule.param, Shorthand::Off) else {
            continue;
        };
        let pattern = split_pattern(&param);
        rules.push(Rule {
            rule,
            pointer: rp,
            param,
            pattern,
        });
    }
    // param index → (rule index, i)
    let mut owner: Vec<Option<(usize, Option<i64>)>> = vec![None; declared.len()];
    let base_env = env(hps, load, source, None);
    for (ri, r) in rules.iter().enumerate() {
        let candidates: Vec<(usize, Option<i64>)> = match &r.pattern {
            None => match r.param.eval_string(&base_env) {
                Ok(name) => declared_index
                    .get(name.as_str())
                    .map(|&d| vec![(d, None)])
                    .unwrap_or_default(),
                Err(e) => {
                    err(
                        out,
                        Diagnostic::load_error(e.code, ptr(&r.pointer, "param"), e.message),
                    );
                    continue;
                }
            },
            Some((pre, suf)) => {
                let (pre_s, suf_s) = match (
                    eval_parts(pre.clone(), &base_env),
                    eval_parts(suf.clone(), &base_env),
                ) {
                    (Ok(a), Ok(b)) => (a, b),
                    (Err(e), _) | (_, Err(e)) => {
                        err(
                            out,
                            Diagnostic::load_error(e.code, ptr(&r.pointer, "param"), e.message),
                        );
                        continue;
                    }
                };
                declared
                    .iter()
                    .enumerate()
                    .filter_map(|(d, (n, _))| {
                        pattern_index(n, &pre_s, &suf_s).map(|i| (d, Some(i)))
                    })
                    .collect()
            }
        };
        let when = r
            .rule
            .when
            .as_ref()
            .and_then(|w| crate::expr::parse(w).ok().map(|e| (e, w.clone())));
        let mut matched_any = false;
        let mut when_true_any = r.rule.when.is_none();
        if candidates.is_empty() && r.pattern.is_none() {
            // A rule for one param: its `when` decides whether a missing param is an error.
            if let Some((e, src)) = &when {
                match crate::expr::eval(e, src, &base_env) {
                    Ok(Val::Bool(b)) => when_true_any = b,
                    Ok(_) => {}
                    Err(x) => {
                        err(
                            out,
                            Diagnostic::load_error(x.code, ptr(&r.pointer, "when"), x.message),
                        );
                        continue;
                    }
                }
            }
        }
        for (d, i) in candidates {
            if let Some((e, src)) = &when {
                let ev = env(hps, load, source, i);
                match crate::expr::eval(e, src, &ev) {
                    Ok(Val::Bool(true)) => when_true_any = true,
                    Ok(_) => continue,
                    Err(x) => {
                        err(
                            out,
                            Diagnostic::load_error(x.code, ptr(&r.pointer, "when"), x.message),
                        );
                        continue;
                    }
                }
            }
            matched_any = true;
            match owner[d] {
                Some((other, _)) => err(
                    out,
                    Diagnostic::error(
                        Code::AmbiguousParam,
                        r.pointer.clone(),
                        format!(
                            "the param `{}` is mapped by two rules: {} and {}",
                            declared[d].0, rules[other].pointer, r.pointer
                        ),
                    )
                    .with_tensor(declared[d].0.to_string()),
                ),
                None => owner[d] = Some((ri, i)),
            }
        }
        if !matched_any && when_true_any {
            err(
                out,
                Diagnostic::error(
                    Code::UnmatchedRule,
                    r.pointer.clone(),
                    format!(
                        "the rule for `{}` maps no declared param of the graph `{gname}`",
                        r.rule.param
                    ),
                ),
            );
        }
    }
    if out.error_count() > errors_before {
        return None;
    }

    // Steps 2–6, per param.
    let kind = source.kind();
    let mut entries = Vec::with_capacity(declared.len());
    for (d, (pname, declared_shape)) in declared.iter().enumerate() {
        let Some((ri, i)) = owner[d] else {
            err(
                out,
                Diagnostic::load_error(
                    Code::UnmappedParam,
                    wp.clone(),
                    format!("no weight rule maps the param `{pname}`"),
                )
                .with_tensor(pname.to_string()),
            );
            continue;
        };
        let r = &rules[ri];
        let (name_tpl, transforms, field) = match kind {
            SourceKind::Gguf => (&r.rule.gguf, &r.rule.gguf_transform, "gguf"),
            SourceKind::Hf => (&r.rule.hf, &r.rule.hf_transform, "hf"),
        };
        let Some(name_tpl) = name_tpl else {
            err(
                out,
                Diagnostic::load_error(
                    Code::MissingSourceRule,
                    r.pointer.clone(),
                    format!(
                        "the rule for `{pname}` has no `{field}` name for this `{field}` model"
                    ),
                )
                .with_tensor(pname.to_string()),
            );
            continue;
        };
        let ev = env(hps, load, source, i);
        let tname = match Template::parse(name_tpl, Shorthand::On)
            .map_err(|e| (e.code, e.message))
            .and_then(|t| t.eval_string(&ev).map_err(|e| (e.code, e.message)))
        {
            Ok(n) => n,
            Err((code, message)) => {
                err(
                    out,
                    Diagnostic::load_error(code, ptr(&r.pointer, field), message),
                );
                continue;
            }
        };
        // Step 3.
        let Some(t) = source.tensor(&tname) else {
            err(
                out,
                Diagnostic::load_error(
                    Code::MissingTensor,
                    ptr(&r.pointer, field),
                    format!(
                        "the param `{pname}` needs the tensor `{tname}`, which {} doesn't have",
                        source.path().display()
                    ),
                )
                .with_tensor(tname.clone()),
            );
            continue;
        };
        mapped.tensors.insert(tname.clone());
        // Step 4.
        let class = t.storage.class();
        if matches!(class, WeightClass::Unsupported | WeightClass::NonFloat) {
            err(
                out,
                Diagnostic::load_error(
                    Code::UnsupportedWeightDtype,
                    ptr(&r.pointer, field),
                    format!(
                        "the tensor `{tname}` (param `{pname}`) is stored as {}, which can't be loaded as a weight",
                        t.storage
                    ),
                )
                .with_tensor(tname.clone()),
            );
            continue;
        }
        // Step 5.
        let tp = ptr(&r.pointer, &format!("{field}_transform"));
        let mut resolved = Vec::new();
        let mut failed = false;
        for (k, tr) in transforms.iter().flatten().enumerate() {
            match resolve_transform(tr, &ev) {
                Ok(x) => resolved.push(x),
                Err(m) => {
                    err(
                        out,
                        Diagnostic::load_error(Code::InvalidTransform, ptr_i(&tp, k), m)
                            .with_tensor(tname.clone()),
                    );
                    failed = true;
                }
            }
        }
        if failed {
            continue;
        }
        match fold(t, &resolved) {
            Err((k, m)) => err(
                out,
                Diagnostic::load_error(
                    Code::InvalidTransform,
                    ptr_i(&tp, k),
                    format!(
                        "the rule for `{pname}`, transform {k} ({}): {m}",
                        resolved[k].describe()
                    ),
                )
                .with_tensor(tname.clone()),
            ),
            Ok(entry) => {
                // Step 6.
                let final_shape = resolved
                    .iter()
                    .skip(resolved.len() - entry.host_transform.len())
                    .try_fold(entry.shape.clone(), |s, tr| tr.output_shape(&s))
                    .unwrap_or_default();
                if &final_shape != declared_shape {
                    let ts: Vec<String> =
                        resolved.iter().map(ResolvedTransform::describe).collect();
                    err(
                        out,
                        Diagnostic::load_error(
                            Code::WeightShapeMismatch,
                            r.pointer.clone(),
                            format!(
                                "the param `{pname}` is declared {declared_shape:?}; the tensor `{tname}` is {:?}{}",
                                t.shape,
                                if ts.is_empty() {
                                    String::new()
                                } else {
                                    format!(", {final_shape:?} after {}", ts.join(", "))
                                }
                            ),
                        )
                        .with_tensor(tname.clone()),
                    );
                    continue;
                }
                let (block, _) = t.storage.block();
                if entry.host_transform.is_empty()
                    && block > 1
                    && final_shape.last().is_none_or(|l| l % block != 0)
                {
                    err(
                        out,
                        Diagnostic::load_error(
                            Code::WeightShapeMismatch,
                            r.pointer.clone(),
                            format!(
                                "the tensor `{tname}` is {}, whose rows must be whole blocks of {block}; its row length is {}",
                                t.storage,
                                final_shape.last().copied().unwrap_or(0)
                            ),
                        )
                        .with_tensor(tname.clone()),
                    );
                    continue;
                }
                if !entry.host_transform.is_empty() && t.storage.is_quantized() {
                    let numel: u64 = entry.shape.iter().product();
                    let extra = numel.saturating_mul(4).saturating_sub(entry.bytes());
                    out.push(
                        Diagnostic::warning(
                            Code::DequantizedWeight,
                            r.pointer.clone(),
                            format!(
                                "the {} tensor `{tname}` (param `{pname}`) has a host transform and is dequantized when loading: {extra} more bytes",
                                t.storage
                            ),
                        )
                        .with_graph(gname.to_string())
                        .with_tensor(tname.clone()),
                    );
                }
                entries.push(ResolvedEntry {
                    param: pname.to_string(),
                    ..entry
                });
            }
        }
    }
    (out.error_count() == errors_before).then(|| ResolvedWeightMap {
        graph: gname.to_string(),
        entries,
    })
}

/// Folds the leading views into the entry's shape and byte range (§10.4) and checks every
/// transform's shape rule. `Err((transform index, why))`.
fn fold(
    t: &SourceTensor,
    transforms: &[ResolvedTransform],
) -> Result<ResolvedEntry, (usize, String)> {
    let mut shape = t.shape.clone();
    let mut range = t.byte_range.clone();
    let mut host_from = transforms.len();
    for (k, tr) in transforms.iter().enumerate() {
        let next = tr.output_shape(&shape).map_err(|m| (k, m))?;
        if host_from == transforms.len() && is_view(tr, &shape, t.storage) {
            if let ResolvedTransform::Split { sizes, index, .. } = tr {
                let row_bytes = tensor_bytes(&shape[1.min(shape.len())..], t.storage)
                    .filter(|_| shape.len() >= 2)
                    .or_else(|| tensor_bytes(&[1], t.storage))
                    .ok_or_else(|| (k, "the rows aren't whole blocks".to_string()))?;
                let before: u64 = sizes[..*index].iter().sum();
                let start = range
                    .start
                    .checked_add(
                        before
                            .checked_mul(row_bytes)
                            .ok_or((k, "overflow".to_string()))?,
                    )
                    .ok_or((k, "overflow".to_string()))?;
                let len = sizes[*index]
                    .checked_mul(row_bytes)
                    .ok_or((k, "overflow".to_string()))?;
                range = start..start.checked_add(len).ok_or((k, "overflow".to_string()))?;
            }
            shape = next;
        } else {
            if host_from == transforms.len() {
                host_from = k;
            }
            // Later transforms are checked on the running shape.
            let mut s = next;
            for (k2, tr2) in transforms.iter().enumerate().skip(k + 1) {
                s = tr2.output_shape(&s).map_err(|m| (k2, m))?;
            }
            break;
        }
    }
    Ok(ResolvedEntry {
        param: String::new(),
        file: t.file.clone(),
        tensor: t.name.clone(),
        storage_dtype: t.storage,
        shape,
        byte_range: range,
        host_transform: transforms[host_from..].to_vec(),
    })
}

/// The unmapped-tensor warnings (§10.5): tensors no rule mapped and no pattern ignores, at most
/// 20 by name, then a count.
pub(crate) fn unmapped_tensors(
    maps: &[(&str, &WeightMap)],
    source: &ModelSource,
    mapped: &Mapped,
    out: &mut Diagnostics,
) -> usize {
    let patterns: Vec<&String> = maps
        .iter()
        .flat_map(|(_, m)| {
            let ig = m.ignore.as_ref();
            match source.kind() {
                SourceKind::Gguf => ig.and_then(|i| i.gguf.as_ref()),
                SourceKind::Hf => ig.and_then(|i| i.hf.as_ref()),
            }
            .into_iter()
            .flatten()
        })
        .collect();
    let unmapped: Vec<&SourceTensor> = source
        .tensors()
        .iter()
        .filter(|t| {
            !mapped.tensors.contains(&t.name)
                && !patterns.iter().any(|p| ignore_matches(p, &t.name))
        })
        .collect();
    for t in unmapped.iter().take(MAX_UNMAPPED_NAMED) {
        out.push(
            Diagnostic::warning(
                Code::UnmappedTensor,
                "/weights",
                format!(
                    "the tensor `{}` is not mapped by any rule and not ignored; it is not loaded",
                    t.name
                ),
            )
            .with_tensor(t.name.clone()),
        );
    }
    if unmapped.len() > MAX_UNMAPPED_NAMED {
        out.push(Diagnostic::warning(
            Code::UnmappedTensor,
            "/weights",
            format!(
                "and {} more unmapped tensors",
                unmapped.len() - MAX_UNMAPPED_NAMED
            ),
        ));
    }
    unmapped.len()
}

/// The start of [`apply_host_transform`]'s error when an output buffer can't be reserved, so a
/// caller can tell an allocation failure (`OutOfMemory`, runtime.md §5) from a transform that
/// doesn't fit the tensor.
pub const HOST_TRANSFORM_ALLOCATION_FAILED: &str = "could not allocate";

/// A zero-filled or empty `f32` buffer of `len` values, reserved fallibly.
fn reserve_f32(len: u64, what: &str) -> Result<Vec<f32>, String> {
    let fail = || {
        format!("{HOST_TRANSFORM_ALLOCATION_FAILED} {len} f32 values for the output of `{what}`")
    };
    let len = usize::try_from(len).map_err(|_| fail())?;
    let mut out = Vec::new();
    out.try_reserve_exact(len).map_err(|_| fail())?;
    Ok(out)
}

/// Applies a host transform (§10.3, §10.4) to `f32` values of `shape` (row-major). Pure; the
/// runtime calls it after dequantizing or widening the entry's tensor.
///
/// # Errors
///
/// A transform whose shape rule the input doesn't meet, or values whose count doesn't match the
/// shape; an output buffer that can't be reserved (the message starts with
/// [`HOST_TRANSFORM_ALLOCATION_FAILED`]).
pub fn apply_host_transform(
    transforms: &[ResolvedTransform],
    mut values: Vec<f32>,
    mut shape: Vec<u64>,
) -> Result<(Vec<f32>, Vec<u64>), String> {
    let count = |s: &[u64]| s.iter().try_fold(1u64, |a, &d| a.checked_mul(d));
    if count(&shape) != Some(values.len() as u64) {
        return Err(format!(
            "{} values don't fill the shape {shape:?}",
            values.len()
        ));
    }
    for t in transforms {
        let next = t.output_shape(&shape)?;
        values = match t {
            ResolvedTransform::Scale { factor } => {
                values.iter_mut().for_each(|x| *x *= *factor);
                values
            }
            ResolvedTransform::Add { value } => {
                values.iter_mut().for_each(|x| *x += *value);
                values
            }
            ResolvedTransform::Reshape { .. } => values,
            ResolvedTransform::Split { dim, sizes, index } => {
                let outer: u64 = shape[..*dim].iter().product();
                let inner: u64 = shape[dim + 1..].iter().product();
                let before: u64 = sizes[..*index].iter().sum();
                let take = sizes[*index];
                let mut out = reserve_f32(outer * take * inner, "split")?;
                for o in 0..outer {
                    let base = (o * shape[*dim] + before) * inner;
                    out.extend_from_slice(&values[base as usize..(base + take * inner) as usize]);
                }
                out
            }
            ResolvedTransform::Transpose => {
                let (r, c) = (shape[0] as usize, shape[1] as usize);
                let mut out = reserve_f32(values.len() as u64, "transpose")?;
                out.resize(values.len(), 0.0);
                for i in 0..r {
                    for j in 0..c {
                        out[j * r + i] = values[i * c + j];
                    }
                }
                out
            }
            ResolvedTransform::Permute { dims } => {
                let rank = shape.len();
                let in_strides: Vec<u64> =
                    (0..rank).map(|d| shape[d + 1..].iter().product()).collect();
                let total = values.len();
                let mut out = reserve_f32(total as u64, "permute")?;
                let mut idx = vec![0u64; rank];
                for _ in 0..total {
                    let src: u64 = (0..rank).map(|k| idx[k] * in_strides[dims[k]]).sum();
                    out.push(values[src as usize]);
                    for k in (0..rank).rev() {
                        idx[k] += 1;
                        if idx[k] < next[k] {
                            break;
                        }
                        idx[k] = 0;
                    }
                }
                out
            }
        };
        shape = next;
    }
    Ok((values, shape))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Output buffers are reserved fallibly: a reservation that can't succeed is an error that
    /// starts with `HOST_TRANSFORM_ALLOCATION_FAILED`, not an abort.
    #[test]
    fn host_transform_buffers_are_reserved_fallibly() {
        let err = reserve_f32(u64::MAX, "split").unwrap_err();
        assert!(err.starts_with(HOST_TRANSFORM_ALLOCATION_FAILED), "{err}");
        let err = reserve_f32((isize::MAX as u64) / 2, "transpose").unwrap_err();
        assert!(err.starts_with(HOST_TRANSFORM_ALLOCATION_FAILED), "{err}");
        assert_eq!(reserve_f32(3, "permute").unwrap().capacity(), 3);
        // The transforms still give the same values.
        let (v, s) = apply_host_transform(
            &[ResolvedTransform::Transpose],
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            vec![2, 3],
        )
        .unwrap();
        assert_eq!((v, s), (vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0], vec![3, 2]));
    }

    #[test]
    fn ignore_patterns() {
        assert!(ignore_matches(
            "model.layers.*.self_attn.rotary_emb.inv_freq",
            "model.layers.12.self_attn.rotary_emb.inv_freq"
        ));
        assert!(!ignore_matches(
            "model.layers.*.inv_freq",
            "model.layers.1.x"
        ));
        assert!(ignore_matches("*", ""));
        assert!(ignore_matches("a*", "a"));
        assert!(ignore_matches("*b", "ab"));
        assert!(!ignore_matches("a*a", "a"));
        assert!(ignore_matches("a*b*c", "a.b.x.c"));
        assert!(ignore_matches("exact", "exact"));
        assert!(!ignore_matches("exact", "exactly"));
    }

    #[test]
    fn pattern_indices() {
        assert_eq!(pattern_index("layers.12.w", "layers.", ".w"), Some(12));
        assert_eq!(pattern_index("layers.012.w", "layers.", ".w"), None);
        assert_eq!(pattern_index("layers.0.w", "layers.", ".w"), Some(0));
        assert_eq!(
            pattern_index("layers.65535.w", "layers.", ".w"),
            Some(65535)
        );
        assert_eq!(pattern_index("layers.65536.w", "layers.", ".w"), None);
        assert_eq!(pattern_index("layers..w", "layers.", ".w"), None);
        assert_eq!(pattern_index("layers.-1.w", "layers.", ".w"), None);
    }

    fn t(shape: &[u64], storage: StorageDtype, start: u64) -> SourceTensor {
        let bytes = tensor_bytes(shape, storage).unwrap();
        SourceTensor {
            name: "w".into(),
            storage,
            shape: shape.to_vec(),
            file: "f".into(),
            byte_range: start..start + bytes,
        }
    }

    #[test]
    fn leading_views_fold_into_the_byte_range() {
        use polypous_formats::gguf::GgmlType;
        // A fused qkv in Q4_K: [3 * 256, 512], rows of 512 / 256 * 144 = 288 bytes.
        let q4k = StorageDtype::Ggml(GgmlType::Q4_K);
        let tensor = t(&[768, 512], q4k, 1000);
        let split = ResolvedTransform::Split {
            dim: 0,
            sizes: vec![256, 256, 256],
            index: 1,
        };
        let e = fold(&tensor, std::slice::from_ref(&split)).unwrap();
        assert_eq!(e.shape, vec![256, 512]);
        assert_eq!(e.byte_range, 1000 + 256 * 288..1000 + 512 * 288);
        assert!(e.host_transform.is_empty());
        // A reshape that keeps the last dim is a view; a transpose is not, and what follows it
        // is a host transform even if it is a view.
        let rs = ResolvedTransform::Reshape {
            shape: vec![2, 128, 512],
        };
        let e = fold(
            &tensor,
            &[split.clone(), rs.clone(), ResolvedTransform::Transpose],
        );
        assert!(e.is_err(), "transpose of rank 3");
        let e = fold(
            &tensor,
            &[split.clone(), ResolvedTransform::Transpose, split.clone()],
        );
        assert!(e.is_err(), "the second split doesn't fit [512, 256]");
        let e = fold(&tensor, &[split.clone(), ResolvedTransform::Transpose]).unwrap();
        assert_eq!(e.host_transform, vec![ResolvedTransform::Transpose]);
        assert_eq!(e.shape, vec![256, 512]);
        // A split of a rank-1 quantized tensor is a host transform; of a float one a view.
        let q1 = t(&[512], q4k, 0);
        let s1 = ResolvedTransform::Split {
            dim: 0,
            sizes: vec![256, 256],
            index: 0,
        };
        assert_eq!(
            fold(&q1, std::slice::from_ref(&s1))
                .unwrap()
                .host_transform
                .len(),
            1
        );
        let f1 = t(&[6], StorageDtype::F32, 8);
        let s2 = ResolvedTransform::Split {
            dim: 0,
            sizes: vec![2, 4],
            index: 1,
        };
        let e = fold(&f1, &[s2]).unwrap();
        assert!(e.host_transform.is_empty());
        assert_eq!(e.byte_range, 16..32);
        // Shape errors name the transform.
        let bad = ResolvedTransform::Split {
            dim: 0,
            sizes: vec![100],
            index: 0,
        };
        assert_eq!(fold(&tensor, &[bad]).unwrap_err().0, 0);
    }

    #[test]
    fn host_transforms_compute_like_torch() {
        let v: Vec<f32> = (0..6).map(|x| x as f32).collect();
        // transpose of [[0,1,2],[3,4,5]]
        let (r, s) =
            apply_host_transform(&[ResolvedTransform::Transpose], v.clone(), vec![2, 3]).unwrap();
        assert_eq!(s, vec![3, 2]);
        assert_eq!(r, vec![0.0, 3.0, 1.0, 4.0, 2.0, 5.0]);
        // split along dim 1
        let (r, s) = apply_host_transform(
            &[ResolvedTransform::Split {
                dim: 1,
                sizes: vec![1, 2],
                index: 1,
            }],
            v.clone(),
            vec![2, 3],
        )
        .unwrap();
        assert_eq!(s, vec![2, 2]);
        assert_eq!(r, vec![1.0, 2.0, 4.0, 5.0]);
        // permute of [1, 2, 3] by (2, 0, 1)
        let (r, s) = apply_host_transform(
            &[ResolvedTransform::Permute {
                dims: vec![2, 0, 1],
            }],
            v.clone(),
            vec![1, 2, 3],
        )
        .unwrap();
        assert_eq!(s, vec![3, 1, 2]);
        assert_eq!(r, vec![0.0, 3.0, 1.0, 4.0, 2.0, 5.0]);
        // A weight offset `1 + w`, and scale, in f32.
        let (r, _) = apply_host_transform(
            &[
                ResolvedTransform::Add { value: 1.0 },
                ResolvedTransform::Scale { factor: 0.5 },
            ],
            vec![1.0, -1.0],
            vec![2],
        )
        .unwrap();
        assert_eq!(r, vec![1.0, 0.0]);
        assert!(apply_host_transform(&[], vec![1.0], vec![2]).is_err());
    }
}
