//! Static validation of a parsed definition, without a model (`docs/specs/polyp-format.md` §4,
//! §5.3, §7–§11, §13 "without `--weights`"): ids and versions, `requires`, every expression and
//! template string (syntax, names, types), hyperparameter entries and cycles, graph template
//! fields, weight rules and the pipeline section.
//!
//! The result is a [`Compiled`] definition: the parsed expressions and the hyperparameters'
//! evaluation order, which model checks and loading use.

use std::collections::HashMap;

use polypous_ir::json::{Number, Value};

use crate::diag::{Code, Diagnostic, Diagnostics};
use crate::expr::{self, Expr, ExprError, Func, Scope, Type, Val};
use crate::json::{self, ptr, ptr_i};
use crate::limits::*;
use crate::model::*;
use crate::template::{Part, Shorthand, Template};
use crate::version::{Version, VersionReq};

/// A bare expression with its source and pointer.
#[derive(Debug, Clone)]
pub(crate) struct Bare {
    pub expr: Expr,
    pub src: String,
    pub pointer: String,
}

/// A template string with its pointer.
#[derive(Debug, Clone)]
pub(crate) struct Tpl {
    pub template: Template,
    pub pointer: String,
}

/// A hyperparameter's `default`.
#[derive(Debug, Clone)]
pub(crate) enum DefaultValue {
    Literal(Val),
    Template(Tpl),
}

/// A checked hyperparameter.
#[derive(Debug, Clone)]
pub(crate) struct Hp {
    pub name: String,
    pub pointer: String,
    pub ty: Type,
    /// `from` keys per source kind: `[gguf, hf]`; `None` if `from` has no entry for the kind.
    pub from: Option<[Option<Vec<Tpl>>; 2]>,
    pub default: Option<DefaultValue>,
    pub expr: Option<Bare>,
}

/// A checked `checks` entry.
#[derive(Debug, Clone)]
pub(crate) struct CheckEntry {
    pub expr: Bare,
    pub message: Tpl,
}

/// The compiled parts of a valid definition.
#[derive(Debug, Clone)]
pub(crate) struct Compiled {
    pub hps: Vec<Hp>,
    /// Hyperparameter indices in evaluation order (§8.4).
    pub order: Vec<usize>,
    pub checks: Vec<CheckEntry>,
}

pub(crate) fn hp_type_of(t: HyperparameterType) -> Type {
    match t {
        HyperparameterType::Int => Type::Int,
        HyperparameterType::Float => Type::Float,
        HyperparameterType::Bool => Type::Bool,
        HyperparameterType::String => Type::Str,
        HyperparameterType::IntArray => Type::IntArr,
        HyperparameterType::FloatArray => Type::FloatArr,
    }
}

/// The version of this Polypous that `requires.polypous` is checked against (§4.3).
pub const POLYPOUS_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Built-in chat template names (pipelines.md §2.4).
pub const BUILTIN_CHAT_TEMPLATES: &[&str] = &["llama3", "chatml", "mistral", "gemma", "phi3"];

/// Whether `id` is a valid id (§4.1).
pub fn is_valid_id(id: &str) -> bool {
    if id.len() < 3 || id.len() > 128 {
        return false;
    }
    let segments: Vec<&str> = id.split('.').collect();
    segments.len() >= 2
        && segments.iter().all(|s| {
            let b = s.as_bytes();
            !b.is_empty()
                && (b[0].is_ascii_lowercase() || b[0].is_ascii_digit())
                && b.iter().all(|c| {
                    c.is_ascii_lowercase() || c.is_ascii_digit() || *c == b'_' || *c == b'-'
                })
        })
}

/// Whether `name` is a valid hyperparameter name (§5.6).
pub fn is_valid_hp_name(name: &str) -> bool {
    let b = name.as_bytes();
    !b.is_empty()
        && b.len() <= 64
        && (b[0].is_ascii_lowercase() || b[0] == b'_')
        && b.iter()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || *c == b'_')
        && !matches!(name, "true" | "false" | "i")
        && !Func::NAMES.contains(&name)
}

fn expr_diag(pointer: &str, err: ExprError) -> Diagnostic {
    Diagnostic::error(err.code, pointer, err.message)
}

/// Static validation (§13 without a model). Returns the compiled definition if there are no
/// errors.
pub(crate) fn check(
    def: &Definition,
    polypous_version: &str,
    out: &mut Diagnostics,
) -> Option<Compiled> {
    let before = out.error_count();
    check_header(def, polypous_version, out);
    let hps = check_hyperparameters(def, out);
    let types: HashMap<String, Type> = hps.iter().map(|h| (h.name.clone(), h.ty)).collect();
    let names = |n: &str| types.get(n).copied();
    let scope = Scope {
        names: &names,
        has_i: false,
    };
    let order = order_hyperparameters(&hps, out);
    let checks = check_checks(def, &scope, out);
    for (name, graph) in def.graphs.iter() {
        check_graph_template(def, name, &graph.0, &names, out);
    }
    check_weights(def, &names, out);
    check_pipeline(def, &scope, out);
    if out.error_count() > before {
        return None;
    }
    Some(Compiled {
        hps,
        order: order?,
        checks,
    })
}

fn check_header(def: &Definition, polypous_version: &str, out: &mut Diagnostics) {
    if !is_valid_id(&def.id) {
        out.error(
            Code::InvalidId,
            "/id",
            format!(
                "`{}` is not a valid id: 3–128 bytes, two or more segments of `[a-z0-9][a-z0-9_-]*` joined by `.`",
                def.id
            ),
        );
    }
    if let Err(e) = Version::parse(&def.version) {
        out.error(
            Code::InvalidVersion,
            "/version",
            format!("`{}` is not a semantic version: {e}", def.version),
        );
    }
    match VersionReq::parse(&def.requires.polypous) {
        Err(e) => out.error(
            Code::InvalidVersionReq,
            "/requires/polypous",
            format!(
                "`{}` is not a version requirement: {e}",
                def.requires.polypous
            ),
        ),
        Ok(req) => {
            let this = Version::parse(polypous_version).map(|v| v.release());
            match this {
                Ok(v) if req.matches(&v) => {}
                _ => out.error(
                    Code::UnsupportedPolypousVersion,
                    "/requires/polypous",
                    format!(
                        "the definition needs Polypous {}; this is Polypous {polypous_version}",
                        def.requires.polypous
                    ),
                ),
            }
        }
    }
    for (name, version) in def.requires.opsets.iter() {
        let supported = polypous_ir::catalog::SUPPORTED_OPSETS
            .iter()
            .any(|(n, v)| *n == name && *v == *version);
        if !supported {
            let known: Vec<String> = polypous_ir::catalog::SUPPORTED_OPSETS
                .iter()
                .map(|(n, v)| format!("{n} {v}"))
                .collect();
            out.error(
                Code::UnsupportedOpset,
                ptr("/requires/opsets", name),
                format!(
                    "opset `{name}` version {version} is not supported (this Polypous has {})",
                    known.join(", ")
                ),
            );
        }
    }
}

fn check_hyperparameters(def: &Definition, out: &mut Diagnostics) -> Vec<Hp> {
    // Types first: expressions may refer to hyperparameters listed later.
    let mut types: HashMap<String, Type> = HashMap::new();
    for (name, hp) in def.hyperparameters.iter() {
        if is_valid_hp_name(name) {
            types.insert(name.to_string(), hp_type_of(hp.ty));
        }
    }
    let names = |n: &str| types.get(n).copied();
    let scope = Scope {
        names: &names,
        has_i: false,
    };
    let mut result = Vec::new();
    for (name, hp) in def.hyperparameters.iter() {
        let p = ptr("/hyperparameters", name);
        if !is_valid_hp_name(name) {
            out.error(
                Code::InvalidHyperparameter,
                p.clone(),
                format!(
                    "`{name}` is not a valid name: 1–64 bytes of `[a-z_][a-z0-9_]*`, not `true`, `false`, `i` or a function name"
                ),
            );
            continue;
        }
        let ty = hp_type_of(hp.ty);
        let mut ok = true;
        match (&hp.from, &hp.expr) {
            (Some(_), Some(_)) => {
                out.error(
                    Code::InvalidHyperparameter,
                    p.clone(),
                    "an entry has either `from` or `expr`, not both",
                );
                ok = false;
            }
            (None, None) => {
                out.error(
                    Code::InvalidHyperparameter,
                    p.clone(),
                    "an entry needs `from` or `expr`",
                );
                ok = false;
            }
            _ => {}
        }
        if hp.default.is_some() && hp.from.is_none() {
            out.error(
                Code::InvalidHyperparameter,
                ptr(&p, "default"),
                "`default` is only allowed with `from`",
            );
            ok = false;
        }
        let mut from = None;
        if let Some(f) = &hp.from {
            let mut per_source: [Option<Vec<Tpl>>; 2] = [None, None];
            for (slot, kind, keys) in [(0, "gguf", &f.gguf), (1, "hf", &f.hf)] {
                let Some(keys) = keys else { continue };
                let kp = ptr(&ptr(&p, "from"), kind);
                let list: Vec<(String, String)> = match keys {
                    KeyList::One(k) => vec![(k.clone(), kp.clone())],
                    KeyList::Many(ks) => ks
                        .iter()
                        .enumerate()
                        .map(|(i, k)| (k.clone(), ptr_i(&kp, i)))
                        .collect(),
                };
                let mut tpls = Vec::new();
                for (k, kp) in list {
                    match check_template(&k, &kp, Shorthand::Off, &scope, out) {
                        Some((t, Type::Str)) => tpls.push(Tpl {
                            template: t,
                            pointer: kp,
                        }),
                        Some((_, other)) => {
                            out.error(
                                Code::TypeMismatch,
                                kp,
                                format!("a key must be a string, not {other}"),
                            );
                            ok = false;
                        }
                        None => ok = false,
                    }
                }
                per_source[slot] = Some(tpls);
            }
            from = Some(per_source);
        }
        let mut default = None;
        if let Some(AnyValue(v)) = &hp.default {
            let dp = ptr(&p, "default");
            match v {
                Value::String(s) => match check_template(s, &dp, Shorthand::Off, &scope, out) {
                    Some((t, got)) => {
                        if got.converts_to(ty) {
                            default = Some(DefaultValue::Template(Tpl {
                                template: t,
                                pointer: dp,
                            }));
                        } else {
                            out.error(
                                Code::TypeMismatch,
                                dp,
                                format!("the default is a {got}, the hyperparameter a {ty}"),
                            );
                            ok = false;
                        }
                    }
                    None => ok = false,
                },
                other => match literal_value(other, ty) {
                    Some(val) => default = Some(DefaultValue::Literal(val)),
                    None => {
                        out.error(
                            Code::InvalidHyperparameter,
                            dp,
                            format!("a literal default must be a {ty}"),
                        );
                        ok = false;
                    }
                },
            }
        }
        let mut expr = None;
        if let Some(src) = &hp.expr {
            let ep = ptr(&p, "expr");
            match check_bare(src, &ep, &scope, out) {
                Some((bare, got)) if got.converts_to(ty) => expr = Some(bare),
                Some((_, got)) => {
                    out.error(
                        Code::TypeMismatch,
                        ep,
                        format!("the expression is a {got}, the hyperparameter a {ty}"),
                    );
                    ok = false;
                }
                None => ok = false,
            }
        }
        if ok {
            result.push(Hp {
                name: name.to_string(),
                pointer: p,
                ty,
                from,
                default,
                expr,
            });
        } else {
            // Keep a placeholder so names and types still resolve for the rest of the checks.
            result.push(Hp {
                name: name.to_string(),
                pointer: p,
                ty,
                from: None,
                default: None,
                expr: None,
            });
        }
    }
    result
}

/// A literal JSON value of type `ty` (an integer for a `float` is converted, §8.1).
fn literal_value(v: &Value, ty: Type) -> Option<Val> {
    let int = |n: &Number| n.as_i64().filter(|_| n.is_integer());
    match (v, ty) {
        (Value::Bool(b), Type::Bool) => Some(Val::Bool(*b)),
        (Value::Number(n), Type::Int) => int(n).map(Val::Int),
        (Value::Number(n), Type::Float) => match n {
            Number::Float(x) => Some(Val::Float(*x)),
            _ => int(n).map(|x| Val::Float(expr::int_to_float(x))),
        },
        (Value::Array(items), Type::IntArr | Type::FloatArr) => {
            if items.len() > MAX_ARRAY_ELEMENTS {
                return None;
            }
            let mut ints = Vec::new();
            let mut floats = Vec::new();
            for item in items {
                let Value::Number(n) = item else { return None };
                if ty == Type::IntArr {
                    ints.push(int(n)?);
                } else {
                    floats.push(match n {
                        Number::Float(x) => *x,
                        _ => expr::int_to_float(int(n)?),
                    });
                }
            }
            Some(if ty == Type::IntArr {
                Val::IntArr(ints.into())
            } else {
                Val::FloatArr(floats.into())
            })
        }
        _ => None,
    }
}

/// Parses and type-checks a bare expression; reports errors at `pointer`.
pub(crate) fn check_bare(
    src: &str,
    pointer: &str,
    scope: &Scope<'_>,
    out: &mut Diagnostics,
) -> Option<(Bare, Type)> {
    let e = match expr::parse(src) {
        Ok(e) => e,
        Err(err) => {
            out.push(expr_diag(pointer, err));
            return None;
        }
    };
    match expr::check(&e, src, scope) {
        Ok(t) => Some((
            Bare {
                expr: e,
                src: src.to_string(),
                pointer: pointer.to_string(),
            },
            t,
        )),
        Err(err) => {
            out.push(expr_diag(pointer, err));
            None
        }
    }
}

/// Parses and type-checks a template string; reports errors at `pointer`.
pub(crate) fn check_template(
    s: &str,
    pointer: &str,
    shorthand: Shorthand,
    scope: &Scope<'_>,
    out: &mut Diagnostics,
) -> Option<(Template, Type)> {
    if s.len() > MAX_TEMPLATE_BYTES {
        out.error(
            Code::StringTooLong,
            pointer,
            format!(
                "a template string of {} bytes is longer than {MAX_TEMPLATE_BYTES}",
                s.len()
            ),
        );
        return None;
    }
    let t = match Template::parse(s, shorthand) {
        Ok(t) => t,
        Err(err) => {
            out.push(expr_diag(pointer, err));
            return None;
        }
    };
    match t.check(scope) {
        Ok(ty) => Some((t, ty)),
        Err(err) => {
            out.push(expr_diag(pointer, err));
            None
        }
    }
}

/// Dependencies of each hyperparameter (§8.4) and a topological order, ties in file order. A
/// cycle is reported once, with its names in order.
fn order_hyperparameters(hps: &[Hp], out: &mut Diagnostics) -> Option<Vec<usize>> {
    let index: HashMap<&str, usize> = hps
        .iter()
        .enumerate()
        .map(|(i, h)| (h.name.as_str(), i))
        .collect();
    let deps: Vec<Vec<usize>> = hps
        .iter()
        .map(|h| {
            let mut names = Vec::new();
            if let Some(e) = &h.expr {
                expr::names(&e.expr, &mut names);
            }
            if let Some(from) = &h.from {
                for tpls in from.iter().flatten() {
                    for t in tpls {
                        t.template.names(&mut names);
                    }
                }
            }
            if let Some(DefaultValue::Template(t)) = &h.default {
                t.template.names(&mut names);
            }
            let mut d: Vec<usize> = names
                .iter()
                .filter_map(|n| index.get(n.as_str()).copied())
                .collect();
            d.sort_unstable();
            d.dedup();
            d
        })
        .collect();
    // Cycles: depth-first search, reporting each cycle once.
    let n = hps.len();
    let mut state = vec![0u8; n]; // 0 new, 1 on stack, 2 done
    let mut in_reported = vec![false; n];
    let mut any_cycle = false;
    for start in 0..n {
        if state[start] != 0 {
            continue;
        }
        // Iterative DFS: (node, next dep index).
        let mut stack: Vec<(usize, usize)> = vec![(start, 0)];
        state[start] = 1;
        while let Some(&mut (node, ref mut next)) = stack.last_mut() {
            if let Some(&dep) = deps[node].get(*next) {
                *next += 1;
                match state[dep] {
                    0 => {
                        state[dep] = 1;
                        stack.push((dep, 0));
                    }
                    1 => {
                        any_cycle = true;
                        let pos = stack.iter().position(|(x, _)| *x == dep).unwrap_or(0);
                        let cycle: Vec<usize> = stack[pos..].iter().map(|(x, _)| *x).collect();
                        if !cycle.iter().any(|&c| in_reported[c]) {
                            for &c in &cycle {
                                in_reported[c] = true;
                            }
                            let mut path: Vec<&str> =
                                cycle.iter().map(|&c| hps[c].name.as_str()).collect();
                            path.push(hps[dep].name.as_str());
                            out.error(
                                Code::HyperparameterCycle,
                                hps[dep].pointer.clone(),
                                format!(
                                    "hyperparameters depend on each other: {}",
                                    path.join(" → ")
                                ),
                            );
                        }
                    }
                    _ => {}
                }
            } else {
                state[node] = 2;
                stack.pop();
            }
        }
    }
    if any_cycle {
        return None;
    }
    // Kahn's algorithm with the smallest ready index first (ties in file order).
    let mut remaining: Vec<usize> = deps.iter().map(Vec::len).collect();
    let mut users: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (i, d) in deps.iter().enumerate() {
        for &j in d {
            users[j].push(i);
        }
    }
    let mut ready: std::collections::BTreeSet<usize> =
        (0..n).filter(|&i| remaining[i] == 0).collect();
    let mut order = Vec::with_capacity(n);
    while let Some(i) = ready.pop_first() {
        order.push(i);
        for &u in &users[i] {
            remaining[u] -= 1;
            if remaining[u] == 0 {
                ready.insert(u);
            }
        }
    }
    Some(order)
}

fn check_checks(def: &Definition, scope: &Scope<'_>, out: &mut Diagnostics) -> Vec<CheckEntry> {
    let mut result = Vec::new();
    for (i, c) in def.checks.iter().enumerate() {
        let p = ptr_i("/checks", i);
        let ep = ptr(&p, "expr");
        let mp = ptr(&p, "message");
        let e = match check_bare(&c.expr, &ep, scope, out) {
            Some((b, Type::Bool)) => Some(b),
            Some((_, t)) => {
                out.error(
                    Code::TypeMismatch,
                    ep,
                    format!("a check must be a bool, not {t}"),
                );
                None
            }
            None => None,
        };
        let m = check_template(&c.message, &mp, Shorthand::Off, scope, out);
        if let (Some(expr), Some((template, _))) = (e, m) {
            result.push(CheckEntry {
                expr,
                message: Tpl {
                    template,
                    pointer: mp,
                },
            });
        }
    }
    result
}

/// Walks every template string of a value (not `meta` where `skip_meta`), checking it.
fn walk_strings(
    v: &Value,
    pointer: &str,
    scope: &Scope<'_>,
    skip_meta: bool,
    out: &mut Diagnostics,
) {
    match v {
        Value::String(s) => {
            check_template(s, pointer, Shorthand::Off, scope, out);
        }
        Value::Array(items) => {
            for (i, item) in items.iter().enumerate() {
                walk_strings(item, &ptr_i(pointer, i), scope, false, out);
            }
        }
        Value::Object(members) => {
            for (k, item) in members {
                if skip_meta && k == "meta" {
                    continue;
                }
                walk_strings(item, &ptr(pointer, k), scope, false, out);
            }
        }
        _ => {}
    }
}

/// Counts `{i}` in the literal text of a template (outside `${…}`).
pub(crate) fn count_i(t: &Template) -> usize {
    t.parts
        .iter()
        .map(|p| match p {
            Part::Lit(s) => s.matches("{i}").count(),
            Part::Expr(..) => 0,
        })
        .sum()
}

fn check_graph_template(
    def: &Definition,
    name: &str,
    graph: &Value,
    names: &dyn Fn(&str) -> Option<Type>,
    out: &mut Diagnostics,
) {
    let gp = ptr("/graphs", name);
    let scope = Scope {
        names,
        has_i: false,
    };
    let Value::Object(members) = graph else {
        return;
    };
    for (key, v) in members {
        let p = ptr(&gp, key);
        match key.as_str() {
            "meta" => {}
            "opsets" => {
                if let Value::Object(opsets) = v {
                    for (opset, ver) in opsets {
                        let ok = match (ver, def.requires.opsets.get(opset)) {
                            (Value::Number(n), Some(req)) => {
                                n.as_i64().is_some_and(|x| x >= 0 && x as u64 == *req)
                            }
                            _ => false,
                        };
                        if !ok {
                            out.error(
                                Code::InvalidValue,
                                p.clone(),
                                format!("the graph's opset `{opset}` must be listed in `requires.opsets` with the same version"),
                            );
                        }
                    }
                } else {
                    walk_strings(v, &p, &scope, false, out);
                }
            }
            "inputs" | "outputs" => {
                if let Value::Array(items) = v {
                    for (i, item) in items.iter().enumerate() {
                        walk_strings(item, &ptr_i(&p, i), &scope, true, out);
                    }
                } else {
                    walk_strings(v, &p, &scope, false, out);
                }
            }
            "params" => {
                if let Value::Array(items) = v {
                    if items.len() > MAX_TEMPLATE_PARAMS {
                        out.error(
                            Code::TooManyItems,
                            p.clone(),
                            format!(
                                "{} param entries, more than {MAX_TEMPLATE_PARAMS}",
                                items.len()
                            ),
                        );
                        continue;
                    }
                    for (i, item) in items.iter().enumerate() {
                        check_param_entry(item, &ptr_i(&p, i), names, out);
                    }
                } else {
                    walk_strings(v, &p, &scope, false, out);
                }
            }
            "nodes" => check_nodes(v, &p, &scope, out),
            _ => walk_strings(v, &p, &scope, false, out),
        }
    }
}

fn check_param_entry(
    item: &Value,
    p: &str,
    names: &dyn Fn(&str) -> Option<Type>,
    out: &mut Diagnostics,
) {
    let Value::Object(members) = item else {
        walk_strings(
            item,
            p,
            &Scope {
                names,
                has_i: false,
            },
            false,
            out,
        );
        return;
    };
    let expand = members.iter().find(|(k, _)| k == "expand").map(|(_, v)| v);
    let has_i = expand.is_some();
    let scope = Scope { names, has_i };
    let outer = Scope {
        names,
        has_i: false,
    };
    for (k, v) in members {
        let fp = ptr(p, k);
        match k.as_str() {
            "meta" => {}
            "expand" => match v {
                Value::Number(n) => match n.as_i64().filter(|_| n.is_integer()) {
                    Some(c) if (0..=MAX_EXPAND).contains(&c) => {}
                    _ => out.error(
                        Code::InvalidExpand,
                        fp,
                        format!("`expand` must be an integer 0–{MAX_EXPAND}"),
                    ),
                },
                Value::String(s) => match check_template(s, &fp, Shorthand::Off, &outer, out) {
                    Some((t, Type::Int)) if t.is_whole() => {}
                    Some(_) => out.error(
                        Code::InvalidExpand,
                        fp,
                        "`expand` must be a whole-string expression of type int (`\"${n_layers}\"`)",
                    ),
                    None => {}
                },
                other => out.error(
                    Code::InvalidExpand,
                    fp,
                    format!("`expand` must be an integer or a template string, not {}", other.type_name()),
                ),
            },
            "when" => check_when(v, &fp, &scope, out),
            "name" => {
                let Value::String(s) = v else {
                    continue;
                };
                let shorthand = if has_i { Shorthand::On } else { Shorthand::Off };
                if let Some((t, _)) = check_template(s, &fp, shorthand, &scope, out) {
                    let raw = Template::parse(s, Shorthand::Off).map(|t| count_i(&t)).unwrap_or(0);
                    let _ = t;
                    if has_i && raw != 1 {
                        out.error(
                            Code::InvalidExpand,
                            fp,
                            format!("an expanded param's name must contain `{{i}}` exactly once (it has {raw})"),
                        );
                    } else if !has_i && raw > 0 {
                        out.error(
                            Code::InvalidExpand,
                            fp,
                            "`{i}` in a param name needs `expand`",
                        );
                    }
                }
            }
            _ => walk_strings(v, &fp, &scope, false, out),
        }
    }
}

fn check_when(v: &Value, p: &str, scope: &Scope<'_>, out: &mut Diagnostics) {
    match v {
        Value::String(s) => match check_bare(s, p, scope, out) {
            Some((_, Type::Bool)) | None => {}
            Some((_, t)) => out.error(
                Code::TypeMismatch,
                p,
                format!("`when` must be a bool, not {t}"),
            ),
        },
        other => out.error(
            Code::InvalidWhen,
            p,
            format!(
                "`when` must be an expression string, not {}",
                other.type_name()
            ),
        ),
    }
}

fn check_nodes(v: &Value, p: &str, scope: &Scope<'_>, out: &mut Diagnostics) {
    let Value::Array(items) = v else {
        walk_strings(v, p, scope, false, out);
        return;
    };
    for (i, node) in items.iter().enumerate() {
        let np = ptr_i(p, i);
        let Value::Object(members) = node else {
            walk_strings(node, &np, scope, false, out);
            continue;
        };
        let has_when = members.iter().any(|(k, _)| k == "when");
        for (k, fv) in members {
            let fp = ptr(&np, k);
            match k.as_str() {
                "meta" => {}
                "when" => check_when(fv, &fp, scope, out),
                "else" => {
                    if !has_when {
                        out.error(Code::InvalidWhen, fp.clone(), "`else` needs `when`");
                    }
                    match fv {
                        Value::String(_) => walk_strings(fv, &fp, scope, false, out),
                        Value::Object(ports) => {
                            for (port, r) in ports {
                                let rp = ptr(&fp, port);
                                if matches!(r, Value::String(_)) {
                                    walk_strings(r, &rp, scope, false, out);
                                } else {
                                    out.error(
                                        Code::InvalidWhen,
                                        rp,
                                        "an `else` entry must be a value reference string",
                                    );
                                }
                            }
                        }
                        other => out.error(
                            Code::InvalidWhen,
                            fp,
                            format!(
                                "`else` must be a value reference or an object of port → reference, not {}",
                                other.type_name()
                            ),
                        ),
                    }
                }
                "id" if has_when => {
                    if let Value::String(s) = fv
                        && s.contains('$')
                    {
                        // The id of a node that may be removed is needed to find references to
                        // it, but a removed node's template strings are never evaluated (§9.3).
                        out.error(
                            Code::InvalidWhen,
                            fp,
                            "the id of a node with `when` must be a plain string (no `$`)",
                        );
                    }
                }
                "body" => {
                    if let Value::Object(body) = fv {
                        for (bk, bv) in body {
                            let bp = ptr(&fp, bk);
                            if bk == "nodes" {
                                check_nodes(bv, &bp, scope, out);
                            } else {
                                walk_strings(bv, &bp, scope, false, out);
                            }
                        }
                    } else {
                        walk_strings(fv, &fp, scope, false, out);
                    }
                }
                _ => walk_strings(fv, &fp, scope, false, out),
            }
        }
    }
}

fn graph_declares_params(graph: &Value) -> bool {
    matches!(json::get(graph, "params"), Some(Value::Array(items)) if !items.is_empty())
}

fn check_weights(def: &Definition, names: &dyn Fn(&str) -> Option<Type>, out: &mut Diagnostics) {
    for (graph, _) in def.weights.iter() {
        if def.graphs.get(graph).is_none() {
            out.error(
                Code::UnknownGraph,
                ptr("/weights", graph),
                format!("`{graph}` is not a graph of this definition"),
            );
        }
    }
    for (name, g) in def.graphs.iter() {
        if graph_declares_params(&g.0) && def.weights.get(name).is_none() {
            out.error(
                Code::MissingField,
                "/weights",
                format!("the graph `{name}` declares params but has no weight map"),
            );
        }
    }
    for (graph, map) in def.weights.iter() {
        let wp = ptr("/weights", graph);
        for (i, rule) in map.rules.iter().enumerate() {
            check_rule(rule, &ptr_i(&ptr(&wp, "rules"), i), names, out);
        }
    }
}

fn check_rule(
    rule: &WeightRule,
    p: &str,
    names: &dyn Fn(&str) -> Option<Type>,
    out: &mut Diagnostics,
) {
    let pp = ptr(p, "param");
    let outer = Scope {
        names,
        has_i: false,
    };
    let mut has_i = false;
    if let Some((t, _)) = check_template(&rule.param, &pp, Shorthand::Off, &outer, out) {
        match count_i(&t) {
            0 => {}
            1 => has_i = true,
            n => out.error(
                Code::InvalidValue,
                pp,
                format!("`param` may contain `{{i}}` once (it has {n})"),
            ),
        }
    }
    let scope = Scope { names, has_i };
    for (field, value) in [("gguf", &rule.gguf), ("hf", &rule.hf)] {
        if let Some(s) = value {
            check_template(s, &ptr(p, field), Shorthand::On, &scope, out);
        }
    }
    if let Some(w) = &rule.when {
        check_when(&Value::String(w.clone()), &ptr(p, "when"), &scope, out);
    }
    for (field, list) in [
        ("gguf_transform", &rule.gguf_transform),
        ("hf_transform", &rule.hf_transform),
    ] {
        let Some(list) = list else { continue };
        for (i, t) in list.iter().enumerate() {
            check_transform(t, &ptr_i(&ptr(p, field), i), &scope, out);
        }
    }
}

fn check_num_i(
    v: &NumberOrExpr<i64>,
    p: &str,
    scope: &Scope<'_>,
    out: &mut Diagnostics,
) -> Option<i64> {
    match v {
        NumberOrExpr::Literal(x) => Some(*x),
        NumberOrExpr::Expr(s) => {
            match check_template(s, p, Shorthand::Off, scope, out) {
                Some((t, Type::Int)) if t.is_whole() => {}
                Some(_) => out.error(
                    Code::TypeMismatch,
                    p,
                    "expected an integer or a whole-string expression of type int",
                ),
                None => {}
            }
            None
        }
    }
}

fn check_num_f(
    v: &NumberOrExpr<f64>,
    p: &str,
    scope: &Scope<'_>,
    out: &mut Diagnostics,
) -> Option<f64> {
    match v {
        NumberOrExpr::Literal(x) => Some(*x),
        NumberOrExpr::Expr(s) => {
            match check_template(s, p, Shorthand::Off, scope, out) {
                Some((t, Type::Int | Type::Float)) if t.is_whole() => {}
                Some(_) => out.error(
                    Code::TypeMismatch,
                    p,
                    "expected a number or a whole-string expression of type float or int",
                ),
                None => {}
            }
            None
        }
    }
}

/// A literal int list's values (`None` if any entry is an expression).
fn check_ints(
    v: &IntsOrExpr,
    p: &str,
    scope: &Scope<'_>,
    out: &mut Diagnostics,
) -> Option<Vec<i64>> {
    match v {
        IntsOrExpr::Expr(s) => {
            match check_template(s, p, Shorthand::Off, scope, out) {
                Some((t, Type::IntArr)) if t.is_whole() => {}
                Some(_) => out.error(
                    Code::TypeMismatch,
                    p,
                    "expected an integer list or a whole-string expression of type int[]",
                ),
                None => {}
            }
            None
        }
        IntsOrExpr::List(items) => {
            let mut all = Some(Vec::new());
            for (i, item) in items.iter().enumerate() {
                match check_num_i(item, &ptr_i(p, i), scope, out) {
                    Some(x) => {
                        if let Some(a) = all.as_mut() {
                            a.push(x);
                        }
                    }
                    None => all = None,
                }
            }
            all
        }
    }
}

fn check_transform(t: &Transform, p: &str, scope: &Scope<'_>, out: &mut Diagnostics) {
    let bad = |out: &mut Diagnostics, field: &str, msg: String| {
        out.error(Code::InvalidTransform, ptr(p, field), msg);
    };
    match t {
        Transform::Split { dim, sizes, index } => {
            let d = check_num_i(dim, &ptr(p, "dim"), scope, out);
            let s = check_ints(sizes, &ptr(p, "sizes"), scope, out);
            let ix = check_num_i(index, &ptr(p, "index"), scope, out);
            if d.is_some_and(|d| d < 0) {
                bad(out, "dim", "`dim` must be ≥ 0".into());
            }
            if let Some(s) = &s {
                if s.is_empty() || s.len() > MAX_SPLIT_SIZES {
                    bad(
                        out,
                        "sizes",
                        format!("`split` takes 1–{MAX_SPLIT_SIZES} sizes"),
                    );
                } else if s.iter().any(|&x| x < 1) {
                    bad(out, "sizes", "every size must be ≥ 1".into());
                } else if let Some(ix) = ix
                    && (ix < 0 || ix as usize >= s.len())
                {
                    bad(
                        out,
                        "index",
                        format!("`index` {ix} is not a part of {} sizes", s.len()),
                    );
                }
            }
        }
        Transform::Reshape { shape } => {
            if let Some(s) = check_ints(shape, &ptr(p, "shape"), scope, out)
                && (s.is_empty() || s.len() > MAX_RESHAPE_RANK || s.iter().any(|&x| x < 1))
            {
                bad(
                    out,
                    "shape",
                    format!("`shape` must have rank 1–{MAX_RESHAPE_RANK} and entries ≥ 1"),
                );
            }
        }
        Transform::Transpose {} => {}
        Transform::Permute { dims } => {
            if let Some(d) = check_ints(dims, &ptr(p, "dims"), scope, out) {
                let mut sorted = d.clone();
                sorted.sort_unstable();
                if d.is_empty() || sorted.iter().enumerate().any(|(i, &x)| x != i as i64) {
                    bad(
                        out,
                        "dims",
                        "`dims` must be a permutation of 0 … rank − 1".into(),
                    );
                }
            }
        }
        Transform::Scale { factor } => {
            if let Some(f) = check_num_f(factor, &ptr(p, "factor"), scope, out)
                && (!f.is_finite() || f == 0.0)
            {
                bad(out, "factor", "`factor` must be finite and non-zero".into());
            }
        }
        Transform::Add { value } => {
            if let Some(v) = check_num_f(value, &ptr(p, "value"), scope, out)
                && !v.is_finite()
            {
                bad(out, "value", "`value` must be finite".into());
            }
        }
    }
}

fn check_pipeline(def: &Definition, scope: &Scope<'_>, out: &mut Diagnostics) {
    let pl = &def.pipeline;
    if def.graphs.get(&pl.graph).is_none() {
        out.error(
            Code::UnknownGraph,
            "/pipeline/graph",
            format!("`{}` is not a graph of this definition", pl.graph),
        );
    }
    if let Some(io) = &pl.io {
        for (field, s) in [
            ("tokens", &io.tokens),
            ("past", &io.past),
            ("logits", &io.logits),
        ] {
            check_string_template(s, &format!("/pipeline/io/{field}"), scope, out);
        }
    }
    if let Some(c) = &pl.context {
        check_string_template(&c.dim, "/pipeline/context/dim", scope, out);
        let limit = check_num_i(&c.limit, "/pipeline/context/limit", scope, out);
        let default = check_num_i(&c.default, "/pipeline/context/default", scope, out);
        if let Some(l) = limit
            && l < 1
        {
            out.error(
                Code::InvalidValue,
                "/pipeline/context/limit",
                format!("`limit` {l} must be ≥ 1"),
            );
        }
        if let Some(d) = default
            && (d < 1 || limit.is_some_and(|l| d > l))
        {
            out.error(
                Code::InvalidValue,
                "/pipeline/context/default",
                format!("`default` {d} must be 1 … `limit`"),
            );
        }
    }
    if let Some(c) = &pl.components {
        match &c.chat_template {
            ChatTemplateComponent::Builtin { name } => {
                check_builtin_name(name, "/pipeline/components/chat_template/name", scope, out);
            }
            ChatTemplateComponent::FromModel {
                fallback: Some(name),
            } => {
                check_builtin_name(
                    name,
                    "/pipeline/components/chat_template/fallback",
                    scope,
                    out,
                );
            }
            _ => {}
        }
    }
    if let Some(d) = &pl.defaults {
        check_defaults(d, scope, out);
    }
}

fn check_string_template(s: &str, p: &str, scope: &Scope<'_>, out: &mut Diagnostics) {
    if let Some((_, t)) = check_template(s, p, Shorthand::Off, scope, out)
        && t != Type::Str
    {
        out.error(Code::TypeMismatch, p, format!("expected a string, got {t}"));
    }
}

fn check_builtin_name(name: &str, p: &str, scope: &Scope<'_>, out: &mut Diagnostics) {
    match check_template(name, p, Shorthand::Off, scope, out) {
        Some((t, _)) if t.is_literal() => {
            let lit = t.literal().unwrap_or_default();
            if !BUILTIN_CHAT_TEMPLATES.contains(&lit.as_str()) {
                out.error(
                    Code::InvalidComponent,
                    p,
                    format!(
                        "unknown built-in chat template `{lit}` ({})",
                        BUILTIN_CHAT_TEMPLATES.join(", ")
                    ),
                );
            }
        }
        Some((_, Type::Str)) | None => {}
        Some((_, t)) => out.error(Code::TypeMismatch, p, format!("expected a string, got {t}")),
    }
}

/// The range rule of a request default (pipelines.md §2.1); `Some(message)` if `v` violates it.
pub(crate) fn default_range_error(field: &str, v: f64) -> Option<String> {
    let ok = match field {
        "max_tokens" => (1.0..=1_048_576.0).contains(&v),
        "temperature" => v == 0.0 || (1e-6..=100.0).contains(&v),
        "top_k" | "repeat_last_n" => (0.0..=1_048_576.0).contains(&v),
        "top_p" | "min_p" => (0.0..=1.0).contains(&v),
        "repeat_penalty" => v > 0.0 && v <= 100.0,
        _ => true,
    };
    (!ok).then(|| {
        let range = match field {
            "max_tokens" => "1–1,048,576",
            "temperature" => "exactly 0 (greedy) or 1e-6–100",
            "top_k" | "repeat_last_n" => "0–1,048,576",
            "top_p" | "min_p" => "0–1",
            _ => "> 0 and ≤ 100",
        };
        format!("`{field}` {v} is out of range ({range})")
    })
}

fn check_defaults(d: &Defaults, scope: &Scope<'_>, out: &mut Diagnostics) {
    let base = "/pipeline/defaults";
    let ints: [(&str, Option<&NumberOrExpr<i64>>); 3] = [
        (
            "max_tokens",
            match &d.max_tokens {
                Some(NullableInt::Value(v)) => Some(v),
                _ => None,
            },
        ),
        ("top_k", d.top_k.as_ref()),
        ("repeat_last_n", d.repeat_last_n.as_ref()),
    ];
    for (field, v) in ints {
        let Some(v) = v else { continue };
        let p = ptr(base, field);
        if let Some(x) = check_num_i(v, &p, scope, out)
            && let Some(msg) = default_range_error(field, x as f64)
        {
            out.error(Code::InvalidValue, p, msg);
        }
    }
    let floats = [
        ("temperature", &d.temperature),
        ("top_p", &d.top_p),
        ("min_p", &d.min_p),
        ("repeat_penalty", &d.repeat_penalty),
    ];
    for (field, v) in floats {
        let Some(v) = v else { continue };
        let p = ptr(base, field);
        if let Some(x) = check_num_f(v, &p, scope, out)
            && let Some(msg) = default_range_error(field, x)
        {
            out.error(Code::InvalidValue, p, msg);
        }
    }
}
