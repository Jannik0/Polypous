//! Graph template instantiation, `docs/specs/polyp-format.md` §9.4: `when` and `else` (§9.3),
//! expanded params (§9.2), substitution of template strings (§5.1), references to removed nodes,
//! removal of the template fields, and validation of the plain graph by `polypous-ir`.
//!
//! Memory is bounded before it is used: the param count from the `expand` counts before any param
//! is created (§3.3), and the instantiated document's value count and size against the Graph IR's
//! limits (graph-ir.md §4.3) while it is built.

use std::collections::HashMap;

use polypous_ir::json::{Number, Value};
use polypous_ir::{ComputeDtype, ValidateOptions};

use crate::diag::{Code, Diagnostic, Diagnostics};
use crate::expr::{self, Val};
use crate::hyper::{EvalEnv, Hyperparameters, LoadValues};
use crate::json::{self, ptr, ptr_i};
use crate::limits::{MAX_ELSE_CHAIN, MAX_EXPAND, MAX_EXPANDED_PARAMS};
use crate::source::ModelSource;
use crate::template::{self, Shorthand, Template};

/// An instantiated, validated graph (§9.4).
#[derive(Debug, Clone)]
pub struct InstantiatedGraph {
    /// The graph's name in the definition.
    pub name: String,
    /// The plain graph.
    pub graph: polypous_ir::Graph,
    /// Nodes in every scope (not expanded by repeats).
    pub node_count: usize,
}

/// The compute dtype of `@load.compute_dtype`.
pub(crate) fn compute_dtype(load: &LoadValues) -> ComputeDtype {
    match load.compute_dtype.as_str() {
        "f16" => ComputeDtype::F16,
        "bf16" => ComputeDtype::Bf16,
        _ => ComputeDtype::F32,
    }
}

/// A node removed by its `when`, with its `else`.
#[derive(Debug, Clone)]
struct Removed {
    /// The `else` value (template), and its pointer.
    else_: Option<(Value, String)>,
    /// Scope depth of the node (0 is the root).
    level: usize,
}

/// The removed nodes of one scope, and the scopes of the remaining `repeat` bodies by node index.
#[derive(Debug, Default)]
struct ScopeInfo {
    removed: HashMap<String, Removed>,
    bodies: HashMap<usize, ScopeInfo>,
}

/// Output node index → template node index per scope, for mapping pointers back.
#[derive(Debug, Default)]
struct NodeMap {
    template_index: Vec<usize>,
    bodies: HashMap<usize, NodeMap>,
}

struct Budget {
    values: usize,
    bytes: usize,
    exceeded: bool,
}

impl Budget {
    fn add(&mut self, bytes: usize) {
        self.values += 1;
        self.bytes = self.bytes.saturating_add(bytes + 8);
        if self.values > polypous_ir::limits::MAX_JSON_VALUES
            || self.bytes > polypous_ir::limits::MAX_DOCUMENT_BYTES
        {
            self.exceeded = true;
        }
    }
}

struct Inst<'a> {
    graph: &'a str,
    hps: &'a Hyperparameters,
    load: &'a LoadValues,
    source: Option<&'a ModelSource>,
    out: &'a mut Diagnostics,
    errors: usize,
    budget: Budget,
    /// Memo of resolved `else` references: (level, id, port) → reference.
    else_cache: HashMap<(usize, String, String), String>,
}

impl<'a> Inst<'a> {
    fn env(&self, i: Option<i64>) -> EvalEnv<'a> {
        EvalEnv {
            values: &self.hps.values,
            i,
            load: self.load,
            source: self.source,
        }
    }

    fn err(&mut self, d: Diagnostic) {
        self.errors += 1;
        self.out.push(d.with_graph(self.graph.to_string()));
    }

    /// Evaluates a bare `when`; `None` after reporting an error.
    fn when(&mut self, v: &Value, p: &str, i: Option<i64>) -> Option<bool> {
        let Value::String(src) = v else {
            self.err(Diagnostic::error(
                Code::InvalidWhen,
                p,
                "`when` must be an expression string",
            ));
            return None;
        };
        let e = match expr::parse(src) {
            Ok(e) => e,
            Err(err) => {
                self.err(Diagnostic::error(err.code, p, err.message));
                return None;
            }
        };
        match expr::eval(&e, src, &self.env(i)) {
            Ok(Val::Bool(b)) => Some(b),
            Ok(other) => {
                self.err(Diagnostic::error(
                    Code::TypeMismatch,
                    p,
                    format!("`when` must be a bool, not {}", other.ty()),
                ));
                None
            }
            Err(err) => {
                self.err(Diagnostic::error(err.code, p, err.message));
                None
            }
        }
    }

    /// Substitutes one template string (§5.1).
    fn string(&mut self, s: &str, p: &str, shorthand: Shorthand, i: Option<i64>) -> Option<Value> {
        let t = match Template::parse(s, shorthand) {
            Ok(t) => t,
            Err(err) => {
                self.err(Diagnostic::error(err.code, p, err.message));
                return None;
            }
        };
        if let Some(lit) = t.literal() {
            self.budget.add(lit.len());
            return Some(Value::String(lit));
        }
        match t.eval(&self.env(i)) {
            Ok(v) => {
                let j = template::to_json(&v);
                let len = match &v {
                    Val::Str(s) => s.len(),
                    Val::IntArr(a) => a.len() * 8,
                    Val::FloatArr(a) => a.len() * 8,
                    Val::StrArr(a) => a.iter().map(|s| s.len()).sum(),
                    _ => 0,
                };
                self.budget.add(len);
                Some(j)
            }
            Err(err) => {
                self.err(Diagnostic::error(err.code, p, err.message));
                None
            }
        }
    }

    /// Substitutes every string of `v` (§9.4 step 3); `meta` members are copied verbatim where
    /// `skip_meta` (the structural objects of a graph).
    fn subst(&mut self, v: &Value, p: &str, i: Option<i64>, skip_meta: bool) -> Option<Value> {
        if self.budget.exceeded {
            return None;
        }
        match v {
            Value::String(s) => self.string(s, p, Shorthand::Off, i),
            Value::Array(items) => {
                self.budget.add(0);
                let mut result = Vec::with_capacity(items.len());
                let mut ok = true;
                for (k, item) in items.iter().enumerate() {
                    match self.subst(item, &ptr_i(p, k), i, false) {
                        Some(x) => result.push(x),
                        None => ok = false,
                    }
                }
                ok.then_some(Value::Array(result))
            }
            Value::Object(members) => {
                self.budget.add(0);
                let mut result = Vec::with_capacity(members.len());
                let mut ok = true;
                for (k, item) in members {
                    if skip_meta && k == "meta" {
                        self.budget.add(item.to_canonical_string().len());
                        result.push((k.clone(), item.clone()));
                        continue;
                    }
                    match self.subst(item, &ptr(p, k), i, false) {
                        Some(x) => result.push((k.clone(), x)),
                        None => ok = false,
                    }
                }
                ok.then_some(Value::Object(result))
            }
            other => {
                self.budget.add(0);
                Some(other.clone())
            }
        }
    }

    /// Step 2 for nodes: evaluates every `when` in document order, depth-first into bodies.
    fn scan_nodes(&mut self, nodes: &Value, p: &str, level: usize) -> ScopeInfo {
        let mut info = ScopeInfo::default();
        let Value::Array(items) = nodes else {
            return info;
        };
        for (k, node) in items.iter().enumerate() {
            let np = ptr_i(p, k);
            let Value::Object(_) = node else { continue };
            if let Some(w) = json::get(node, "when") {
                match self.when(w, &ptr(&np, "when"), None) {
                    Some(true) => {}
                    Some(false) => {
                        let id = match json::get(node, "id") {
                            Some(Value::String(s)) => s.replace("$$", "$"),
                            _ => continue,
                        };
                        let else_ = json::get(node, "else").map(|e| (e.clone(), ptr(&np, "else")));
                        info.removed.insert(id, Removed { else_, level });
                        continue;
                    }
                    None => continue,
                }
            }
            if let Some(body) = json::get(node, "body")
                && let Some(body_nodes) = json::get(body, "nodes")
            {
                let sub = self.scan_nodes(body_nodes, &ptr(&ptr(&np, "body"), "nodes"), level + 1);
                info.bodies.insert(k, sub);
            }
        }
        info
    }

    /// Resolves a reference string against the removed nodes visible from `scopes` (§9.3).
    /// Returns the replacement, or the reference unchanged.
    fn resolve_ref(&mut self, r: &str, scopes: &[&ScopeInfo], p: &str) -> Option<String> {
        let mut current = r.to_string();
        let mut level_limit = scopes.len();
        for _ in 0..=MAX_ELSE_CHAIN {
            let (id, port) = match current.split_once(':') {
                Some((id, port)) => (id.to_string(), Some(port.to_string())),
                None => (current.clone(), None),
            };
            let found = scopes[..level_limit]
                .iter()
                .rev()
                .find_map(|s| s.removed.get(&id).cloned());
            let Some(removed) = found else {
                return Some(current);
            };
            let port_name = port.clone().unwrap_or_else(|| "out".to_string());
            let key = (removed.level, id.clone(), port_name.clone());
            let next = if let Some(cached) = self.else_cache.get(&key) {
                cached.clone()
            } else {
                let Some((else_v, else_p)) = removed.else_.clone() else {
                    self.err(Diagnostic::error(
                        Code::InvalidWhen,
                        p,
                        format!("`{current}` refers to the node `{id}`, which `when` removed, and it has no `else`"),
                    ));
                    return None;
                };
                let (tpl, tp) = match &else_v {
                    Value::String(_) if port_name == "out" => (else_v.clone(), else_p.clone()),
                    Value::Object(_) => match json::get(&else_v, &port_name) {
                        Some(x) => (x.clone(), ptr(&else_p, &port_name)),
                        None => {
                            self.err(Diagnostic::error(
                                Code::InvalidWhen,
                                p,
                                format!("`{current}` refers to the port `{port_name}` of the removed node `{id}`, and its `else` has no entry for it"),
                            ));
                            return None;
                        }
                    },
                    _ => {
                        self.err(Diagnostic::error(
                            Code::InvalidWhen,
                            p,
                            format!("`{current}` refers to the port `{port_name}` of the removed node `{id}`; its `else` is a single reference (for the port `out`)"),
                        ));
                        return None;
                    }
                };
                let Value::String(s) = tpl else {
                    self.err(Diagnostic::error(
                        Code::InvalidWhen,
                        tp,
                        "an `else` reference must be a string",
                    ));
                    return None;
                };
                let Value::String(resolved) = self.string(&s, &tp, Shorthand::Off, None)? else {
                    self.err(Diagnostic::error(
                        Code::InvalidWhen,
                        tp,
                        "an `else` reference must evaluate to a string",
                    ));
                    return None;
                };
                self.else_cache.insert(key, resolved.clone());
                resolved
            };
            current = next;
            // The `else` value is in the removed node's scope: look it up from there outward.
            level_limit = removed.level + 1;
        }
        self.err(Diagnostic::error(
            Code::InvalidWhen,
            p,
            format!("the `else` chain from `{r}` is longer than {MAX_ELSE_CHAIN} steps or a cycle"),
        ));
        None
    }

    /// Replaces references in a substituted value of a reference field (a string, or an array of
    /// strings for a variadic input, or an object of strings).
    fn fix_refs(&mut self, v: Value, scopes: &[&ScopeInfo], p: &str) -> Option<Value> {
        match v {
            Value::String(s) => self.resolve_ref(&s, scopes, p).map(Value::String),
            Value::Array(items) => {
                let mut out = Vec::with_capacity(items.len());
                for (k, item) in items.into_iter().enumerate() {
                    out.push(self.fix_refs(item, scopes, &ptr_i(p, k))?);
                }
                Some(Value::Array(out))
            }
            Value::Object(members) => {
                let mut out = Vec::with_capacity(members.len());
                for (k, item) in members {
                    let fp = ptr(p, &k);
                    out.push((k, self.fix_refs(item, scopes, &fp)?));
                }
                Some(Value::Object(out))
            }
            other => Some(other),
        }
    }

    /// Builds the nodes of one scope (steps 3–5).
    fn build_nodes<'s>(
        &mut self,
        nodes: &Value,
        p: &str,
        scopes: &mut Vec<&'s ScopeInfo>,
        info: &'s ScopeInfo,
        map: &mut NodeMap,
    ) -> Option<Value> {
        let Value::Array(items) = nodes else {
            return self.subst(nodes, p, None, false);
        };
        scopes.push(info);
        let mut result = Vec::new();
        let mut ok = true;
        for (k, node) in items.iter().enumerate() {
            let np = ptr_i(p, k);
            let Value::Object(members) = node else {
                match self.subst(node, &np, None, false) {
                    Some(x) => {
                        map.template_index.push(k);
                        result.push(x);
                    }
                    None => ok = false,
                }
                continue;
            };
            if let Some(Value::String(id)) = json::get(node, "id")
                && json::get(node, "when").is_some()
                && info.removed.contains_key(&id.replace("$$", "$"))
            {
                continue;
            }
            self.budget.add(0);
            let mut out_members = Vec::with_capacity(members.len());
            let out_index = result.len();
            for (key, fv) in members {
                let fp = ptr(&np, key);
                match key.as_str() {
                    "when" | "else" => {}
                    "meta" => out_members.push((key.clone(), fv.clone())),
                    "inputs" | "carry" => {
                        let Some(sv) = self.subst(fv, &fp, None, false) else {
                            ok = false;
                            continue;
                        };
                        match self.fix_refs(sv, scopes, &fp) {
                            Some(x) => out_members.push((key.clone(), x)),
                            None => ok = false,
                        }
                    }
                    "body" => {
                        let Value::Object(body) = fv else {
                            match self.subst(fv, &fp, None, false) {
                                Some(x) => out_members.push((key.clone(), x)),
                                None => ok = false,
                            }
                            continue;
                        };
                        let body_info = info.bodies.get(&k);
                        let mut body_out = Vec::with_capacity(body.len());
                        let mut body_map = NodeMap::default();
                        self.budget.add(0);
                        // References in `carry_out` and `state_updates` see the body's scope.
                        let empty = ScopeInfo::default();
                        let body_scope: &ScopeInfo = match body_info {
                            Some(b) => b,
                            None => &empty,
                        };
                        for (bk, bv) in body {
                            let bp = ptr(&fp, bk);
                            match bk.as_str() {
                                "nodes" => {
                                    let Some(bi) = body_info else {
                                        match self.subst(bv, &bp, None, false) {
                                            Some(x) => body_out.push((bk.clone(), x)),
                                            None => ok = false,
                                        }
                                        continue;
                                    };
                                    match self.build_nodes(bv, &bp, scopes, bi, &mut body_map) {
                                        Some(x) => body_out.push((bk.clone(), x)),
                                        None => ok = false,
                                    }
                                }
                                "carry_out" | "state_updates" => {
                                    let Some(sv) = self.subst(bv, &bp, None, false) else {
                                        ok = false;
                                        continue;
                                    };
                                    let mut inner: Vec<&ScopeInfo> = scopes.to_vec();
                                    inner.push(body_scope);
                                    match self.fix_refs(sv, &inner, &bp) {
                                        Some(x) => body_out.push((bk.clone(), x)),
                                        None => ok = false,
                                    }
                                }
                                _ => match self.subst(bv, &bp, None, false) {
                                    Some(x) => body_out.push((bk.clone(), x)),
                                    None => ok = false,
                                },
                            }
                        }
                        map.bodies.insert(out_index, body_map);
                        out_members.push((key.clone(), Value::Object(body_out)));
                    }
                    _ => match self.subst(fv, &fp, None, false) {
                        Some(x) => out_members.push((key.clone(), x)),
                        None => ok = false,
                    },
                }
            }
            map.template_index.push(k);
            result.push(Value::Object(out_members));
        }
        scopes.pop();
        ok.then_some(Value::Array(result))
    }

    /// Step 2 and 3 for params: `expand` and `when`, the count check, then the entries.
    fn build_params(&mut self, params: &Value, p: &str, index: &mut Vec<usize>) -> Option<Value> {
        let Value::Array(items) = params else {
            return self.subst(params, p, None, false);
        };
        // Counts first (§9.2): `expand` of every entry, before any param is created.
        let mut counts: Vec<Option<i64>> = Vec::with_capacity(items.len());
        let mut ok = true;
        for (k, entry) in items.iter().enumerate() {
            let ep = ptr_i(p, k);
            let Some(e) = json::get(entry, "expand") else {
                counts.push(None);
                continue;
            };
            let xp = ptr(&ep, "expand");
            let c = match e {
                Value::Number(n) => n.as_i64().filter(|_| n.is_integer()),
                Value::String(s) => match self.string(s, &xp, Shorthand::Off, None) {
                    Some(Value::Number(n)) => n.as_i64().filter(|_| n.is_integer()),
                    Some(_) => None,
                    None => {
                        ok = false;
                        counts.push(Some(0));
                        continue;
                    }
                },
                _ => None,
            };
            match c {
                Some(c) if (0..=MAX_EXPAND).contains(&c) => counts.push(Some(c)),
                _ => {
                    self.err(Diagnostic::error(
                        Code::InvalidExpand,
                        xp,
                        format!("`expand` must give an int count 0–{MAX_EXPAND}"),
                    ));
                    ok = false;
                    counts.push(Some(0));
                }
            }
        }
        if !ok {
            return None;
        }
        let total: u64 = counts.iter().map(|c| c.map_or(1, |c| c as u64)).sum();
        if total > MAX_EXPANDED_PARAMS {
            self.err(Diagnostic::error(
                Code::TooManyItems,
                p,
                format!("the graph would have {total} params after expanding, more than {MAX_EXPANDED_PARAMS}"),
            ));
            return None;
        }
        let mut result = Vec::new();
        for (k, entry) in items.iter().enumerate() {
            let ep = ptr_i(p, k);
            let Value::Object(members) = entry else {
                match self.subst(entry, &ep, None, false) {
                    Some(x) => {
                        index.push(k);
                        result.push(x);
                    }
                    None => ok = false,
                }
                continue;
            };
            let iterations: Vec<Option<i64>> = match counts[k] {
                None => vec![None],
                Some(c) => (0..c).map(Some).collect(),
            };
            for i in iterations {
                if self.budget.exceeded {
                    return None;
                }
                if let Some(w) = json::get(entry, "when") {
                    match self.when(w, &ptr(&ep, "when"), i) {
                        Some(true) => {}
                        Some(false) => continue,
                        None => {
                            ok = false;
                            continue;
                        }
                    }
                }
                self.budget.add(0);
                let mut out_members = Vec::with_capacity(members.len());
                for (key, fv) in members {
                    let fp = ptr(&ep, key);
                    match key.as_str() {
                        "expand" | "when" => {}
                        "meta" => out_members.push((key.clone(), fv.clone())),
                        "name" if i.is_some() => {
                            let Value::String(s) = fv else {
                                ok = false;
                                continue;
                            };
                            match self.string(s, &fp, Shorthand::On, i) {
                                Some(Value::Number(n)) => {
                                    // `"{i}"` alone: the name is the index, as a string.
                                    out_members.push((key.clone(), Value::String(number_text(&n))));
                                }
                                Some(x) => out_members.push((key.clone(), x)),
                                None => ok = false,
                            }
                        }
                        _ => match self.subst(fv, &fp, i, false) {
                            Some(x) => out_members.push((key.clone(), x)),
                            None => ok = false,
                        },
                    }
                }
                index.push(k);
                result.push(Value::Object(out_members));
            }
        }
        ok.then_some(Value::Array(result))
    }
}

fn number_text(n: &Number) -> String {
    match n {
        Number::PosInt(x) => x.to_string(),
        Number::NegInt(x) => x.to_string(),
        Number::Float(x) => x.to_string(),
    }
}

/// Maps a pointer into the instantiated graph back to the template (§9.4 step 6).
fn map_pointer(
    graph_pointer: &str,
    base: &str,
    template: &Value,
    params: &[usize],
    nodes: &NodeMap,
) -> String {
    let tokens: Vec<&str> = graph_pointer
        .strip_prefix('/')
        .map(|r| r.split('/').collect())
        .unwrap_or_default();
    let mut out: Vec<String> = Vec::new();
    let mut rest: &[&str] = &tokens;
    match rest {
        ["params", k, tail @ ..] => {
            let t = k.parse::<usize>().ok().and_then(|k| params.get(k)).copied();
            match t {
                Some(t) => {
                    out.push("params".into());
                    out.push(t.to_string());
                    rest = tail;
                }
                None => rest = &tokens[..0],
            }
        }
        ["nodes", ..] => {
            let mut map = nodes;
            while let ["nodes", k, tail @ ..] = rest {
                let Some(idx) = k.parse::<usize>().ok() else {
                    break;
                };
                let Some(&t) = map.template_index.get(idx) else {
                    break;
                };
                out.push("nodes".into());
                out.push(t.to_string());
                rest = tail;
                match (rest, map.bodies.get(&idx)) {
                    (["body", "nodes", ..], Some(sub)) => {
                        out.push("body".into());
                        rest = &rest[1..];
                        map = sub;
                    }
                    _ => break,
                }
            }
        }
        _ => {}
    }
    let mut candidate = base.to_string();
    for t in &out {
        candidate.push('/');
        candidate.push_str(t);
    }
    for t in rest {
        candidate.push('/');
        candidate.push_str(t);
    }
    // Keep the deepest location that exists in the file.
    json::deepest_existing(template, &candidate)
}

/// Instantiates one graph template and validates the result (§9.4). Errors are reported with
/// `graph` set; returns the graph only if it validates.
#[allow(clippy::too_many_arguments)]
pub(crate) fn instantiate(
    name: &str,
    template: &Value,
    root: &Value,
    hps: &Hyperparameters,
    source: Option<&ModelSource>,
    load: &LoadValues,
    out: &mut Diagnostics,
) -> Option<InstantiatedGraph> {
    let base = ptr("/graphs", name);
    let Value::Object(members) = template else {
        return None;
    };
    let mut inst = Inst {
        graph: name,
        hps,
        load,
        source,
        out,
        errors: 0,
        budget: Budget {
            values: 0,
            bytes: 0,
            exceeded: false,
        },
        else_cache: HashMap::new(),
    };
    // Step 2: `when` of the nodes.
    let root_info = match json::get(template, "nodes") {
        Some(nodes) => inst.scan_nodes(nodes, &ptr(&base, "nodes"), 0),
        None => ScopeInfo::default(),
    };
    if inst.errors > 0 {
        return None;
    }
    // Steps 2–5.
    let mut param_index = Vec::new();
    let mut node_map = NodeMap::default();
    let mut result = Vec::with_capacity(members.len());
    let mut ok = true;
    for (key, v) in members {
        let p = ptr(&base, key);
        let built = match key.as_str() {
            "meta" => Some(v.clone()),
            "params" => inst.build_params(v, &p, &mut param_index),
            "nodes" => {
                let mut scopes = Vec::new();
                inst.build_nodes(v, &p, &mut scopes, &root_info, &mut node_map)
            }
            "outputs" => inst.subst(v, &p, None, false).and_then(|sv| {
                let Value::Array(items) = sv else {
                    return Some(sv);
                };
                let mut fixed = Vec::with_capacity(items.len());
                for (k, item) in items.into_iter().enumerate() {
                    let ip = ptr_i(&p, k);
                    match item {
                        Value::Object(fields) => {
                            let mut f2 = Vec::with_capacity(fields.len());
                            for (fk, fv) in fields {
                                if fk == "value" {
                                    let vp = ptr(&ip, "value");
                                    f2.push((fk, inst.fix_refs(fv, &[&root_info], &vp)?));
                                } else {
                                    f2.push((fk, fv));
                                }
                            }
                            fixed.push(Value::Object(f2));
                        }
                        other => fixed.push(other),
                    }
                }
                Some(Value::Array(fixed))
            }),
            "state_updates" => inst
                .subst(v, &p, None, false)
                .and_then(|sv| inst.fix_refs(sv, &[&root_info], &p)),
            "inputs" => {
                // `meta` of inputs is kept verbatim.
                match v {
                    Value::Array(items) => {
                        let mut r = Vec::new();
                        let mut all = true;
                        for (k, item) in items.iter().enumerate() {
                            match inst.subst(item, &ptr_i(&p, k), None, true) {
                                Some(x) => r.push(x),
                                None => all = false,
                            }
                        }
                        all.then_some(Value::Array(r))
                    }
                    other => inst.subst(other, &p, None, false),
                }
            }
            _ => inst.subst(v, &p, None, false),
        };
        match built {
            Some(x) => result.push((key.clone(), x)),
            None => ok = false,
        }
        if inst.budget.exceeded {
            break;
        }
    }
    if inst.budget.exceeded {
        inst.err(Diagnostic::error(
            Code::Graph(polypous_ir::ErrorCode::DocumentTooLarge),
            base.clone(),
            format!(
                "the instantiated graph exceeds the Graph IR's limits ({} JSON values, {} bytes)",
                polypous_ir::limits::MAX_JSON_VALUES,
                polypous_ir::limits::MAX_DOCUMENT_BYTES
            ),
        ));
        return None;
    }
    if !ok || inst.errors > 0 {
        return None;
    }
    let doc = Value::Object(result);
    let text = doc.to_canonical_string();
    drop(doc);
    let options = ValidateOptions {
        compute_dtype: compute_dtype(load),
    };
    let outcome = polypous_ir::load(text.as_bytes(), &options);
    if !outcome.report.is_ok() {
        for d in &outcome.report.diagnostics {
            let pointer = map_pointer(&d.pointer, &base, root, &param_index, &node_map);
            let mut diag = Diagnostic::error(Code::Graph(d.code), pointer, d.message.clone())
                .with_graph(name.to_string())
                .with_graph_pointer(d.pointer.clone());
            if let Some(node) = &d.node_id {
                diag = diag.with_node(node.clone());
            }
            inst.out.push(diag);
        }
        return None;
    }
    let graph = outcome.graph?;
    let node_count = count_nodes(&graph.nodes);
    Some(InstantiatedGraph {
        name: name.to_string(),
        graph,
        node_count,
    })
}

fn count_nodes(nodes: &[polypous_ir::model::Node]) -> usize {
    nodes
        .iter()
        .map(|n| match &n.kind {
            polypous_ir::model::NodeKind::Repeat(r) => 1 + count_nodes(&r.body.nodes),
            polypous_ir::model::NodeKind::Op(_) => 1,
        })
        .sum()
}
