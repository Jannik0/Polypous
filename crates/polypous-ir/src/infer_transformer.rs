//! Shape rules of the `transformer` opset, `docs/specs/graph-ir.md` §3.4: `transformer.rope`
//! (§3.4.1, "Inputs and attributes") and `transformer.attention` (§3.4.2, "Shapes" and
//! "Attributes"). The `invalid_kv_cache` rule of §3.4.2 ("KV cache entries") needs the node's scope
//! and is [`check_kv_caches`].

use std::collections::HashMap;

use super::{Cx, Fail, R};
use crate::analysis::{AttrValue, ValueInfo, shape_string};
use crate::diag::{Diagnostic, ErrorCode, Item};
use crate::dim::DimExpr;
use crate::json::push_pointer;
use crate::model::{Graph, InputRef, Node, NodeKind, StateEntry};

/// The `scaling` attributes of `transformer.rope` other than `scaling` (§3.4.1).
const SCALING_ATTRS: [&str; 4] = [
    "factor",
    "low_freq_factor",
    "high_freq_factor",
    "original_max_position",
];

impl Cx<'_> {
    pub(super) fn given(&self, input: &str) -> bool {
        self.def
            .inputs
            .iter()
            .position(|d| d.name == input)
            .and_then(|k| self.present.get(k).copied())
            .unwrap_or(false)
    }

    /// Dim `axis` of input `name` as a literal, else `shape_mismatch` (`what` names the dim).
    fn literal_dim(&mut self, name: &str, v: &ValueInfo, axis: usize, what: &str) -> R<i64> {
        match v.shape[axis].as_literal() {
            Some(d) => Ok(d),
            None => Err(self.input_err(
                ErrorCode::ShapeMismatch,
                name,
                None,
                format!(
                    "{what} (dim {axis} of `{name}`, {}) must be a literal, not `{}`",
                    v.shape_string(),
                    v.shape[axis]
                ),
            )),
        }
    }

    /// Dim `axis` of input `name` must be provably equal to `want` (§2.3.3), else
    /// `shape_mismatch`.
    fn dim_equal(
        &mut self,
        name: &str,
        v: &ValueInfo,
        axis: usize,
        want: &DimExpr,
        what: &str,
    ) -> R<()> {
        if &v.shape[axis] == want {
            return Ok(());
        }
        Err(self.input_err(
            ErrorCode::ShapeMismatch,
            name,
            None,
            format!(
                "dim {axis} of `{name}` is `{}` ({}) but {what} is `{want}`; they must be provably equal",
                v.shape[axis],
                v.shape_string()
            ),
        ))
    }

    /// `transformer.rope` (§3.4.1): `x` `[batch, heads, seq, head_dim]` with a literal
    /// `head_dim`, `rotary_dim` even in `2…head_dim` (filled in as `head_dim` when left out),
    /// `positions` `[pb, seq]` with `pb` the literal `1` or `batch`, the `scaling` attributes, and
    /// `freq_factors` `[rotary_dim / 2]` only with `scaling: "none"`. The output has `x`'s shape.
    pub(super) fn rope(
        &mut self,
        x: &ValueInfo,
        positions: &ValueInfo,
        params: &[Option<Vec<i64>>],
    ) -> R<Vec<DimExpr>> {
        let mut ok = true;
        let head_dim = self.literal_dim("x", x, 3, "`head_dim`")?;
        let rotary = match self.attrs.int("rotary_dim") {
            Some(r) if r % 2 != 0 || r > head_dim => {
                return Err(self.attr_err(
                    ErrorCode::InvalidAttr,
                    "rotary_dim",
                    format!(
                        "`rotary_dim` is {r}; it must be even and between 2 and `head_dim` = {head_dim}"
                    ),
                ));
            }
            Some(r) => r,
            None if head_dim % 2 != 0 => {
                return Err(self.input_err(
                    ErrorCode::ShapeMismatch,
                    "x",
                    None,
                    format!(
                        "`head_dim` (dim 3 of `x`) is {head_dim}, which is odd; rotary embeddings rotate pairs, so give an even `rotary_dim` below it"
                    ),
                ));
            }
            None => {
                // The default, filled in for the runtime like `max_pool2d`'s `stride`.
                self.attrs.set("rotary_dim", AttrValue::Int(head_dim));
                head_dim
            }
        };
        if self
            .dim_equal(
                "positions",
                positions,
                1,
                &x.shape[2],
                "`seq` (dim 2 of `x`)",
            )
            .is_err()
        {
            ok = false;
        }
        let pb = &positions.shape[0];
        if pb.as_literal() != Some(1) && pb != &x.shape[0] {
            self.input_err(
                ErrorCode::BroadcastMismatch,
                "positions",
                None,
                format!(
                    "dim 0 of `positions` is `{pb}` ({}); it must be the literal 1 or provably equal to `batch` (dim 0 of `x`, `{}`)",
                    positions.shape_string(),
                    x.shape[0]
                ),
            );
            ok = false;
        }

        let scaling = self
            .attrs
            .enum_value("scaling")
            .unwrap_or("none")
            .to_owned();
        let (required, allowed): (&[&str], &[&str]) = match scaling.as_str() {
            "linear" => (&["factor"], &["factor"]),
            "ntk_by_parts" => (&SCALING_ATTRS, &SCALING_ATTRS),
            _ => (&[], &[]),
        };
        for name in SCALING_ATTRS {
            let present = self.attrs.get(name).is_some();
            if present && !allowed.contains(&name) {
                self.attr_err(
                    ErrorCode::InvalidAttr,
                    name,
                    format!("`{name}` is not allowed with `scaling: \"{scaling}\"`"),
                );
                ok = false;
            } else if !present && required.contains(&name) {
                self.diag(
                    ErrorCode::MissingAttr,
                    self.p.to_owned(),
                    Some(Item::Attr(name.to_owned())),
                    format!(
                        "`transformer.rope` with `scaling: \"{scaling}\"` needs attribute `{name}`"
                    ),
                );
                ok = false;
            }
        }
        if let (Some(low), Some(high)) = (
            self.attrs.float("low_freq_factor"),
            self.attrs.float("high_freq_factor"),
        ) && scaling == "ntk_by_parts"
            && high <= low
        {
            self.attr_err(
                ErrorCode::InvalidAttr,
                "high_freq_factor",
                format!(
                    "`high_freq_factor` is {high}; it must be greater than `low_freq_factor` ({low})"
                ),
            );
            ok = false;
        }

        if let Some(Some(shape)) = params.first() {
            if scaling != "none" {
                self.attr_err(
                    ErrorCode::InvalidAttr,
                    "scaling",
                    format!(
                        "the param `freq_factors` is a scaling of its own; it is allowed only with `scaling: \"none\"`, not \"{scaling}\""
                    ),
                );
                ok = false;
            }
            let want = [rotary / 2];
            if shape.as_slice() != want {
                self.param_err(
                    ErrorCode::ShapeMismatch,
                    "freq_factors",
                    format!(
                        "param `freq_factors` has shape {shape:?} but needs {want:?} (`rotary_dim / 2`, one factor per rotated pair)"
                    ),
                );
                ok = false;
            }
        }
        if ok { Ok(x.shape.clone()) } else { Err(Fail) }
    }

    /// `transformer.attention` (§3.4.2, "Shapes" and "Attributes"). Returns the shapes of `out`
    /// and, with the cache, of the `k_cache` and `v_cache` ports.
    pub(super) fn attention(&mut self, inputs: &[Vec<ValueInfo>]) -> R<Vec<Vec<DimExpr>>> {
        let get = |k: usize| inputs.get(k).and_then(|v| v.first()).cloned();
        let (Some(q), Some(k), Some(v)) = (get(0), get(1), get(2)) else {
            return Err(Fail);
        };
        let cache = match (get(3), get(4), get(5)) {
            (Some(kc), Some(vc), Some(past)) => Some((kc, vc, past)),
            (None, None, None) => None,
            // A partial group was reported by check 4.
            _ => return Err(Fail),
        };
        let mut ok = true;

        let batch = q.shape[0].clone();
        let n_heads = self.literal_dim("q", &q, 1, "`n_heads`")?;
        let n_kv_heads = self.literal_dim("k", &k, 1, "`n_kv_heads`")?;
        self.literal_dim("q", &q, 3, "`head_dim`")?;
        self.literal_dim("v", &v, 3, "`v_dim`")?;
        let kv_heads = k.shape[1].clone();
        let hd = q.shape[3].clone();
        if n_heads % n_kv_heads != 0 {
            self.input_err(
                ErrorCode::ShapeMismatch,
                "k",
                None,
                format!(
                    "`n_kv_heads` = {n_kv_heads} (dim 1 of `k`) must divide `n_heads` = {n_heads} (dim 1 of `q`)"
                ),
            );
            ok = false;
        }
        let batch_what = "`batch` (dim 0 of `q`)";
        ok &= self.dim_equal("k", &k, 0, &batch, batch_what).is_ok();
        ok &= self.dim_equal("v", &v, 0, &batch, batch_what).is_ok();
        ok &= self
            .dim_equal("v", &v, 1, &kv_heads, "`n_kv_heads` (dim 1 of `k`)")
            .is_ok();
        ok &= self
            .dim_equal("k", &k, 3, &hd, "`head_dim` (dim 3 of `q`)")
            .is_ok();
        ok &= self
            .dim_equal("v", &v, 2, &k.shape[2], "`kv_seq` (dim 2 of `k`)")
            .is_ok();

        let mask = self.attrs.enum_value("mask").unwrap_or("causal").to_owned();
        let window = self.attrs.get("window").is_some();
        if mask == "sliding" && !window {
            self.diag(
                ErrorCode::MissingAttr,
                self.p.to_owned(),
                Some(Item::Attr("window".into())),
                "`transformer.attention` with `mask: \"sliding\"` needs attribute `window`".into(),
            );
            ok = false;
        } else if mask != "sliding" && window {
            self.attr_err(
                ErrorCode::InvalidAttr,
                "window",
                format!("`window` is allowed only with `mask: \"sliding\"`, not \"{mask}\""),
            );
            ok = false;
        }

        let seq_what = "`seq` (dim 2 of `q`)";
        let mut ports = Vec::new();
        match &cache {
            None => {
                if mask != "none" {
                    let what = format!(
                        "{seq_what}; with `mask: \"{mask}\"` keys and queries are the same tokens, and"
                    );
                    ok &= self.dim_equal("k", &k, 2, &q.shape[2], &what).is_ok();
                }
            }
            Some((kc, vc, past)) => {
                ok &= self
                    .dim_equal(
                        "k",
                        &k,
                        2,
                        &q.shape[2],
                        &format!("{seq_what}; with the cache `k` holds the new tokens, and"),
                    )
                    .is_ok();
                ok &= self.dim_equal("k_cache", kc, 0, &batch, batch_what).is_ok();
                ok &= self.dim_equal("v_cache", vc, 0, &batch, batch_what).is_ok();
                ok &= self
                    .dim_equal("k_cache", kc, 1, &kv_heads, "`n_kv_heads` (dim 1 of `k`)")
                    .is_ok();
                ok &= self
                    .dim_equal("v_cache", vc, 1, &kv_heads, "`n_kv_heads` (dim 1 of `k`)")
                    .is_ok();
                ok &= self
                    .dim_equal("k_cache", kc, 3, &hd, "`head_dim` (dim 3 of `q`)")
                    .is_ok();
                ok &= self
                    .dim_equal("v_cache", vc, 3, &v.shape[3], "`v_dim` (dim 3 of `v`)")
                    .is_ok();
                ok &= self
                    .dim_equal(
                        "v_cache",
                        vc,
                        2,
                        &kc.shape[2],
                        "`max_ctx` (dim 2 of `k_cache`)",
                    )
                    .is_ok();
                if past.shape.len() != 1 || past.shape[0].as_literal() != Some(1) {
                    self.input_err(
                        ErrorCode::ShapeMismatch,
                        "past",
                        None,
                        format!(
                            "`past` has shape {}; it must be [1]",
                            shape_string(&past.shape)
                        ),
                    );
                    ok = false;
                }
                ports.push(kc.shape.clone());
                ports.push(vc.shape.clone());
            }
        }
        if !ok {
            return Err(Fail);
        }
        let mut shapes = vec![vec![
            batch,
            q.shape[1].clone(),
            q.shape[2].clone(),
            v.shape[3].clone(),
        ]];
        shapes.extend(ports);
        Ok(shapes)
    }
}

/// The `invalid_kv_cache` rule of §3.4.2 ("KV cache entries") for every `transformer.attention`
/// node with the cache, in the root scope and every `repeat` body: `k_cache` and `v_cache` each
/// name a state entry of the node's own scope, two different ones; the scope's `state_updates`
/// update each with exactly this node's port of the same name; and neither the entry nor the port
/// has any other use (node input, carry, `carry_out`, state update or graph output, anywhere).
/// Names never shadow each other (§2.6), so a reference names one value wherever it is.
pub(super) fn check_kv_caches(graph: &Graph, out: &mut Vec<Diagnostic>) {
    if !graph.opsets.iter().any(|(s, _)| s == "transformer") {
        return;
    }
    let mut uses: HashMap<&str, usize> = HashMap::new();
    for o in &graph.outputs {
        *uses.entry(o.value.as_str()).or_default() += 1;
    }
    for (_, v) in &graph.state_updates {
        *uses.entry(v.as_str()).or_default() += 1;
    }
    count_uses(&graph.nodes, &mut uses);
    check_scope(
        &graph.nodes,
        &graph.state,
        &graph.state_updates,
        "",
        &uses,
        out,
    );
}

fn count_uses<'g>(nodes: &'g [Node], uses: &mut HashMap<&'g str, usize>) {
    for node in nodes {
        match &node.kind {
            NodeKind::Op(op) => {
                for (_, r) in &op.inputs {
                    match r {
                        InputRef::One(s) => *uses.entry(s.as_str()).or_default() += 1,
                        InputRef::Many(list) => {
                            for s in list {
                                *uses.entry(s.as_str()).or_default() += 1;
                            }
                        }
                    }
                }
            }
            NodeKind::Repeat(r) => {
                let body = &r.body;
                let refs = r
                    .carry
                    .iter()
                    .chain(&body.state_updates)
                    .chain(&body.carry_out);
                for (_, v) in refs {
                    *uses.entry(v.as_str()).or_default() += 1;
                }
                count_uses(&body.nodes, uses);
            }
        }
    }
}

fn check_scope(
    nodes: &[Node],
    state: &[StateEntry],
    updates: &[(String, String)],
    base: &str,
    uses: &HashMap<&str, usize>,
    out: &mut Vec<Diagnostic>,
) {
    for (i, node) in nodes.iter().enumerate() {
        let p = format!("{base}/nodes/{i}");
        match &node.kind {
            NodeKind::Repeat(r) => {
                let body = &r.body;
                check_scope(
                    &body.nodes,
                    &body.state,
                    &body.state_updates,
                    &format!("{p}/body"),
                    uses,
                    out,
                );
            }
            NodeKind::Op(op) if op.op == "transformer.attention" => {
                let mut entries = Vec::new();
                for port in ["k_cache", "v_cache"] {
                    let Some((_, r)) = op.inputs.iter().find(|(n, _)| n == port) else {
                        continue;
                    };
                    let mut err = |msg: String| {
                        out.push(
                            Diagnostic::new(
                                ErrorCode::InvalidKvCache,
                                push_pointer(&format!("{p}/inputs"), port),
                                msg,
                            )
                            .with_node(&node.id)
                            .with_item(Item::Input(port.to_owned())),
                        );
                    };
                    let InputRef::One(name) = r else { continue };
                    if !state.iter().any(|e| &e.name == name) {
                        err(format!(
                            "input `{port}` is `{name}`, which is not a state entry of the node's scope; a KV cache must be one (§3.4.2), so that the node can write it in place"
                        ));
                        continue;
                    }
                    if entries.contains(name) {
                        err(format!(
                            "`k_cache` and `v_cache` both name the state entry `{name}`; they must be two different entries"
                        ));
                        continue;
                    }
                    entries.push(name.clone());
                    let port_ref = format!("{}:{port}", node.id);
                    let update = updates.iter().find(|(k, _)| k == name).map(|(_, v)| v);
                    if update != Some(&port_ref) {
                        err(format!(
                            "the state entry `{name}` must be updated by this node's port `{port_ref}` in the scope's `state_updates`{}",
                            update.map_or(String::new(), |v| format!(", not by `{v}`"))
                        ));
                        continue;
                    }
                    let entry_uses = uses.get(name.as_str()).copied().unwrap_or(0);
                    if entry_uses > 1 {
                        err(format!(
                            "the state entry `{name}` is read elsewhere too; a KV cache entry may have no reader besides this node, which overwrites it in place"
                        ));
                        continue;
                    }
                    let port_uses = uses.get(port_ref.as_str()).copied().unwrap_or(0);
                    if port_uses > 1 {
                        err(format!(
                            "the port `{port_ref}` is used elsewhere too; it may only update `{name}`"
                        ));
                    }
                }
            }
            NodeKind::Op(_) => {}
        }
    }
}
