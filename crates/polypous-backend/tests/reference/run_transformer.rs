//! Runner of `transformer.rope` and `transformer.attention` (graph-ir.md §3.4) for the forward
//! reference test `tests/reference_transformer.rs`. The ops are inference only (§3.1.11), so there
//! is no gradient test; the harness checks that tracked inputs are refused instead.
//!
//! The sidecars hold the attributes as written in a graph; [`run`] fills in the defaults the way
//! `polypous_ir::Analysis` does (`rotary_dim` = `head_dim`, `scaling` = `none`) and reads `past`
//! like the runtime will. Attention cases with the cache return `out`, then the `k_cache` and
//! `v_cache` ports (fixture outputs `new_k_cache`, `new_v_cache`, testing-strategy.md §3.11).

use super::common::Case;
use polypous_backend::ops::{
    AttentionMask, AttentionOptions, KvCache, RopeOptions, RopeScaling, RopeStyle,
};
use polypous_backend::{DynTensor, TensorError};

fn float(case: &Case, name: &str) -> Option<f64> {
    case.attributes.get(name).map(|v| {
        v.as_f64()
            .unwrap_or_else(|| panic!("{}/{}: {name} is not a number", case.op, case.name))
    })
}

fn text<'a>(case: &'a Case, name: &str) -> Option<&'a str> {
    case.attributes.get(name).and_then(|v| v.as_str())
}

/// The `transformer.rope` attributes of a case, for an `x` with `head_dim`.
pub fn rope_options(case: &Case, head_dim: usize) -> RopeOptions {
    let style = match text(case, "style") {
        Some("rotate_half") => RopeStyle::RotateHalf,
        Some("interleaved") => RopeStyle::Interleaved,
        other => panic!("{}: style {other:?}", case.name),
    };
    let scaling = match text(case, "scaling").unwrap_or("none") {
        "none" => RopeScaling::None,
        "linear" => RopeScaling::Linear {
            factor: float(case, "factor").expect("factor"),
        },
        "ntk_by_parts" => RopeScaling::NtkByParts {
            factor: float(case, "factor").expect("factor"),
            low_freq_factor: float(case, "low_freq_factor").expect("low_freq_factor"),
            high_freq_factor: float(case, "high_freq_factor").expect("high_freq_factor"),
            original_max_position: case
                .int("original_max_position")
                .expect("original_max_position") as u64,
        },
        other => panic!("{}: scaling {other}", case.name),
    };
    RopeOptions {
        style,
        theta: float(case, "theta").expect("theta"),
        rotary_dim: case.int("rotary_dim").map_or(head_dim, |r| r as usize),
        scaling,
    }
}

/// The `transformer.attention` attributes of a case.
pub fn attention_options(case: &Case) -> AttentionOptions {
    let mask = match text(case, "mask") {
        Some("none") => AttentionMask::None,
        Some("causal") => AttentionMask::Causal,
        Some("sliding") => AttentionMask::Sliding {
            window: case.int("window").expect("window") as usize,
        },
        other => panic!("{}: mask {other:?}", case.name),
    };
    AttentionOptions {
        mask,
        scale: float(case, "scale"),
        softcap: float(case, "softcap"),
    }
}

/// Runs one case: inputs in the op's order, then the params.
pub fn run(case: &Case, inputs: Vec<DynTensor>) -> Result<Vec<DynTensor>, TensorError> {
    let mut inputs = inputs.into_iter();
    let mut next = || inputs.next().expect("an input of the case");
    match case.op.as_str() {
        "transformer.rope" => {
            let (x, positions) = (next(), next());
            let freq_factors = (!case.params.is_empty()).then(&mut next);
            let options = rope_options(case, x.shape()[3]);
            Ok(vec![x.rope(&positions, freq_factors.as_ref(), &options)?])
        }
        "transformer.attention" => {
            let (q, k, v) = (next(), next(), next());
            let options = attention_options(case);
            let cache = if case.input_names.len() == 6 {
                let (k_cache, v_cache, past) = (next(), next(), next());
                Some(KvCache {
                    k_cache,
                    v_cache,
                    past: past.read_past()?,
                })
            } else {
                None
            };
            let output = q.attention(k, v, cache, &options)?;
            let mut outs = vec![output.out];
            if let Some((k_cache, v_cache)) = output.cache {
                outs.extend([k_cache, v_cache]);
            }
            Ok(outs)
        }
        other => panic!("not a transformer op: {other}"),
    }
}
