//! The sampler of text generation (`docs/specs/pipelines.md` §2.5): llama.cpp's default chain
//! restricted to the samplers Polypous supports, in `f64`, with a total order on the candidates
//! and the draw from the Polypous generator (graph-ir.md §3.1.12).
//!
//! [`sample`] chooses one id from a position's logits:
//!
//! 1. **Check:** a NaN or `+∞` logit among the first `n_vocab`, or all of them `−∞`, is an error
//!    ([`SampleError`]; the pipeline reports it as `Internal` with the id and the step, §2.8).
//! 2. **Repeat penalty** over the distinct ids of the last `repeat_last_n` session tokens.
//! 3. **Greedy** (`temperature = 0` or the `greedy` kind): the first candidate in sorted order.
//! 4. **Top-k**, 5. **top-p**, 6. **min-p**, 7. **temperature**, 8. **draw** with
//!    `u = U(0)` of `stream_key(seed, step, "sample")`.
//!
//! The **sorted order** is by logit, highest first, then by id, lowest first (`−0.0` and `+0.0`
//! are equal logits). Every sum runs left to right in that order. Logits beyond `n_vocab` are
//! ignored.

use std::cmp::Ordering;

use polypous_ir::rng::{draw, stream_key, u53};

/// The label of the sampler's stream (§2.5 step 8): `stream_key(seed, step, "sample")`.
pub const SAMPLE_LABEL: &str = "sample";

/// The sampler kinds of a definition's sampler component (§2.5).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SamplerKind {
    /// The chain of §2.5 with the request's parameters.
    #[default]
    Standard,
    /// Steps 1–3 only: the penalized argmax. The other parameters and the seed are ignored.
    Greedy,
}

impl SamplerKind {
    /// `"standard"` or `"greedy"`.
    pub fn as_str(self) -> &'static str {
        match self {
            SamplerKind::Standard => "standard",
            SamplerKind::Greedy => "greedy",
        }
    }
}

impl From<&polypous_polyp::model::SamplerComponent> for SamplerKind {
    fn from(c: &polypous_polyp::model::SamplerComponent) -> Self {
        match c {
            polypous_polyp::model::SamplerComponent::Standard {} => SamplerKind::Standard,
            polypous_polyp::model::SamplerComponent::Greedy {} => SamplerKind::Greedy,
        }
    }
}

/// The parameters of one draw, after the request's fields and the defaults (§2.1). The ranges
/// are the request's: [`TextRequest::validate`](crate::TextRequest::validate) checks them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplerParams {
    /// Exactly `0` (greedy), or `1e-6`–`100`.
    pub temperature: f64,
    /// `0` turns it off.
    pub top_k: u32,
    /// `1` turns it off.
    pub top_p: f64,
    /// `0` turns it off.
    pub min_p: f64,
    /// `1` turns it off.
    pub repeat_penalty: f64,
    /// `0` turns it off.
    pub repeat_last_n: u32,
}

impl Default for SamplerParams {
    /// The built-in defaults of §2.1 (llama.cpp's `common_params_sampling`).
    fn default() -> Self {
        SamplerParams {
            temperature: 0.8,
            top_k: 40,
            top_p: 0.95,
            min_p: 0.05,
            repeat_penalty: 1.0,
            repeat_last_n: 64,
        }
    }
}

/// Why a draw failed (§2.5 step 1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SampleError {
    /// A NaN logit at this id.
    NaN(u32),
    /// A `+∞` logit at this id.
    PosInf(u32),
    /// Every logit is `−∞`.
    AllNegInf,
    /// Fewer logits than `n_vocab`, or `n_vocab` is 0.
    TooFewLogits {
        /// The number of logits.
        logits: usize,
        /// `n_vocab`.
        n_vocab: u32,
    },
}

impl std::fmt::Display for SampleError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SampleError::NaN(id) => write!(f, "the logit of id {id} is NaN"),
            SampleError::PosInf(id) => write!(f, "the logit of id {id} is +inf"),
            SampleError::AllNegInf => f.write_str("every logit is -inf"),
            SampleError::TooFewLogits { logits, n_vocab } => {
                write!(f, "{logits} logits for a vocabulary of {n_vocab} ids")
            }
        }
    }
}

impl std::error::Error for SampleError {}

/// The sorted order (§2.5): logit highest first, then id lowest first. A total order also for
/// NaN (after every number), which only parameters outside the request's ranges can produce
/// (a NaN or infinite penalty), so that the sort can't panic.
fn sorted_order(a: &(u32, f64), b: &(u32, f64)) -> Ordering {
    let by_logit = match (a.1.is_nan(), b.1.is_nan()) {
        (false, false) => b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal),
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
    };
    by_logit.then(a.0.cmp(&b.0))
}

/// Chooses one id from `logits` (§2.5).
///
/// `logits` holds at least `n_vocab` values (the rest are ignored); `recent` is the session's
/// tokens, oldest first (the penalty window is its last `repeat_last_n` ids; ids ≥ `n_vocab` are
/// ignored); `step` is the number of tokens the request sampled before.
///
/// # Errors
///
/// [`SampleError`] for a NaN or `+∞` logit (the lowest such id), for all `−∞`, and for fewer
/// logits than `n_vocab`.
pub fn sample(
    logits: &[f32],
    n_vocab: u32,
    recent: &[u32],
    params: &SamplerParams,
    kind: SamplerKind,
    seed: u64,
    step: u64,
) -> Result<u32, SampleError> {
    let n = n_vocab as usize;
    if n == 0 || logits.len() < n {
        return Err(SampleError::TooFewLogits {
            logits: logits.len(),
            n_vocab,
        });
    }
    // 1. Check.
    let mut l: Vec<f64> = Vec::with_capacity(n);
    let mut any_finite_or_neg = false;
    for (id, &x) in logits[..n].iter().enumerate() {
        // `id < n_vocab ≤ u32::MAX`.
        let id = id as u32;
        if x.is_nan() {
            return Err(SampleError::NaN(id));
        }
        if x == f32::INFINITY {
            return Err(SampleError::PosInf(id));
        }
        any_finite_or_neg |= x != f32::NEG_INFINITY;
        l.push(f64::from(x));
    }
    if !any_finite_or_neg {
        return Err(SampleError::AllNegInf);
    }
    // 2. Repeat penalty.
    let r = params.repeat_penalty;
    if r != 1.0 && params.repeat_last_n > 0 {
        let window = (params.repeat_last_n as usize).min(recent.len());
        let mut seen = vec![false; n];
        for &id in &recent[recent.len() - window..] {
            let i = id as usize;
            if i < n && !seen[i] {
                seen[i] = true;
                l[i] = if l[i] <= 0.0 { l[i] * r } else { l[i] / r };
            }
        }
    }
    // 3. Greedy: the first candidate in sorted order (the highest logit, the lowest id on ties).
    if params.temperature == 0.0 || kind == SamplerKind::Greedy {
        let mut best = 0usize;
        for (i, &x) in l.iter().enumerate().skip(1) {
            if x > l[best] {
                best = i;
            }
        }
        return Ok(best as u32);
    }
    let mut c: Vec<(u32, f64)> = l
        .into_iter()
        .enumerate()
        .map(|(i, x)| (i as u32, x))
        .collect();
    // 4. Top-k: select the first `top_k` in the (total) sorted order, then sort only those.
    let k = params.top_k as usize;
    if k > 0 && k < c.len() {
        c.select_nth_unstable_by(k - 1, sorted_order);
        c.truncate(k);
    }
    c.sort_unstable_by(sorted_order);
    // 5. Top-p on the weights at temperature 1. `c[0]` is finite: the penalty keeps finite
    // logits finite and `−∞` as `−∞`, and not every logit is `−∞`.
    if params.top_p < 1.0 {
        let m = c[0].1;
        let total: f64 = c.iter().map(|&(_, x)| (x - m).exp()).sum();
        let threshold = params.top_p * total;
        let mut running = 0.0;
        let mut keep = c.len();
        for (i, &(_, x)) in c.iter().enumerate() {
            running += (x - m).exp();
            if running >= threshold {
                keep = i + 1;
                break;
            }
        }
        c.truncate(keep.max(1));
    }
    // 6. Min-p in logit space.
    if params.min_p > 0.0 {
        let bound = c[0].1 + params.min_p.ln();
        // The kept candidates are a prefix of the sorted order, and `c[0]` is always kept
        // (`ln(min_p) ≤ 0`).
        let keep = c.iter().take_while(|&&(_, x)| x >= bound).count();
        c.truncate(keep.max(1));
    }
    // 7. Temperature.
    let t = params.temperature;
    for e in &mut c {
        e.1 /= t;
    }
    // 8. Draw.
    let m = c[0].1;
    let w: Vec<f64> = c.iter().map(|&(_, x)| (x - m).exp()).collect();
    let total: f64 = w.iter().sum();
    let u = u53(draw(stream_key(seed, step, SAMPLE_LABEL), 0));
    let target = u * total;
    let mut running = 0.0;
    for (i, &wi) in w.iter().enumerate() {
        running += wi;
        if running >= target {
            return Ok(c[i].0);
        }
    }
    // Rounding left none: the last candidate with a weight above 0 (`c[0]` has weight 1).
    let last = w.iter().rposition(|&wi| wi > 0.0).unwrap_or(0);
    Ok(c[last].0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(temperature: f64, top_k: u32, top_p: f64, min_p: f64) -> SamplerParams {
        SamplerParams {
            temperature,
            top_k,
            top_p,
            min_p,
            repeat_penalty: 1.0,
            repeat_last_n: 0,
        }
    }

    fn s(logits: &[f32], params: SamplerParams, seed: u64) -> u32 {
        sample(
            logits,
            logits.len() as u32,
            &[],
            &params,
            SamplerKind::Standard,
            seed,
            0,
        )
        .unwrap()
    }

    #[test]
    fn greedy_ties_go_to_the_lowest_id() {
        assert_eq!(s(&[1.0, 3.0, 3.0, 2.0], p(0.0, 40, 0.95, 0.05), 0), 1);
        // −0.0 and +0.0 are equal logits.
        assert_eq!(
            s(&[-0.0, 0.0, f32::NEG_INFINITY], p(0.0, 0, 1.0, 0.0), 0),
            0
        );
        assert_eq!(s(&[0.0, -0.0], p(0.0, 0, 1.0, 0.0), 0), 0);
        // The greedy kind ignores temperature, top-k, top-p, min-p and the seed.
        for seed in [0, 1, u64::MAX] {
            let r = sample(
                &[0.0, 5.0, 5.0],
                3,
                &[],
                &p(5.0, 1, 0.1, 0.9),
                SamplerKind::Greedy,
                seed,
                seed,
            );
            assert_eq!(r, Ok(1));
        }
    }

    #[test]
    fn top_k_inside_a_tie_keeps_the_lower_ids() {
        // top_k = 2 of four equal logits keeps ids 0 and 1; top_p 0 then keeps the first.
        for seed in 0..50 {
            let id = s(&[2.0, 2.0, 2.0, 2.0], p(1.0, 2, 1.0, 0.0), seed);
            assert!(id <= 1, "{id}");
            assert_eq!(s(&[2.0, 2.0, 2.0, 2.0], p(1.0, 3, 0.0, 0.0), seed), 0);
        }
    }

    #[test]
    fn top_p_reached_exactly_keeps_the_shortest_prefix() {
        // Four equal weights: 0.5 of the sum is reached exactly after two.
        let logits = [1.0, 1.0, 1.0, 1.0];
        let mut seen = [false; 4];
        for seed in 0..200 {
            seen[s(&logits, p(1.0, 0, 0.5, 0.0), seed) as usize] = true;
        }
        assert_eq!(seen, [true, true, false, false]);
        // The next f64 above 0.5 needs a third.
        let above = f64::from_bits(0.5f64.to_bits() + 1);
        let mut seen = [false; 4];
        for seed in 0..200 {
            seen[s(&logits, p(1.0, 0, above, 0.0), seed) as usize] = true;
        }
        assert_eq!(seen, [true, true, true, false]);
    }

    #[test]
    fn min_p_one_keeps_only_the_maximum_and_drops_neg_inf() {
        for seed in 0..100 {
            let id = s(&[1.0, 3.0, 3.0, 2.0], p(1.0, 0, 1.0, 1.0), seed);
            assert!(id == 1 || id == 2);
            let id = s(&[0.0, f32::NEG_INFINITY, 0.0], p(1.0, 0, 1.0, 1e-300), seed);
            assert_ne!(id, 1);
        }
    }

    #[test]
    fn penalty_sign_rule_and_window() {
        let params = SamplerParams {
            temperature: 0.0,
            repeat_penalty: 2.0,
            repeat_last_n: 1,
            ..SamplerParams::default()
        };
        // id 0's 3.0 becomes 1.5 (l / r) below id 1's 2.0; only the last token is penalized.
        let r = sample(
            &[3.0, 2.0],
            2,
            &[1, 0],
            &params,
            SamplerKind::Standard,
            0,
            0,
        );
        assert_eq!(r, Ok(1));
        let r = sample(
            &[3.0, 2.0],
            2,
            &[0, 1],
            &params,
            SamplerKind::Standard,
            0,
            0,
        );
        assert_eq!(r, Ok(0));
        // At or below 0 the logit is multiplied: −1 becomes −2, below id 1's −1.5.
        let r = sample(&[-1.0, -1.5], 2, &[0], &params, SamplerKind::Standard, 0, 0);
        assert_eq!(r, Ok(1));
        // Ids ≥ n_vocab in the session are ignored.
        let r = sample(&[3.0, 2.0], 2, &[7], &params, SamplerKind::Standard, 0, 0);
        assert_eq!(r, Ok(0));
    }

    #[test]
    fn errors() {
        let params = SamplerParams::default();
        let run = |l: &[f32]| sample(l, l.len() as u32, &[], &params, SamplerKind::Greedy, 0, 0);
        assert_eq!(
            run(&[0.0, f32::NAN, f32::INFINITY]),
            Err(SampleError::NaN(1))
        );
        assert_eq!(run(&[f32::INFINITY, f32::NAN]), Err(SampleError::PosInf(0)));
        assert_eq!(
            run(&[f32::NEG_INFINITY, f32::NEG_INFINITY]),
            Err(SampleError::AllNegInf)
        );
        // Logits beyond n_vocab are ignored.
        let r = sample(
            &[1.0, 2.0, f32::NAN],
            2,
            &[],
            &params,
            SamplerKind::Greedy,
            0,
            0,
        );
        assert_eq!(r, Ok(1));
        let r = sample(&[1.0], 2, &[], &params, SamplerKind::Greedy, 0, 0);
        assert!(matches!(r, Err(SampleError::TooFewLogits { .. })));
    }

    #[test]
    fn the_draw_uses_u0_of_the_sample_stream() {
        // Two equal weights: id 0 if u < 0.5, else id 1.
        for seed in 0..64u64 {
            for step in [0u64, 1, 1 << 32] {
                let u = u53(draw(stream_key(seed, step, "sample"), 0));
                let r = sample(
                    &[0.0, 0.0],
                    2,
                    &[],
                    &p(1.0, 0, 1.0, 0.0),
                    SamplerKind::Standard,
                    seed,
                    step,
                );
                assert_eq!(r, Ok(u32::from(u > 0.5)), "seed {seed} step {step} u {u}");
            }
        }
    }
}
