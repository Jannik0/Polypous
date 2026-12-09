#!/usr/bin/env python3
"""Sampler reference fixtures (docs/testing-strategy.md §3.15).

    python tools/reference/gen_sampler.py            # rewrites fixtures/small/sampler/
    python tools/reference/gen_sampler.py --check    # regenerates into a temporary directory and compares

A Python implementation of the text-generation sampler of docs/specs/pipelines.md §2.5, in `f64`,
written from the spec (not from llama.cpp), with the draw from the Polypous generator
(`polyrng.py`, graph-ir.md §3.1.12). It writes, per case, the logits (`F32`, exact bits) and the
session's tokens, and per run the parameters, seed and step and the chosen id (or the error).
Polypous's sampler must choose the identical id.

Standard library only (no NumPy or PyTorch): the logits come from the generator's exact uniform
values, the safetensors files are written with `struct`, and `exp`/`log` are Python's `math`
(the platform's). The generator stops if any run's choice sits closer to a boundary than
`MARGIN` (relative), so the last-bit differences of `exp` between platforms, and the summation
order, can't change a committed result. Runs that hit a boundary exactly by design use weights
that are exact in every implementation (equal logits, `-inf`) and say so (`exact_boundary`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import struct
import sys
import tempfile
from dataclasses import dataclass, field
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)

import fixturelib  # noqa: E402
import polyrng  # noqa: E402

GENERATOR = "tools/reference/gen_sampler.py"
DEFAULT_OUT = os.path.join(REPO, "fixtures", "small", "sampler")
SCHEMA_VERSION = 1
LABEL = "sample"
# A choice must be at least this far (relative to the sum it is compared with) from the next
# boundary, unless the run is an exact boundary by design. exp's last bit (≤ 1 ulp per term) and
# the summation order move sums by about n · 2^-52 relative; 1e-9 covers 128k terms with room.
MARGIN = 1e-9

# pipelines.md §2.1: the sampler fields, their ranges and defaults (llama.cpp's). Temperature is
# exactly 0 (greedy) or in [1e-6, 100] (owner decision on the sampler).
MIN_TEMPERATURE = 1e-6
DEFAULTS = {"temperature": 0.8, "top_k": 40, "top_p": 0.95, "min_p": 0.05, "repeat_penalty": 1.0, "repeat_last_n": 64}
PARAM_KEYS = tuple(DEFAULTS)
SAMPLERS = ("standard", "greedy")


class SamplerError(Exception):
    """An error of pipelines.md §2.8 (the sampler's: `Internal`)."""

    def __init__(self, kind: str, details: str):
        super().__init__(details)
        self.kind = kind


# =============================================================================================
# The reference (pipelines.md §2.5)


@dataclass
class Trace:
    """What a run's steps did, for debugging a consumer (not compared): candidates after each
    filtering step (null where the step didn't run), the draw's `U(0)` as its 53-bit integer
    (`u = u53 · 2^-53`), and the relative margins of the decisions near a boundary."""
    greedy: bool = False
    top_k: int | None = None
    top_p: int | None = None
    min_p: int | None = None
    u53: int | None = None
    margins: dict[str, float] = field(default_factory=dict)
    exact: list[str] = field(default_factory=list)


def f32_to_f64(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def to_f32(x: float) -> float:
    """`x` rounded to the nearest `f32` (ties to even), as a Python float."""
    return struct.unpack("<f", struct.pack("<f", x))[0]


def sample(logits: list[float], tokens: list[int], sampler: str, p: dict[str, Any], seed: int, step: int,
           survivors: list[tuple[int, float]] | None = None) -> tuple[int, Trace]:
    """pipelines.md §2.5 in f64. `logits` are the f32 values (as Python floats), `tokens` the
    session's tokens, `p` the six sampler fields. Returns the chosen id and the trace, or raises
    SamplerError. `survivors`, if given, receives the candidates and their logits after step 7."""
    t = Trace()
    # 1. Check.
    if any(math.isnan(x) or x == math.inf for x in logits):
        raise SamplerError("Internal", "a NaN or +inf logit")
    if all(x == -math.inf for x in logits):
        raise SamplerError("Internal", "every logit is -inf")
    l = list(logits)
    # 2. Repeat penalty.
    r, last_n = p["repeat_penalty"], p["repeat_last_n"]
    if r != 1 and last_n > 0:
        for i in set(tokens[-last_n:]):
            l[i] = l[i] * r if l[i] <= 0 else l[i] / r
    cand = sorted(range(len(l)), key=lambda i: (-l[i], i))  # the sorted order
    # 3. Greedy.
    if p["temperature"] == 0 or sampler == "greedy":
        t.greedy = True
        return cand[0], t
    # 4. Top-k.
    k = p["top_k"]
    if 0 < k < len(cand):
        cand = cand[:k]
        t.top_k = len(cand)
    # 5. Top-p (sums left to right in sorted order).
    if p["top_p"] < 1:
        m = l[cand[0]]
        w = [math.exp(l[i] - m) for i in cand]
        total = fsum_sorted(w)
        thr = p["top_p"] * total
        # The running sum over all of them is `total` (same order) ≥ thr, so some prefix reaches it.
        run, prev, n = 0.0, 0.0, len(cand)
        for j, x in enumerate(w):
            prev, run = run, run + x
            if run >= thr:
                n = j + 1
                break
        if run == thr or all(x in (0.0, 1.0) for x in w):
            t.exact.append("top_p")  # every implementation computes these sums exactly
        t.margins["top_p"] = min(run - thr, thr - prev if n > 1 else math.inf) / total
        cand = cand[:n]
        t.top_p = len(cand)
    # 6. Min-p.
    if p["min_p"] > 0:
        m = l[cand[0]]
        thr = m + math.log(p["min_p"])
        kept = [i for i in cand if l[i] >= thr]
        finite = [abs(l[i] - thr) for i in cand if math.isfinite(l[i])]
        scale = max(1.0, abs(thr)) if math.isfinite(thr) else 1.0
        near = min(finite) / scale if finite else math.inf
        if p["min_p"] == 1:
            t.exact.append("min_p")  # ln 1 = 0 exactly: the threshold is the largest logit
        elif any(l[i] == thr for i in cand):
            t.exact.append("min_p")
            near = min((abs(l[i] - thr) / scale for i in cand if math.isfinite(l[i]) and l[i] != thr), default=math.inf)
        t.margins["min_p"] = near
        cand = kept
        t.min_p = len(cand)
    # 7. Temperature.
    T = p["temperature"]
    lt = {i: l[i] / T for i in cand}
    if any(math.isinf(v) and v > 0 for v in lt.values()):
        # Can't happen: temperature is 0 or in [1e-6, 100] (owner decision), so |l / T| ≤ 3.4e44.
        raise RuntimeError(f"temperature {T}: outside [1e-6, 100], which request validation rejects")
    if survivors is not None:  # for the llama.cpp cross-check: the candidates the draw sees
        survivors.extend((i, lt[i]) for i in cand)
    # 8. Draw.
    m = lt[cand[0]]
    w = [math.exp(lt[i] - m) for i in cand]
    S = fsum_sorted(w)
    if all(x in (0.0, 1.0) for x in w):
        t.exact.append("draw")  # weights 1 and 0: the sums are exact everywhere
    z = polyrng.draw(polyrng.stream_key(seed, step, LABEL), 0)
    t.u53 = z >> 11
    target = polyrng.u53(z) * S
    run, choice = 0.0, None
    for j, x in enumerate(w):
        prev = run
        run += x
        if run >= target:
            choice = j
            t.margins["draw"] = min(run - target, target - prev if j > 0 else math.inf) / S
            break
    if choice is None:
        choice = max(j for j, x in enumerate(w) if x > 0)
        t.margins["draw"] = 0.0
        t.exact.append("draw_fallback")
    return cand[choice], t


def fsum_sorted(w: list[float]) -> float:
    """Σ w left to right (sorted order), plain f64 additions."""
    s = 0.0
    for x in w:
        s += x
    return s


# =============================================================================================
# Inputs: logits from the Polypous generator's exact uniform values


def uniform(seed: int, label: str, n: int) -> list[float]:
    key = polyrng.stream_key(seed, 0, label)
    return [polyrng.u24(polyrng.draw(key, i)) for i in range(n)]


def random_logits(seed: int, n: int, scale: float = 8.0, peaks: int = 8, lift: float = 2.0) -> list[float]:
    """Logits like a model's (a broad bulk and a few high peaks), exact in f64 and rounded once to
    f32: (u1 + u2 − 1) · scale for the bulk (triangular on (−scale, scale)), and `peaks` ids raised
    by `lift` · scale (plus 0.25 per peak). Platform-independent: only u24 values, sums and
    multiplications by powers of two (and by `lift`, rounded once to f32)."""
    a, b = uniform(seed, "bulk_a", n), uniform(seed, "bulk_b", n)
    out = [(x + y - 1.0) * scale for x, y in zip(a, b)]
    pk = uniform(seed, "peaks", peaks)
    for j, u in enumerate(pk):
        out[int(u * n)] += lift * scale + j * 0.25
    return [to_f32(x) for x in out]


def history(seed: int, n_vocab: int, length: int, hot: list[int]) -> list[int]:
    """A session's tokens: `length` ids, every third one from `hot` (so the penalty window has repeats)."""
    u = uniform(seed, "tokens", length)
    return [hot[i % len(hot)] if i % 3 == 0 else int(x * n_vocab) for i, x in enumerate(u)]


# =============================================================================================
# Cases


def params(**kw: Any) -> dict[str, Any]:
    p = dict(DEFAULTS)
    for k, v in kw.items():
        if k not in p:
            raise KeyError(k)
        p[k] = v
    return p


OFF = {"temperature": 1.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "repeat_penalty": 1.0, "repeat_last_n": 0}


def only(**kw: Any) -> dict[str, Any]:
    """Every step off (temperature 1, no top-k/top-p/min-p, no penalty) except the ones given."""
    p = dict(OFF)
    p.update(kw)
    return p


@dataclass
class Run:
    name: str
    params: dict[str, Any]
    seed: int = 0
    step: int = 0
    sampler: str = "standard"
    description: str = ""


@dataclass
class Case:
    name: str
    description: str
    logits: list[float]
    tokens: list[int]
    runs: list[Run]
    notes: str = ""


NEG = -math.inf
SEEDS = (0, 1, 42, 2**53 - 1, 2**64 - 1)


def seeded(prefix: str, p: dict[str, Any], seeds=SEEDS, steps=(0, 1, 7, 1000)) -> list[Run]:
    return [Run(f"{prefix}_s{si}_t{st}", p, seed=s, step=st) for si, s in enumerate(seeds) for st in steps]


def cases() -> list[Case]:
    out: list[Case] = []

    # --- every step alone and in the chain, on a small vocabulary
    small = [to_f32(x) for x in (2.0, 1.5, 1.25, 0.5, 0.0, -0.5, -1.0, -3.0, 3.0, -8.0, 1.0, 0.25)]
    runs = [Run("greedy_kind", params(), sampler="greedy", description="the greedy kind: argmax, other fields ignored"),
            Run("temperature_0", params(temperature=0.0), description="temperature 0: the argmax"),
            Run("greedy_kind_ignores_sampling_fields", params(temperature=5.0, top_k=1, top_p=0.1, min_p=0.9), sampler="greedy")]
    for k in (1, 2, 5, 11, 12, 13, 1_048_576):
        runs.append(Run(f"top_k_{k}", only(top_k=k), seed=7, description=f"top-k {k} alone (12 candidates)"))
    for tp in (0.0, 0.3, 0.6, 0.9, 0.999):
        runs.append(Run(f"top_p_{tp}", only(top_p=tp), seed=11, description=f"top-p {tp} alone"))
    for mp in (0.01, 0.1, 0.3, 0.6, 1.0):
        runs.append(Run(f"min_p_{mp}", only(min_p=mp), seed=13, description=f"min-p {mp} alone"))
    for temp in (MIN_TEMPERATURE, 0.05, 0.5, 1.0, 2.0, 100.0):
        runs.append(Run(f"temperature_{temp}", only(temperature=temp), seed=17, description=f"temperature {temp} alone"))
    runs += seeded("defaults", params())
    runs += seeded("chain", params(temperature=1.3, top_k=6, top_p=0.9, min_p=0.02), seeds=(3, 2**64 - 1), steps=(0, 5))
    out.append(Case("steps_small", "Each step alone and the full chain on 12 hand-written logits (the largest is id 8)",
                    small, [], runs))

    # --- ties
    tie = [to_f32(x) for x in (1.0, 2.0, 2.0, 1.0, 2.0, 0.0, 1.0, 2.0)]
    runs = [Run("greedy_lowest_id", params(temperature=0.0), description="four ids share the largest logit: the lowest (1)"),
            Run("top_k_2_of_tie", only(top_k=2), seed=5, description="top-k cuts inside a tie: ids 1 and 2 stay"),
            Run("top_k_5_cuts_next_tie", only(top_k=5), seed=5, description="top-k 5: the four 2.0s and id 0 (lowest of the 1.0s)"),
            Run("min_p_1_keeps_the_tie", only(min_p=1.0), seed=5, description="min-p 1 keeps exactly the ids equal to the largest logit")]
    for s in range(6):
        runs.append(Run(f"draw_in_tie_{s}", only(min_p=1.0), seed=100 + s, description="a draw among four equal weights, in id order"))
    out.append(Case("ties", "Equal logits at every cut-off: the sorted order breaks ties by the lower id", tie, [], runs))

    # --- exact top-p boundary: weights 1 (equal logits) and 0 (-inf)
    flat = [to_f32(0.5)] * 4 + [NEG] * 4
    runs = [Run("top_p_exactly_half", only(top_p=0.5), seed=9, description="Σ w = 4; 0.5 · 4 = 2 reached exactly by two candidates: two stay"),
            Run("top_p_just_above_half", only(top_p=0.5000000000000001), seed=9, description="the next f64 above 0.5: three stay"),
            Run("top_p_quarter", only(top_p=0.25), seed=9, description="0.25 · 4 = 1 reached by the first: one stays"),
            Run("top_p_0", only(top_p=0.0), seed=9, description="top-p 0 keeps one candidate"),
            Run("min_p_1", only(min_p=1.0), seed=9, description="min-p 1: the four equal ids stay, the -inf ones go"),
            Run("min_p_small_drops_inf", only(min_p=1e-300), seed=9, description="any min-p > 0 drops -inf logits")]
    for s in range(4):
        runs.append(Run(f"draw_{s}", only(), seed=200 + s, description="a draw over 4 equal weights and 4 zero weights"))
    out.append(Case("exact_boundaries", "Weights that are exact in every implementation (1 and 0), so the boundaries are hit exactly",
                    flat, [], runs, notes="top-p and the draw compare exact sums here; exact_boundary lists them"))

    # --- penalties
    pen = [to_f32(x) for x in (3.0, 2.9, -1.0, 0.0, 1.0, -2.0, NEG, 2.5)]
    toks = [0, 0, 2, 3, 6, 4, 0, 1]
    runs = [Run("no_penalty_argmax", params(temperature=0.0), description="without a penalty the argmax is id 0"),
            Run("penalty_flips_argmax", params(temperature=0.0, repeat_penalty=1.25, repeat_last_n=64),
                description="ids 0 and 1 are in the window: 3.0 / 1.25 = 2.4 and 2.9 / 1.25 = 2.32 fall below id 7's 2.5"),
            Run("window_of_2", params(temperature=0.0, repeat_penalty=1.5, repeat_last_n=2),
                description="the window is the last two tokens (0, 1): 3.0/1.5 = 2, 2.9/1.5 < 2.5, id 7 wins"),
            Run("window_of_1", params(temperature=0.0, repeat_penalty=1.5, repeat_last_n=1),
                description="the window is token 1 only: id 0 (3.0) still wins"),
            Run("window_longer_than_session", params(temperature=0.0, repeat_penalty=2.0, repeat_last_n=1_048_576),
                description="a window longer than the session covers every token"),
            Run("penalty_1_is_off", params(temperature=0.0, repeat_penalty=1.0, repeat_last_n=64)),
            Run("last_n_0_is_off", params(temperature=0.0, repeat_penalty=5.0, repeat_last_n=0)),
            Run("penalty_below_1_boosts", params(temperature=0.0, repeat_penalty=0.5, repeat_last_n=3),
                description="r < 1: a positive logit in the window grows (l / r = 6 for id 0), a negative one moves toward 0 (l · r)"),
            Run("penalty_100", params(temperature=0.0, repeat_penalty=100.0, repeat_last_n=64)),
            Run("negative_and_zero_logits", only(repeat_penalty=4.0, repeat_last_n=8, min_p=0.001), seed=31,
                description="0 stays 0, -1 becomes -4, -inf stays -inf (id 6)")]
    runs += seeded("penalty_chain", params(repeat_penalty=1.3, repeat_last_n=4), seeds=(1, 2), steps=(0, 3))
    out.append(Case("penalties", "The repeat penalty: windows, values, the sign rule, -inf", pen, toks, runs))
    out.append(Case("penalty_empty_session", "A session without tokens: the penalty window is empty", pen, [],
                    [Run("empty_window", params(temperature=0.0, repeat_penalty=2.0, repeat_last_n=64)),
                     Run("empty_window_draw", params(repeat_penalty=2.0, repeat_last_n=64), seed=4)]))

    # --- extreme logits
    big = 3.4028234663852886e38  # the largest finite f32
    ext = [to_f32(x) for x in (big, big * 0.999, -big, 1e-3, NEG, 1e30, -1e30, 0.0)]
    runs = [Run("greedy_max_f32", params(temperature=0.0)),
            Run("draw_huge_range", only(), seed=1, description="exp(l - m) underflows to 0 for all but the largest"),
            Run("min_p_huge", only(min_p=0.5), seed=1),
            Run("top_p_huge", only(top_p=0.5), seed=1),
            Run("min_temperature_huge", only(temperature=MIN_TEMPERATURE), seed=1,
                description="the smallest temperature on logits at the f32 limit: l / T stays finite (3.4e44)")]
    out.append(Case("extreme", "Logits near the f32 range and -inf", ext, [], runs))
    near = [to_f32(10.0), math.nextafter(to_f32(10.0), math.inf), to_f32(10.0) - 2.0**-20, to_f32(9.999)]
    near = [to_f32(x) for x in near]
    runs = [Run("greedy_one_ulp", params(temperature=0.0), description="id 1 is one f32 ulp above id 0")]
    runs += [Run(f"draw_near_equal_s{s}", only(temperature=1e-5), seed=s, description="temperature 1e-5 turns 1-ulp differences into large weight ratios")
             for s in range(4)]
    runs += [Run(f"near_equal_defaults_s{s}", params(), seed=s) for s in range(3)]
    runs += [Run(f"min_temperature_s{s}", only(temperature=MIN_TEMPERATURE), seed=s,
                 description="temperature 1e-6, the smallest allowed: 1-ulp differences become weight ratios of e^-1") for s in range(3)]
    out.append(Case("near_equal", "Logits one f32 ulp apart: f32 and f64 arithmetic tell them apart differently", near, [], runs))
    one = [NEG] * 5 + [to_f32(-7.0)] + [NEG] * 2
    out.append(Case("one_finite", "Only one finite logit", one, [],
                    [Run("greedy", params(temperature=0.0)), Run("defaults", params(), seed=3),
                     Run("min_p", only(min_p=0.9), seed=3)]))

    # --- errors (§2.8: Internal)
    out.append(Case("error_nan", "A NaN logit is an error", [1.0, math.nan, 0.5], [],
                    [Run("defaults", params(), seed=1), Run("greedy", params(), sampler="greedy")]))
    out.append(Case("error_pos_inf", "A +inf logit is an error", [1.0, math.inf, 0.5], [],
                    [Run("defaults", params(), seed=1), Run("greedy", params(), sampler="greedy")]))
    out.append(Case("error_all_neg_inf", "Every logit -inf is an error", [NEG] * 4, [],
                    [Run("defaults", params(), seed=1), Run("greedy", params(), sampler="greedy")]))

    # --- seeds and steps on a medium vocabulary
    med = random_logits(1, 1000, scale=2.0)
    toks = history(1, 1000, 80, [5, 17, 999])
    runs = seeded("defaults", params(), seeds=SEEDS, steps=(0, 1, 2, 3, 100, 2**32))
    runs += seeded("hot", params(temperature=1.5, top_k=100, top_p=0.99, min_p=0.0, repeat_penalty=1.2, repeat_last_n=32),
                   seeds=(0, 9), steps=(0, 1, 2))
    out.append(Case("vocab_1000", "1,000 ids, a flat distribution: many seeds and steps", med, toks, runs))

    # --- real-model sizes
    # Peaks just above the bulk: tens of candidates survive the defaults (a confident model's
    # logits would leave fewer; vocab_1000 and steps_small have those).
    for n, seed in ((32000, 2), (128256, 3)):
        lg = random_logits(seed, n, scale=4.0, lift=0.75)
        toks = history(seed, n, 128, [int(u * n) for u in uniform(seed, "hot", 4)])
        runs = [Run("greedy", params(temperature=0.0)), Run("greedy_penalized", params(temperature=0.0, repeat_penalty=1.5))]
        runs += seeded("defaults", params(), seeds=(0, 42, 2**64 - 1), steps=(0, 1, 31))
        runs += [Run("no_top_k", params(top_k=0), seed=5), Run("top_k_1", params(top_k=1), seed=5),
                 Run("top_k_vocab", params(top_k=n), seed=5), Run("top_p_only", only(top_p=0.9), seed=5),
                 Run("min_p_only", only(min_p=0.05), seed=5), Run("everything_off", only(), seed=5)]
        out.append(Case(f"vocab_{n}", f"{n:,} ids like a real model's (a broad bulk and 8 peaks just above it)", lg, toks, runs))
    return out


# Request validation (pipelines.md §2.1) for the sampler fields: what TextRequest::from_json must
# accept or reject (InvalidInput with the pointer), without a model.
def validation_cases() -> list[dict[str, Any]]:
    v: list[tuple[str, dict[str, Any], str | None]] = []
    below = math.nextafter(MIN_TEMPERATURE, 0.0)  # the f64 just below 1e-6
    above = math.nextafter(100.0, math.inf)
    ok = [("temperature", 0), ("temperature", 0.0), ("temperature", 100), ("temperature", MIN_TEMPERATURE), ("top_k", 0), ("top_k", 1_048_576),
          ("top_p", 0), ("top_p", 1), ("min_p", 0), ("min_p", 1.0), ("repeat_penalty", 100), ("repeat_penalty", 1e-9),
          ("repeat_last_n", 0), ("repeat_last_n", 1_048_576), ("seed", 0), ("seed", 2**64 - 1), ("seed", None)]
    bad = [("temperature", -0.5), ("temperature", 100.5), ("temperature", below), ("temperature", above),
           ("temperature", 5e-324), ("temperature", 5e-7), ("temperature", "1"), ("top_k", -1), ("top_k", 1_048_577), ("top_k", 2.5),
           ("top_p", -0.1), ("top_p", 1.5), ("min_p", -0.01), ("min_p", 1.01), ("repeat_penalty", 0), ("repeat_penalty", -1),
           ("repeat_penalty", 100.01), ("repeat_last_n", -1), ("repeat_last_n", 1_048_577), ("seed", -1), ("seed", 2**64),
           ("seed", 1.5), ("top_k", True), ("temperature", None)]
    for k, val in ok:
        v.append((f"{k}_ok_{json.dumps(val)}", {"prompt": "x", k: val}, None))
    for k, val in bad:
        v.append((f"{k}_bad_{json.dumps(val)}", {"prompt": "x", k: val}, f"/{k}"))
    out = []
    for name, req, ptr in v:
        clean = "".join(c if c.isalnum() else "_" for c in name).strip("_").lower()
        out.append({"name": clean, "request": req, "expect": "ok" if ptr is None else {"error": "InvalidInput", "pointer": ptr}})
    return out


# =============================================================================================
# Writing


def safetensors_bytes(logits: list[float]) -> bytes:
    data = struct.pack(f"<{len(logits)}f", *logits)
    header = json.dumps({"logits": {"dtype": "F32", "shape": [len(logits)], "data_offsets": [0, len(data)]}},
                        separators=(",", ":")).encode()
    header += b" " * (-len(header) % 8)
    return struct.pack("<Q", len(header)) + header + data


def run_doc(case: Case, run: Run) -> dict[str, Any]:
    doc: dict[str, Any] = {"name": run.name, "sampler": run.sampler, "params": {k: run.params[k] for k in PARAM_KEYS},
                           "seed": run.seed, "step": run.step}
    try:
        choice, t = sample(case.logits, case.tokens, run.sampler, run.params, run.seed, run.step)
    except SamplerError as e:
        doc["expect"] = {"error": e.kind}
        return doc
    for key, margin in t.margins.items():
        if key not in t.exact and margin < MARGIN:
            raise SystemExit(f"error: {case.name}/{run.name}: the {key} decision is {margin:.3g} (relative) from a boundary; "
                             f"pick another seed or value (MARGIN {MARGIN})")
    doc["expect"] = {"id": choice}
    doc["trace"] = {"greedy": t.greedy, "top_k": t.top_k, "top_p": t.top_p, "min_p": t.min_p, "u53": t.u53,
                    "exact_boundary": sorted(t.exact)}
    if run.description:
        doc["description"] = run.description
    return doc


def case_doc(case: Case) -> dict[str, Any]:
    names = [r.name for r in case.runs]
    if len(set(names)) != len(names):
        raise SystemExit(f"error: {case.name}: duplicate run names")
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": "sampler",
        "case": case.name,
        "description": case.description,
        "n_vocab": len(case.logits),
        "tensors": [{"name": "logits", "dtype": "F32", "shape": [len(case.logits)]}],
        "tokens": case.tokens,
        "notes": case.notes,
        "reference": "pipelines.md 2.5 in f64 (tools/reference/gen_sampler.py, sample()), the draw from polyrng.py",
        "runs": [run_doc(case, r) for r in case.runs],
        "generator": GENERATOR,
    }


def validation_doc() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": "sampler_validation",
        "description": "TextRequest::from_json on the sampler fields of pipelines.md 2.1: accepted, or InvalidInput "
                       "with the JSON pointer of the field",
        "cases": validation_cases(),
        "generator": GENERATOR,
    }


def generate(out: str) -> int:
    all_cases = cases()
    if len({c.name for c in all_cases}) != len(all_cases):
        raise SystemExit("error: duplicate case names")
    os.makedirs(out, exist_ok=True)
    for c in all_cases:
        with open(os.path.join(out, f"{c.name}.safetensors"), "wb") as fh:
            fh.write(safetensors_bytes(c.logits))
        with open(os.path.join(out, f"{c.name}.json"), "w", encoding="utf-8", newline="\n") as fh:
            fh.write(fixturelib.tokenizer_fixture_text(case_doc(c)))
    with open(os.path.join(out, "validation.json"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(fixturelib.tokenizer_fixture_text(validation_doc()))
    return len(all_cases)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=DEFAULT_OUT, help="output directory (default: fixtures/small/sampler)")
    parser.add_argument("--check", action="store_true", help="regenerate into a temporary directory and compare")
    args = parser.parse_args(argv)
    if not args.check:
        if os.path.isdir(args.out):
            shutil.rmtree(args.out)
        n = generate(args.out)
        print(f"wrote {n} cases to {args.out}")
        return 0
    with tempfile.TemporaryDirectory() as tmp:
        n = generate(tmp)
        problems = fixturelib.compare_trees(args.out, tmp)
    for line in problems:
        print(line, file=sys.stderr)
    if problems:
        print(f"{len(problems)} problem(s); run python {GENERATOR} and commit the result", file=sys.stderr)
        return 1
    print(f"ok: {n} cases match {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
