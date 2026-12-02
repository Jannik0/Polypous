#!/usr/bin/env python3
"""Generates the quantized-kernel fixtures in fixtures/small/quant/ from gguf-py.

    python tools/reference/gen_quant.py            # regenerate fixtures/small/quant/
    python tools/reference/gen_quant.py --check    # fail if the committed fixtures differ

Layout, sidecar (quant sidecar schema version 1) and cases: docs/testing-strategy.md §3.12. Formats
and formulas: docs/specs/quantization.md §2; tolerances: quantization.md §6.

- `dequantize/`: gguf-py 0.19.0's `gguf.quants.dequantize` is the bit-exact f32 reference. For the
  native types (`Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`) the generator also evaluates quantization.md §2.3's
  formulas with its own implementation (`spec_dequantize`, written from the spec's text, not from
  gguf-py) and stops on any mismatch (any NaN matches any NaN). The block builders are checked to
  round-trip their fields, so each case covers what its description says.
- `qmatvec/`, `qmatmul/`: the dequantized weight times `x` (widened exactly) in f64, plus `bias`,
  rounded once to the compute dtype; `scale_expected` is `Σ_j |w_j · x_j|` in f64, rounded to f32.
  Every product of an f32 weight and an f32/f16/bf16 activation is exact in f64, and `math.fsum`
  sums them correctly rounded, so the bytes don't depend on the CPU's BLAS. The generator checks that
  NumPy's f32 matmul and the scalar accumulation of quantization.md §5.2 meet the tolerance.
- `qget_rows/`: the dequantized rows at `ids`, rounded once to the compute dtype.

Random data comes from NumPy's PCG64 (`integers` and `random` only: integer arithmetic, the same on
every CPU and OS), seeded per case from the case's name (`ggmllib.case_seed`). f16/bf16 rounding is
done by `round_to_dtype` (round to nearest, ties to even, directly from f64).

Needs the pinned versions from requirements.txt (numpy, safetensors, gguf; no PyTorch).
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib.metadata
import math
import os
import platform
import shutil
import sys
import tempfile
from collections.abc import Callable
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import fixturelib  # noqa: E402
import ggmllib  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
DEFAULT_OUT = os.path.join(REPO, "fixtures", "small", "quant")
REQUIREMENTS = os.path.join(HERE, "requirements.txt")
GENERATOR = "tools/reference/gen_quant.py"
PYTHON = "3.14"
PACKAGES = ("numpy", "safetensors", "gguf")

try:
    import gguf
    import gguf.quants
    import numpy as np
    import safetensors
except ImportError as e:  # pragma: no cover - depends on the environment
    gguf = np = safetensors = None  # type: ignore[assignment]
    IMPORT_ERROR: ImportError | None = e
else:
    IMPORT_ERROR = None

# The f16 scale values of the `edge_scales` cases (testing-strategy.md §3.12), as bit patterns.
EDGE_SCALES = (
    0x0000,  # +0
    0x8000,  # -0
    0x0001,  # +2^-24, the smallest subnormal
    0x8001,  # -2^-24
    0x03FF,  # the largest subnormal
    0x0400,  # the smallest normal
    0x7BFF,  # +65504
    0xFBFF,  # -65504
    0x7C00,  # +inf
    0xFC00,  # -inf
    0x7E00,  # quiet NaN
    0x7C01,  # signaling NaN
    0xFD00,  # negative NaN
    0x3C00,  # 1.0
)
F16_ONE, F16_MINUS_ONE, F16_ZERO, F16_MINUS_ZERO, F16_NAN = 0x3C00, 0xBC00, 0x0000, 0x8000, 0x7E00

# ---------------------------------------------------------------------------------------------
# Rounding and f16 helpers.


def round_to_dtype(v: Any, dtype: str) -> Any:
    """Rounds f64 values once to `dtype` (`f32`, `f16`, `bf16`), to nearest with ties to even.
    Returns f64 values that are exact in `dtype` (±inf on overflow). Done directly from f64, so
    there is no double rounding through f32."""
    v = np.asarray(v, dtype=np.float64)
    p, emin, fmax = {"f32": (24, -126, float(np.finfo(np.float32).max)),
                     "f16": (11, -14, 65504.0),
                     "bf16": (8, -126, float.fromhex("0x1.fep127"))}[dtype]
    out = v.copy()
    finite = np.isfinite(v) & (v != 0)
    _, e = np.frexp(np.where(finite, v, 1.0))  # v = m · 2^e with 0.5 <= |m| < 1
    q = np.maximum(e - 1, emin) - (p - 1)  # the exponent of one unit in the last place
    r = np.ldexp(np.rint(np.ldexp(np.where(finite, v, 0.0), -q)), q)
    r = np.where(np.abs(r) > fmax, np.copysign(np.inf, v), r)
    out[finite] = r[finite]
    return out


def dtype_bits(v: Any, dtype: str) -> Any:
    """Values exact in `dtype` as the array that is stored: f32/f16 arrays, bf16 as uint16 bits."""
    v = np.asarray(v, dtype=np.float64)
    if dtype == "f32":
        return v.astype(np.float32)
    if dtype == "f16":
        return v.astype(np.float16)
    return (v.astype(np.float32).view(np.uint32) >> np.uint32(16)).astype(np.uint16)


def from_dtype(a: Any, dtype: str) -> Any:
    """The f64 values of a stored f32/f16/bf16 array (bf16 as uint16 bits)."""
    if dtype == "bf16":
        return (a.astype(np.uint32) << np.uint32(16)).view(np.float32).astype(np.float64)
    return a.astype(np.float64)


def is_subnormal(v: Any, dtype: str) -> Any:
    tiny = {"f32": 2.0**-126, "f16": 2.0**-14, "bf16": 2.0**-126}[dtype]
    v = np.asarray(v, dtype=np.float64)
    return (v != 0) & (np.abs(v) < tiny)


def f16_random(rng: Any, n: int, lo_exp: int, hi_exp: int, signed: bool = True) -> Any:
    """`n` normal f16 bit patterns with exponents in [lo_exp, hi_exp] (unbiased) and random
    mantissas and signs: integer arithmetic only."""
    e = rng.integers(lo_exp + 15, hi_exp + 16, size=n)
    m = rng.integers(0, 1024, size=n)
    s = rng.integers(0, 2, size=n) if signed else np.zeros(n, dtype=np.int64)
    return ((s << 15) | (e << 10) | m).astype(np.uint16)


def uniform(rng: Any, shape: tuple[int, ...], dtype: str, low: float, high: float) -> Any:
    """Values from [low, high) rounded once to `dtype`; f16 subnormals become 0."""
    v = round_to_dtype(low + (high - low) * rng.random(size=shape), dtype)
    return np.where(is_subnormal(v, dtype), 0.0, v)


# ---------------------------------------------------------------------------------------------
# Block builders (quantization.md §2.1) and the spec's formulas (§2.3), independent of gguf-py.


def h(bits: Any) -> Any:
    """quantization.md §2.2's `h`: f16 bit patterns decoded exactly to f32 with integer operations."""
    bits = np.asarray(bits).astype(np.int64)
    sign, exp, man = bits >> 15, (bits >> 10) & 31, bits & 1023
    mag = np.where(
        exp == 0,
        np.ldexp(man.astype(np.float64), -24),
        np.ldexp((man + 1024).astype(np.float64), (exp - 25).clip(-25, 6)),
    )
    mag = np.where(exp == 31, np.where(man == 0, np.inf, np.nan), mag)
    return np.where(sign == 1, -mag, mag).astype(np.float32)


def f(n: Any) -> Any:
    """quantization.md §2.2's `f`: an integer converted to f32 (exact here)."""
    return np.asarray(n).astype(np.float32)


def u16le(b: Any, at: int) -> Any:
    return b[:, at].astype(np.int64) | (b[:, at + 1].astype(np.int64) << 8)


def pack_q8_0(d: Any, qs: Any) -> Any:
    """Blocks from `d` (f16 bits, [n]) and `qs` (i8 values, [n, 32])."""
    out = np.zeros((len(d), 34), dtype=np.uint8)
    out[:, 0], out[:, 1] = d & 0xFF, d >> 8
    out[:, 2:] = np.asarray(qs, dtype=np.int64) & 0xFF
    return out


def fields_q8_0(b: Any) -> dict[str, Any]:
    return {"d": u16le(b, 0), "qs": b[:, 2:].view(np.int8).astype(np.int64)}


def pack_scales_k4(sc: Any, m: Any) -> Any:
    """The 12 `scales` bytes of Q4_K/Q5_K from 6-bit scales and mins ([n, 8]): the inverse of
    `get_scale_min_k4` (quantization.md §2.3's table)."""
    sc, m = np.asarray(sc, dtype=np.int64), np.asarray(m, dtype=np.int64)
    s = np.zeros((len(sc), 12), dtype=np.int64)
    for j in range(4):
        s[:, j] = (sc[:, j] & 63) | ((sc[:, j + 4] >> 4) << 6)
        s[:, j + 4] = (m[:, j] & 63) | ((m[:, j + 4] >> 4) << 6)
        s[:, j + 8] = (sc[:, j + 4] & 15) | ((m[:, j + 4] & 15) << 4)
    return s.astype(np.uint8)


def unpack_scales_k4(s: Any) -> tuple[Any, Any]:
    """`sc(j)` and `m(j)` for j in 0…7 exactly as quantization.md §2.3's table."""
    s = s.astype(np.int64)
    sc = np.zeros((len(s), 8), dtype=np.int64)
    m = np.zeros((len(s), 8), dtype=np.int64)
    for j in range(8):
        if j < 4:
            sc[:, j] = s[:, j] & 63
            m[:, j] = s[:, j + 4] & 63
        else:
            sc[:, j] = (s[:, j + 4] & 15) | ((s[:, j - 4] >> 6) << 4)
            m[:, j] = (s[:, j + 4] >> 4) | ((s[:, j] >> 6) << 4)
    return sc, m


def pack_q4_k(d: Any, dmin: Any, sc: Any, m: Any, q: Any) -> Any:
    """Blocks from `d`, `dmin` (f16 bits), `sc`, `m` ([n, 8], 0…63) and quants `q` ([n, 256], 0…15)."""
    q = np.asarray(q, dtype=np.int64)
    out = np.zeros((len(d), 144), dtype=np.uint8)
    out[:, 0], out[:, 1], out[:, 2], out[:, 3] = d & 0xFF, d >> 8, dmin & 0xFF, dmin >> 8
    out[:, 4:16] = pack_scales_k4(sc, m)
    for p in range(4):
        out[:, 16 + 32 * p:16 + 32 * p + 32] = q[:, 64 * p:64 * p + 32] | (q[:, 64 * p + 32:64 * p + 64] << 4)
    return out


def fields_q4_k(b: Any) -> dict[str, Any]:
    sc, m = unpack_scales_k4(b[:, 4:16])
    qs = b[:, 16:144].astype(np.int64)
    q = np.zeros((len(b), 256), dtype=np.int64)
    for p in range(4):
        q[:, 64 * p:64 * p + 32] = qs[:, 32 * p:32 * p + 32] & 15
        q[:, 64 * p + 32:64 * p + 64] = qs[:, 32 * p:32 * p + 32] >> 4
    return {"d": u16le(b, 0), "dmin": u16le(b, 2), "sc": sc, "m": m, "q": q}


def pack_q5_k(d: Any, dmin: Any, sc: Any, m: Any, q: Any) -> Any:
    """As `pack_q4_k` with quants 0…31: `qh` (bytes 16–47) holds the fifth bits, `qs` (48–175) the rest."""
    q = np.asarray(q, dtype=np.int64)
    out = np.zeros((len(d), 176), dtype=np.uint8)
    out[:, 0], out[:, 1], out[:, 2], out[:, 3] = d & 0xFF, d >> 8, dmin & 0xFF, dmin >> 8
    out[:, 4:16] = pack_scales_k4(sc, m)
    qh = np.zeros((len(d), 32), dtype=np.int64)
    for p in range(4):
        lo, hi = q[:, 64 * p:64 * p + 32], q[:, 64 * p + 32:64 * p + 64]
        out[:, 48 + 32 * p:48 + 32 * p + 32] = (lo & 15) | ((hi & 15) << 4)
        qh |= ((lo >> 4) << (2 * p)) | ((hi >> 4) << (2 * p + 1))
    out[:, 16:48] = qh
    return out


def fields_q5_k(b: Any) -> dict[str, Any]:
    sc, m = unpack_scales_k4(b[:, 4:16])
    qh = b[:, 16:48].astype(np.int64)
    qs = b[:, 48:176].astype(np.int64)
    q = np.zeros((len(b), 256), dtype=np.int64)
    for p in range(4):
        q[:, 64 * p:64 * p + 32] = (qs[:, 32 * p:32 * p + 32] & 15) + 16 * ((qh >> (2 * p)) & 1)
        q[:, 64 * p + 32:64 * p + 64] = (qs[:, 32 * p:32 * p + 32] >> 4) + 16 * ((qh >> (2 * p + 1)) & 1)
    return {"d": u16le(b, 0), "dmin": u16le(b, 2), "sc": sc, "m": m, "q": q}


def pack_q6_k(d: Any, scales: Any, q: Any) -> Any:
    """Blocks from `d` (f16 bits), `scales` ([n, 16], i8 values) and quants `q` ([n, 256], −32…31)."""
    u = np.asarray(q, dtype=np.int64) + 32
    out = np.zeros((len(d), 210), dtype=np.uint8)
    for t in range(2):
        e = u[:, 128 * t:128 * t + 128]
        q1, q2, q3, q4 = e[:, 0:32], e[:, 32:64], e[:, 64:96], e[:, 96:128]
        out[:, 64 * t:64 * t + 32] = (q1 & 15) | ((q3 & 15) << 4)
        out[:, 64 * t + 32:64 * t + 64] = (q2 & 15) | ((q4 & 15) << 4)
        out[:, 128 + 32 * t:128 + 32 * t + 32] = (q1 >> 4) | ((q2 >> 4) << 2) | ((q3 >> 4) << 4) | ((q4 >> 4) << 6)
    out[:, 192:208] = np.asarray(scales, dtype=np.int64) & 0xFF
    out[:, 208], out[:, 209] = d & 0xFF, d >> 8
    return out


def fields_q6_k(b: Any) -> dict[str, Any]:
    ql, qh = b[:, 0:128].astype(np.int64), b[:, 128:192].astype(np.int64)
    q = np.zeros((len(b), 256), dtype=np.int64)
    for t in range(2):
        L, H = ql[:, 64 * t:64 * t + 64], qh[:, 32 * t:32 * t + 32]
        q[:, 128 * t:128 * t + 32] = ((L[:, 0:32] & 15) | (((H >> 0) & 3) << 4)) - 32
        q[:, 128 * t + 32:128 * t + 64] = ((L[:, 32:64] & 15) | (((H >> 2) & 3) << 4)) - 32
        q[:, 128 * t + 64:128 * t + 96] = ((L[:, 0:32] >> 4) | (((H >> 4) & 3) << 4)) - 32
        q[:, 128 * t + 96:128 * t + 128] = ((L[:, 32:64] >> 4) | (((H >> 6) & 3) << 4)) - 32
    return {"d": u16le(b, 208), "scales": b[:, 192:208].view(np.int8).astype(np.int64), "q": q}


PACKERS = {"Q8_0": pack_q8_0, "Q4_K": pack_q4_k, "Q5_K": pack_q5_k, "Q6_K": pack_q6_k}
UNPACKERS = {"Q8_0": fields_q8_0, "Q4_K": fields_q4_k, "Q5_K": fields_q5_k, "Q6_K": fields_q6_k}
FIELD_ORDER = {"Q8_0": ("d", "qs"), "Q4_K": ("d", "dmin", "sc", "m", "q"), "Q5_K": ("d", "dmin", "sc", "m", "q"),
               "Q6_K": ("d", "scales", "q")}


def pack(t: str, **fields: Any) -> Any:
    """Packs blocks of native type `t` and checks that the spec's unpacking gives the fields back."""
    blocks = PACKERS[t](*(np.asarray(fields[k]) for k in FIELD_ORDER[t]))
    back = UNPACKERS[t](blocks)
    for k in FIELD_ORDER[t]:
        if not np.array_equal(np.asarray(back[k]).reshape(np.shape(fields[k])), np.asarray(fields[k])):
            raise SystemExit(f"{t}: packing field {k} does not round-trip")
    return blocks


def spec_dequantize(t: str, blocks: Any) -> Any:
    """quantization.md §2.3, element by element in f32 (vectorized over blocks): every product
    from left to right in the spec's order, the integers converted separately, one f32 operation at
    a time. `blocks` is [n, S] bytes; returns [n, B] f32."""
    fl = UNPACKERS[t](blocks)
    with np.errstate(all="ignore"):
        if t == "Q8_0":
            return f(fl["qs"]) * h(fl["d"])[:, None]
        if t in ("Q4_K", "Q5_K"):
            d, dmin = h(fl["d"])[:, None], h(fl["dmin"])[:, None]
            y = np.zeros((len(blocks), 256), dtype=np.float32)
            for j in range(8):
                d_j = d * f(fl["sc"][:, j:j + 1])
                m_j = dmin * f(fl["m"][:, j:j + 1])
                y[:, 32 * j:32 * j + 32] = (d_j * f(fl["q"][:, 32 * j:32 * j + 32])) - m_j
            return y
        d = h(fl["d"])[:, None]
        y = np.zeros((len(blocks), 256), dtype=np.float32)
        for g in range(16):  # scale g covers elements 16g … 16g + 15 (§2.3: S[i + 2k] of half t)
            y[:, 16 * g:16 * g + 16] = (d * f(fl["scales"][:, g:g + 1])) * f(fl["q"][:, 16 * g:16 * g + 16])
        return y


def gguf_dequantize(t: str, blocks: Any) -> Any:
    with np.errstate(all="ignore"):
        return gguf.quants.dequantize(np.ascontiguousarray(blocks), gguf.GGMLQuantizationType[t])


def same_bits(a: Any, b: Any) -> bool:
    """Bit-identical f32 arrays, any NaN matching any NaN."""
    a, b = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
    both_nan = np.isnan(a) & np.isnan(b)
    return a.shape == b.shape and bool(np.all(both_nan | (a.view(np.uint32) == b.view(np.uint32))))


def dequantize_checked(t: str, blocks2d: Any, row_len: int) -> Any:
    """gguf-py's dequantization of `[rows, row_bytes]` blocks; for native types also the spec's
    formulas, which must agree bit for bit (testing-strategy.md §3.12, Expected values)."""
    ref = gguf_dequantize(t, blocks2d)
    if ref.dtype != np.float32 or ref.shape != (blocks2d.shape[0], row_len):
        raise SystemExit(f"{t}: gguf-py returned {ref.dtype} {ref.shape}")
    if t in ggmllib.NATIVE_TYPES:
        _, s = ggmllib.block_geometry(t)
        mine = spec_dequantize(t, blocks2d.reshape(-1, s)).reshape(ref.shape)
        if not same_bits(mine, ref):
            bad = np.flatnonzero(~((np.isnan(mine) & np.isnan(ref)) | (mine.view(np.uint32) == ref.view(np.uint32))))
            raise SystemExit(f"{t}: quantization.md §2.3's formulas and gguf-py differ at {bad[:8]} "
                             f"({mine.ravel()[bad[:4]]} vs {ref.ravel()[bad[:4]]})")
    return ref


# ---------------------------------------------------------------------------------------------
# Random weights of the native types.


def random_blocks(rng: Any, t: str, n: int, scales: str = "model") -> Any:
    """`n` random blocks of native type `t` with normal f16 scales. `scales="model"` gives weights of
    order 0.01–1 (realistic magnitudes); `"f16_exact"` keeps `d` and `dmin` at 2^-4 and above, so every
    dequantized value is a multiple of 2^-14 and none is an f16 subnormal (for f16 `qget_rows`)."""
    lo, hi = (-4, -2) if scales == "f16_exact" else {"Q8_0": (-10, -7), "Q4_K": (-10, -7), "Q5_K": (-11, -8),
                                                     "Q6_K": (-14, -11)}[t]
    if t == "Q8_0":
        return pack(t, d=f16_random(rng, n, lo, hi), qs=rng.integers(-128, 128, size=(n, 32)))
    if t in ("Q4_K", "Q5_K"):
        return pack(t, d=f16_random(rng, n, lo, hi, signed=False), dmin=f16_random(rng, n, lo - 1, hi - 1, signed=False),
                    sc=rng.integers(0, 64, size=(n, 8)), m=rng.integers(0, 64, size=(n, 8)),
                    q=rng.integers(0, 16 if t == "Q4_K" else 32, size=(n, 256)))
    return pack(t, d=f16_random(rng, n, lo, hi, signed=False), scales=rng.integers(-128, 128, size=(n, 16)),
                q=rng.integers(-32, 32, size=(n, 256)))


def weight(rng: Any, t: str, rows: int, row_len: int, scales: str = "model") -> Any:
    """Random `[rows, row_bytes]` blocks for a `[rows, row_len]` weight."""
    b, s = ggmllib.block_geometry(t)
    return random_blocks(rng, t, rows * row_len // b, scales).reshape(rows, row_len // b * s)


# ---------------------------------------------------------------------------------------------
# Cases.


@dataclasses.dataclass(frozen=True)
class QCase:
    kernel: str
    name: str
    ggml_type: str
    compute_dtype: str
    description: str
    notes: str
    # Builds the case's tensors from the seeded generator: a dict with `blocks` ([rows, row_bytes]
    # u8), `row_len`, and per kernel `x`, `bias` (f64 values exact in the compute dtype) or `ids`.
    build: Callable[[Any], dict[str, Any]]


def dequantize_cases() -> list[QCase]:
    cases = []
    edge_note = ("Scales: +0, -0, ±2^-24, the largest subnormal 0x03ff, the smallest normal 0x0400, ±65504, ±inf, "
                 "quiet NaN 0x7e00, signaling NaN 0x7c01, negative NaN 0xfd00 and 1.0 (f16 bit patterns). "
                 "Special values follow IEEE 754 in quantization.md §2.3's order (§2.4); any NaN matches any NaN.")
    order_note = "Exactly quantization.md §2.3's operations in its order (§2.4): the signed zeros depend on it."

    def edge(t: str) -> QCase:
        e = np.array(EDGE_SCALES, dtype=np.int64)

        def build(rng: Any) -> dict[str, Any]:
            k = len(e)
            if t == "Q8_0":
                blocks = pack(t, d=e, qs=rng.integers(-128, 128, size=(k, 32)))
                return {"blocks": blocks.reshape(k, 34), "row_len": 32}
            if t == "Q6_K":
                blocks = pack(t, d=e, scales=rng.integers(-128, 128, size=(k, 16)), q=rng.integers(-32, 32, size=(k, 256)))
                return {"blocks": blocks.reshape(k, 210), "row_len": 256}
            d, dmin = np.repeat(e, k), np.tile(e, k)
            blocks = pack(t, d=d, dmin=dmin, sc=rng.integers(0, 64, size=(k * k, 8)), m=rng.integers(0, 64, size=(k * k, 8)),
                          q=rng.integers(0, 16 if t == "Q4_K" else 32, size=(k * k, 256)))
            return {"blocks": blocks.reshape(k, -1), "row_len": k * 256}

        if t in ("Q4_K", "Q5_K"):
            desc = (f"{t}: every pair of 14 special f16 values in d (row i) and dmin (block j of the row): "
                    "196 blocks with random scales, mins and quants")
        else:
            desc = f"{t}: each of 14 special f16 values as the scale d (one block per row), random quants"
        return QCase("dequantize", f"{t.lower()}_edge_scales", t, "f32", desc, edge_note, build)

    def all_quants(t: str) -> QCase:
        def build(rng: Any) -> dict[str, Any]:
            if t == "Q8_0":
                d = np.repeat(np.array([F16_ONE, 0x1400, 0xB800, 0x7BFF]), 8)  # 1, 2^-10, -0.5, 65504
                qs = np.tile(np.arange(-128, 128).reshape(8, 32), (4, 1))
                return {"blocks": pack(t, d=d, qs=qs).reshape(4, 8 * 34), "row_len": 256}
            if t in ("Q4_K", "Q5_K"):
                n, levels = 64, 16 if t == "Q4_K" else 32
                k, j = np.arange(n)[:, None], np.arange(8)[None, :]
                sc, m = (k + 8 * j) % 64, (k + 8 * j + 32) % 64
                l = np.arange(256)[None, :]
                q = (l % 32 + k + l // 32) % levels
                blocks = pack(t, d=f16_random(rng, n, -8, -2), dmin=f16_random(rng, n, -9, -3), sc=sc, m=m, q=q)
                return {"blocks": blocks.reshape(4, -1), "row_len": 16 * 256}
            n = 256
            k, i = np.arange(n)[:, None], np.arange(16)[None, :]
            scales = (k + 16 * i) % 256 - 128
            q = (np.arange(256)[None, :] + k) % 64 - 32
            blocks = pack(t, d=f16_random(rng, n, -12, -6), scales=scales, q=q)
            return {"blocks": blocks.reshape(16, -1), "row_len": 16 * 256}

        desc = {
            "Q8_0": "Q8_0: every quant -128…127 with each of the scales 1, 2^-10, -0.5 and 65504 (one row per scale)",
            "Q4_K": "Q4_K: every 6-bit scale and min 0…63 in each of the eight sub-block positions (64 blocks), "
                    "every quant 0…15 in every sub-block; random normal d and dmin",
            "Q5_K": "Q5_K: every 6-bit scale and min 0…63 in each of the eight sub-block positions (64 blocks), "
                    "every quant 0…31 in every sub-block; random normal d and dmin",
            "Q6_K": "Q6_K: every i8 scale -128…127 in each of the 16 scale positions (256 blocks), "
                    "every quant -32…31 in every block; random normal d",
        }[t]
        note = "Scales and mins 32…63 set the high bits of get_scale_min_k4 (quantization.md §2.3)." if t in ("Q4_K", "Q5_K") else ""
        return QCase("dequantize", f"{t.lower()}_all_quants", t, "f32", desc, note, build)

    def signed_zeros(t: str) -> QCase:
        def build(rng: Any) -> dict[str, Any]:
            if t == "Q8_0":
                d = np.repeat(np.array([F16_ZERO, F16_MINUS_ZERO, F16_ONE, F16_MINUS_ONE]), 8)
                qs = np.tile(np.arange(-128, 128).reshape(8, 32), (4, 1))
                return {"blocks": pack(t, d=d, qs=qs).reshape(4, -1), "row_len": 256}
            if t == "Q6_K":
                d = np.repeat(np.array([F16_ZERO, F16_MINUS_ZERO, F16_ONE, F16_MINUS_ONE]), 2)
                pattern = np.array([[0, 5, 0, -7, 0, 0, 127, -128, 0, 1, -1, 0, 0, 3, 0, 0],
                                    [-3, 0, 0, 0, 64, 0, -2, 0, 0, 0, 9, 0, -128, 0, 0, 2]])
                scales = np.tile(pattern, (4, 1))
                q = np.tile(np.arange(256) % 64 - 32, (8, 1))
                return {"blocks": pack(t, d=d, scales=scales, q=q).reshape(4, -1), "row_len": 512}
            dvals = np.array([F16_ZERO, F16_MINUS_ZERO, F16_ONE, F16_MINUS_ONE])
            dmins = np.array([0x3800, 0xB800, F16_ZERO, F16_MINUS_ZERO])  # 0.5, -0.5, +0, -0
            d, dmin = np.repeat(dvals, 4), np.tile(dmins, 4)
            sc = np.tile(np.array([0, 7, 0, 63, 1, 0, 32, 0]), (16, 1))
            m = np.tile(np.array([0, 0, 5, 63, 0, 33, 0, 1]), (16, 1))
            levels = 16 if t == "Q4_K" else 32
            q = rng.integers(0, levels, size=(16, 256))
            q[:, ::3] = 0
            return {"blocks": pack(t, d=d, dmin=dmin, sc=sc, m=m, q=q).reshape(4, -1), "row_len": 4 * 256}

        desc = {
            "Q8_0": "Q8_0: scales +0, -0, 1 and -1 with every quant -128…127: f(q) · h(d) gives -0 for a zero "
                    "scale with a negative quant and for a negative scale with a zero quant",
            "Q6_K": "Q6_K: d of +0, -0, 1 and -1 with sub-block scales of 0 and of both signs and every quant: "
                    "(h(d) · f(S)) · f(q) is -0 for a zero scale and a negative quant, which d · (S · q) would make +0",
            "Q4_K": "Q4_K: d of ±0 and ±1 with dmin of ±0.5 and ±0, scales and mins of 0 and non-zero, quants "
                    "with zeros: the ±0 of (d_a · f(q)) - m_a",
            "Q5_K": "Q5_K: d of ±0 and ±1 with dmin of ±0.5 and ±0, scales and mins of 0 and non-zero, quants "
                    "with zeros: the ±0 of (d_a · f(q)) - m_a",
        }[t]
        return QCase("dequantize", f"{t.lower()}_signed_zeros", t, "f32", desc, order_note, build)

    def random(t: str) -> QCase:
        b, _ = ggmllib.block_geometry(t)

        def build(rng: Any) -> dict[str, Any]:
            return {"blocks": weight(rng, t, 4, 16 * b), "row_len": 16 * b}

        return QCase("dequantize", f"{t.lower()}_random", t, "f32",
                     f"{t}: shape [4, {16 * b}] (4 rows of 16 blocks), random quants and normal f16 scales", "", build)

    for t in ggmllib.NATIVE_TYPES:
        cases += [edge(t), all_quants(t), signed_zeros(t), random(t)]

    def fallback(t: str) -> QCase:
        b, s = ggmllib.block_geometry(t)

        def build(rng: Any) -> dict[str, Any]:
            blocks = rng.integers(0, 256, size=(4, 16, s), dtype=np.uint8)
            if t == "MXFP4":
                # Owner decision (PR 160): no subnormal fixtures. MXFP4's E8M0 exponents 0 and 1 (byte 0
                # of each block) dequantize to f32 subnormals, so they are excluded here explicitly:
                # 0 -> 2 and 1 -> 3. They are covered by a Rust unit test in #142 instead.
                e = blocks[:, :, 0]
                blocks[:, :, 0] = np.where(e < 2, e + 2, e)
            return {"blocks": blocks.reshape(4, 16 * s), "row_len": 16 * b}

        notes = ("Random bytes, so some scales are infinite or NaN (f16) or extreme (E8M0, E4M3). The reference is "
                 "gguf-py's dequantization (quantization.md §2.6), host only.")
        if t == "MXFP4":
            notes += (" E8M0 exponents 0 and 1 are excluded (replaced by 2 and 3) because they give f32 subnormals, "
                      "which fixtures don't contain; they are covered by a Rust unit test in #142 instead.")
        return QCase("dequantize", f"{t.lower()}_random", t, "f32",
                     f"{t} (fallback type): 64 blocks of random bytes in 4 rows", notes, build)

    cases += [fallback(t) for t in ggmllib.FALLBACK_TYPES]
    return cases


@dataclasses.dataclass(frozen=True)
class MatSpec:
    """One qmatvec/qmatmul case: `n` activation rows, `[out, in]` weight."""

    n: int
    inn: int
    out: int
    bias: bool
    dtype: str
    variant: str = ""  # "", "cancel" or "nan_scale"

    def name(self, t: str) -> str:
        if self.variant:
            return f"{t.lower()}_{self.variant}_{self.dtype}"
        return f"{t.lower()}_n{self.n}_in{self.inn}_out{self.out}{'_bias' if self.bias else ''}_{self.dtype}"


QMATVEC = (
    MatSpec(1, 256, 16, False, "f32"),
    MatSpec(8, 256, 33, True, "f32"),
    MatSpec(1, 4096, 33, True, "f32"),
    MatSpec(8, 4096, 16, False, "f32"),
    MatSpec(1, 256, 33, True, "f16"),
    MatSpec(8, 4096, 16, False, "f16"),
    MatSpec(8, 256, 16, True, "bf16"),
    MatSpec(1, 4096, 33, False, "bf16"),
    MatSpec(1, 14336, 16, False, "f32"),  # the row length of Llama 3-8B's ffn_down
    MatSpec(1, 4096, 16, False, "f32", "cancel"),
    MatSpec(8, 256, 16, False, "f32", "nan_scale"),
)
QMATMUL = (
    MatSpec(9, 512, 17, False, "f32"),
    MatSpec(64, 512, 64, True, "f32"),
    MatSpec(9, 4096, 64, False, "f32"),
    MatSpec(64, 4096, 17, False, "f16"),
    MatSpec(9, 4096, 17, True, "f16"),
    MatSpec(64, 512, 64, True, "bf16"),
    MatSpec(9, 4096, 17, False, "bf16"),
)


def flip_low_quant_bit(t: str, blocks: Any, element: int) -> Any:
    """A copy of one block with the lowest quant bit of element `element` flipped."""
    fl = UNPACKERS[t](blocks.reshape(1, -1))
    key = "qs" if t == "Q8_0" else "q"
    fl[key] = fl[key].copy()
    fl[key][0, element] ^= 1
    return pack(t, **fl).reshape(-1)


def mat_case(kernel: str, t: str, spec: MatSpec) -> QCase:
    b, s = ggmllib.block_geometry(t)

    def build(rng: Any) -> dict[str, Any]:
        w = weight(rng, t, spec.out, spec.inn)
        x = uniform(rng, (spec.n, spec.inn), spec.dtype, -2.0, 2.0)
        if spec.variant == "cancel":
            # Each row's second half repeats its first half, except one quant bit, and x's second
            # half is the negated first half: the dot product is one small term, the sum of the
            # magnitudes is large (the case of quantization.md §6 that only `atol · M` passes).
            # The activation at each flipped position is scaled by 2^-12 (exactly), so the remaining
            # term is far below the f32 rounding of the large sums.
            half = spec.inn // 2 // b * s
            w[:, half:] = w[:, :half]
            for r in range(spec.out):
                blk, element = r % (spec.inn // 2 // b), (r * 7) % b
                at = half + blk * s
                w[r, at:at + s] = flip_low_quant_bit(t, w[r, at:at + s], element)
                x[:, blk * b + element] *= 2.0**-12
            x[:, spec.inn // 2:] = -x[:, :spec.inn // 2]
        if spec.variant == "nan_scale":
            # Row 3, its last block: d (the first f16 field, Q6_K's last) set to a quiet NaN.
            at = (spec.inn // b - 1) * s + (208 if t == "Q6_K" else 0)
            w[3, at], w[3, at + 1] = F16_NAN & 0xFF, F16_NAN >> 8
        out = {"blocks": w, "row_len": spec.inn, "x": x}
        if spec.bias:
            out["bias"] = uniform(rng, (spec.out,), spec.dtype, -1.0, 1.0)
        return out

    desc = f"{t}: {spec.n} activation row(s), weight [{spec.out}, {spec.inn}]{', with bias' if spec.bias else ''}, compute dtype {spec.dtype}"
    notes = ("x and bias in the compute dtype (converted to f32 inside, quantization.md §4); accumulation in f32 "
             "in any order; sum-relative tolerance of quantization.md §6.")
    if spec.variant == "cancel":
        desc = (f"{t}: cancelling outputs: each weight row's second half repeats its first half except one quant bit, "
                f"and x's second half is the negated first half (x at the flipped position scaled by 2^-12), so every output "
                f"is one small term of a large sum "
                f"([{spec.out}, {spec.inn}], f32)")
        notes += (" At least half of the outputs miss the plain rtol in f32 (checked by the generator for NumPy's matmul "
                  "and the scalar accumulation): only the atol · M term passes them.")
    if spec.variant == "nan_scale":
        desc = (f"{t}: one block (row 3, its last block) with a NaN scale d: the outputs of weight row 3 are NaN for every "
                f"activation row, all others finite ([{spec.out}, {spec.inn}], {spec.n} rows, f32)")
        notes += " scale_expected is NaN where the output is NaN (Σ|w·x| over a NaN weight)."
    if spec.inn == 14336:
        desc += " (the row length of Llama 3-8B's ffn_down)"
    return QCase(kernel, spec.name(t), t, spec.dtype, desc, notes, build)


QGET_ROWS = (
    ("i64_f32", "i64", "f32", [[9, 0, 4], [4, 4, 9]]),
    ("i32_f32", "i32", "f32", [0, 3, 9, 3, 0, 9, 1]),
    ("i64_f16", "i64", "f16", [9, 9, 0, 2, 0]),
    ("i32_bf16", "i32", "bf16", [[0, 9], [9, 0]]),
)


def get_rows_case(t: str, suffix: str, id_dtype: str, dtype: str, ids: list[Any]) -> QCase:
    b, _ = ggmllib.block_geometry(t)

    def build(rng: Any) -> dict[str, Any]:
        scales = "f16_exact" if dtype == "f16" else "model"
        return {"blocks": weight(rng, t, 10, 2 * b, scales), "row_len": 2 * b, "ids": np.array(ids, dtype=np.int64)}

    notes = "ids include repeats, the first row (0) and the last row (9); out = dequant(W)[ids], rounded once to the compute dtype."
    if dtype == "f16":
        notes += " Scales d and dmin are at least 2^-4, so every dequantized value is a multiple of 2^-14 and none rounds to an f16 subnormal."
    return QCase("qget_rows", f"{t.lower()}_{suffix}", t, dtype,
                 f"{t}: rows of a [10, {2 * b}] weight at {id_dtype} ids of shape {list(np.shape(ids))}, compute dtype {dtype}",
                 notes, build)


def build_cases() -> list[QCase]:
    cases = dequantize_cases()
    for t in ggmllib.NATIVE_TYPES:
        cases += [mat_case("qmatvec", t, s) for s in QMATVEC]
        cases += [mat_case("qmatmul", t, s) for s in QMATMUL]
        cases += [get_rows_case(t, *g) for g in QGET_ROWS]
    keys = [(c.kernel, c.name) for c in cases]
    if len(set(keys)) != len(keys):
        raise SystemExit("duplicate case names")
    return cases


# ---------------------------------------------------------------------------------------------
# Expected values and checks.


def reference_matmul(w: Any, x: Any, bias: Any | None) -> tuple[Any, Any]:
    """(f64 result, f64 Σ|w·x|) per output element `[n, out]`. Each product of an f32 weight and an
    activation (≤ 24 significant bits each) is exact in f64, and `math.fsum` rounds the sum once, so
    the result doesn't depend on summation order or the CPU."""
    w64, x64 = w.astype(np.float64), x.astype(np.float64)
    n, out = x.shape[0], w.shape[0]
    res, mag = np.zeros((n, out)), np.zeros((n, out))
    with np.errstate(all="ignore"):
        for i in range(n):
            prods = w64 * x64[i][None, :]
            for o in range(out):
                p = prods[o]
                terms = list(p) + ([float(bias[o])] if bias is not None else [])
                if np.all(np.isfinite(p)):
                    res[i, o] = math.fsum(terms)
                    mag[i, o] = math.fsum(np.abs(p))
                else:
                    res[i, o] = float(np.sum(p)) + (float(bias[o]) if bias is not None else 0.0)
                    mag[i, o] = float(np.sum(np.abs(p)))
    return res, mag


def within(actual: Any, expected: Any, scale: Any, tol: dict[str, Any]) -> Any:
    """Per element: §3.11's rule with `scale` (NaN exactly where expected is NaN, the same inf)."""
    a, e = np.asarray(actual, dtype=np.float64), np.asarray(expected, dtype=np.float64)
    with np.errstate(all="ignore"):
        close = np.abs(a - e) <= tol["rtol"] * np.abs(e) + tol["atol"] * np.asarray(scale, dtype=np.float64)
    return np.where(np.isnan(e), np.isnan(a), np.where(np.isinf(e), a == e, close & ~np.isnan(a)))


def f32_sequential(w: Any, x: Any, bias: Any | None) -> Any:
    """quantization.md §5.2's scalar accumulation: acc = acc + w_k · x_k in f32, k = 0 … in − 1, then
    the bias, in f32 (vectorized over output elements)."""
    w32, x32 = w.astype(np.float32), x.astype(np.float32)
    acc = np.zeros((x.shape[0], w.shape[0]), dtype=np.float32)
    with np.errstate(all="ignore"):
        for k in range(w.shape[1]):
            acc = acc + x32[:, k:k + 1] * w32[None, :, k]
        if bias is not None:
            acc = acc + bias.astype(np.float32)[None, :]
    return acc


def check_matmul(case: QCase, w: Any, x: Any, bias: Any | None, expected: Any, scale: Any) -> None:
    tol = ggmllib.SUM_RELATIVE[case.compute_dtype]
    with np.errstate(all="ignore"):
        numpy_f32 = x.astype(np.float32) @ w.T.astype(np.float32)
        if bias is not None:
            numpy_f32 = numpy_f32 + bias.astype(np.float32)
    seq = f32_sequential(w, x, bias)
    for label, got in (("NumPy f32 matmul", numpy_f32), ("the f32 scalar accumulation", seq)):
        got = round_to_dtype(got.astype(np.float64), case.compute_dtype)
        ok = within(got, expected, scale, tol)
        if not ok.all():
            i = np.argwhere(~ok)[0]
            raise SystemExit(f"{case.kernel}/{case.name}: {label} misses the tolerance at {tuple(i)}: "
                             f"{got[tuple(i)]} vs {expected[tuple(i)]} (M = {scale[tuple(i)]})")
        if "cancel" in case.name:
            plain = within(got, expected, np.zeros_like(scale), {"rtol": tol["rtol"], "atol": 0.0})
            if 2 * int(plain.sum()) > plain.size:
                raise SystemExit(f"{case.kernel}/{case.name}: {label} meets the plain rtol at {int(plain.sum())} of "
                                 f"{plain.size} outputs; the case must need the atol · M term")
    if "nan_scale" in case.name:
        want = np.zeros(expected.shape, dtype=bool)
        want[:, 3] = True
        if not np.array_equal(np.isnan(expected), want):
            raise SystemExit(f"{case.kernel}/{case.name}: NaN must be exactly in column 3 (weight row 3)")


def tensor_entry(name: str, role: str, dtype: str, arr: Any) -> dict[str, Any]:
    return {"name": name, "role": role, "dtype": dtype, "shape": list(arr.shape)}


ST_DTYPES = {"u8": "uint8", "f32": "float32", "f16": "float16", "bf16": "bfloat16", "i64": "int64", "i32": "int32"}


def serialize(tensors: list[tuple[str, str, Any]]) -> bytes:
    """safetensors bytes of `(name, dtype, array)` (bf16 as uint16 bits), no metadata."""
    keep = []
    specs = {}
    for name, dtype, arr in tensors:
        a = np.ascontiguousarray(arr)
        if a.dtype.byteorder == ">":
            raise SystemExit("big-endian arrays")
        keep.append(a)
        specs[name] = safetensors.TensorSpec(dtype=ST_DTYPES[dtype], shape=list(a.shape), data_ptr=a.ctypes.data,
                                             data_len=a.nbytes)
    return bytes(safetensors.serialize(specs, None))


def make_case(case: QCase, seed: int) -> tuple[dict[str, Any], bytes]:
    """The sidecar and the safetensors bytes of one case."""
    rng = np.random.Generator(np.random.PCG64(seed))
    data = case.build(rng)
    blocks = np.ascontiguousarray(data["blocks"], dtype=np.uint8)
    row_len = data["row_len"]
    rows = blocks.shape[0]
    t = case.ggml_type
    if blocks.shape[1] != ggmllib.row_bytes(t, row_len):
        raise SystemExit(f"{case.kernel}/{case.name}: blocks {blocks.shape} don't match row length {row_len}")
    deq = dequantize_checked(t, blocks, row_len)
    dt = case.compute_dtype
    tensors: list[tuple[str, str, str, Any]] = [("blocks", "blocks", "u8", blocks)]
    if case.kernel == "dequantize":
        expected = deq
        tensors.append(("expected", "expected", "f32", deq))
        reference = f"gguf.quants.dequantize(blocks, GGMLQuantizationType.{t})"
        if is_subnormal(deq, "f32").any():
            raise SystemExit(f"{case.kernel}/{case.name}: dequantized values include f32 subnormals")
    elif case.kernel == "qget_rows":
        ids = data["ids"]
        id_dtype = "i64" if "i64" in case.name else "i32"
        rows_out = deq[ids]
        expected = round_to_dtype(rows_out.astype(np.float64), dt)
        if is_subnormal(expected, dt).any():
            raise SystemExit(f"{case.kernel}/{case.name}: an f16 subnormal in the expected rows")
        tensors.append(("ids", "ids", id_dtype, ids.astype(np.int64 if id_dtype == "i64" else np.int32)))
        tensors.append(("expected", "expected", dt, dtype_bits(expected, dt)))
        reference = f"gguf.quants.dequantize(blocks, GGMLQuantizationType.{t})[ids], rounded once to {dt}"
    else:
        x, bias = data["x"], data.get("bias")
        res, mag = reference_matmul(deq, x, bias)
        expected = round_to_dtype(res, dt)
        scale = mag.astype(np.float32)
        check_matmul(case, deq, x, bias, expected, scale.astype(np.float64))
        for label, v, d in (("x", x, dt), ("bias", bias, dt), ("expected", expected, dt), ("scale", scale, "f32")):
            if v is not None and is_subnormal(v, d).any():
                raise SystemExit(f"{case.kernel}/{case.name}: {label} has {d} subnormals")
        tensors.append(("x", "x", dt, dtype_bits(x, dt)))
        if bias is not None:
            tensors.append(("bias", "bias", dt, dtype_bits(bias, dt)))
        tensors.append(("expected", "expected", dt, dtype_bits(expected, dt)))
        tensors.append((ggmllib.SCALE_NAME, "scale", "f32", scale))
        reference = (f"f64 matmul of x with gguf.quants.dequantize(blocks, GGMLQuantizationType.{t}) transposed"
                     f"{' plus bias' if bias is not None else ''} (math.fsum of the exact products), rounded once to {dt}; "
                     "scale_expected = sum of |w_j * x_j| in f64, rounded to f32")
    tol = ggmllib.EXACT if case.kernel in ("dequantize", "qget_rows") else ggmllib.SUM_RELATIVE[dt]
    sidecar = {
        "schema_version": ggmllib.QUANT_SCHEMA_VERSION,
        "kernel": case.kernel,
        "case": case.name,
        "description": case.description,
        "ggml_type": t,
        "shape": [rows, row_len],
        "compute_dtype": dt,
        "tensors": [tensor_entry(n, r, d, a) for n, r, d, a in tensors],
        "tolerance": dict(tol),
        "reference": reference,
        "notes": case.notes,
        "seed": seed,
        "generator": GENERATOR,
        "versions": None,
    }
    blob = serialize([(n, d, a) for n, _, d, a in tensors])
    return sidecar, blob


def installed_versions() -> dict[str, str]:
    return {
        "python": ".".join(platform.python_version_tuple()[:2]),
        "numpy": np.__version__,
        "gguf": importlib.metadata.version("gguf"),
        "safetensors": safetensors.__version__,
    }


def version_problems() -> list[str]:
    have = installed_versions()
    pins = ggmllib.pinned_versions(REQUIREMENTS)
    problems = [] if have["python"] == PYTHON else [f"Python {have['python']} is running, the fixtures are generated with Python {PYTHON}"]
    return problems + [f"{p} {have[p]} is installed, requirements.txt pins {pins.get(p)}" for p in PACKAGES if pins.get(p) != have[p]]


def generate(out_dir: str, only: str | None = None) -> int:
    versions = installed_versions()
    n = 0
    for case in build_cases():
        if only and only not in f"{case.kernel}/{case.name}":
            continue
        seed = ggmllib.case_seed(case.kernel, case.name)
        sidecar, blob = make_case(case, seed)
        sidecar["versions"] = {k: versions[k] for k in ggmllib.QUANT_VERSIONS_KEYS}
        d = os.path.join(out_dir, case.kernel)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, case.name + ".safetensors"), "wb") as fh:
            fh.write(blob)
        with open(os.path.join(d, case.name + ".json"), "w", encoding="utf-8", newline="\n") as fh:
            fh.write(fixturelib.canonical_json(sidecar))
        n += 1
    return n


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=DEFAULT_OUT, help="output directory (default: fixtures/small/quant)")
    parser.add_argument("--check", action="store_true", help="regenerate into a temporary directory and compare")
    parser.add_argument("--allow-version-mismatch", action="store_true",
                        help="generate with versions other than the pinned ones (never for committed fixtures)")
    args = parser.parse_args(argv)
    if IMPORT_ERROR is not None:
        print(f"error: {IMPORT_ERROR}. Install tools/reference/requirements.txt (docs/dev-environment.md).", file=sys.stderr)
        return 2
    mismatch = version_problems()
    if mismatch and not args.allow_version_mismatch:
        for line in mismatch:
            print(f"error: {line}", file=sys.stderr)
        return 2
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
